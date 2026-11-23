"""Run a SuperMimic two-agent policy (Locomanipulation_game h12_train) without ROS: robot state in, 27 joint targets out.

The policy is two TorchScript actors exported by h12_train's ``scripts/export.py`` with an
``export.yaml`` that states everything a controller needs (its ``scripts/deploy_reference.py``
is the reference this module follows):

  1. one proprio frame (87): projected gravity and gyro of the torso IMU (URDF ``imu_link``),
     ``q - default_joint_pos``, ``dq``, and both agents' raw actions of the previous step;
  2. the history: the last ``history_length`` frames, oldest first; at a reset it is that many
     copies of the first frame, whose actions term is zero;
  3. the commands: the legs' ``[vx, vy, wz]`` (pelvis frame), the arms' two tool-frame poses in
     the pelvis frame, each a position (m) and the first two columns of its rotation, row-major;
  4. ``action = [legs(history, velocity), arms(history, tool frames)]``, then
     ``target = clip(default_joint_pos + action_scale * action, target_limits)`` at export.yaml's
     ``kp`` and ``kd``.

Both agents act on every step: the legs follow the velocity command while the arms hold their
tool-frame command, so there is no walking mode and no arm mode. ``set_arm_goals`` and
``request_arm_goal`` take ``<side>_wrist_yaw_link`` poses in the pelvis frame, as MarlController
does, and apply them at once; the tool frame is the wrist frame moved by export.yaml's
``end_effector.offset_m``. The goals are commands in the pelvis frame and move with it: the SLAM
pose is not used. ``end_arm_goal`` returns the arms to their rest command, the tool frames at
the default joint pose. ``set_mode`` accepts both modes and changes nothing.
"""

import os

import numpy as np
import torch

from lmg_deploy.controller import NUM_JOINTS, JointCommand, Mode, RobotState
from lmg_deploy.kinematics import ArmKinematics
from lmg_deploy.rotations import projected_gravity, quat_apply

PROPRIO_TERMS = ["projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions"]
EE_FRAMES = ["left_wrist_yaw_link", "right_wrist_yaw_link"]


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Return the rotation matrix of a wxyz quaternion."""
    return np.stack([quat_apply(q, axis) for axis in np.eye(3)], axis=1)


def tool_command(wrist_poses: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Return the arms' command (18) for (2, 7) wrist poses (x, y, z, qw, qx, qy, qz), pelvis frame.

    Per arm: the tool frame's position (the wrist's moved by offset, m, in the wrist frame), then
    the first two columns of the wrist's rotation, row-major.
    """
    out = []
    for pose in wrist_poses:
        rot = quat_to_matrix(pose[3:] / np.linalg.norm(pose[3:]))
        out.append(np.concatenate([pose[:3] + rot @ offset, rot[:, :2].reshape(-1)]))
    return np.concatenate(out)


class SuperMimicController:
    """Step both actors on the shared proprio history and turn their actions into bounded joint targets."""

    def __init__(self, cfg: dict, kinematics: ArmKinematics, policy_dir: str):
        """Read export.yaml's keys from cfg and load legs.pt and arms.pt from policy_dir.

        Raises ValueError on a config whose sizes, joint order or proprio terms are not this controller's.
        """
        self.cfg = cfg
        self.kin = kinematics
        self.dt = float(cfg["control_dt"])
        self.joint_names = list(cfg["joint_names"])
        self.default = np.asarray(cfg["default_joint_pos"], dtype=np.float64)
        self.kp = np.asarray(cfg["kp"], dtype=np.float64)
        self.kd = np.asarray(cfg["kd"], dtype=np.float64)
        self.scale = np.asarray(cfg["action_scale"], dtype=np.float64)
        if not (len(self.joint_names) == len(self.default) == len(self.kp) == len(self.kd) == len(self.scale)
                == NUM_JOINTS):
            raise ValueError("joint_names, default_joint_pos, kp, kd and action_scale need one entry per joint (27)")
        terms = [t["name"] for t in cfg["proprio_terms"]]
        if terms != PROPRIO_TERMS:
            raise ValueError(f"proprio_terms {terms} are not the frame this controller builds, {PROPRIO_TERMS}")
        limits = cfg["target_limits"]
        self.lower = np.array([limits[j][0] for j in self.joint_names], dtype=np.float64)
        self.upper = np.array([limits[j][1] for j in self.joint_names], dtype=np.float64)
        self.history_length = int(cfg["history_length"])
        ranges = cfg["legs"]["command"]["trained_ranges"]
        self.cmd_low = np.array([ranges[k][0] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
        self.cmd_high = np.array([ranges[k][1] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
        self.offset = np.asarray(cfg["arms"]["command"]["end_effector"]["offset_m"], dtype=np.float64)
        self.slices = {a: slice(cfg[a]["joint_indices"][0], cfg[a]["joint_indices"][-1] + 1) for a in ("legs", "arms")}
        if (self.slices["legs"], self.slices["arms"]) != (slice(0, 12), slice(12, NUM_JOINTS)):
            raise ValueError("the agents' joints are not the legs (0-11) then the torso and arms (12-26)")
        self.policies = {a: torch.jit.load(os.path.join(policy_dir, cfg[a]["policy"]), map_location="cpu").eval()
                         for a in ("legs", "arms")}
        self.num_arms = len(EE_FRAMES)
        self.arm_goals_trained = True
        self.mode = Mode.NAV
        self.kin.update(self.default)
        self.rest_pose = np.stack([np.concatenate(self.kin.wrist_pose(arm)) for arm in range(self.num_arms)])
        self.cmd_vel = np.zeros(3)
        self.arm_goals = self.rest_pose.copy()   # (2, 7) wrist poses, pelvis frame, wxyz; kept across resets
        self.reset(None)

    def reset(self, state: RobotState | None) -> None:
        """Start an episode: an empty history and a zero last action (state is not read)."""
        self.history: np.ndarray | None = None
        self.last_action = np.zeros(NUM_JOINTS)
        self.last_obs: dict[str, np.ndarray] = {}

    def set_slam_pose(self, pos: np.ndarray, quat: np.ndarray) -> None:
        """Ignore the SLAM pose: the arms' goals are pelvis-frame commands."""

    def set_velocity_command(self, cmd: np.ndarray) -> None:
        """Set the legs' command (vx, vy m/s, wz rad/s, pelvis frame), clipped to the trained ranges."""
        self.cmd_vel = np.clip(np.asarray(cmd, dtype=np.float64), self.cmd_low, self.cmd_high)

    def set_arm_goals(self, poses: np.ndarray) -> None:
        """Set the wrist goals, (2, 7) (x, y, z, qw, qx, qy, qz) in the pelvis frame; they apply at once."""
        poses = np.asarray(poses, dtype=np.float64)
        if poses.shape != (self.num_arms, 7):
            raise ValueError(f"arm goals must be {(self.num_arms, 7)}, got {poses.shape}")
        self.arm_goals = poses.copy()

    def request_arm_goal(self, poses: np.ndarray) -> None:
        """Set the wrist goals, as set_arm_goals does."""
        self.set_arm_goals(poses)

    def set_mode(self, mode: str) -> None:
        """Accept "walk" or "arm" and change nothing: both agents act on every step."""
        if mode not in ("walk", "arm"):
            raise ValueError(f"mode must be 'walk' or 'arm', not {mode!r}")

    def end_arm_goal(self) -> None:
        """Return the arms to their rest command."""
        self.arm_goals = self.rest_pose.copy()

    def arm_command(self) -> np.ndarray:
        """Return the arms' command (18) for the current wrist goals."""
        return tool_command(self.arm_goals, self.offset)

    def frame(self, state: RobotState) -> np.ndarray:
        """Return one proprio frame (87) at the measured state."""
        return np.concatenate([projected_gravity(state.quat), state.gyro, state.q - self.default, state.dq,
                               self.last_action])

    def step(self, state: RobotState) -> JointCommand:
        """Run both actors once at the measured state and return the joint command."""
        frame = self.frame(state)
        if self.history is None:
            self.history = np.repeat(frame[None], self.history_length, axis=0)
        else:
            self.history = np.concatenate([self.history[1:], frame[None]])
        commands = {"legs": self.cmd_vel, "arms": self.arm_command()}
        self.last_obs = {"proprio": frame, **commands}
        hist = torch.as_tensor(self.history, dtype=torch.float32)[None]
        with torch.no_grad():
            action = np.concatenate([
                self.policies[a](hist, torch.as_tensor(commands[a], dtype=torch.float32)[None])[0].numpy()
                for a in ("legs", "arms")])
        self.last_action = action.astype(np.float64)
        target = np.clip(self.default + self.scale * self.last_action, self.lower, self.upper)
        self.kin.update(state.q)
        return JointCommand(q=target, kp=self.kp.copy(), kd=self.kd.copy())

    def wrist_errors(self) -> np.ndarray:
        """Return each wrist's position error to its goal (m) at the last step's joint angles, for logging."""
        return np.array([np.linalg.norm(self.arm_goals[arm, :3] - self.kin.wrist_pose(arm)[0])
                         for arm in range(self.num_arms)])
