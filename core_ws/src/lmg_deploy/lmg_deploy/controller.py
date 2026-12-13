"""Run the two-agent MARL controller without ROS: robot state in, 27 joint targets out.

One step() is one env step of LocoManip-Marl-Paper-v0, in the env's order
(locomanip_marl_env.py: the commands, _get_observations, then
_pre_physics_step):

  1. commands: the velocity command's low-pass; the arm command re-expressed
     in the pelvis frame as it is now and its joint solution solve.step_iters
     iterations on (below);
  2. observations: each agent's terms in export.yaml's legs_obs_terms /
     arms_obs_terms (OBS_TERMS' order, any of them left out), the agent's own
     reward-share lambda among them;
  3. actions: clamp to +-clip; legs = scale * a + default (one scale, or per
     joint from export.yaml's leg_action_scales), the arms as
     mdp.IKPostureArmAction does (below); both bounded to the hard limits +-
     target_margin (negative: inside them), narrowed to target_limits where it
     names a joint (the run's GOLEM position e-stop range, from export.yaml).
     With torque_headroom set, each target is then kept where the PD torque it
     asks for at the measured state, kp (target - q) - kd qd, is within
     torque_headroom x effort_limits (mdp.actions.torque_bounds).

The arm command (mdp.ArmTargetsCommand, one robot): per arm a wrist pose in the
pelvis frame (believed) and its joint solution (seed_q). An arm without a goal
holds its rest pose on the pelvis, its solution the default angles. An arm goal
holds its height over the ground: it is kept in the stance frame (goal_v), the
pelvis's position with its height set to arm_goal_sampler.stance_height over
the ground, upright, its x axis along the pelvis's heading, so the legs
lowering the pelvis bring a low goal within reach and the pelvis's roll and
pitch do not move it. The ground is the lower sole (SOLE_Z in each foot link's
frame) along the IMU's up, and upright is that up (stance_frame). Every step
the goal is re-expressed in the pelvis frame. Its joint solution is damped least squares on
the URDF's kinematics (kinematics.solve_arms, arm_ik.solve): draw_iters
iterations from the goal pool's (arm_goal_pool.npz) row nearest the goal when
it is set, then step_iters every step from the last step's; seed_error is the
solution's wrist position error (m, the worse goal arm). Training's world-fixed
goals (held in the world while the velocity command is still) are not run here:
every goal rides on the stance frame.

The arms (export.yaml's arm_ik: mdp.IKPostureArmAction; Locomanipulation_game's
evals/mujoco/sim.py MarlMujoco is the numpy twin). Per step, from the arms'
14-wide action a:
  - residual: integrated (residual_integrate: leak exp(-dt / leak_s), plus
    gain x a, clamped to +-clamp); held while frozen; the arms observe it as
    their last action;
  - posture: seed_q, inside the target bounds narrowed by limit_margin;
  - trajectory: the target ik_q moves from its own last value (not the
    measured angles) to the posture, each arm's joints together at
    trajectory_max_vel / trajectory_max_acc;
  - arrived: ik_q within arrived_tol (rad) of the posture and seed_error under
    arrived_reach_tol (m);
  - target: ik_q + gravity offset (minus each arm joint's gravity torque at
    ik_q over its kp, gravity in the pelvis frame from the IMU attitude carried
    through imu.frame's pose) + integral + residual scale (arm_residual_scales)
    x residual, then the bounds above;
  - integral: leaks (integral.leak_s); once arrived, integral.gain x each arm's
    integral.rot_weight-weighted DLS step (integral.damping) on the measured
    wrist's error is added; clamped to +-integral.clamp;
  - freeze: the residual is latched once arrived with both wrists within
    freeze.pos_tol / rot_tol of the arm command for settle_s; released when the
    trajectory leaves the posture or the arm goal ends.
reset() starts ik_q at the measured arm angles with everything else zero.

The export format is LocoManip-Marl-Paper-v0's (_check_format): an older export
(the arm seed table's posture, world-frame arm goals, no term lists, an IMU
other than the calibrated torso IMU) is refused, not run as if it were this
one.

With command_filter_tau (export.yaml; s), the velocity command the policies
see and the gait clock reads is the operator's through a first-order low-pass
stepped once per control step and zeroed at reset, as ModalVelocityCommand
filters it in training. It stays live through an arm goal.

Reward share: each actor observes its agent's lambda, the share of the other
agent's command-following reward its own reward included in training (drawn
per episode from export.yaml's reward_share range). The deploy holds one per
agent (set_reward_share), 0.5 by default, inside the trained range.

Recurrent actors (networks.RecurrentTorchScriptNetwork) carry their LSTM
state from step to step; reset() zeroes it, as training did at each episode
start.

Engage blend: with export.yaml's engage_blend_s (s; absent or 0: none), over the
first engage_blend_s of an episode the legs' target goes linearly from the
target the legs held before it (reset()'s held_target: the last command sent,
the pre-pose's hold) to the policy's, then is bounded as in step 3; the legs
observe the blended target as their last action (mdp.BoundedJointPositionAction's
engage_blend_s). It keeps the first commands continuous with the held ones when
the policy's first targets are far from them (an engage from a sagged pose).

Leg target low-pass: with export.yaml's leg_action_lowpass_hz (Hz; absent or 0:
none), after the engage blend the legs' target goes through a one-pole low-pass
per control step, y += alpha (target - y) with alpha = 1 - exp(-2 pi f
control_dt), and is then bounded as in step 3, so the bounds hold every step
(mdp.BoundedJointPositionAction's target_lowpass_hz). Its state y is the filtered
target before the bounds; reset() starts it at held_target (the engage), else
at the measured legs (the default pose without a state). The legs observe the
filtered, bounded target as their last action.

IMU calibration (imu_calibration.py): the policy trained on a level torso IMU
(export.yaml imu.orientation calibrated), so the controller removes the
robot's static torso-IMU offset (MarlController's imu_calibration) from every
state it reads; the observations, the arms' gravity offset, the stance frame
and step() all see the corrected attitude.

Modes follow the training command schedule: navigation (arms holding the rest
pose) until the first arm goal, then the arm goal. A goal may target one arm;
the other keeps its command and joint solution. hold_arms() stops arms where
they are (a canceled or timed-out goal).
"""

import logging
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from lmg_deploy.imu_calibration import FEET, correct_imu, resolve_calibration
from lmg_deploy.kinematics import ArmKinematics
from lmg_deploy.rotations import (compute_pose_error, projected_gravity, quat_apply, quat_apply_inverse, quat_conjugate,
                                  quat_mul, quat_unique, wxyz_to_xyzw)

NUM_JOINTS = 27
NUM_LEGS = 12
UPPER_START = 12
NUM_UPPER_JOINTS = 15
ARM_START = 13
NUM_ARM_JOINTS = 14
# The observation terms step() can build, in order. An export's legs_obs_terms / arms_obs_terms name the ones its
# actors saw, in this order, any left out.
COMMON_OBS_TERMS = ["base_ang_vel", "projected_gravity", "velocity_commands", "ee_targets", "joint_pos", "joint_vel",
                    "gait_phase", "gait_phase_cos"]
LEGS_OBS_TERMS = COMMON_OBS_TERMS + ["actions", "reward_share"]
ARMS_OBS_TERMS = COMMON_OBS_TERMS + ["actions", "wrist_poses", "wrist_errors", "reward_share"]
GRAVITY = 9.81             # m/s^2, the training sim's
SOLE_Z = -0.045            # m: the sole's height in each foot's ankle_roll_link frame (the collision mesh's bottom)
REWARD_SHARE = 0.5         # each agent's lambda unless set_reward_share sets another, kept inside its trained range
LOG = logging.getLogger(__name__)


@dataclass
class RobotState:
    """Hold the measured state one step reads."""

    q: np.ndarray       # (27,) rad, policy order
    dq: np.ndarray      # (27,) rad/s
    quat: np.ndarray    # (4,) IMU orientation, wxyz
    gyro: np.ndarray    # (3,) rad/s, IMU frame


@dataclass
class JointCommand:
    """Hold one step's joint targets and gains, in policy order."""

    q: np.ndarray       # (27,) rad
    kp: np.ndarray      # (27,) Nm/rad
    kd: np.ndarray      # (27,) Nm s/rad


class Mode(Enum):
    """Name the controller's command modes; the values are what ~/state publishes."""

    NAV = "nav"
    ARM = "arm_goal"


def _apply(frame: tuple[np.ndarray, np.ndarray], pose: np.ndarray) -> np.ndarray:
    """Return frame o pose: pose (7,; x y z qw qx qy qz) in frame (position, wxyz) expressed in frame's parent, qw >= 0."""
    pos, quat = frame
    return np.concatenate([pos + quat_apply(quat, pose[:3]), quat_unique(quat_mul(quat, pose[3:]))])


def _relative(frame: tuple[np.ndarray, np.ndarray], pose: np.ndarray) -> np.ndarray:
    """Return frame^-1 o pose: pose (7,; x y z qw qx qy qz) in frame's parent expressed in frame (position, wxyz),
    qw >= 0."""
    pos, quat = frame
    return np.concatenate([quat_apply_inverse(quat, pose[:3] - pos),
                           quat_unique(quat_mul(quat_conjugate(quat), pose[3:]))])


def _check_format(cfg: dict) -> None:
    """Raise ValueError, saying what and why, on a config of an export format this controller does not run.

    It runs LocoManip-Marl-Paper-v0's format (module doc); each refused key or value selects behaviour older exports
    trained with and this controller no longer has.
    """
    def refuse(what: str) -> None:
        """Raise the refusal for what."""
        raise ValueError(f"export.yaml {what}: an older export format, no longer supported by this lmg_deploy (it "
                         "runs LocoManip-Marl-Paper-v0 exports from 2026-12-01 on: README 'Exporting a checkpoint')")

    for key in ("settle_to_arm_s", "settle_to_nav_s"):
        if float(cfg.get(key) or 0.0) != 0.0:
            raise ValueError(f"{key} {cfg[key]}: this lmg_deploy switches between navigation and an arm goal at "
                             "once, as the shipped policy trained; a settle at the switch is no longer supported")
    if cfg.get("arm_goals", True) is not True:
        refuse(f"arm_goals {cfg['arm_goals']!r} (a run that never trained an arm goal)")
    for key, what in (("arm_seed_table", "the seed table's posture, set once per goal"),
                      ("arm_goal_frame", "the arm goals' frame of runs before the stance frame"),
                      ("arm_goal_keeps_walking", "the arm goals' walking switch of runs before the stance frame")):
        if key in cfg:
            refuse(f"{key} ({what})")
    for agent in ("legs", "arms"):
        if cfg.get(f"{agent}_obs_terms") is None:
            refuse(f"without {agent}_obs_terms (every observation term)")
    if cfg.get("rest_pose") is None:
        refuse("without rest_pose")
    ik = cfg.get("arm_ik")
    if not ik:
        refuse("without arm_ik (mdp.IKResidualArmAction's arms)")
    for key in ("trajectory_max_vel", "trajectory_max_acc", "arrived_tol", "arrived_reach_tol", "integral",
                "residual_integrate", "freeze", "solve"):
        if ik.get(key) is None:
            refuse(f"arm_ik without {key}")
    for key in ("draw_iters", "step_iters", "damping", "rot_weight", "low", "high"):
        if ik["solve"].get(key) is None:
            refuse(f"arm_ik.solve without {key} (the arm command's joint solve)")
    sampler = cfg.get("arm_goal_sampler") or {}
    if sampler.get("stance_height") is None:
        refuse("arm_goal_sampler without stance_height (the stance frame)")
    if cfg.get("reward_share") is None:
        refuse("without reward_share (each agent's trained lambda range)")


class MarlController:
    """Step the legs and arms policies and turn their actions into bounded joint targets."""

    def __init__(self, cfg: dict, kinematics: ArmKinematics, legs, arms, imu_calibration: dict | None = None):
        """Read the deploy config (config/example.yaml, export.yaml's keys over it) and start an episode.

        legs / arms: callables numpy -> numpy (networks.py). kinematics needs the IMU frame (imu.frame) among its extra
        frames for arm_ik's gravity offset. imu_calibration: the robot's torso-IMU calibration, {"roll_deg",
        "pitch_deg", "yaw_deg", "rotate_gyro"} (config/imu_calibration.yaml) (imu_calibration.resolve_calibration).
        Raises ValueError on an export format it does not run (_check_format), on a config whose sizes or target
        bounds are wrong, and without a calibration.
        """
        _check_format(cfg)
        self.cfg = cfg
        # the calibration applied to every state read, and the line saying so
        self.imu_calibration, self.imu_calibration_note = resolve_calibration(cfg, imu_calibration)
        LOG.info(self.imu_calibration_note)
        self.kin = kinematics
        self.legs, self.arms = legs, arms
        self.dt = float(cfg["control_dt"])
        self.default = np.asarray(cfg["default_joint_pos"], dtype=np.float64)
        self.kp = np.asarray(cfg["kp"], dtype=np.float64)
        self.kd = np.asarray(cfg["kd"], dtype=np.float64)
        self.clip = float(cfg["clip_actions"])
        self.lower, self.upper = self._position_bounds(kinematics.joint_limits, float(cfg["target_margin"]),
                                                       cfg.get("target_limits"))
        self.legs_scale = self._scales(cfg["leg_action_scales"], NUM_LEGS)
        solve_use_torso = bool((cfg.get("arm_ik") or {}).get("solve", {}).get("use_torso", False))
        self.use_torso = solve_use_torso or (len(cfg["arm_residual_scales"]) == NUM_UPPER_JOINTS)
        self.arm_start = UPPER_START if self.use_torso else ARM_START
        self.num_arm_joints = NUM_UPPER_JOINTS if self.use_torso else NUM_ARM_JOINTS
        self._arm_slice = slice(self.arm_start, NUM_JOINTS)
        self.arms_scale = self._scales(cfg["arm_residual_scales"], self.num_arm_joints)
        tau = float(cfg.get("command_filter_tau") or 0.0)
        self.cmd_alpha = 1.0 - np.exp(-self.dt / tau) if tau > 0.0 else None
        self.gait_period = float(cfg["gait_period"])
        self.engage_blend_steps = int(round(float(cfg.get("engage_blend_s") or 0.0) / self.dt))
        # export.yaml's leg_action_lowpass_hz (module doc, leg target low-pass); 1.0: no filter
        lowpass_hz = float(cfg.get("leg_action_lowpass_hz") or 0.0)
        self.legs_lowpass_alpha = 1.0 - np.exp(-2.0 * np.pi * lowpass_hz * self.dt) if lowpass_hz > 0.0 else 1.0
        self.zero_cmd_eps = float(cfg["zero_cmd_eps"])
        # each agent's trained lambda range (export.yaml reward_share), and the lambda its actor observes
        self.reward_share_range = {agent: tuple(float(v) for v in cfg["reward_share"][agent])
                                   for agent in ("legs", "arms")}
        self.set_reward_share(REWARD_SHARE, REWARD_SHARE)
        self.obs_terms = {agent: self._agent_terms(cfg[f"{agent}_obs_terms"], terms)
                          for agent, terms in (("legs", LEGS_OBS_TERMS), ("arms", ARMS_OBS_TERMS))}
        ranges = cfg["command_ranges"]
        self.cmd_low = np.array([ranges["lin_vel_x"][0], ranges["lin_vel_y"][0], ranges["ang_vel_z"][0]])
        self.cmd_high = np.array([ranges["lin_vel_x"][1], ranges["lin_vel_y"][1], ranges["ang_vel_z"][1]])
        self.torque_headroom = cfg.get("torque_headroom")
        if self.torque_headroom is not None:
            self.effort_limits = np.asarray(cfg["effort_limits"], dtype=np.float64)
        self.num_arms = len(cfg["arms"]["ee_frames"])
        self._init_arm_ik(cfg)
        if len(self.default) != NUM_JOINTS or len(self.kp) != NUM_JOINTS or len(self.kd) != NUM_JOINTS:
            raise ValueError("default_joint_pos, kp and kd need one entry per policy joint (27)")
        self.rest_pose = np.asarray(cfg["rest_pose"], dtype=np.float64).reshape(self.num_arms, 7)
        for arm in range(self.num_arms):
            self.rest_pose[arm, 3:] = quat_unique(self.rest_pose[arm, 3:])
        self.cmd_vel = np.zeros(3)
        self.cmd_filtered = np.zeros(3)
        self.reset(None)

    def reset(self, state: RobotState | None, held_target: np.ndarray | None = None) -> None:
        """Start an episode at the measured state (None: the default pose): navigation, empty histories.

        held_target: the 27 joint targets last sent before the episode (rad): the engage blend starts there (module
        doc, engage blend). None: no blend (a restart of a running policy, the band's release in the sim).
        """
        self.mode = Mode.NAV
        self.last_state = state                 # the stance frame of a goal requested before the next step
        self.believed = self.rest_pose.copy()   # (arms, 7) pelvis frame, wxyz: the arm command
        self.goal_v = self.rest_pose.copy()     # (arms, 7) stance frame, wxyz: each goal arm's goal
        self.goal_arm = np.zeros(self.num_arms, dtype=bool)   # the arm has a goal (else its rest pose)
        self.seed_error = 0.0                   # m: the joint solution's wrist position error, the worse goal arm
        self.steps = 0                          # since reset: the gait clock
        self.cmd_filtered = np.zeros(3)         # the command low-pass starts from zero, as training's does
        # The action terms' state after a reset: the legs see the applied target in action units, the arms zero.
        q_legs = state.q[:NUM_LEGS] if state is not None else self.default[:NUM_LEGS]
        self.legs_last = (q_legs - self.default[:NUM_LEGS]) / self.legs_scale
        # rad, the engage blend's start (None: no blend)
        self.blend_from = (None if held_target is None or not self.engage_blend_steps
                           else np.asarray(held_target, dtype=np.float64)[:NUM_LEGS].copy())
        # rad, the leg target low-pass's state: from the held target at the engage, else the measured legs
        self.legs_lowpass = (np.asarray(held_target, dtype=np.float64)[:NUM_LEGS].copy() if held_target is not None
                             else np.asarray(q_legs, dtype=np.float64).copy())
        self.arms_last = np.zeros(self.num_arm_joints)
        self.residual = np.zeros(self.num_arm_joints)   # the arms' action after the integration
        # arm_ik's state, as IKPostureArmAction.reset leaves it: the target from the measured upper angles, at rest
        self.ik_q = (state.q if state is not None else self.default)[self._arm_slice].copy()
        self.traj_v = np.zeros(self.num_arm_joints)      # the trajectory's velocity (rad/s)
        self.integral = np.zeros(self.num_arm_joints)    # the pose-error integral (rad)
        self.frozen, self.settled_steps = False, 0  # the residual latched (arm_ik.freeze)
        self.posture = self.default[self._arm_slice].copy()
        self.seed_q = self.default[self._arm_slice].copy()   # (15 or 14,) the arm command's joint solution
        self.last_obs: dict[str, np.ndarray] = {}
        for network in (self.legs, self.arms):
            if hasattr(network, "reset"):
                network.reset()

    def set_velocity_command(self, cmd: np.ndarray) -> None:
        """Set the velocity command (vx, vy m/s, wz rad/s, body frame), clipped to the training ranges."""
        self.cmd_vel = np.clip(np.asarray(cmd, dtype=np.float64), self.cmd_low, self.cmd_high)

    def set_reward_share(self, legs: float, arms: float) -> None:
        """Set each agent's reward-share lambda, which its actor observes, clipped into the agent's trained range."""
        self.reward_share = {agent: float(np.clip(value, *self.reward_share_range[agent]))
                             for agent, value in (("legs", legs), ("arms", arms))}

    def request_arm_goal(self, poses: np.ndarray, arms=None) -> None:
        """Start an arm goal: (arms, 7) wrist targets (x, y, z, qw, qx, qy, qz) in the pelvis frame now.

        arms: the arms (indices) the goal targets, None: all. Each other arm keeps its arm command and joint solution,
        and its row of poses is not read. It starts at once, from navigation or replacing the goal in arm mode. Each
        targeted pose is kept in the stance frame from now on (module doc), and its joint solution is solved for it
        from the goal pool's nearest row.
        """
        arms = list(range(self.num_arms)) if arms is None else list(arms)
        poses = np.asarray(poses, dtype=np.float64).reshape(self.num_arms, 7)
        stance = self.stance_frame(self.last_state)
        for arm in arms:
            self.believed[arm, :3] = poses[arm, :3]
            self.believed[arm, 3:] = quat_unique(poses[arm, 3:] / np.linalg.norm(poses[arm, 3:]))
            self.goal_v[arm] = _relative(stance, self.believed[arm])
            self.goal_arm[arm] = True
        self.mode = Mode.ARM
        start = self.default.copy()
        start[self._arm_slice] = self.seed_q
        draw_iters = int(self.arm_ik["solve"]["draw_iters"])
        if self.pool is not None:
            torso_seeds = []
            for arm in arms:
                row = self._nearest_pool_row(arm)
                if self.use_torso and len(row) == 8:
                    torso_seeds.append(float(row[0]))
                    start[self.kin.arm_cols[arm]] = row[1:]
                else:
                    start[self.kin.arm_cols[arm]] = row
            if self.use_torso and torso_seeds and len(arms) == self.num_arms:
                start[self.arm_start] = float(np.mean(torso_seeds))
            self.seed_q = self._solve(start, draw_iters, arms)
        else:
            # No pose table: solve directly from current seed_q, falling back to default if error is above reach tol
            cand = self._solve(start, draw_iters, arms)
            q_check = self.default.copy()
            q_check[self._arm_slice] = cand
            err_cand = max(np.linalg.norm(self.kin.wrist_positions(q_check)[a] - self.believed[a, :3]) for a in arms)
            if err_cand > float(self.arm_ik["arrived_reach_tol"]):
                alt_start = self.default.copy()
                if len(arms) < self.num_arms:
                    alt_start[self._arm_slice] = self.seed_q
                    for arm in arms:
                        cols = self.kin.arm_cols[arm]
                        alt_start[cols] = self.default[cols]
                alt = self._solve(alt_start, max(draw_iters, 60), arms)
                q_alt = self.default.copy()
                q_alt[self._arm_slice] = alt
                err_alt = max(np.linalg.norm(self.kin.wrist_positions(q_alt)[a] - self.believed[a, :3]) for a in arms)
                if err_alt < err_cand:
                    cand = alt
            self.seed_q = cand

    def hold_arms(self, q: np.ndarray, arms) -> None:
        """Stop the arms (indices) where they are: each one's command to its measured wrist pose (kept in the stance
        frame from now on), its joint solution to its measured joint angles (q: rad, policy order), and its trajectory
        stopped there (ik_q at q, at rest), so its target holds the measured pose instead of running on ahead of the
        lagging arm. The other arm keeps its command and trajectory."""
        self.kin.update(q)
        stance = self.stance_frame(self.last_state)
        for arm in arms:
            pos, quat = self.kin.wrist_pose(arm)
            self.believed[arm] = np.concatenate([pos, quat])
            self.goal_v[arm] = _relative(stance, self.believed[arm])
            self.goal_arm[arm] = True
            cols = self.kin.arm_cols[arm]
            # SAFETY: the target steps back onto the measured angles, which only lowers the PD torque it asks for
            self.seed_q[cols - self.arm_start] = q[cols]
            self.ik_q[cols - self.arm_start] = q[cols]
            self.traj_v[cols - self.arm_start] = 0.0
        if self.use_torso and len(arms) > 0:
            self.seed_q[0] = q[self.arm_start]
            self.ik_q[0] = q[self.arm_start]
            self.traj_v[0] = 0.0
        self.mode = Mode.ARM

    def step(self, state: RobotState) -> JointCommand:
        """Run one env step at the measured state and return the joint command."""
        self.kin.update(state.q)
        self.last_state = state                 # the stance frame of a goal requested before the next step
        self._filter_command()
        self._update_arm_command(state)

        self.last_obs = self.observations(state)
        legs_obs, arms_obs = self.last_obs["legs"], self.last_obs["arms"]

        legs_action = np.clip(self.legs(legs_obs), -self.clip, self.clip)
        arms_action = np.clip(self.arms(arms_obs), -self.clip, self.clip)

        target = self.default.copy()
        target[:NUM_LEGS] = self.legs_targets(legs_action, state)
        target[self._arm_slice] = self._posture_arms(state, arms_action)

        # What each agent observes of its action next step (mdp.applied_action).
        self.legs_last = (target[:NUM_LEGS] - self.default[:NUM_LEGS]) / self.legs_scale
        self.arms_last = self.residual.copy()
        self.steps += 1
        return JointCommand(q=target, kp=self.kp.copy(), kd=self.kd.copy())

    def legs_targets(self, legs_action: np.ndarray, state: RobotState) -> np.ndarray:
        """Return the legs' 12 joint targets (rad) for their clipped action at state: scaled, blended at the engage
        (module doc, engage blend; by step()'s count, self.steps), low-passed (leg_action_lowpass_hz), then bounded."""
        target = legs_action * self.legs_scale + self.default[:NUM_LEGS]
        if self.blend_from is not None and self.steps < self.engage_blend_steps:
            # SAFETY: the engage's first targets stay continuous with the held ones (module doc, engage blend)
            target = self.blend_from + (self.steps + 1) / self.engage_blend_steps * (target - self.blend_from)
        if self.legs_lowpass_alpha < 1.0:
            self.legs_lowpass = self.legs_lowpass + self.legs_lowpass_alpha * (target - self.legs_lowpass)
            target = self.legs_lowpass.copy()
        return self._torque_bound(self._bound(target, slice(0, NUM_LEGS)), state, slice(0, NUM_LEGS))

    # -- arm_ik: mdp.IKPostureArmAction ------------------------------------------

    def _init_arm_ik(self, cfg: dict) -> None:
        """Read export.yaml's arm_ik block and the arm command's goal pool and stance height (arm_goal_sampler)."""
        self.arm_ik = c = cfg["arm_ik"]
        num_actions = cfg["arms"].get("num_actions")
        if num_actions is not None and int(num_actions) != self.num_arm_joints:
            raise ValueError(f"arms.num_actions {num_actions}, but arm_ik's action is {self.num_arm_joints} wide")
        if self.num_arms != 2:
            raise ValueError("arm_ik needs two arms")
        arms = self._arm_slice
        self.ik_lower = self.lower[arms] + float(c["limit_margin"])
        self.ik_upper = self.upper[arms] - float(c["limit_margin"])
        rot_weight = float(c["integral"]["rot_weight"])
        self.row_weight = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])
        self.row_weight12 = np.tile(self.row_weight, self.num_arms)
        self.upper_joint_weights = np.ones(self.num_arm_joints, dtype=np.float64)
        if self.use_torso:
            self.upper_joint_weights[0] = float(c["integral"].get("torso_weight", 0.1))
        self.settle_steps = max(1, int(round(float(c["freeze"]["settle_s"]) / self.dt)))
        # the joint solve's range per policy joint (rad): the upper body's from the export (the soft limits less
        # joint_range_margin, as the goal pool was built), the other joints unbounded (the solve holds them)
        solve = c["solve"]
        self.solve_low, self.solve_high = np.full(NUM_JOINTS, -np.inf), np.full(NUM_JOINTS, np.inf)
        self.solve_low[arms] = np.asarray(solve["low"], dtype=np.float64).reshape(-1)
        self.solve_high[arms] = np.asarray(solve["high"], dtype=np.float64).reshape(-1)
        # optional legacy goal pool (export.yaml arm_goal_sampler.pool); omitted by online-IK exports
        sampler = cfg["arm_goal_sampler"]
        if sampler.get("pool"):
            pool = np.load(sampler["pool"])
            self.pool = [(pool[f"poses_{arm}"].astype(np.float64), pool[f"joints_{arm}"].astype(np.float64))
                         for arm in range(self.num_arms)]
        else:
            self.pool = None
        self.stance_height = float(sampler["stance_height"])   # m, the pelvis over the ground in the stance
        # the IMU frame the state's attitude is in (the gravity offset's pelvis-frame gravity) and the feet (the
        # stance frame's ground)
        self.imu_frame = cfg["imu"]["frame"]
        missing = [f for f in (self.imu_frame, *FEET) if f not in self.kin.extra_frames]
        if missing:
            raise ValueError(f"arm_ik needs the frames {missing} among the kinematics' extra frames")

    def _nearest_pool_row(self, arm: int) -> np.ndarray:
        """Return the joint angles of the goal pool's row nearest the arm's goal (stance frame): squared position
        distance plus (solve.rot_weight x rotation angle)^2, the angle squared from 8 (1 - |q . q_row|)."""
        poses, joints = self.pool[arm]
        goal = self.goal_v[arm]
        w2 = float(self.arm_ik["solve"]["rot_weight"]) ** 2
        d = ((poses[:, :3] - goal[:3]) ** 2).sum(axis=1) + w2 * 8.0 * (1.0 - np.abs(poses[:, 3:] @ goal[3:]))
        return joints[int(np.argmin(d))]

    def _solve(self, start: np.ndarray, iters: int, arms) -> np.ndarray:
        """Return seed_q (15 or 14,) with the upper body solved iters iterations from start (27, policy order)
        toward believed; when use_torso is False, only the listed arms update."""
        c = self.arm_ik["solve"]
        solved = self.kin.solve_arms(
            self.believed, start, self.solve_low, self.solve_high, iters=iters,
            damping=float(c["damping"]), rot_weight=float(c["rot_weight"]), use_torso=self.use_torso,
            torso_weight=float(c.get("torso_weight", 0.1)),
            torso_center_gain=float(c.get("torso_center_gain", 0.3)))
        if self.use_torso:
            return solved[self._arm_slice].copy()
        seed = self.seed_q.copy()
        for arm in arms:
            cols = self.kin.arm_cols[arm]
            seed[cols - self.arm_start] = solved[cols]
        return seed

    def stance_frame(self, state: RobotState | None) -> tuple[np.ndarray, np.ndarray]:
        """Return the stance frame's pose in the pelvis frame at state: its origin (3,; m), the IMU's up (calibrated)
        times stance_height less the pelvis's height over the lower sole along it, and its orientation (wxyz), the
        pelvis's heading alone (training's yaw_quat of the root, ZYX): the inverse of the pelvis's pitch and roll,
        which the up gives. The pelvis frame itself without a state (before the first reset at a measured state)."""
        if state is None:
            return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        (_, q_pelvis_imu), *feet = self.kin.frame_poses(state.q, [self.imu_frame, *FEET])
        up = -quat_apply(q_pelvis_imu, projected_gravity(self.corrected_state(state).quat))
        up /= np.linalg.norm(up)
        soles = [float((pos + quat_apply(quat, np.array([0.0, 0.0, SOLE_Z]))) @ up) for pos, quat in feet]
        # up in the pelvis frame is (-sin p, sin r cos p, cos r cos p) for the root's R_z(yaw) R_y(p) R_x(r)
        pitch, roll = np.arctan2(-up[0], np.hypot(up[1], up[2])), np.arctan2(up[1], up[2])
        tilt = quat_mul(np.array([np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]),
                        np.array([np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0]))
        return (self.stance_height + min(soles)) * up, quat_conjugate(tilt)

    def _update_arm_command(self, state: RobotState) -> None:
        """Re-express each goal arm's goal in the pelvis frame at state, then step its joint solution solve.step_iters
        iterations on and measure its wrist error (ArmTargetsCommand._update_command)."""
        self.seed_error = 0.0
        arms = np.flatnonzero(self.goal_arm).tolist()
        if not arms:
            return
        stance = self.stance_frame(state)
        for arm in arms:
            self.believed[arm] = _apply(stance, self.goal_v[arm])
        start = self.default.copy()
        start[self._arm_slice] = self.seed_q
        self.seed_q = self._solve(start, int(self.arm_ik["solve"]["step_iters"]), arms)
        q = self.default.copy()
        q[self._arm_slice] = self.seed_q
        wrists = self.kin.wrist_positions(q)
        self.seed_error = float(max(np.linalg.norm(wrists[arm] - self.believed[arm, :3]) for arm in arms))

    def _posture_arms(self, state: RobotState, action: np.ndarray) -> np.ndarray:
        """Return the upper body's (15 or 14) targets from its action, IKPostureArmAction.process_actions."""
        c = self.arm_ik
        if action.shape != (self.num_arm_joints,):
            raise ValueError(f"arms action of {action.shape}, arm_ik expects ({self.num_arm_joints},)")
        if not self.frozen:
            ri = c["residual_integrate"]
            leak = np.exp(-self.dt / float(ri["leak_s"]))
            self.residual = np.clip(leak * self.residual + float(ri["gain"]) * action,
                                    -float(ri["clamp"]), float(ri["clamp"]))
        self.posture = np.clip(self.seed_q, self.ik_lower, self.ik_upper)
        arms = self._arm_slice
        self.ik_q = self._bound(self._synchronized_step(), arms)
        arrived = self._arrived()
        self._update_integral(arrived)
        target = self.ik_q + self._gravity_offset(state, self.ik_q) + self.integral + self.arms_scale * self.residual
        target = self._torque_bound(self._bound(target, arms), state, arms)
        self._update_freeze(arrived)
        return target

    def _synchronized_step(self) -> np.ndarray:
        """Return the trajectory's next target: all upper-body joints together when use_torso else per arm, along the
        straight line to the posture, the fastest at trajectory_max_vel, slowed to stop there, its velocity changed by
        at most trajectory_max_acc x dt."""
        c, dt = self.arm_ik, self.dt
        vmax, amax = float(c["trajectory_max_vel"]), float(c["trajectory_max_acc"])
        ik = self.ik_q.copy()
        groups = [np.arange(self.num_arm_joints)] if self.use_torso else [
            self.kin.arm_cols[arm] - self.arm_start for arm in range(self.num_arms)]
        for cols in groups:
            delta = self.posture[cols] - self.ik_q[cols]
            dist = max(float(np.abs(delta).max()), 1e-9)
            cap = min(vmax, np.sqrt(2.0 * amax * dist))
            v = delta / dt * min(1.0, cap * dt / dist)
            dv = v - self.traj_v[cols]
            v = self.traj_v[cols] + dv * min(1.0, amax * dt / max(float(np.abs(dv).max()), 1e-12))
            self.traj_v[cols] = v
            ik[cols] = self.ik_q[cols] + v * dt
        return ik

    def _arrived(self) -> bool:
        """Return whether the trajectory's target is within arrived_tol of the posture and the joint solution's wrists
        within arrived_reach_tol of the command (a goal within reach)."""
        c = self.arm_ik
        return bool(np.abs(self.ik_q - self.posture).max() < float(c["arrived_tol"])
                    and self.seed_error < float(c["arrived_reach_tol"]))

    def _wrist_error(self, arm: int) -> np.ndarray:
        """Return the arm's measured wrist (position, axis-angle) error to the arm command, pelvis frame."""
        pos, quat = self.kin.wrist_pose(arm)
        return np.concatenate(compute_pose_error(pos, quat, self.believed[arm, :3], self.believed[arm, 3:]))

    def _update_integral(self, arrived: bool) -> None:
        """Leak the pose-error integral; once arrived, add gain x weighted DLS step on the wrists' error."""
        c = self.arm_ik["integral"]
        self.integral *= np.exp(-self.dt / float(c["leak_s"]))
        if arrived:
            if self.use_torso:
                damp = float(c["damping"]) ** 2 * np.eye(6 * self.num_arms)
                jac = self.kin.coupled_jacobian() * self.row_weight12[:, None]
                jac_q = jac * self.upper_joint_weights[None, :]
                err = np.concatenate([self._wrist_error(arm) for arm in range(self.num_arms)]) * self.row_weight12
                self.integral += float(c["gain"]) * (jac_q.T @ np.linalg.solve(jac_q @ jac.T + damp, err))
            else:
                damp = float(c["damping"]) ** 2 * np.eye(6)
                for arm in range(self.num_arms):
                    jac = self.kin.jacobian(arm) * self.row_weight[:, None]
                    err = self._wrist_error(arm) * self.row_weight
                    cols = self.kin.arm_cols[arm] - self.arm_start
                    self.integral[cols] += float(c["gain"]) * (jac.T @ np.linalg.solve(jac @ jac.T + damp, err))
        self.integral = np.clip(self.integral, -float(c["clamp"]), float(c["clamp"]))

    def _update_freeze(self, arrived: bool) -> None:
        """Latch the residual once arrived with both wrists on the command for settle_s; release when the trajectory
        leaves the posture or the arm goal ends."""
        f = self.arm_ik["freeze"]
        arm_mode = self.mode == Mode.ARM
        self.frozen = self.frozen and arrived and arm_mode
        on_goal = arm_mode
        for arm in range(self.num_arms):
            err = self._wrist_error(arm)
            on_goal = on_goal and np.linalg.norm(err[:3]) < float(f["pos_tol"]) and np.linalg.norm(err[3:]) < float(f["rot_tol"])
        self.settled_steps = self.settled_steps + 1 if (arrived and on_goal and not self.frozen) else 0
        self.frozen = self.frozen or self.settled_steps >= self.settle_steps

    def corrected_state(self, state: RobotState) -> RobotState:
        """Return the measured state with the IMU calibration applied."""
        quat, gyro = correct_imu(state.quat, state.gyro, self.imu_calibration)
        return replace(state, quat=quat, gyro=gyro)

    def gravity_b(self, state: RobotState) -> np.ndarray:
        """Return gravity (m/s^2) in the pelvis frame at the measured state: the IMU's projected gravity (calibrated)
        carried through imu_frame's pose."""
        _, q_pelvis_imu = self.kin.frame_pose(self.imu_frame)
        return GRAVITY * quat_apply(q_pelvis_imu, projected_gravity(self.corrected_state(state).quat))

    def _gravity_offset(self, state: RobotState, arm_q: np.ndarray) -> np.ndarray:
        """Return minus each upper-body joint's gravity torque at arm_q over its kp."""
        q = self.default.copy()
        q[self._arm_slice] = arm_q
        tau = self.kin.gravity_torques(q, self.gravity_b(state))[self._arm_slice]
        return -tau / self.kp[self._arm_slice]

    # -- observations and bounds -----------------------------------------------

    def _agent_terms(self, trained, terms: list[str]) -> list[str]:
        """Return the terms an actor observes: trained (an export's list), checked to be terms, in order."""
        full = list(terms)
        trained = list(trained)
        unknown = [t for t in trained if t not in full]
        order = [full.index(t) for t in trained if t in full]
        if unknown or order != sorted(set(order)):
            raise ValueError(f"obs terms {trained} are not observations this controller builds in its order {full}")
        return trained

    def _position_bounds(self, hard: np.ndarray, margin: float, target_limits: dict | None):
        """Return (lower, upper) per joint (rad): the hard limits widened by margin, narrowed to target_limits."""
        lower, upper = hard[:, 0] - margin, hard[:, 1] + margin
        names = list(self.cfg["joint_names"])
        for name, (low, high) in (target_limits or {}).items():
            if name not in names:
                raise ValueError(f"target_limits names {name!r}, not a policy joint")
            i = names.index(name)
            lower[i], upper[i] = max(lower[i], float(low)), min(upper[i], float(high))
        if np.any(lower > upper):
            raise ValueError("target bounds are empty for some joint")
        return lower, upper

    def _bound(self, target: np.ndarray, joints: slice) -> np.ndarray:
        """Clip the joints' targets to the position bounds."""
        return np.minimum(np.maximum(target, self.lower[joints]), self.upper[joints])

    def _torque_bound(self, target: np.ndarray, state: RobotState, joints: slice) -> np.ndarray:
        """Clip the joints' targets so the PD torque they ask for stays within torque_headroom x effort_limits."""
        if self.torque_headroom is None:
            return target
        q, dq = state.q[joints], state.dq[joints]
        kp, kd = self.kp[joints], self.kd[joints]
        tau = self.torque_headroom * self.effort_limits[joints]
        return np.minimum(np.maximum(target, q + (kd * dq - tau) / kp), q + (kd * dq + tau) / kp)

    def velocity_command(self) -> np.ndarray:
        """Return the operator's velocity command, live in navigation and through an arm goal."""
        return self.cmd_vel.copy()

    def observed_command(self) -> np.ndarray:
        """Return the command the policies see and the gait clock reads: velocity_command low-passed (command_filter_tau)."""
        return self.cmd_filtered.copy() if self.cmd_alpha is not None else self.velocity_command()

    def _filter_command(self) -> None:
        """Step the command low-pass once toward velocity_command."""
        if self.cmd_alpha is not None:
            self.cmd_filtered += self.cmd_alpha * (self.velocity_command() - self.cmd_filtered)

    @staticmethod
    def _scales(per_joint, n: int) -> np.ndarray:
        """Return per_joint as (n,) action scales (rad per action unit); raise ValueError on another length."""
        out = np.asarray(per_joint, dtype=np.float64)
        if out.shape != (n,):
            raise ValueError(f"{len(out)} action scales for {n} joints")
        return out

    def _gait_phase(self, cmd: np.ndarray) -> np.ndarray:
        """Return the sin of each leg's gait phase, then its cos; phase 0 while standing."""
        if np.linalg.norm(cmd) < self.zero_cmd_eps:
            phase = np.zeros(2)
        else:
            p = (self.steps * self.dt % self.gait_period) / self.gait_period
            phase = np.array([p, (p + 0.5) % 1.0])
        angle = 2.0 * np.pi * phase
        return np.concatenate([np.sin(angle), np.cos(angle)])

    def observations(self, state: RobotState) -> dict[str, np.ndarray]:
        """Return each agent's observation vector at the measured state (the IMU calibrated): its terms (obs_terms)
        in the env's order."""
        state = self.corrected_state(state)
        cmd = self.observed_command()
        phase = self._gait_phase(cmd)
        terms = {
            "base_ang_vel": state.gyro,
            "projected_gravity": projected_gravity(state.quat),
            "velocity_commands": cmd,
            "ee_targets": np.concatenate([np.concatenate([p[:3], wxyz_to_xyzw(p[3:])]) for p in self.believed]),
            "joint_pos": state.q - self.default,
            "joint_vel": state.dq,
            "gait_phase": phase[:2],
            "gait_phase_cos": phase[2:],
        }
        legs = {**terms, "actions": self.legs_last, "reward_share": np.array([self.reward_share["legs"]])}
        arms = {**terms, "actions": self.arms_last, "wrist_poses": self._wrist_poses(),
                "wrist_errors": self._wrist_errors(), "reward_share": np.array([self.reward_share["arms"]])}
        return {"legs": np.concatenate([legs[t] for t in self.obs_terms["legs"]]),
                "arms": np.concatenate([arms[t] for t in self.obs_terms["arms"]])}

    def _wrist_poses(self) -> np.ndarray:
        """Return each wrist's pelvis-frame pose as position and xyzw quaternion, concatenated."""
        out = []
        for arm in range(self.num_arms):
            pos, quat = self.kin.wrist_pose(arm)
            out.append(np.concatenate([pos, wxyz_to_xyzw(quat)]))
        return np.concatenate(out)

    def _wrist_errors(self) -> np.ndarray:
        """Return each wrist's (position, axis-angle) error to the arm command, concatenated."""
        out = []
        for arm in range(self.num_arms):
            pos, quat = self.kin.wrist_pose(arm)
            pos_err, rot_err = compute_pose_error(pos, quat, self.believed[arm, :3], self.believed[arm, 3:])
            out.append(np.concatenate([pos_err, rot_err]))
        return np.concatenate(out)
