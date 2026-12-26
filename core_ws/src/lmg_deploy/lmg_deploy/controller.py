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
pelvis frame (believed), and one joint solution of the upper body for both
(seed_q: 15 angles, torso_joint then each arm's 7; both arms hang from the
torso). An arm without a goal holds its rest pose on the pelvis; with no goal on
either arm the solution is the default angles. An arm goal
holds its height over the ground: it is kept in the stance frame (goal_v), the
pelvis's position with its height set to arm_goal_sampler.stance_height over
the ground, upright, its x axis along the pelvis's heading, so the legs
lowering the pelvis bring a low goal within reach and the pelvis's roll and
pitch do not move it. The ground is the lower sole (SOLE_Z in each foot link's
frame) along the IMU's up, and upright is that up (stance_frame). Every step
the goal is re-expressed in the pelvis frame. The joint solution is training's
coupled damped least squares for both wrists on the URDF's kinematics
(kinematics.solve_upper, arm_ik.solve): draw_iters iterations when a goal is
set, each targeted arm and the torso started at the goal pool's
(arm_goal_pool.npz) rows nearest it (with arm_ik.solve.draw_from_last also
from the last solution and from the default angles, the best of the three
kept: request_arm_goal), then
step_iters every step from the last step's; seed_error is the solution's wrist position error (m, the worse goal
arm). Training's world-fixed goals (held in the world while the velocity
command is still) are not run here: every goal rides on the stance frame.

The arms (export.yaml's arm_ik: mdp.IKPostureArmAction with the torso unlocked,
arm_ik.solve.use_torso; Locomanipulation_game's evals/mujoco/sim.py MarlMujoco
is the numpy twin). The arms' action drives the upper body, policy joints 12-26
(torso, left 7, right 7). Per step, from the 15-wide action a:
  - residual: integrated (residual_integrate: leak exp(-dt / leak_s), plus
    gain x a, clamped to +-clamp); held while frozen; the arms observe it as
    their last action;
  - posture: seed_q, inside the target bounds narrowed by limit_margin (an elbow's or wrist's end by the deploy
    config's arm_range where that names it, for the joint solve too);
  - trajectory: the target ik_q moves from its own last value (not the
    measured angles) to the posture, all 15 joints together at
    trajectory_max_vel / trajectory_max_acc;
  - arrived: ik_q within arrived_tol (rad) of the posture and seed_error under
    arrived_reach_tol (m);
  - target: ik_q + gravity offset (minus each joint's gravity torque at ik_q
    over its kp, the torso's carrying the torso and both arms, gravity in the
    pelvis frame from the IMU attitude carried through imu.frame's pose) +
    integral + residual scale (arm_residual_scales) x residual, then the bounds
    above;
  - integral: leaks (integral.leak_s); once arrived, integral.gain x the
    coupled DLS step (integral.damping) on both measured wrists' errors, rows
    weighted by integral.rot_weight and the torso's column by
    integral.torso_weight (TORSO_DEFAULTS without it), is added; clamped to
    +-integral.clamp;
  - freeze: the residual is latched once arrived with both wrists within
    freeze.pos_tol / rot_tol of the arm command for settle_s; released when the
    trajectory leaves the posture or the arm goal ends.
reset() starts ik_q at the measured upper body with everything else zero.

The export format is LocoManip-Marl-Paper-v0's with the torso unlocked
(_check_format): an older export (arms of 14 joints with the torso held, the
arm seed table's posture, world-frame arm goals, no term lists, an IMU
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

Move target: with target_odometry among export.yaml's legs_obs_terms the legs see
how far the current move still has to go (move_target.py), read from the poses
set_base_poses() gives; without them the input is 0. The gait clock may then run
on after a move (target_odometry.correct) until the robot is there.

Walk target: with target among export.yaml's legs_obs_terms the policy walks to targets (walk_target.py): walk_to() gives
one in the odometry's frame, set_base_poses() the poses, and the rule in target_law.py makes the velocity command from both,
in place of set_velocity_command()'s and without the command low-pass. The legs see the way there. Such a policy follows no
velocity command: one that is not zero only stops the walk. With walk_targets in the config the rule drives a policy trained
on velocity commands the same way, until a velocity command that is not zero takes over; without a target nothing changes.

IMU calibration (imu_calibration.py): the policy trained on a level torso IMU
(export.yaml imu.orientation calibrated), so the controller removes the
robot's static torso-IMU offset (MarlController's imu_calibration) from every
state it reads; the observations, the arms' gravity offset, the stance frame
and step() all see the corrected attitude.

Modes follow the training command schedule: navigation (arms holding the rest
pose) until the first arm goal, then the arm goal. A goal may target one arm;
the other keeps its command and joint solution. hold_joints() stops the whole
upper body where it is (a canceled or timed-out goal, the arm guard).
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from scipy.spatial import cKDTree

from lmg_deploy.arm_range import solution_ranges
from lmg_deploy.imu_calibration import FEET, correct_imu, resolve_calibration
from lmg_deploy.kinematics import ArmKinematics
from lmg_deploy.move_target import MoveTarget
from lmg_deploy.rotations import (compute_pose_error, projected_gravity, quat_apply, quat_apply_inverse, quat_conjugate,
                                  quat_mul, quat_unique, wxyz_to_xyzw)
from lmg_deploy.walk_target import LIMITS, WalkTarget, check_aim, check_settings

NUM_JOINTS = 27
NUM_LEGS = 12
UPPER_START = 12           # the upper body the arms' action drives: torso_joint, then both arms (policy order)
NUM_UPPER = 15
# The torso's settings in arm_ik when the export has none: training's ArmKinematics.solve defaults (its torso column
# weight and pull toward 0) and IKPostureArmAction's torso_integral_weight. Exports that set them carry their own.
TORSO_DEFAULTS = {"solve_torso_weight": 0.1, "solve_torso_center_gain": 0.3, "integral_torso_weight": 0.1}
ARM_START = 13
# The observation terms step() can build, in order. An export's legs_obs_terms / arms_obs_terms name the ones its
# actors saw, in this order, any left out.
COMMON_OBS_TERMS = ["base_ang_vel", "projected_gravity", "velocity_commands", "ee_targets", "joint_pos", "joint_vel",
                    "gait_phase", "gait_phase_cos"]
LEGS_OBS_TERMS = COMMON_OBS_TERMS + ["actions", "reward_share"]
ARMS_OBS_TERMS = COMMON_OBS_TERMS + ["actions", "wrist_poses", "wrist_errors", "reward_share"]
MOVE_TERM = "target_odometry"   # the legs' last term, for an export with a target_odometry block (module doc, move target)
WALK_TERM = "target"            # the legs' last term, for a policy that walks to targets (module doc, walk target)
GRAVITY = 9.81             # m/s^2, the training sim's
SOLE_Z = -0.045            # m: the sole's height in each foot's ankle_roll_link frame (the collision mesh's bottom)
REWARD_SHARE = 0.5         # each agent's lambda unless set_reward_share sets another, kept inside its trained range
# N m, torso and both arms (wrists 2.5): what the integral of an arm that is held off by something may go on asking
# for. The hand pushes with about 25 N then, if the arm was wound up already when its goal began.
HOLD_TORQUE = np.array([5.0] + [5.0, 5.0, 5.0, 5.0, 2.5, 2.5, 2.5] * 2)
STOPPED_SHORT = 0.015      # m: a hand farther from where its arm's trajectory has arrived is held off by something
AT_REST = 0.01             # rad/s: an arm whose trajectory is slower has arrived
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


def _or_default(value, key: str) -> float:
    """Return value as a float, or TORSO_DEFAULTS[key] when the export has none (absent or null)."""
    return float(TORSO_DEFAULTS[key] if value is None else value)


def _relative(frame: tuple[np.ndarray, np.ndarray], pose: np.ndarray) -> np.ndarray:
    """Return frame^-1 o pose: pose (7,; x y z qw qx qy qz) in frame's parent expressed in frame (position, wxyz),
    qw >= 0."""
    pos, quat = frame
    return np.concatenate([quat_apply_inverse(quat, pose[:3] - pos),
                           quat_unique(quat_mul(quat_conjugate(quat), pose[3:]))])


def _check_format(cfg: dict) -> None:
    """Raise ValueError, saying what and why, on a config of an export format this controller does not run.

    It runs LocoManip-Marl-Paper-v0's format with the torso unlocked (module doc); each refused key or value selects behaviour older exports
    trained with and this controller no longer has.
    """
    def refuse(what: str) -> None:
        """Raise the refusal for what."""
        raise ValueError(f"export.yaml {what}: an older export format, no longer supported by this lmg_deploy (it "
                         "runs LocoManip-Marl-Paper-v0 exports with the torso unlocked, from 2026-12-09 on: README "
                         "'Exporting a checkpoint')")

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
    if ik["solve"].get("use_torso") is not True:
        refuse(f"arm_ik.solve.use_torso {ik['solve'].get('use_torso')!r} (arms of 14 joints with the torso held; "
               "needs true: the torso and both arms, 15 joints)")
    sampler = cfg.get("arm_goal_sampler") or {}
    for key in ("stance_height", "pool"):
        if sampler.get(key) is None:
            refuse(f"arm_goal_sampler without {key} (the stance frame and the goal pool)")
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
        self.hold_integral = HOLD_TORQUE / self.kp[UPPER_START:]   # rad: hold_joints()'s bound on the integral
        self.clip = float(cfg["clip_actions"])
        self.lower, self.upper = self._position_bounds(kinematics.joint_limits, float(cfg["target_margin"]),
                                                       cfg.get("target_limits"))
        self.legs_scale = self._scales(cfg["leg_action_scales"], NUM_LEGS)
        self.arms_scale = self._scales(cfg["arm_residual_scales"], NUM_UPPER)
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
                          for agent, terms in (("legs", LEGS_OBS_TERMS + [MOVE_TERM, WALK_TERM]), ("arms", ARMS_OBS_TERMS))}
        self.move_target: MoveTarget | None = None   # None: the legs see no distance (module doc, move target)
        if MOVE_TERM in self.obs_terms["legs"]:
            if not (cfg.get("target_odometry") or {}).get("distance"):
                raise ValueError(f"legs_obs_terms has {MOVE_TERM}, but the export has no target_odometry.distance")
            self.move_target = MoveTarget(cfg["target_odometry"], self.dt, self.zero_cmd_eps)
        self.sees_target = WALK_TERM in self.obs_terms["legs"]
        if self.sees_target:
            check_settings((cfg.get("target") or {}).get("law"))
        aim = check_aim((cfg.get("target") or {}).get("aim"))
        # None: no targets (module doc, walk target)
        self.walk = WalkTarget(self.dt, stays=self.sees_target, aim=aim) if self.sees_target or cfg.get("walk_targets") else None
        if self.walk is not None and self.move_target is not None:
            raise ValueError(f"a policy with {MOVE_TERM} follows velocity commands only: it can't walk to targets")
        self.base_poses: tuple[tuple, float] = ((), 0.0)   # set_base_poses()'s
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
        self.joint_hold = False   # hold_joints(): the joint solution stays where it is
        self.integral_before = np.zeros(NUM_UPPER)   # rad: the integral when the running arm goal began
        self.holds = 0            # hold_joints() calls so far, by which the arm guard knows its own hold
        # request_motion()'s path the joint solution runs along: (waypoints (N, 15) rad, dt s, s since its start)
        self.path: tuple[np.ndarray, float, float] | None = None
        self.center_torso = True                # each step's solve pulls the torso toward 0, as training's does
        self.seed_error = 0.0                   # m: the joint solution's wrist position error, the worse goal arm
        self.steps = 0                          # since reset
        self.gait_clock = 0.0                   # control periods since reset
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
        self.arms_last = np.zeros(NUM_UPPER)
        self.residual = np.zeros(NUM_UPPER)   # the arms' action after the integration
        # arm_ik's state, as IKPostureArmAction.reset leaves it: the target from the measured upper body, at rest
        self.ik_q = (state.q if state is not None else self.default)[UPPER_START:].copy()
        self.traj_v = np.zeros(NUM_UPPER)      # the trajectory's velocity (rad/s)
        self.integral = np.zeros(NUM_UPPER)    # the pose-error integral (rad)
        self.frozen, self.settled_steps = False, 0  # the residual latched (arm_ik.freeze)
        self.posture = self.default[UPPER_START:].copy()
        self.seed_q = self.default[UPPER_START:].copy()   # (15,) the arm command's joint solution: the default angles
        self.move_way = np.zeros(3)             # the legs' target_odometry: forward, left (m), counter-clockwise (rad)
        if self.move_target is not None:
            self.move_target.reset()
        if self.walk is not None:
            self.walk.reset()
        self.last_obs: dict[str, np.ndarray] = {}
        for network in (self.legs, self.arms):
            if hasattr(network, "reset"):
                network.reset()

    def set_velocity_command(self, cmd: np.ndarray) -> None:
        """Set the velocity command (vx, vy m/s, wz rad/s, body frame), clipped to the training ranges."""
        self.cmd_vel = np.clip(np.asarray(cmd, dtype=np.float64), self.cmd_low, self.cmd_high)
        if self.cmd_vel.any() and self.walks_to_target():
            if self.walk.staying == "":
                self.walk.stop()
            if not self.sees_target:                # the command takes over, from the speed the robot has
                self.cmd_filtered = self.walk.command.copy()
                self.walk.command, self.walk.target = np.zeros(3), None

    def walk_to(self, target, limits=LIMITS) -> None:
        """Walk to target (x, y m, heading rad; in set_base_poses()'s frame), at most as fast as limits (m/s, rad/s). Raises
        ValueError when this controller takes no targets, or for a target or limits the rule can't keep."""
        if self.walk is None:
            raise ValueError("this policy follows velocity commands and walk_targets is off")
        moving = None if self.walks_to_target() else self.observed_command()
        self.walk.give(target, limits)
        if moving is not None:
            self.walk.command = moving

    def stop_walk(self) -> None:
        """Give the current target up, if there is one: the robot stays where it comes to rest."""
        if self.walk is not None and self.walk.staying == "":
            self.walk.stop()

    def walks_to_target(self) -> bool:
        """Return whether the velocity command comes from walk_to()'s target and not from set_velocity_command()."""
        w = self.walk
        return w is not None and (self.sees_target or w.staying == "" or np.linalg.norm(w.command) > 1e-6)

    def set_base_poses(self, readings: Iterable[tuple[float, float, float, float]], now: float) -> None:
        """Set the readings of where the pelvis stands that came since the last step(), for the next one: each (stamp s,
        x, y m, yaw rad) in a frame that never jumps, oldest first; now: s, the stamps' clock. Unused by a policy without
        a move target."""
        self.base_poses = (tuple(readings), float(now))

    def set_reward_share(self, legs: float, arms: float) -> None:
        """Set each agent's reward-share lambda, which its actor observes, clipped into the agent's trained range."""
        self.reward_share = {agent: float(np.clip(value, *self.reward_share_range[agent]))
                             for agent, value in (("legs", legs), ("arms", arms))}

    def request_arm_goal(self, poses: np.ndarray, arms=None) -> None:
        """Start an arm goal: (arms, 7) wrist targets (x, y, z, qw, qx, qy, qz) in the pelvis frame now.

        arms: the arms (indices) the goal targets, None: all. Each other arm keeps its arm command, and its row of poses
        is not read; its joints may still move in the joint solution, to hold its wrist on that command while the
        torso they share turns. It starts at once, from navigation or replacing the goal in arm mode. Each targeted
        pose is kept in the stance frame from now on (module doc). The upper body's joint solution is solved for both
        wrists' commands from the last one, each targeted arm's joints and the torso started at the goal pool's rows
        nearest its goal (the torso at their mean, as training combines a pair of rows). With arm_ik.solve.draw_from_last
        it is also solved from the last solution unchanged and from the default joint angles, each for draw_iters, and
        the solution of least kinematics.upper_cost is kept, the earlier start (pool, last, default) on a tie
        (training's ArmKinematics.solve_best).
        """
        arms = list(range(self.num_arms)) if arms is None else list(arms)
        poses = np.asarray(poses, dtype=np.float64).reshape(self.num_arms, 7)
        self.joint_hold = False
        self.integral_before = self.integral.copy()
        self.path = None
        self.center_torso = True
        stance = self.stance_frame(self.last_state)
        for arm in arms:
            self.believed[arm, :3] = poses[arm, :3]
            self.believed[arm, 3:] = quat_unique(poses[arm, 3:] / np.linalg.norm(poses[arm, 3:]))
            self.goal_v[arm] = _relative(stance, self.believed[arm])
            self.goal_arm[arm] = True
        self.mode = Mode.ARM
        start = self.default.copy()
        start[UPPER_START:] = self.seed_q
        rows = [self._nearest_pool_row(arm) for arm in arms]   # each [torso, the arm's 7]
        for arm, row in zip(arms, rows):
            start[self.kin.arm_cols[arm]] = row[1:]
        start[UPPER_START] = float(np.mean([row[0] for row in rows]))
        solve = self.arm_ik["solve"]
        iters = int(solve["draw_iters"])
        starts = [start]
        if solve.get("draw_from_last"):
            last = self.default.copy()
            last[UPPER_START:] = self.seed_q
            starts += [last, self.default.copy()]
        seed = self._solve(starts[0], iters)
        if len(starts) > 1:
            rot_weight = float(solve["rot_weight"])
            best = self._upper_cost(seed, rot_weight)
            for other in starts[1:]:
                candidate = self._solve(other, iters)
                cost = self._upper_cost(candidate, rot_weight)
                if cost < best:   # strictly lower: a tie keeps the earlier start
                    seed, best = candidate, cost
        self.seed_q = seed

    def solve_candidates(self, poses: np.ndarray, stance: tuple, last: np.ndarray,
                         count: int) -> list[tuple[np.ndarray, tuple[float, float]]]:
        """Return joint solutions (15,) of the wrists' goals poses ((arms, 7), pelvis frame), each with its worse arm's
        error (m, rad): from last (15,), with the torso left free and three times the iterations so that a short step
        ends near it, and as request_arm_goal() solves them from the default joints and from the count pool rows nearest
        each arm's goal in the stance frame stance.

        For goal_planner's solver, on a controller of its own: it sets this controller's arm command.
        """
        for arm, pose in enumerate(poses):
            self.believed[arm] = pose
            self.goal_v[arm] = _relative(stance, self.believed[arm])
        rows = [self._nearest_pool_rows(arm, count) for arm in range(self.num_arms)]
        starts = [last, self.default[UPPER_START:]]
        for pair in zip(*rows):
            start = np.empty(NUM_UPPER)
            start[0] = float(np.mean([row[0] for row in pair]))
            for cols, row in zip(self.kin.upper_arm_cols, pair):
                start[cols] = row[1:]
            starts.append(start)
        found = []
        q = self.default.copy()
        draw_iters = int(self.arm_ik["solve"]["draw_iters"])
        for index, start in enumerate(starts):
            q[UPPER_START:] = start
            solution = self._solve(q, 3 * draw_iters, center_torso=False) if index == 0 else self._solve(q, draw_iters)
            solution = np.clip(solution, self.ik_lower, self.ik_upper)
            reached = self.default.copy()
            reached[UPPER_START:] = solution
            errors = [compute_pose_error(at[:3], at[3:], goal[:3], goal[3:])
                      for at, goal in zip(self.kin.wrist_poses_at(reached), self.believed)]
            found.append((solution, (max(float(np.linalg.norm(p)) for p, _ in errors),
                                     max(float(np.linalg.norm(r)) for _, r in errors))))
        return found

    def request_motion(self, poses: np.ndarray, arms, path: np.ndarray, dt: float, center_torso: bool = True) -> None:
        """Start an arm goal along a checked path: request_arm_goal()'s poses and arms, and path (N, 15) rad.

        The wrists' commands are the goal's at once, as for any goal. The joint solution runs along the path, a waypoint
        every dt s (0: it goes to the last one at once, so the trajectory's own limits make a straight joint move), and
        is solved for the goal again from the path's end. center_torso False: for poses at the arms' limits, which cannot
        make up for the torso being pulled toward 0, so that the hands would drift off them.
        """
        stance = self.stance_frame(self.last_state)
        for arm in arms:
            self.believed[arm, :3] = poses[arm, :3]
            self.believed[arm, 3:] = quat_unique(poses[arm, 3:] / np.linalg.norm(poses[arm, 3:]))
            self.goal_v[arm] = _relative(stance, self.believed[arm])
            self.goal_arm[arm] = True
        self.mode = Mode.ARM
        self.joint_hold = False
        self.integral_before = self.integral.copy()
        self.path = (np.asarray(path, dtype=np.float64), float(dt), 0.0)
        self.center_torso = bool(center_torso)

    def _step_path(self) -> None:
        """Move the joint solution one step along the path; at its end the goal is solved again from there."""
        path, dt, elapsed = self.path
        elapsed += self.dt
        at = elapsed / dt if dt > 0.0 else np.inf
        if at >= len(path) - 1:
            self.seed_q = path[-1].copy()
            # the trajectory still has to arrive before the goal may be solved afresh
            if np.abs(self.ik_q - self.seed_q).max() < float(self.arm_ik["arrived_tol"]):
                self.path = None
        else:
            low = int(at)
            self.seed_q = path[low] + (at - low) * (path[low + 1] - path[low])
        if self.path is not None:
            self.path = (path, dt, elapsed)

    def _upper_cost(self, upper: np.ndarray, rot_weight: float) -> float:
        """Return kinematics.upper_cost of the upper body's joint solution upper (15,) for both wrists' commands."""
        q = self.default.copy()
        q[UPPER_START:] = upper
        return self.kin.upper_cost(self.believed, q, rot_weight)

    def hold_joints(self, q: np.ndarray, arms=None) -> None:
        """Stop the torso and the arms (indices, default both) at the measured joint angles q (rad, policy order) until
        the next arm goal. Another arm keeps its commanded joints and what it carries if it was at rest, so that a hand
        holding something does not sink a little with every cancel of the other; else it stops too.

        The joint solution, the trajectory and so the targets stay where they are, and the wrists' commands follow them.
        A hold of the wrists' poses instead would let the solve turn the torso back and swing the elbows around the hands.

        SAFETY: the integral carries the arm's load, but winds up against anything the hand is stopped by, and would go on
        pressing. An arm whose trajectory has arrived, but whose hand is STOPPED_SHORT of it, therefore keeps only the
        smaller of what each joint carried when the goal began and carries now, at most hold_integral. A hand on its way
        or in place keeps what it carries. The price: a load picked up a second or two ago can sag.
        """
        arrived = np.concatenate([self.default[:UPPER_START], self.ik_q])
        wanted = self.kin.wrist_poses_at(arrived)
        self.kin.update(q)
        joints = [np.array([0])]   # columns of the upper body
        for arm in range(self.num_arms):
            cols = self.kin.arm_cols[arm] - UPPER_START
            if arms is not None and arm not in arms and np.abs(self.traj_v[cols]).max() < AT_REST:
                continue
            joints.append(cols)
            short = np.linalg.norm(self.kin.wrist_pose(arm)[0] - wanted[arm][:3])
            if short > STOPPED_SHORT and np.abs(self.traj_v[cols]).max() < AT_REST:
                before, now = self.integral_before[cols], self.integral[cols]
                carried = np.minimum(np.minimum(np.abs(before), np.abs(now)), self.hold_integral[cols])
                self.integral[cols] = np.where(before * now > 0.0, np.sign(now) * carried, 0.0)
        cols = np.concatenate(joints)
        # SAFETY: the target steps back onto the measured angles, which only lowers the PD torque it asks for
        self.ik_q[cols] = q[UPPER_START:][cols]
        self.seed_q = self.ik_q.copy()
        self.traj_v[:] = 0.0
        self.path = None
        self.center_torso = True
        self.goal_arm[:] = True
        self.residual[:] = 0.0
        self.frozen, self.settled_steps = False, 0
        self.joint_hold = True
        self.holds += 1
        self.mode = Mode.ARM
        self._command_held_joints(self.last_state)

    def step(self, state: RobotState, periods: float = 1.0, left_out: float = 0.0) -> JointCommand:
        """Run one env step at the measured state and return the joint command.

        periods: control periods since the last step, which the gait clock moves on by (0 at an episode's first step).
        left_out: the periods that passed beyond these, which only the move target counts. Everything else moves on by
        one step.
        """
        if self.steps:
            self.gait_clock += periods
        self.kin.update(state.q)
        self.last_state = state                 # the stance frame of a goal requested before the next step
        if self.walk is not None:
            walking = self.walks_to_target()
            self.walk.step(self._heading(state), *self.base_poses, periods + left_out)
            if walking:                             # its last step too: the low-pass goes on from the walk's speed
                self.cmd_filtered = self.walk.command.copy()
        self._filter_command()
        if self.move_target is not None:
            self.move_way = self.move_target.step(self.observed_command(), self.velocity_command(), periods + left_out,
                                                  *self.base_poses)
        self._update_arm_command(state)

        self.last_obs = self.observations(state)
        legs_obs, arms_obs = self.last_obs["legs"], self.last_obs["arms"]

        legs_action = np.clip(self.legs(legs_obs), -self.clip, self.clip)
        arms_action = np.clip(self.arms(arms_obs), -self.clip, self.clip)

        target = self.default.copy()
        target[:NUM_LEGS] = self.legs_targets(legs_action, state)
        target[UPPER_START:] = self._posture_arms(state, arms_action)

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
        if num_actions is not None and int(num_actions) != NUM_UPPER:
            raise ValueError(f"arms.num_actions {num_actions}, but arm_ik's action is {NUM_UPPER} wide")
        if self.num_arms != 2:
            raise ValueError("arm_ik needs two arms")
        if list(self.kin.upper_cols) != list(range(UPPER_START, NUM_JOINTS)):
            raise ValueError("the kinematics' upper body is not the policy's joints 12-26 [torso, left 7, right 7]")
        upper = slice(UPPER_START, NUM_JOINTS)
        # the integral's weights: both wrists' rows [position, rot_weight x rotation], the torso's column
        # torso_weight (training's torso_integral_weight; TORSO_DEFAULTS when the export has none), the arms' 1
        rot_weight = float(c["integral"]["rot_weight"])
        self.row_weight = np.tile([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight], self.num_arms)
        self.joint_weight = np.ones(NUM_UPPER)
        self.joint_weight[0] = _or_default(c["integral"].get("torso_weight"), "integral_torso_weight")
        # the joint solve's torso column weight and pull toward 0 (training's ArmKinematics.solve arguments)
        self.solve_torso_weight = _or_default(c["solve"].get("torso_weight"), "solve_torso_weight")
        self.solve_torso_center_gain = _or_default(c["solve"].get("torso_center_gain"), "solve_torso_center_gain")
        self.settle_steps = max(1, int(round(float(c["freeze"]["settle_s"]) / self.dt)))
        # the joint solve's range per policy joint and the range its solution is cut to (rad): the upper body's from the
        # export (the soft limits less joint_range_margin, as the goal pool was built; the target bounds less
        # limit_margin), widened by the deploy config's arm_range; the other joints unbounded (the solve holds them).
        # SAFETY: the target bounds stay. What is left between them and a solution is all the gravity offset and the
        # integral have to hold the arm up with, so at a small margin the arm may droop from where it was sent.
        solve = [np.asarray(c["solve"][end], dtype=np.float64).reshape(-1) for end in ("low", "high")]
        (low, high), (self.ik_lower, self.ik_upper) = solution_ranges(
            self.cfg["joint_names"][UPPER_START:], (self.lower[upper], self.upper[upper]), solve, float(c["limit_margin"]),
            cfg.get("arm_range"))
        self.solve_low, self.solve_high = np.full(NUM_JOINTS, -np.inf), np.full(NUM_JOINTS, np.inf)
        self.solve_low[upper], self.solve_high[upper] = low, high
        # the goal pool's wrist poses (stance frame) and joint solutions per arm, each [torso, the arm's 7]
        # (export.yaml arm_goal_sampler.pool; marl_deploy_node makes the path absolute)
        sampler = cfg["arm_goal_sampler"]
        pool = np.load(sampler["pool"])
        self.pool = [(pool[f"poses_{arm}"].astype(np.float64), pool[f"joints_{arm}"].astype(np.float64))
                     for arm in range(self.num_arms)]
        # each arm's pool poses as points [position, 2 x rot_weight x quaternion]: their squared distance is
        # _nearest_pool_row's metric for the quaternion's nearer sign, so a tree finds its row
        self._pool_scale = 2.0 * float(c["solve"]["rot_weight"])
        self._pool_trees = [cKDTree(np.hstack([poses[:, :3], self._pool_scale * poses[:, 3:]])) for poses, _ in self.pool]
        self.stance_height = float(sampler["stance_height"])   # m, the pelvis over the ground in the stance
        # the IMU frame the state's attitude is in (the gravity offset's pelvis-frame gravity) and the feet (the
        # stance frame's ground)
        self.imu_frame = cfg["imu"]["frame"]
        missing = [f for f in (self.imu_frame, *FEET) if f not in self.kin.extra_frames]
        if missing:
            raise ValueError(f"arm_ik needs the frames {missing} among the kinematics' extra frames")

    def _nearest_pool_row(self, arm: int) -> np.ndarray:
        """Return the joint angles [torso, the arm's 7] of the goal pool's row nearest the arm's goal (stance frame): squared position
        distance plus (solve.rot_weight x rotation angle)^2, the angle squared from 8 (1 - |q . q_row|).

        For unit quaternions 8 (1 - |q . q_row|) is 4 |q -+ q_row|^2 at the nearer sign, so the metric is the squared
        distance between [p, 2 rot_weight q] points: the pool's tree is queried with the goal's quaternion and its
        negative, and the nearer hit kept (the first on a tie)."""
        goal = self.goal_v[arm]
        tree = self._pool_trees[arm]
        hits = [tree.query(np.concatenate([goal[:3], sign * self._pool_scale * goal[3:]])) for sign in (1.0, -1.0)]
        (d_pos, row_pos), (d_neg, row_neg) = hits
        return self.pool[arm][1][int(row_pos if d_pos <= d_neg else row_neg)]

    def _nearest_pool_rows(self, arm: int, count: int) -> list[np.ndarray]:
        """Return the count rows nearest the arm's goal, the nearest first, as _nearest_pool_row returns its one."""
        goal, tree = self.goal_v[arm], self._pool_trees[arm]
        best = {}
        for sign in (1.0, -1.0):
            distances, rows = tree.query(np.concatenate([goal[:3], sign * self._pool_scale * goal[3:]]), k=count)
            for distance, row in zip(np.atleast_1d(distances), np.atleast_1d(rows)):
                best[int(row)] = min(float(distance), best.get(int(row), np.inf))
        return [self.pool[arm][1][row] for row in sorted(best, key=best.get)[:count]]

    def _solve(self, start: np.ndarray, iters: int, center_torso: bool = True) -> np.ndarray:
        """Return the upper body's joint solution (15,): iters coupled solve iterations from start's (27, policy order)
        toward both wrists' commands (believed). center_torso False leaves out training's pull of the torso toward 0."""
        c = self.arm_ik["solve"]
        solved = self.kin.solve_upper(self.believed, start, self.solve_low, self.solve_high, iters=iters,
                                      damping=float(c["damping"]), rot_weight=float(c["rot_weight"]),
                                      torso_weight=self.solve_torso_weight,
                                      torso_center_gain=self.solve_torso_center_gain if center_torso else 0.0)
        return solved[UPPER_START:].copy()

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

    def _heading(self, state: RobotState) -> float:
        """Return the pelvis's heading at state by the calibrated IMU (rad, the IMU's own zero)."""
        ((_, q_pelvis_imu),) = self.kin.frame_poses(state.q, [self.imu_frame])
        w, x, y, z = quat_mul(self.corrected_state(state).quat, quat_conjugate(q_pelvis_imu))
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    def _update_arm_command(self, state: RobotState) -> None:
        """Re-express each goal arm's goal in the pelvis frame at state, then step the upper body's joint solution
        solve.step_iters coupled iterations on, toward both wrists' commands, and measure the goal arms' wrist error
        (ArmTargetsCommand._update_command)."""
        self.seed_error = 0.0
        arms = np.flatnonzero(self.goal_arm).tolist()
        if not arms:
            return
        stance = self.stance_frame(state)
        if self.joint_hold:
            self._command_held_joints(state)
            return
        for arm in arms:
            self.believed[arm] = _apply(stance, self.goal_v[arm])
        if self.path is not None:
            self._step_path()
            self.seed_error = np.inf   # not at the goal yet: neither the integral nor the freeze may act
            return
        start = self.default.copy()
        start[UPPER_START:] = self.seed_q
        self.seed_q = self._solve(start, int(self.arm_ik["solve"]["step_iters"]), self.center_torso)
        q = self.default.copy()
        q[UPPER_START:] = self.seed_q
        wrists = self.kin.wrist_positions(q)
        self.seed_error = float(max(np.linalg.norm(wrists[arm] - self.believed[arm, :3]) for arm in arms))

    def _command_held_joints(self, state: RobotState | None) -> None:
        """Command the wrists' poses of the held joints, so that the arms' policy sees no error to work off."""
        held = np.concatenate([self.default[:UPPER_START], self.seed_q])   # the legs don't move the wrists in the pelvis
        stance = self.stance_frame(state)
        for arm, pose in enumerate(self.kin.wrist_poses_at(held)):
            self.believed[arm] = pose
            self.goal_v[arm] = _relative(stance, pose)

    def _posture_arms(self, state: RobotState, action: np.ndarray) -> np.ndarray:
        """Return the upper body's 15 targets (torso, both arms) from the arms' action,
        IKPostureArmAction.process_actions (module doc)."""
        c = self.arm_ik
        if action.shape != (NUM_UPPER,):
            raise ValueError(f"arms action of {action.shape}, arm_ik expects ({NUM_UPPER},)")
        # SAFETY: under hold_joints() neither the policy's residual nor the integral moves the arms off the held joints
        if not self.frozen and not self.joint_hold:
            ri = c["residual_integrate"]
            leak = np.exp(-self.dt / float(ri["leak_s"]))
            self.residual = np.clip(leak * self.residual + float(ri["gain"]) * action,
                                    -float(ri["clamp"]), float(ri["clamp"]))
        self.posture = np.clip(self.seed_q, self.ik_lower, self.ik_upper)
        upper = slice(UPPER_START, NUM_JOINTS)
        self.ik_q = self._bound(self._synchronized_step(), upper)
        arrived = self._arrived()
        if not self.joint_hold:
            self._update_integral(arrived)
        target = self.ik_q + self._gravity_offset(state, self.ik_q) + self.integral + self.arms_scale * self.residual
        target = self._torque_bound(self._bound(target, upper), state, upper)
        self._update_freeze(arrived)
        return target

    def _synchronized_step(self) -> np.ndarray:
        """Return the trajectory's next target: all 15 upper-body joints together (the torso and both arms, one group as
        training's with the torso unlocked) along the straight line to the posture, the fastest at
        trajectory_max_vel, slowed to stop there, its velocity changed by at most trajectory_max_acc x dt."""
        c, dt = self.arm_ik, self.dt
        vmax, amax = float(c["trajectory_max_vel"]), float(c["trajectory_max_acc"])
        delta = self.posture - self.ik_q
        dist = max(float(np.abs(delta).max()), 1e-9)
        cap = min(vmax, np.sqrt(2.0 * amax * dist))
        v = delta / dt * min(1.0, cap * dt / dist)
        dv = v - self.traj_v
        self.traj_v = self.traj_v + dv * min(1.0, amax * dt / max(float(np.abs(dv).max()), 1e-12))
        return self.ik_q + self.traj_v * dt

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
        """Leak the pose-error integral; once arrived, add gain x the coupled weighted DLS step on both wrists' errors
        over the 15 upper-body joints, the torso's column weighted by torso_weight."""
        c = self.arm_ik["integral"]
        self.integral *= np.exp(-self.dt / float(c["leak_s"]))
        if arrived:
            jac = np.vstack([self.kin.upper_jacobian(arm) for arm in range(self.num_arms)]) * self.row_weight[:, None]
            jac_q = jac * self.joint_weight[None, :]
            err = np.concatenate([self._wrist_error(arm) for arm in range(self.num_arms)]) * self.row_weight
            damp = float(c["damping"]) ** 2 * np.eye(len(err))
            self.integral += float(c["gain"]) * (jac_q.T @ np.linalg.solve(jac_q @ jac.T + damp, err))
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

    def _gravity_offset(self, state: RobotState, upper_q: np.ndarray) -> np.ndarray:
        """Return minus each upper-body joint's gravity torque at upper_q (15,: torso, both arms) over its kp; the
        torso's carries the torso and both arms."""
        q = self.default.copy()        # the legs do not move the pelvis-frame torques
        q[UPPER_START:] = upper_q
        tau = self.kin.gravity_torques(q, self.gravity_b(state))[UPPER_START:]
        return -tau / self.kp[UPPER_START:]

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
        """Return the command the policies see and the gait clock reads: velocity_command low-passed (command_filter_tau), or
        the walk's to a target as it is."""
        if self.walks_to_target():
            return self.walk.command.copy()
        return self.cmd_filtered.copy() if self.cmd_alpha is not None else self.velocity_command()

    def walks_on(self) -> bool:
        """Return whether the gait clock runs on after a move although the command has ended (module doc, move target)."""
        return self.move_target is not None and self.move_target.walking

    def _filter_command(self) -> None:
        """Step the command low-pass once toward velocity_command; a walk to a target takes it along."""
        if self.walks_to_target():
            self.cmd_filtered = self.walk.command.copy()
            return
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
        if np.linalg.norm(cmd) < self.zero_cmd_eps and not self.walks_on():
            phase = np.zeros(2)
        else:
            p = (self.gait_clock * self.dt % self.gait_period) / self.gait_period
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
        if self.move_target is not None:
            legs[MOVE_TERM] = self.move_way
        if self.sees_target:
            legs[WALK_TERM] = self.walk.seen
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
