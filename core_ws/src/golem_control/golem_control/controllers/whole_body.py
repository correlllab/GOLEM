"""
Run the unified whole-body MARL controller (legs policy, arm IK and ArmPipeline).

Pure-Python controller (no ROS): takes WholeBodyState in, returns 27-DoF JointCommand out.
GOLEM's single Pink QP IKSolver searches a goal's joint solution outside the control step
(ik/goal_search.py), which follows the stance from there with one damped least-squares step on the
unlocked 15-DoF upper body. ArmPipeline is shared (trajectory limiter, gravity offset, integral,
RL residual hook, torque bounds); both actors run in a lazy-loaded RecurrentTorchScriptRuntime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import PurePosixPath
import os

import numpy as np
import yaml

from golem_control.controllers.arm_guard import ABORT_PREFIX, load_guard
from golem_control.controllers.waypoint import WaypointCommand
from golem_control.controllers.whole_body_export import check_export
from golem_control.ik.arm_pipeline import ArmPipeline, ArmPipelineConfig
from golem_control.ik.goal_search import InlineGoalSearch, SolverSpec, add_wrist_tasks
from golem_control.ik.solver import IKSolver
from golem_control.inference.action_map import ActionLowpass, torque_bounds
from golem_control.inference.runtime import RecurrentTorchScriptRuntime, TorchScriptRuntime
from golem_control.model.arm_range import solution_ranges
from golem_control.model.body_poses import BodyPoses
from golem_control.model.profile import RobotProfile, load_profile
from golem_control.model.robot_model import RobotModel, compute_stance_frame
from golem_control.sensors.imu import (
    correct_imu,
    FEET,
    fk_projected_gravity,
    IMU_FRAME,
    lead_gravity,
    resolve_calibration,
)
from golem_control.sensors.rotations import (
    compute_pose_error,
    projected_gravity,
    quat_apply,
    quat_conjugate,
    quat_mul,
    quat_unique,
    wxyz_to_xyzw,
)

__all__ = [
    'JointCommand',
    'Mode',
    'WholeBodyController',
    'WholeBodyState',
    'load_whole_body_config',
    'policy_key',
]


def policy_key(source: dict | None) -> str:
    """Return '<run>/<agent>' of an export's source block, or '' when unnamed."""
    path = PurePosixPath(str((source or {}).get('checkpoint') or ''))
    run = path.parent.parent.name
    return f'{run}/{path.stem}' if path.parent.name == 'checkpoints' and run else ''


REWARD_SHARE = 0.5
# A goal is near when every hand it moves is at most this far (m, rad) from where it is commanded:
# more than the 0.10 m and 0.35 rad golem_skills puts between two waypoints
NEAR_M = 0.15
NEAR_RAD = 0.5
TORSO_CENTER_COST = 1.0  # Pink PostureTask weight pulling torso toward 0 when arms can reach
# Following the stance between searches: the share of the way back to the goal's posture that the
# motion the wrists leave free makes each step, and how far (rad) a joint may go from that posture
# SAFETY: the solver checked that posture against the robot's own body, not what lies beyond
FOLLOW_KEEP = 0.05
FOLLOW_RANGE = 0.35
FOLLOW_MAX_STEP = 0.2   # rad a step
# hold_joints: a hand farther than this (m) from where its arm's trajectory has arrived is held
# off by something; an arm whose trajectory is slower than this (rad/s) has arrived
STOPPED_SHORT = 0.015
AT_REST = 0.01
# Nm by which such a hand may go on pressing: the torso, then each arm's seven joints
HOLD_TORQUE = np.array([5.0] + [5.0, 5.0, 5.0, 5.0, 2.5, 2.5, 2.5] * 2)
# singular values of the hand's Jacobian under this share of the largest count as none: a stretched
# arm's joint torques say little about the force along it
LIFT_RCOND = 0.05
# Nm over the gravity torque with which a hold brings a wrist joint back that something bent out
# of the arm solution's range
WRIST_RETURN_TORQUE = 1.0
# rad/s^2 for starts and planned arrivals; the export's own limit (10 in training) is left for
# braking in need and holds if it is lower. At 10 a 10 cm move is over within one swing of the
# weakly damped shoulder and overshoots by a third, and goals 2 cm apart are a stop each
GENTLE_ACC = 3.0
# How long (s) after a hold, and how far (rad), an arm that pressed down on something gives way:
# arm, robot and obstacle spring back, and a stiff hold would press on against that
GIVE_WAY_S = 1.0
GIVE_WAY_RAD = 0.05
# N down on the hand by the integral, which no load causes; as much up before the goal is a load
PRESSING_N = 5.0


@dataclass
class WholeBodyState:
    """Hold one measured whole-body state sample in /lowcmd slot order."""

    q: np.ndarray  # (num_joints,) rad
    dq: np.ndarray  # (num_joints,) rad/s
    quat: np.ndarray  # (4,) IMU quaternion wxyz
    gyro: np.ndarray  # (3,) rad/s, IMU frame, low-passed as the policy was trained
    gyro_raw: np.ndarray | None = None  # the same sample unfiltered; a gravity lead needs it


@dataclass
class JointCommand:
    """Hold one step's whole-body position targets and PD gains."""

    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


class Mode(Enum):
    """Whole-body manipulation mode."""

    NAV = 'nav'
    ARM = 'arm_goal'


def _apply_frame(frame: tuple[np.ndarray, np.ndarray], pose: np.ndarray) -> np.ndarray:
    """Express pose (7: xyz + wxyz) from child frame in parent frame."""
    pos, quat = frame
    return np.concatenate([
        pos + quat_apply(quat, pose[:3]),
        quat_unique(quat_mul(quat, pose[3:])),
    ])


def _relative_frame(frame: tuple[np.ndarray, np.ndarray], pose: np.ndarray) -> np.ndarray:
    """Express parent-frame pose (7: xyz + wxyz) in child frame."""
    pos, quat = frame
    q_inv = quat_conjugate(quat)
    return np.concatenate([
        quat_apply(q_inv, pose[:3] - pos),
        quat_unique(quat_mul(q_inv, pose[3:])),
    ])


def load_whole_body_config(policy_dir: str, robot: str) -> dict:
    """Merge <policy_dir>/<robot>.yaml and <policy_dir>/export.yaml into one config dict."""
    base_path = os.path.join(policy_dir, f'{robot}.yaml')
    export_path = os.path.join(policy_dir, 'export.yaml')
    with open(base_path, encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    with open(export_path, encoding='utf-8') as handle:
        export = yaml.safe_load(handle)
    cfg.update(export)
    cfg['policy_dir'] = policy_dir
    cfg['robot'] = robot
    return cfg


def _load_actor(path: str, num_obs: int, num_actions: int, threads: int = 1):
    """Load RecurrentTorchScriptRuntime or TorchScriptRuntime lazily and warm up."""
    import torch

    probe = torch.jit.load(path, map_location='cpu')
    if hasattr(probe, 'hidden_size'):
        runtime = RecurrentTorchScriptRuntime(path, threads=threads)
    else:
        runtime = TorchScriptRuntime(path, reset=None, threads=threads)
    runtime.check(num_obs, num_actions)
    runtime.warm_up(num_obs)
    return runtime


class WholeBodyController:
    """Dual-actor whole-body controller using single Pink QP IK and shared ArmPipeline."""

    def __init__(
        self,
        cfg: dict,
        profile: RobotProfile | None = None,
        imu_calibration: dict | None = None,
        legs_runtime=None,
        arms_runtime=None,
        robot_model: RobotModel | None = None,
        d_min: float = 0.02,
        torso_center_cost: float = TORSO_CENTER_COST,
        make_search=None,
    ):
        """
        Build unified kinematics, single Pink IK, ArmPipeline, and both actor runtimes.

        make_search: gives the goal search from a SolverSpec (GoalSearchProcess); None searches
        inside request_grasp_goal(), which then takes up to a second.
        """
        self.cfg = cfg
        self.profile = load_profile(cfg['robot']) if profile is None else profile
        self.imu_calibration, self.imu_note = resolve_calibration(cfg, imu_calibration)
        self.dt = float(cfg['control_dt'])
        self.num_joints = len(self.profile.body_joints)
        self.leg_slots = self.profile.slots(self.profile.legs)
        self.upper_joints = tuple(self.profile.held_joints) + tuple(self.profile.enabled_joints)
        self.upper_slots = self.profile.slots(self.upper_joints)
        self.num_legs = len(self.leg_slots)
        self.num_upper = len(self.upper_slots)
        self.ee_frames = tuple(cfg['arms']['ee_frames'])
        self.num_arms = len(self.ee_frames)
        check_export(cfg, self.num_joints, self.num_legs, self.num_upper)

        self.kp = np.asarray(cfg['kp'], dtype=np.float64)
        self.kd = np.asarray(cfg['kd'], dtype=np.float64)
        self.default = np.asarray(cfg['default_joint_pos'], dtype=np.float64)
        self.effort_limits = np.asarray(cfg['effort_limits'], dtype=np.float64)
        self.clip_actions = float(cfg.get('clip_actions', 10.0))
        self.torque_headroom = cfg.get('torque_headroom')
        self.leg_scales = np.asarray(cfg['leg_action_scales'], dtype=np.float64)
        self.arm_residual_scales = np.asarray(cfg['arm_residual_scales'], dtype=np.float64)

        # Target bounds from profile limits + target_margin + optional target_limits override
        margin = float(cfg.get('target_margin', 0.0))
        lower = np.array(self.profile.q_low, dtype=np.float64) - margin
        upper = np.array(self.profile.q_high, dtype=np.float64) + margin
        target_limits = cfg.get('target_limits') or {}
        for idx, name in enumerate(self.profile.body_joints):
            if name in target_limits:
                lo, hi = target_limits[name]
                lower[idx] = max(lower[idx], float(lo))
                upper[idx] = min(upper[idx], float(hi))
        self.lower = lower
        self.upper = upper

        # Unified Pinocchio RobotModel with unlocked upper body (torso + arms)
        q_limits = np.stack([self.lower, self.upper], axis=1)
        q_limits[self.upper_slots] = np.stack(self._solution_ranges()[0], axis=1)
        imu_frame = cfg.get('imu', {}).get('frame', self.profile.imu_frame)
        if robot_model is None:
            self.robot_model = RobotModel(
                self.profile,
                imu_frame=imu_frame,
                q_limits=q_limits,
                enabled_joints=self.upper_joints,
            )
        else:
            self.robot_model = robot_model

        self.poses = BodyPoses(self.robot_model)

        # The arm goals' search: the single Pink QP IK solver with its self-collision barrier
        spec = SolverSpec(
            robot=self.profile.robot,
            imu_frame=imu_frame,
            q_limits=q_limits,
            enabled_joints=self.upper_joints,
            ee_frames=self.ee_frames,
            dt=self.dt,
            d_min=d_min,
            torso_center_cost=torso_center_cost,
        )
        if make_search is None:
            solver = IKSolver(
                self.robot_model,
                self.profile.named_configs,
                dt=spec.dt,
                d_min=spec.d_min,
                torso_center_cost=spec.torso_center_cost,
            )
            add_wrist_tasks(solver, self.ee_frames)
            self.search = InlineGoalSearch(solver, load_guard(self.profile))
        else:
            self.search = make_search(spec)
        self._solve_low, self._solve_high = q_limits[self.upper_slots].T

        # Rigid wrist -> grasp frame transforms from RobotModel (for /grasp_frame_target)
        q0 = np.zeros(self.num_joints, dtype=np.float64)
        self._wrist_to_grasp: list[tuple[np.ndarray, np.ndarray]] = []
        for arm, gf in enumerate(self.profile.grasp_frames):
            p_w, q_w = self.poses.get_frame_pose_body(self.ee_frames[arm], q0)
            p_g, q_g = self.poses.get_frame_pose_body(gf.name, q0)
            q_wi = quat_conjugate(q_w)
            self._wrist_to_grasp.append((quat_apply(q_wi, p_g - p_w), quat_mul(q_wi, q_g)))

        # Shared ArmPipeline (trajectory limiter + gravity offset + integral + residual RL)
        arm_ik = cfg['arm_ik']
        follow = arm_ik['solve']
        self._follow_rows = np.array([1.0] * 3 + [float(follow['rot_weight'])] * 3)
        self._follow_columns = self._held_weights(float(follow['torso_weight']))
        self._follow_damping = float(follow['damping'])
        ik_lower, ik_upper = self._solution_ranges()[1]
        u_low = self.lower[self.upper_slots]
        u_high = self.upper[self.upper_slots]
        self.arm_pipeline = ArmPipeline(ArmPipelineConfig(
            dt=self.dt,
            lower=u_low,
            upper=u_high,
            ik_lower=ik_lower,
            ik_upper=ik_upper,
            kp=self.kp[self.upper_slots],
            kd=self.kd[self.upper_slots],
            effort_limits=self.effort_limits[self.upper_slots],
            trajectory_max_vel=float(arm_ik.get('trajectory_max_vel', 2.0)),
            trajectory_max_acc=float(arm_ik.get('trajectory_max_acc', 10.0)),
            trajectory_gentle_acc=GENTLE_ACC,
            arrived_tol=float(arm_ik.get('arrived_tol', 0.01)),
            arrived_reach_tol=float(arm_ik.get('arrived_reach_tol', 0.01)),
            integral_gain=float(arm_ik['integral'].get('gain', 0.01)),
            integral_leak_s=float(arm_ik['integral'].get('leak_s', 60.0)),
            integral_clamp=float(arm_ik['integral'].get('clamp', 0.3)),
            residual_scales=self.arm_residual_scales,
            residual_gain=float(arm_ik['residual_integrate'].get('gain', 0.02)),
            residual_leak_s=float(arm_ik['residual_integrate'].get('leak_s', 5.0)),
            residual_clamp=float(arm_ik['residual_integrate'].get('clamp', 1.0)),
            freeze_pos_tol=float(arm_ik['freeze'].get('pos_tol', 0.001)),
            freeze_rot_tol=float(arm_ik['freeze'].get('rot_tol', 0.08726646259971647)),
            freeze_settle_s=float(arm_ik['freeze'].get('settle_s', 0.5)),
            torque_headroom=(
                None if self.torque_headroom is None else float(self.torque_headroom)
            ),
            hold_return_torque=np.array([
                WRIST_RETURN_TORQUE if 'wrist' in joint else np.inf for joint in self.upper_joints
            ]),
        ))

        integral = arm_ik['integral']
        self._integral_damping = float(integral['damping'])
        self._integral_rows = np.array([1.0] * 3 + [float(integral['rot_weight'])] * 3)
        self._integral_columns = self._held_weights(float(integral['torso_weight']))

        policy_dir = cfg.get('policy_dir', '')
        self.legs_net = legs_runtime or _load_actor(
            os.path.join(policy_dir, cfg['legs']['policy']),
            int(cfg['legs']['num_obs']),
            int(cfg['legs']['num_actions']),
        )
        self.arms_net = arms_runtime or _load_actor(
            os.path.join(policy_dir, cfg['arms']['policy']),
            int(cfg['arms']['num_obs']),
            int(cfg['arms']['num_actions']),
        )
        self.legs_terms = tuple(cfg['legs_obs_terms'])
        self.arms_terms = tuple(cfg['arms_obs_terms'])
        self.gait_period = float(cfg.get('gait_period', 0.7))
        self.zero_cmd_eps = float(cfg.get('zero_cmd_eps', 0.03))
        self.command_filter_tau = float(cfg.get('command_filter_tau', 0.0))
        # the command of a policy that walks to poses; None for one that follows velocities
        self._waypoint = None
        if cfg.get('waypoint') is not None:
            self._waypoint = WaypointCommand(
                cfg['waypoint'], self.zero_cmd_eps, self._command_filter_share())
        self.engage_blend_s = float(cfg.get('engage_blend_s', 0.0))
        ranges = cfg.get('command_ranges') or {}
        self.cmd_low = np.array([
            float(ranges.get('lin_vel_x', (-np.inf, np.inf))[0]),
            float(ranges.get('lin_vel_y', (-np.inf, np.inf))[0]),
            float(ranges.get('ang_vel_z', (-np.inf, np.inf))[0]),
        ], dtype=np.float64)
        self.cmd_high = np.array([
            float(ranges.get('lin_vel_x', (-np.inf, np.inf))[1]),
            float(ranges.get('lin_vel_y', (-np.inf, np.inf))[1]),
            float(ranges.get('ang_vel_z', (-np.inf, np.inf))[1]),
        ], dtype=np.float64)
        self.stance_height = float(cfg.get('arm_goal_sampler', {}).get('stance_height', 0.98))
        self.rest_pose = np.asarray(cfg['rest_pose'], dtype=np.float64)
        for arm in range(self.num_arms):
            self.rest_pose[arm, 3:] = quat_unique(self.rest_pose[arm, 3:])

        leg_lp_hz = cfg.get('leg_action_lowpass_hz')
        self._leg_lowpass = (
            ActionLowpass(float(leg_lp_hz), self.dt) if leg_lp_hz else None
        )
        self.reward_share = {'legs': REWARD_SHARE, 'arms': REWARD_SHARE}
        self.mode = Mode.NAV
        self.believed = self.rest_pose.copy()
        self.goal_v = self.rest_pose.copy()
        self.goal_arm = np.zeros(self.num_arms, dtype=bool)
        self.joint_hold = False
        self.seed_q = self.default[self.upper_slots].copy()
        self.seed_error = 0.0
        self._goal_q = self.seed_q.copy()   # rad: the posture the goal was solved to
        self._integral_before = np.zeros(self.num_upper)   # rad: when the last goal began
        self._give_way = np.zeros(self.num_upper, dtype=int)   # steps left of GIVE_WAY_S
        self._held_q = self.seed_q.copy()   # rad: the measured joints when the hold began
        self.holds = 0   # hold_joints() calls so far, by which the arm guard knows its own
        # the goals still searched: {arm: wrist pose in the stance frame}
        self._wanted: dict[int, np.ndarray] = {}
        self._searching = False
        self._replaces = False   # whether the goal searched follows one the arms still move to
        self._arm_fault: str | None = None
        self.last_obs: dict[str, np.ndarray] = {}
        self._cmd_raw = np.zeros(3)
        self._cmd_filt = np.zeros(3)
        self._phase = 0.0
        self._step_count = 0
        self._held_legs: np.ndarray | None = None
        self._last_leg_action = np.zeros(self.num_legs)
        self._last_state: WholeBodyState | None = None
        # the stance frame of the state it was computed last for
        self._stance_of: WholeBodyState | None = None
        self._stance: tuple[np.ndarray, np.ndarray] | None = None

    def _held_weights(self, weight: float) -> np.ndarray:
        """Return the upper joints' weights in a least-squares step: the torso's, else 1."""
        held = self.profile.held_joints
        return np.array([weight if joint in held else 1.0 for joint in self.upper_joints])

    def _solution_ranges(self):
        """Return solution_ranges() of the upper joints: the solver's and the posture's (rad)."""
        arm_ik = self.cfg['arm_ik']
        return solution_ranges(
            self.upper_joints,
            (self.lower[self.upper_slots], self.upper[self.upper_slots]),
            (arm_ik['solve']['low'], arm_ik['solve']['high']),
            float(arm_ik['limit_margin']),
            self.cfg.get('arm_range'),
        )

    def corrected_state(self, state: WholeBodyState) -> WholeBodyState:
        """Apply static torso-IMU calibration to state."""
        quat, gyro = correct_imu(state.quat, state.gyro, self.imu_calibration)
        return replace(state, quat=quat, gyro=gyro)

    def _policy_gravity(self, corr: WholeBodyState) -> np.ndarray:
        """
        Return the actors' projected gravity, ahead by gravity_lead_s, of a corrected state.

        Raises ValueError with a lead and no unfiltered gyro.
        """
        lead = self.imu_calibration['gravity_lead_s']
        gravity = projected_gravity(corr.quat)
        if lead == 0.0:
            return gravity
        if corr.gyro_raw is None:
            raise ValueError('gravity_lead_s needs the unfiltered gyro in the state')
        _, gyro = correct_imu(corr.quat, corr.gyro_raw, self.imu_calibration)
        return lead_gravity(gravity, gyro, lead)

    def stance_frame(self, state: WholeBodyState | None) -> tuple[np.ndarray, np.ndarray]:
        """Return upright foot-referenced stance frame (pos m, quat wxyz) in pelvis frame."""
        if state is None:
            return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        if state is not self._stance_of:
            # asked for several times a tick, most often in the one that starts a goal
            corr = self.corrected_state(state)
            self._stance = compute_stance_frame(
                self.poses, corr.q, corr.quat, self.stance_height
            )
            self._stance_of = state
        return self._stance

    def standing_tilts(self, state: WholeBodyState) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Return the projected gravity the policy sees and the one the level soles give, or None.

        None unless the controller stands: no velocity command and no arm goal.
        """
        if self.mode is not Mode.NAV or self._cmd_raw.any():
            return None
        if float(np.linalg.norm(self._cmd_filt)) >= self.zero_cmd_eps:
            return None
        imu = self.poses.get_frame_pose_body(IMU_FRAME, state.q)[1]
        soles = [
            fk_projected_gravity(self.poses.get_frame_pose_body(foot, state.q)[1], imu)
            for foot in FEET
        ]
        return projected_gravity(self.corrected_state(state).quat), np.mean(soles, axis=0)

    def grasp_to_wrist_pose(
        self, arm: int, pos: np.ndarray, quat_wxyz: np.ndarray
    ) -> np.ndarray:
        """Convert pelvis-frame grasp target (pos, quat wxyz) to 7-vector wrist target."""
        p_wg, q_wg = self._wrist_to_grasp[arm]
        q_w = quat_mul(quat_wxyz, quat_conjugate(q_wg))
        return np.concatenate([pos - quat_apply(q_w, p_wg), quat_unique(q_w)])

    def wrist_to_grasp_pose(
        self, arm: int, wrist_pos: np.ndarray, wrist_quat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert pelvis-frame wrist pose to (pos, quat wxyz) grasp pose."""
        p_wg, q_wg = self._wrist_to_grasp[arm]
        return wrist_pos + quat_apply(wrist_quat, p_wg), quat_unique(quat_mul(wrist_quat, q_wg))

    def grasp_poses(
        self, q: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Return measured (left, right) grasp frame poses in pelvis frame at body q."""
        return tuple(
            self.poses.get_frame_pose_body(gf.name, q)
            for gf in self.profile.grasp_frames
        )

    def _command_filter_share(self) -> float:
        """Return the share of the way to a new command that its low-pass makes in one step."""
        if self.command_filter_tau <= 0.0:
            return 1.0
        return float(1.0 - np.exp(-self.dt / self.command_filter_tau))

    def set_velocity_command(self, vx: float, vy: float, yaw: float) -> None:
        """Update desired base velocity command (m/s, m/s, rad/s), clipped to command_ranges."""
        raw = np.array([vx, vy, yaw], dtype=np.float64)
        self._cmd_raw = np.clip(raw, self.cmd_low, self.cmd_high)
        if self._waypoint is not None:
            self._waypoint.drive(self._cmd_raw)
            self._cmd_raw = self._waypoint.reference

    def set_waypoint(self, goal: np.ndarray, pose: np.ndarray) -> None:
        """
        Walk to goal from the measured pelvis pose, in place of a velocity; call it every step.

        goal, pose: (x m, y m, yaw rad) in one fixed frame, both yaws unwrapped. A goal that
        changes at all is a new one. The way left stays until the next call: the caller checks that
        the pose is fresh, and orders zero velocity to end the goal. Raises ValueError for a policy
        that follows velocities, and, standing from then on, for a value that is not finite.
        """
        if self._waypoint is None:
            raise ValueError('this policy follows velocities and takes no waypoint')
        goal, pose = (np.asarray(value, dtype=np.float64) for value in (goal, pose))
        for name, value in (('goal', goal), ('pose', pose)):
            if value.shape != (3,) or not np.isfinite(value).all():
                self.set_velocity_command(0.0, 0.0, 0.0)
                raise ValueError(f'waypoint {name} {value.tolist()}: must be 3 finite numbers')
        self._waypoint.go_to(goal, pose)
        self._cmd_raw = self._waypoint.reference

    @property
    def arrived(self) -> bool:
        """Return whether a policy that walks to poses stands at its goal, or by order."""
        return self._waypoint is not None and self._waypoint.arrived

    @arrived.setter
    def arrived(self, value: bool) -> None:
        """Set what the next set_waypoint() goes on from, to compare a step with the training."""
        self._waypoint.resume(value)

    @property
    def gait_command(self) -> np.ndarray:
        """
        Return the low-passed velocity (m/s, m/s, rad/s) that starts and stops the gait.

        On the way to a pose it follows the measured pose, where the training has the true one.
        """
        return self._cmd_filt.copy()

    @gait_command.setter
    def gait_command(self, value: np.ndarray) -> None:
        """Set what the next step's low-pass goes on from."""
        self._cmd_filt = np.array(value, dtype=np.float64)

    def reset(
        self, state: WholeBodyState | None = None, held_legs: np.ndarray | None = None
    ) -> None:
        """Reset LSTM states, filters, ArmPipeline, and Pink IK at state (or default)."""
        self.legs_net.reset()
        self.arms_net.reset()
        self.mode = Mode.NAV
        self.believed = self.rest_pose.copy()
        self.goal_v = self.rest_pose.copy()
        self.goal_arm[:] = False
        self.joint_hold = False
        self.search.cancel()
        self._searching = False
        self._wanted.clear()
        self._arm_fault = None
        self._cmd_raw[:] = 0.0
        self._cmd_filt[:] = 0.0
        if self._waypoint is not None:
            self._waypoint.stand()
        self._phase = 0.0
        self._step_count = 0
        self._last_state = state

        q_init = self.default.copy() if state is None else np.asarray(state.q, dtype=np.float64)
        q_legs = q_init[self.leg_slots]
        self._last_leg_action = (
            (q_legs - self.default[self.leg_slots])
            / np.where(self.leg_scales != 0.0, self.leg_scales, 1.0)
        )
        # the arms start measured and go to the default posture, which lifts one that sags
        self.seed_q = self.default[self.upper_slots].copy()
        self.seed_error = 0.0
        self._goal_q = self.seed_q.copy()
        self._integral_before[:] = 0.0
        self._give_way[:] = 0
        self.arm_pipeline.reset(q_init[self.upper_slots])
        self._held_legs = (
            None
            if held_legs is None or self.engage_blend_s <= 0.0
            else np.asarray(held_legs, dtype=np.float64).copy()
        )
        if self._leg_lowpass is not None:
            self._leg_lowpass.reset(
                q_legs if held_legs is None else np.asarray(held_legs, dtype=np.float64)
            )

    def request_grasp_goal(
        self, grasp_targets: dict[int, tuple[np.ndarray, np.ndarray]], replaces: bool = False
    ) -> None:
        """
        Command targeted arms to pelvis-frame grasp targets using single Pink QP IK.

        grasp_targets: {arm_index (0 or 1): (pos m, quat wxyz)} in pelvis frame. replaces:
        whether the arms still move to an earlier goal, which they do until this one is solved.
        SAFETY: the arms and what the policy sees keep the last targets until the joint solution
        has been searched (ik/goal_search.py). The policy walks after a target far out of reach.
        """
        stance = self.stance_frame(self._last_state)
        self.mode = Mode.ARM
        self._arm_fault = None
        if replaces or not self._searching:
            self._wanted.clear()
        for arm, (pos, quat) in grasp_targets.items():
            self._wanted[arm] = _relative_frame(stance, self.grasp_to_wrist_pose(arm, pos, quat))
        targets = np.stack([self.goal_pose(arm) for arm in range(self.num_arms)])
        near = True
        for arm in self._wanted:
            now, goal = (self.wrist_to_grasp_pose(arm, pose[:3], pose[3:])
                         for pose in (self.believed[arm], targets[arm]))
            far_m, far_rad = map(np.linalg.norm, compute_pose_error(*now, *goal))
            near = near and far_m <= NEAR_M and far_rad <= NEAR_RAD

        q_curr = (
            self.default.copy()
            if self._last_state is None
            else np.asarray(self._last_state.q, dtype=np.float64)
        )
        self.search.start(targets, q_curr, near)
        self._searching, self._replaces = True, replaces

    def goal_pose(self, arm: int) -> np.ndarray:
        """Return arm's newest wrist goal (7: m, wxyz) in the pelvis frame, searched or not."""
        if arm in self._wanted:
            return _apply_frame(self.stance_frame(self._last_state), self._wanted[arm])
        return self.believed[arm]

    def _take_solution(self, state: WholeBodyState) -> bool:
        """
        Take the goal and the search's solution once it is there; return whether it was taken.

        Without a solution the goal is dropped, and take_arm_fault() says why.
        """
        result = self.search.poll()
        if result is None:
            return False
        self._searching = False
        if result.q is None:
            self._arm_fault = (
                result.failure if result.failure.startswith(ABORT_PREFIX)
                else f'the arm IK has no solution ({result.failure})'
            )
            self._wanted.clear()
            return False
        stance = self.stance_frame(state)
        if self.joint_hold:
            # the pelvis may have moved since the hold: the other arm goes on from where it is now
            for arm in range(self.num_arms):
                self.goal_v[arm] = _relative_frame(stance, self.believed[arm])
        self.joint_hold = False
        self._give_way[:] = 0
        if not self._replaces:
            # goals that replace each other are one move: a hold goes back to before the first
            self._integral_before = self.arm_pipeline.integral.copy()
        for arm, wanted in self._wanted.items():
            self.goal_v[arm] = wanted
            self.goal_arm[arm] = True
        self._wanted.clear()
        self.seed_q = result.q.copy()
        self._goal_q = result.q.copy()
        return True

    def _follow_step(self) -> None:
        """
        Move the joint solution one damped least-squares step toward both wrists' commands.

        SAFETY: what the wrists leave free goes back to the goal's posture, so that a hand that
        is held moves neither elbows nor torso to another one.
        """
        q = self.default.copy()
        q[self.upper_slots] = self.seed_q
        rows, errors = [], []
        for arm, frame in enumerate(self.ee_frames):
            pos, quat = self.poses.get_frame_pose_body(frame, q)
            wanted = self.believed[arm]
            errors.append(np.concatenate(compute_pose_error(pos, quat, wanted[:3], wanted[3:])))
            rows.append(self.poses.jacobian(frame, q)[:, self.upper_slots])
        weights = np.tile(self._follow_rows, self.num_arms)
        jac = np.vstack(rows) * weights[:, None]
        jac_q = jac * self._follow_columns[None, :]
        keep = FOLLOW_KEEP * (self._goal_q - self.seed_q)
        damping = self._follow_damping ** 2 * np.eye(len(weights))
        left = np.concatenate(errors) * weights - jac @ keep
        step = keep + jac_q.T @ np.linalg.solve(jac_q @ jac.T + damping, left)
        solution = self.seed_q + np.clip(step, -FOLLOW_MAX_STEP, FOLLOW_MAX_STEP)
        self.seed_q = np.clip(
            solution,
            np.maximum(self._solve_low, self._goal_q - FOLLOW_RANGE),
            np.minimum(self._solve_high, self._goal_q + FOLLOW_RANGE),
        )

    @property
    def searching(self) -> bool:
        """Return whether a goal's joint solution is still searched."""
        return self._searching

    def take_arm_fault(self) -> str | None:
        """Return why the arms cannot follow their goal, once; None if they can."""
        fault, self._arm_fault = self._arm_fault, None
        return fault

    def _hand_jacobian(self, arm: int, joints: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Return how arm's hand moves (3, joints; m/rad, pelvis axes) with joints at body q."""
        return self.poses.jacobian(
            self.ee_frames[arm], q, self._wrist_to_grasp[arm][0]
        )[:3, self.upper_slots[joints]]

    def _lift(self, arm: int, joints: np.ndarray, q: np.ndarray, integral: np.ndarray) -> float:
        """Return the force (N) with which integral (upper joints, rad) lifts arm's hand at q."""
        torque = (self.kp[self.upper_slots] * integral)[joints]
        jac = self._hand_jacobian(arm, joints, q)
        force = np.linalg.lstsq(jac.T, torque, rcond=LIFT_RCOND)[0]
        return float(force @ self._pelvis_up(q))

    def _let_go(
        self, arm: int, joints: np.ndarray, q_measured: np.ndarray, blocked: bool
    ) -> None:
        """
        Cut from the integral what arm's hand (joints: its mask) pushes with since its goal began.

        Each joint keeps the smaller of what it carried when the goal began and carries now, and
        of the rest what lifts the hand: a load only ever pulls down. blocked: nothing of the
        rest, because something holds the hand off. q_measured: rad.
        SAFETY: no joint keeps more than it carries now, or the other way round: a load set down
        during the goal must not make the hand jump up. A hand that pushes up from below without
        counting as blocked looks loaded and goes on pushing.
        """
        pipe, kp = self.arm_pipeline, self.kp[self.upper_slots][joints]
        turned = ~np.array([joint.startswith(('left_', 'right_')) for joint in self.upper_joints])
        before, now = self._integral_before, pipe.integral.copy()
        kept = np.where(
            before * now > 0.0, np.sign(now) * np.minimum(np.abs(before), np.abs(now)), 0.0
        )
        pipe.integral[turned] = kept[turned]   # the torso's yaw lifts nothing
        if blocked:
            pipe.integral[joints] = kept[joints]
            return

        jac, up = self._hand_jacobian(arm, joints, q_measured), self._pelvis_up(q_measured)
        newton = self._lift(arm, joints, q_measured, now - kept)
        lift = jac.T @ up * max(newton, 0.0) / kp
        ends = np.stack([np.zeros(len(lift)), now[joints]])
        pipe.integral[joints] = np.clip(kept[joints] + lift, ends.min(axis=0), ends.max(axis=0))

    def _give_way_step(self, state: WholeBodyState) -> None:
        """Let the joints that a hold lets give way (_give_way) rest where they are for now."""
        joints = self._give_way > 0
        if not joints.any():
            return
        self._give_way[joints] -= 1
        # SAFETY: bounded, so that a wrong gravity torque cannot take the arm far
        rest = np.clip(
            np.asarray(state.q, dtype=np.float64)[self.upper_slots],
            self._held_q - GIVE_WAY_RAD, self._held_q + GIVE_WAY_RAD,
        )[joints]
        self.arm_pipeline.ik_q[joints] = self.seed_q[joints] = self._goal_q[joints] = rest
        self._believe_seed()

    def _believe_seed(self) -> None:
        """Take the wrists' poses at the joint solution for the arms' goals."""
        q = self.default.copy()
        q[self.upper_slots] = self.seed_q
        for arm, frame in enumerate(self.ee_frames):
            self.believed[arm] = np.concatenate(self.poses.get_frame_pose_body(frame, q))

    def _pelvis_up(self, q: np.ndarray) -> np.ndarray:
        """Return the upward unit vector in the pelvis frame at body q (rad), by the last state."""
        up = np.array([0.0, 0.0, 1.0])
        if self._last_state is None:
            return up
        _, imu = self.poses.get_frame_pose_body(self.robot_model.imu_frame, q)
        quat = self.corrected_state(self._last_state).quat
        return quat_apply(imu, quat_apply(quat_conjugate(quat), up))

    def hold_joints(self, q_measured: np.ndarray, arms: list[int] | None = None) -> None:
        """
        Stop the torso and arms (indices; None: both) at the measured joints until the next goal.

        q_measured: body joints (rad). Another arm keeps its commanded joints and its integral if
        it was at rest, so that a loaded hand does not sink with every cancel of the other one.
        SAFETY: the integral carries the arm's load but winds up against whatever stops the hand,
        and would go on pressing: _let_go() cuts it. An arm that has arrived with its hand
        STOPPED_SHORT off keeps at most HOLD_TORQUE. A wrist bent out of the solution's range
        comes back with at most WRIST_RETURN_TORQUE over its gravity torque. An arm that pressed
        down when it was held off gives way for GIVE_WAY_S, at most GIVE_WAY_RAD a joint, and its
        bent wrist stays as it is until the next goal.
        """
        pipe = self.arm_pipeline
        q_measured = np.asarray(q_measured, dtype=np.float64)
        q_ordered = q_measured.copy()
        q_ordered[self.upper_slots] = pipe.ik_q
        stopped = np.array([joint in self.profile.held_joints for joint in self.upper_joints])
        for arm, side in enumerate(('left_', 'right_')):
            joints = np.array([joint.startswith(side) for joint in self.upper_joints])
            at_rest = np.abs(pipe.traj_v[joints]).max() < AT_REST
            if arms is not None and arm not in arms and at_rest:
                continue
            stopped |= joints
            frame = self.ee_frames[arm]
            wanted, _ = self.poses.get_frame_pose_body(frame, q_ordered)
            hand, _ = self.poses.get_frame_pose_body(frame, q_measured)
            blocked = at_rest and np.linalg.norm(hand - wanted) > STOPPED_SHORT
            # SAFETY: a hand that carried a load before the goal would sink with it
            pressing = (
                blocked
                and self._lift(arm, joints, q_measured, pipe.integral) < -PRESSING_N
                and self._lift(arm, joints, q_measured, self._integral_before) < PRESSING_N
            )
            self._give_way[joints] = round(GIVE_WAY_S / self.dt) if pressing else 0
            pipe.held_off[joints] = pressing
            self._held_q[joints] = q_measured[self.upper_slots][joints]
            self._let_go(arm, joints, q_measured, blocked)
            if blocked:
                bound = (HOLD_TORQUE / self.kp[self.upper_slots])[joints]
                pipe.integral[joints] = np.clip(pipe.integral[joints], -bound, bound)
        # SAFETY: the target steps back onto the measured angles, which only lowers the torque
        pipe.ik_q[stopped] = q_measured[self.upper_slots][stopped]
        pipe.traj_v[:] = 0.0
        pipe.residual[:] = 0.0
        pipe.frozen, pipe.settled_steps = False, 0
        self.seed_q = pipe.ik_q.copy()
        self._goal_q = self.seed_q.copy()
        self.search.cancel()
        self._searching = False
        self._wanted.clear()
        self.joint_hold = True
        self.holds += 1
        self.mode = Mode.ARM
        self.goal_arm[:] = True
        self._believe_seed()

    def _compute_seed_error(self) -> float:
        """Return max position error (m) between Pink seed_q wrists and believed targets."""
        arms = np.flatnonzero(self.goal_arm).tolist()
        if not arms:
            return 0.0
        q_full = self.default.copy()
        q_full[self.upper_slots] = self.seed_q
        return float(
            max(
                np.linalg.norm(
                    self.poses.get_frame_pose_body(self.ee_frames[arm], q_full)[0]
                    - self.believed[arm, :3]
                )
                for arm in arms
            )
        )

    def _imu_quat_at(self, q: np.ndarray, corr: WholeBodyState) -> np.ndarray:
        """Return the IMU's attitude (wxyz) at body q (rad) with the pelvis as corr measures it."""
        frame = self.robot_model.imu_frame
        _, measured = self.poses.get_frame_pose_body(frame, corr.q)
        _, there = self.poses.get_frame_pose_body(frame, q)
        return quat_mul(quat_mul(corr.quat, quat_conjugate(measured)), there)

    def _integral_step(self, q: np.ndarray, wrist_errors: np.ndarray) -> np.ndarray:
        """
        Return the upper joints' damped least-squares step (rad) on both wrists' pose errors.

        q: measured body joints (rad). wrist_errors: (arms, 6), m and axis-angle rad. The rows are
        weighted by arm_ik.integral's rot_weight and the held joints' columns by its
        torso_weight, as the policy trained.
        """
        rows = np.tile(self._integral_rows, self.num_arms)
        jac = np.vstack([
            self.poses.jacobian(frame, q, self.robot_model.link_com(frame))[:, self.upper_slots]
            for frame in self.ee_frames
        ]) * rows[:, None]
        jac_q = jac * self._integral_columns[None, :]
        damping = self._integral_damping ** 2 * np.eye(len(rows))
        return jac_q.T @ np.linalg.solve(jac_q @ jac.T + damping, wrist_errors.reshape(-1) * rows)

    def _update_arm_command(self, state: WholeBodyState) -> None:
        """Re-express active goals in the pelvis frame and bring the joint solution after them."""
        taken = self._searching and self._take_solution(state)
        arms = np.flatnonzero(self.goal_arm).tolist()
        if not arms or self.joint_hold:
            if self.joint_hold:
                self._give_way_step(state)
            self.seed_error = 0.0
            return
        stance = self.stance_frame(state)
        for arm in arms:
            self.believed[arm] = _apply_frame(stance, self.goal_v[arm])
        if not taken:
            self._follow_step()
        self.seed_error = self._compute_seed_error()

    def _build_obs(
        self,
        terms: tuple[str, ...],
        corr: WholeBodyState,
        wrist_poses: np.ndarray,
        wrist_errors: np.ndarray,
        actions: np.ndarray,
        reward_share: float,
    ) -> np.ndarray:
        """Assemble actor observation vector in export.yaml term order."""
        standing = float(np.linalg.norm(self._cmd_filt)) < self.zero_cmd_eps
        phase = (
            np.zeros(2)
            if standing
            else np.array([self._phase, (self._phase + 0.5) % 1.0])
        )
        angle = 2.0 * np.pi * phase
        gait_sin = np.sin(angle)
        gait_cos = np.cos(angle)
        ee_targets_xyzw = np.concatenate([
            np.concatenate([p[:3], wxyz_to_xyzw(p[3:])]) for p in self.believed
        ])
        wrist_poses_xyzw = np.concatenate([
            np.concatenate([p[:3], wxyz_to_xyzw(p[3:])]) for p in wrist_poses
        ])
        table = {
            'base_ang_vel': corr.gyro,
            'projected_gravity': self._policy_gravity(corr),
            'velocity_commands': self._cmd_filt,
            'ee_targets': ee_targets_xyzw,
            'joint_pos': corr.q - self.default,
            'joint_vel': corr.dq,   # the motor drivers filter the reported speeds already
            'gait_phase': gait_sin,
            'gait_phase_cos': gait_cos,
            'actions': actions,
            'wrist_poses': wrist_poses_xyzw,
            'wrist_errors': wrist_errors.reshape(-1),
            'reward_share': np.array([reward_share]),
        }
        if self._waypoint is not None:
            table.update(waypoint=self._waypoint.left, waypoint_velocity=self._cmd_raw)
        return np.concatenate([np.asarray(table[t], dtype=np.float64) for t in terms])

    def step(self, state: WholeBodyState, periods: float = 1.0) -> JointCommand:
        """
        Run one whole-body control tick: legs RL, arm solution, ArmPipeline.

        periods: control periods since the last step, which the gait clock moves on by.
        """
        self._last_state = state
        corr = self.corrected_state(state)

        # 1. Velocity command filter & gait phase (phase stays 0 on episode step 0)
        if self._step_count:
            self._phase = (self._phase + periods * self.dt / self.gait_period) % 1.0
        if self._waypoint is not None:
            self._cmd_filt = self._waypoint.low_passed(self._cmd_filt)
        elif self.command_filter_tau > 0.0:
            self._cmd_filt = self._cmd_filt + self._command_filter_share() * (
                self._cmd_raw - self._cmd_filt)
        else:
            self._cmd_filt = self._cmd_raw.copy()

        # 2. Update stance-tracked arm solution
        self._update_arm_command(state)

        # 3. Measured wrist poses & pose errors
        wrist_poses_list = []
        wrist_errs_list = []
        wrist_err_norms: list[tuple[float, float]] = []
        for arm, frame in enumerate(self.ee_frames):
            pos, quat = self.poses.get_frame_pose_body(frame, corr.q)
            wrist_poses_list.append(np.concatenate([pos, quat]))
            p_err, r_err = compute_pose_error(
                pos, quat, self.believed[arm, :3], self.believed[arm, 3:]
            )
            wrist_errs_list.append(np.concatenate([p_err, r_err]))
            wrist_err_norms.append((float(np.linalg.norm(p_err)), float(np.linalg.norm(r_err))))
        wrist_poses = np.stack(wrist_poses_list)
        wrist_errors = np.stack(wrist_errs_list)

        # 4. Build observations & run both actors
        legs_obs = self._build_obs(
            self.legs_terms,
            corr,
            wrist_poses,
            wrist_errors,
            self._last_leg_action,
            self.reward_share['legs'],
        )
        arms_obs = self._build_obs(
            self.arms_terms,
            corr,
            wrist_poses,
            wrist_errors,
            self.arm_pipeline.residual,
            self.reward_share['arms'],
        )
        self.last_obs = {'legs': legs_obs, 'arms': arms_obs}
        leg_raw = np.clip(
            np.asarray(self.legs_net(legs_obs), dtype=np.float64),
            -self.clip_actions,
            self.clip_actions,
        )
        arm_raw = np.clip(
            np.asarray(self.arms_net(arms_obs), dtype=np.float64),
            -self.clip_actions,
            self.clip_actions,
        )

        # 5. Leg targets (scale, engage blend, lowpass, bounds, torque headroom)
        leg_target = self.leg_scales * leg_raw + self.default[self.leg_slots]
        if self._held_legs is not None and self.engage_blend_s > 0.0:
            blend = min(1.0, (self._step_count + 1) * self.dt / self.engage_blend_s)
            leg_target = (1.0 - blend) * self._held_legs + blend * leg_target
        if self._leg_lowpass is not None:
            leg_target = self._leg_lowpass(leg_target)
        leg_target = np.clip(leg_target, self.lower[self.leg_slots], self.upper[self.leg_slots])
        if self.torque_headroom is not None:
            leg_target = torque_bounds(
                leg_target,
                corr.q[self.leg_slots],
                corr.dq[self.leg_slots],
                self.kp[self.leg_slots],
                self.kd[self.leg_slots],
                self.effort_limits[self.leg_slots],
                float(self.torque_headroom),
            )
        self._last_leg_action = (
            (leg_target - self.default[self.leg_slots]) / np.where(
                self.leg_scales != 0.0, self.leg_scales, 1.0
            )
        )

        # 6. Upper-body targets via shared ArmPipeline (gravity comp at ik_q + integral + residual)
        q_grav = corr.q.copy()
        q_grav[self.upper_slots] = self.arm_pipeline.ik_q
        gravity_tau = self.robot_model.dynamics.get_gravity_compensation(
            q_grav, imu_quat=self._imu_quat_at(q_grav, corr)
        )[self.upper_slots]
        upper_target = self.arm_pipeline.step(
            self.seed_q,
            corr.q[self.upper_slots],
            corr.dq[self.upper_slots],
            gravity_tau,
            residual_action=arm_raw,
            integral_step=self._integral_step(corr.q, wrist_errors),
            seed_error_m=self.seed_error,
            wrist_errors=wrist_err_norms,
            arm_mode=self.mode == Mode.ARM,
            joint_hold=self.joint_hold,
        )

        q_cmd = self.default.copy()
        q_cmd[self.leg_slots] = leg_target
        q_cmd[self.upper_slots] = upper_target
        self._step_count += 1
        return JointCommand(q=q_cmd, kp=self.kp.copy(), kd=self.kd.copy())
