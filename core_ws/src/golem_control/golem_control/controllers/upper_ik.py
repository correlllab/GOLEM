"""
Run the split upper-body Pink QP IK controller (UpperController).

Reads /lowstate via StateSubscriber, solves Pink QP IK on RobotModel's reduced model
(with SelfCollisionBarrier), applies speed/acceleration limits, gravity compensation,
anti-windup steady-state integral hold with blocked-joint detection, and publishes to
/safety/lowcmd_upper_in via LowCmdHandler.
"""

import numpy as np
from pink.exceptions import NoSolutionFound
import pinocchio as pin

from golem_control.ik.solver import IKSolver
from golem_control.lifecycle.ik_config import SAFETY_OUTPUT_TOPIC
from golem_control.lifecycle.timing import RobotClock
from golem_control.model.profile import RobotProfile
from golem_control.model.robot_model import RobotModel
from golem_control.ros.lowcmd_publisher import LowCmdHandler
from golem_control.ros.ros_io import StaleStateError, StateSubscriber

__all__ = [
    'ACCEL_LIMIT',
    'UpperController',
    'accel_scale',
    'back_calculation',
    'ros_domain_id',
    'saturated_increment',
    'step_bounds',
    'stop_step',
]

REAL_ROBOT_DOMAIN_ID = 0
STATE_MAX_AGE = 0.1
COMMAND_SEED_MAX_GAP = 0.1
BIAS_PAST_CLIP = 0.005
BLOCK_BIAS = 0.01
BLOCK_MOVE_RATIO = 0.5
BLOCK_REST_SPEED = 0.05
BLOCK_REST_TIME = 0.1
BLOCK_LEAD = 0.01
BLOCK_CLIP_BAND = 0.02
TAU_BIAS_FADE_SEC = 1.0
HOLD_SPEED = 0.3
STARTUP_THRESHOLD = 1e-3
STOP_REFERENCE_MAX_SPEED = 0.05
ACCEL_LIMIT = 5.0


def saturated_increment(increment, tau_motor, tau_limit) -> np.ndarray:
    """Drop integral bias increments that push further into motor torque saturation."""
    increment = np.array(increment, dtype=np.float64)
    tau_motor = np.asarray(tau_motor, dtype=np.float64)
    saturated = np.abs(tau_motor) >= np.asarray(tau_limit, dtype=np.float64)
    increment[saturated & (np.sign(increment) == np.sign(tau_motor))] = 0.0
    return increment


def back_calculation(tau_motor, tau_limit, t_track, dt: float) -> np.ndarray:
    """Return integral bias bleed (Nm) bringing saturated motors back to tau_limit."""
    tau_motor = np.asarray(tau_motor, dtype=np.float64)
    tau_limit = np.asarray(tau_limit, dtype=np.float64)
    excess = np.clip(tau_motor, -tau_limit, tau_limit) - tau_motor
    return excess / np.asarray(t_track, dtype=np.float64) * dt


def stop_step(remaining, change: float) -> np.ndarray:
    """Return largest step (rad) from which a joint can still brake within remaining."""
    remaining = np.maximum(np.asarray(remaining, dtype=np.float64), 0.0)
    m = np.floor(np.sqrt(0.25 + 2.0 * remaining / change) - 0.5)
    m = np.where(change * m * (m + 1.0) / 2.0 > remaining, m - 1.0, m)
    return m * change + (remaining - change * m * (m + 1.0) / 2.0) / (m + 1.0)


def step_bounds(remaining, last, change: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (low, high) step bounds (rad) enforcing acceleration and braking limits."""
    remaining = np.asarray(remaining, dtype=np.float64)
    low, high = last - change, last + change
    stop = stop_step(np.abs(remaining), change)
    high = np.where(remaining > 0.0, np.minimum(high, np.maximum(stop, low)), high)
    low = np.where(remaining < 0.0, np.maximum(low, np.minimum(-stop, high)), low)
    return low, high


def accel_scale(step, remaining, last, change: float) -> float:
    """Return scalar factor in [0, 1] scaling one arm's IK step to the acceleration limit."""
    step = np.asarray(step, dtype=np.float64)
    moving = step != 0.0
    if not moving.any():
        return 1.0
    step, last = step[moving], np.asarray(last, dtype=np.float64)[moving]
    most = min(
        1.0,
        float(
            np.min(
                stop_step(np.abs(np.asarray(remaining, dtype=np.float64)[moving]), change)
                / np.abs(step)
            )
        ),
    )
    ends = np.stack([(last - change) / step, (last + change) / step])
    low, high = float(np.max(np.min(ends, axis=0))), float(np.min(np.max(ends, axis=0)))
    if max(low, 0.0) <= min(high, most):
        return min(high, most)
    with np.errstate(divide='ignore', invalid='ignore'):
        crossings = np.concatenate(
            [
                (last[:, None] - last[None, :]) / (step[:, None] - step[None, :]),
                (last[:, None] + last[None, :]) / (step[:, None] + step[None, :]),
            ],
            axis=None,
        )
    candidates = np.clip(
        np.concatenate([[0.0, most], last / step, crossings[np.isfinite(crossings)]]),
        0.0,
        most,
    )
    worst = np.max(np.abs(candidates[:, None] * step[None, :] - last[None, :]), axis=1)
    best = candidates[worst <= worst.min() + 1e-12]
    return float(best.max())


def ros_domain_id(node) -> int:
    """Return the ROS domain id of node's context."""
    return node.context.get_domain_id()


class UpperController:
    """Command one robot's upper body via single Pink QP IK through golem_safety."""

    def __init__(
        self,
        node,
        profile: RobotProfile,
        config: dict,
        robot_model: RobotModel = None,
        init: bool = True,
        tau_limit=None,
    ):
        """Wait for fresh /lowstate, command measured pose, then run startup sequence."""
        if config['robot'] != profile.robot:
            raise ValueError(
                f"the controller config is for robot {config['robot']}, not {profile.robot}"
            )
        controller = config['controller']
        if robot_model is None:
            robot_model = RobotModel(profile, imu_frame=controller['imu_frame'])
        elif robot_model.profile.robot != profile.robot:
            raise ValueError(
                f'the robot model is of robot {robot_model.profile.robot}, not {profile.robot}'
            )
        elif robot_model.imu_frame != controller['imu_frame']:
            raise ValueError(
                f'the robot model takes the IMU in {robot_model.imu_frame}, '
                f"not in controller.imu_frame {controller['imu_frame']}"
            )
        # SAFETY: IK and limit checks stay inside configured clip limits
        robot_model.set_position_limits(config['limits']['q_clip_limits'])
        self.node = node
        self.profile = profile
        self.config = config
        self.robot_model = robot_model
        self._logger = node.get_logger()
        self.clock = RobotClock(node)

        self.dt = 1.0 / float(config['frequency']['ctrl_hz'])
        self.v_lim = controller['v_lim']
        self.w_lim = controller['w_lim']
        self.dq_lim = controller['dq_lim']
        self.d_min = controller['d_min']
        self._tau_bias = np.zeros(robot_model.num_motor)
        self._last_step = np.zeros(robot_model.num_motor)
        self._tau_bias_decay = float(np.exp(-self.dt / TAU_BIAS_FADE_SEC))
        self._kp = np.asarray(config['gains']['kp'], dtype=np.float64)
        self._tau_limit = np.array(
            profile.tau_max if tau_limit is None else tau_limit, dtype=np.float64
        )
        if self._tau_limit.shape != (len(profile.body_joints),):
            raise ValueError(
                f'tau_limit must hold one torque per body joint of the '
                f'{profile.robot}, not shape {self._tau_limit.shape}'
            )
        self._q_clip_limits = np.asarray(config['limits']['q_clip_limits'], dtype=np.float64)
        self._blocked_release: dict[int, float] = {}
        self._lead: dict[int, tuple[float, float]] = {}
        self._lead_next: dict[int, tuple[float, float]] = {}
        self._asked: np.ndarray | None = None
        self.bias_joints = None
        self.max_state_lag_ms = (
            controller['max_state_lag_ms']
            if ros_domain_id(node) == REAL_ROBOT_DOMAIN_ID
            else 0.0
        )
        self.state_timeout = controller['state_timeout']
        self.startup_timeout = controller['startup_timeout']
        self.startup_move_timeout = controller['startup_move_timeout']
        self.hold_targets = np.array(
            [controller['hold_targets'][joint] for joint in profile.held_joints]
        )
        body = profile.body_joints
        self.enabled_ids = [body.index(joint) for joint in profile.enabled_joints]
        self._held_ids = [body.index(joint) for joint in profile.held_joints]
        self.upper_ids = list(profile.upper_slots)
        self.left_ee_name, self.right_ee_name = profile.ee_frames
        self.steady_state_limited_joints: list[tuple[str, float, float]] = []
        self._steady = None

        self.low_cmd_handler = None
        self.state_topic = config['topics']['low_state']
        self.state_subscriber = StateSubscriber(
            node, profile, topic=self.state_topic, clock=self.clock
        )
        robot_model.state_subscriber = self.state_subscriber
        try:
            self._wait_for_state()
        except BaseException:
            robot_model.shutdown()
            self.clock.close()
            raise
        try:
            robot_model.update_kinematics()
            self.low_cmd_handler = LowCmdHandler(
                node, profile, config, robot_model, clock=self.clock
            )
            q_measured = np.asarray(robot_model.state['q'], dtype=np.float64)
            self.low_cmd_handler.start(
                q_init=q_measured,
                tau=robot_model.dynamics.get_gravity_compensation(q_measured),
            )
            self.ik_solver = IKSolver(
                robot_model, profile.named_configs, dt=self.dt, d_min=self.d_min
            )
            if init:
                self._startup_routine()
        except BaseException:
            self.shutdown()
            raise

    def _wait_for_state(self) -> None:
        """Wait for first /clock (if sim time) and fresh finite /lowstate."""
        clock = self.clock
        clock.wait_for_clock(self.state_timeout)
        subscriber = self.state_subscriber
        deadline = clock.now() + self.state_timeout
        while clock.now() < deadline:
            age = subscriber.age_s()
            if (
                age is not None
                and age < STATE_MAX_AGE
                and np.all(np.isfinite(subscriber.state['q']))
            ):
                return
            clock.sleep(0.01)
        raise RuntimeError(
            f'No fresh {self.state_topic} with finite joint positions within '
            f'{self.state_timeout:.1f} s on ROS domain {ros_domain_id(self.node)}'
        )

    def _startup_routine(self) -> None:
        """Wait for golem_safety relay then step through startup_sequence and hold_targets."""
        self._wait_until_following(self.clock.now() + self.startup_timeout)
        deadline = self.clock.now() + self.startup_move_timeout
        for name in self.profile.startup_sequence:
            self._move_to_reduced_configuration(
                self.profile.named_configs[name], deadline, desc=f'Moving {name}'
            )
        self._move_held_joints_to_targets(deadline)

    def _wait_until_following(self, deadline: float) -> None:
        """Refresh gated measured-pose command until FollowGate opens."""
        handler = self.low_cmd_handler
        if handler.following:
            return
        self._logger.info(
            f'Waiting for golem_safety to relay commands on {SAFETY_OUTPUT_TOPIC}...'
        )
        clock = self.clock
        while not handler.following:
            if clock.now() > deadline:
                raise RuntimeError(
                    f'golem_safety did not relay commands within {self.startup_timeout:.0f} s'
                )
            start = clock.now()
            self._apply_joint_position(self.ik_solver.q)
            self.update_robot_model()
            clock.sleep(max(0.0, self.dt - (clock.now() - start)))

    def _move_to_reduced_configuration(
        self, q_reduced: np.ndarray, deadline: float, desc: str
    ) -> None:
        """Step IK toward startup posture q_reduced until within STARTUP_THRESHOLD."""
        q_reduced = np.asarray(q_reduced, dtype=np.float64)
        self._logger.info(f'{desc}...')
        while True:
            try:
                self.goto_reduced_configuration(q_reduced)
            except NoSolutionFound as error:
                pairs = self.robot_model.closest_collision_pairs(self.ik_solver.q_reduced)
                detail = '; '.join(f'{a} - {b} {d * 1000:.1f} mm' for a, b, d in pairs)
                raise RuntimeError(
                    f'{desc}: IK has no solution ({error}); closest pairs: {detail}'
                ) from error
            if np.max(np.abs(self.ik_solver.q_reduced - q_reduced)) < STARTUP_THRESHOLD:
                return
            if self.clock.now() > deadline:
                raise RuntimeError(
                    f'{desc}: timed out after {self.startup_move_timeout:.0f} s'
                )
            self.clock.sleep(self.dt)

    def _move_held_joints_to_targets(self, deadline: float) -> None:
        """Ease held joints to hold_targets at HOLD_SPEED."""
        handler = self.low_cmd_handler
        step = max(min(HOLD_SPEED, self.dq_lim) * self.dt, 1e-6)
        targets = self.hold_targets
        while np.any(handler.hold != targets):
            if self.clock.now() > deadline:
                raise RuntimeError('Moving held joints to hold targets timed out')
            remaining = targets - handler.hold
            handler.set_hold(
                np.where(
                    np.abs(remaining) <= step,
                    targets,
                    handler.hold + np.clip(remaining, -step, step),
                )
            )
            self._apply_joint_position(self.ik_solver.q)
            self.update_robot_model()
            self.clock.sleep(self.dt)

    def stop_reference(self, joint_ids, moving=None) -> tuple[np.ndarray, np.ndarray]:
        """
        Snapshot resting offset and torque bias for stop_joints().

        moving: (joints, their reference) of a goal this one replaces; those joints keep theirs.
        """
        joint_ids = list(joint_ids)
        state = self.robot_model.state
        offset = (
            self.low_cmd_handler.q_cmd.astype(np.float64)[joint_ids]
            - np.asarray(state['q'], dtype=np.float64)[joint_ids]
        )
        unknown = (
            (np.abs(np.asarray(state['dq'], dtype=np.float64)[joint_ids])
             > STOP_REFERENCE_MAX_SPEED)
            | ~(np.abs(offset) <= COMMAND_SEED_MAX_GAP)
        )
        offset[unknown] = 0.0
        bias = self._tau_bias[joint_ids].copy()
        if moving is not None:
            for joint, offset_then, bias_then in zip(moving[0], *moving[1]):
                slot = joint_ids.index(joint)
                offset[slot], bias[slot] = offset_then, bias_then
        return offset, bias

    def stop_joints(self, joint_ids, reference=None) -> None:
        """Stop joint_ids cleanly at measured position plus adjusted resting offset."""
        self.check_state_fresh()
        joint_ids = list(joint_ids)
        measured = np.asarray(self.robot_model.state['q'], dtype=np.float64)
        offset = np.zeros(len(joint_ids))
        if reference is not None:
            offset_then, bias_then = reference
            kp = np.asarray(self.config['gains']['kp'], dtype=np.float64)[joint_ids]
            faded = (bias_then - self._tau_bias[joint_ids]) / np.where(kp > 0.0, kp, np.inf)
            offset = offset_then + faded
        q = self.low_cmd_handler.q_cmd.astype(np.float64)
        q[joint_ids] = measured[joint_ids] + offset
        asked = q.copy() if self._asked is None else self._asked.copy()
        asked[joint_ids] = q[joint_ids]
        self._asked = asked
        q = self._lead_limited(q)
        self._bound_bias(q)
        tau = self.robot_model.dynamics.get_gravity_compensation(measured) + self._tau_bias
        self._command(q, np.zeros(self.robot_model.num_motor), tau)

    def arm_joint_ids(self, arms) -> list[int]:
        """Return sorted body joint slots for arms ('left', 'right')."""
        index = {
            'left': self.robot_model.left_arm_index,
            'right': self.robot_model.right_arm_index,
        }
        return sorted(joint for arm in arms for joint in index[arm])

    def check_state_fresh(self) -> None:
        """Raise StaleStateError when /lowstate exceeds max_state_lag_ms on hardware domain."""
        if self.max_state_lag_ms <= 0.0:
            return
        staleness_ms = self.robot_model.state_staleness_ms
        if staleness_ms > self.max_state_lag_ms:
            raise StaleStateError(
                f'{self.state_topic} is {staleness_ms:.0f} ms stale '
                f'(> {self.max_state_lag_ms:.0f} ms); holding last command'
            )

    def update_ik_solver(self) -> None:
        """Re-lock frozen joints at measured pose and seed Pink IK from last command."""
        self.check_state_fresh()
        self.robot_model.rebuild_reduced_model()
        self.ik_solver.rebuild_reduced()
        q_seed, from_command = self._command_seed()
        if not from_command:
            self._tau_bias[:] = 0.0
            self._lead_next = {}
        else:
            self._release_blocked_bias()
        self._blocked_release = {}
        self._lead, self._lead_next = self._lead_next, {}
        self.ik_solver.update_configurations(q_seed)
        self._last_step[:] = 0.0

    def _release_blocked_bias(self) -> None:
        """Restore pre-hold torque bias for joints previously flagged blocked."""
        if not self._blocked_release:
            return
        q = np.asarray(self.robot_model.state['q'], dtype=np.float64)
        start = np.array(self._tau_bias)
        for joint, bias in self._blocked_release.items():
            start[joint] = bias
        keep = self._holds_off_a_clip(q, self._tau_bias - start)
        ids = sorted(joint for joint in self._blocked_release if not keep[joint])
        if ids:
            self._tau_bias[ids] = [self._blocked_release[joint] for joint in ids]

    def _command_seed(self) -> tuple[np.ndarray, bool]:
        """Return (seed q, seeded_from_command)."""
        q_seed = np.array(self.robot_model.state['q'], dtype=np.float64)
        q_cmd = self.low_cmd_handler.q_cmd
        ids = self.enabled_ids
        gap = float(np.max(np.abs(q_cmd[ids] - q_seed[ids])))
        if not np.isfinite(gap) or gap > COMMAND_SEED_MAX_GAP:
            return q_seed, False
        q_seed[ids] = q_cmd[ids]
        return q_seed, True

    def add_frame_task(self, task_name: str, frame_name: str, target: np.ndarray) -> None:
        """Add Pink FrameTask pulling frame_name to 4x4 target in pelvis frame."""
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (4, 4):
            raise ValueError(
                f'the target of {frame_name} must be a 4x4 transformation, not {target.shape}'
            )
        self.ik_solver.add_frame_task(task_name, frame_name, target=pin.SE3(target))

    def frame_pose_error(self, frame_name: str, target: np.ndarray) -> tuple[float, float]:
        """Return (distance m, rotation angle rad) on reduced model at measured IK joints."""
        pose = self.robot_model.get_frame_transformation_reduced(
            frame_name, self.robot_model.state_reduced['q']
        )
        target = np.asarray(target, dtype=np.float64)
        distance = float(np.linalg.norm(pose[:3, 3] - target[:3, 3]))
        cosine = (np.trace(target[:3, :3].T @ pose[:3, :3]) - 1.0) / 2.0
        return distance, float(np.arccos(np.clip(cosine, -1.0, 1.0)))

    def clear_frame_tasks(self) -> None:
        """Clear all Pink frame tasks."""
        self.ik_solver.clear_frame_tasks()

    def get_frame_transformation(self, frame_name: str) -> np.ndarray:
        """Return 4x4 placement of frame_name in pelvis frame at measured body state."""
        return self.robot_model.get_frame_transformation_body(
            frame_name, self.robot_model.state['q']
        )

    def update_robot_model(self) -> None:
        """Update Pinocchio kinematics from latest /lowstate."""
        self.robot_model.update_kinematics()

    def goto_reduced_configuration(self, q_reduced: np.ndarray) -> np.ndarray:
        """Step Pink IK toward startup posture q_reduced within speed/accel limits."""
        self.check_state_fresh()
        return self._step_ik(
            self.ik_solver.goto_reduced_configuration(q_reduced),
            self.ik_solver.goto_reduced_configuration(q_reduced, capped=False),
            capped=True,
        )

    def control_step_reduced(self) -> np.ndarray:
        """Step Pink IK on active frame tasks within speed/accel limits."""
        self.check_state_fresh()
        vel = self.ik_solver.ik_step_reduced()
        return self._step_ik(vel, vel)

    def _step_ik(self, vel_ik: np.ndarray, vel_free: np.ndarray, capped: bool = False):
        """Apply speed and acceleration limits to IK velocity and integrate/command."""
        vel = self._limit_joint_vel(
            self._limit_joint_acc(self._limit_joint_vel(vel_ik), vel_free, capped)
        )
        self._apply_velocity_command(vel)
        return np.maximum(np.abs(vel_ik), np.abs(vel))

    def init_steady_state(self) -> None:
        """Initialize integral hold state at last commanded target."""
        limits = self.config['limits']
        count = self.robot_model.num_motor
        target = self.low_cmd_handler.q_cmd.astype(np.float64)
        if self.low_cmd_handler.following and self._asked is not None and self._lead:
            ids = sorted(self._lead)
            target[ids] = self._asked[ids]
        self._steady = {
            'target': target,
            'q': self._lead_limited(target),
            'dq': np.zeros(count),
            'ki': np.asarray(self.config['gains']['ki'], dtype=np.float64),
            'tau_bias_limit': np.asarray(limits['integral_limits'], dtype=np.float64),
            'q_clip_limits': np.asarray(limits['q_clip_limits'], dtype=np.float64),
            'bias_start': self._tau_bias.copy(),
            'q_low': np.asarray(self.robot_model.state['q'], dtype=np.float64).copy(),
            'q_high': np.asarray(self.robot_model.state['q'], dtype=np.float64).copy(),
            'rest_since': np.full(count, np.nan),
            'blocked': np.zeros(count, dtype=bool),
        }
        self._steady['t_track'] = self._tracking_time()
        self.steady_state_limited_joints = []

    def _steady_state_limited_joints(self, q_state, tau_bias_increment, threshold):
        """Return upper joints being driven into their clip limits by integral bias."""
        limits = self._steady['q_clip_limits']
        limited = []
        for i in self.upper_ids:
            low, high = limits[i]
            if q_state[i] >= high - threshold and tau_bias_increment[i] > 0.0:
                limited.append((self.profile.body_joints[i], float(q_state[i]), float(high)))
            elif q_state[i] <= low + threshold and tau_bias_increment[i] < 0.0:
                limited.append((self.profile.body_joints[i], float(q_state[i]), float(low)))
        return limited

    def _blocked_in_hold(self, q_state, dq_state) -> np.ndarray:
        """Detect blocked joints during hold and freeze their integral bias."""
        steady = self._steady
        now = self.clock.now()
        resting = np.abs(dq_state) < BLOCK_REST_SPEED
        steady['rest_since'][~resting] = np.nan
        steady['rest_since'][resting & np.isnan(steady['rest_since'])] = now
        rested = (now - np.nan_to_num(steady['rest_since'], nan=np.inf)) >= BLOCK_REST_TIME
        kp = np.where(self._kp > 0.0, self._kp, np.inf)
        pushed = (self._tau_bias - steady['bias_start']) / kp
        steady['q_low'] = np.minimum(steady['q_low'], q_state)
        steady['q_high'] = np.maximum(steady['q_high'], q_state)
        moved = np.where(pushed > 0.0, q_state - steady['q_low'], steady['q_high'] - q_state)
        newly = (
            ~steady['blocked']
            & rested
            & (np.abs(pushed) > BLOCK_BIAS)
            & (moved < BLOCK_MOVE_RATIO * np.abs(pushed))
            & ~self._holds_off_a_clip(q_state, pushed)
        )
        if newly.any():
            for joint in np.nonzero(newly)[0]:
                self._blocked_release[int(joint)] = float(steady['bias_start'][joint])
                sign = 1.0 if pushed[joint] > 0.0 else -1.0
                anchor = float(q_state[joint])
                kept = self._lead.get(int(joint))
                if kept is not None and kept[0] == sign:
                    anchor = sign * max(sign * anchor, sign * kept[1])
                self._lead[int(joint)] = self._lead_next[int(joint)] = (sign, anchor)
            steady['q'] = self._lead_limited(steady['target'])
            steady['blocked'] |= newly
        return steady['blocked']

    def _advance_anchors(self) -> None:
        """Advance lead-limited joint anchors monotonically with measured motion."""
        measured = np.asarray(self.robot_model.state['q'], dtype=np.float64)
        for joint, (sign, anchor) in self._lead.items():
            q = float(measured[joint])
            if np.isfinite(q) and sign * (q - anchor) > 0.0:
                self._lead[joint] = (sign, q)
                if self._lead_next.get(joint, (None,))[0] == sign:
                    self._lead_next[joint] = (sign, q)

    def _lead_limited(self, q: np.ndarray) -> np.ndarray:
        """Cap lead-limited joints to BLOCK_LEAD past their anchors."""
        if not self._lead:
            return q
        self._advance_anchors()
        q = np.array(q, dtype=np.float64)
        low, high = self._q_clip_limits[:, 0], self._q_clip_limits[:, 1]
        for joint, (sign, anchor) in self._lead.items():
            limit = anchor + sign * BLOCK_LEAD
            if sign * (q[joint] - limit) > 0.0:
                q[joint] = min(max(limit, low[joint]), high[joint])
        return q

    def _tracking_time(self) -> np.ndarray:
        """Return back-calculation tracking time sqrt(kd / ki) per joint."""
        ki = np.asarray(self.config['gains']['ki'], dtype=np.float64)
        kd = np.asarray(self.config['gains']['kd'], dtype=np.float64)
        with np.errstate(divide='ignore'):
            return np.where(ki > 0.0, np.sqrt(kd / np.where(ki > 0.0, ki, 1.0)), np.inf)

    def _motor_torque(self, q_cmd, q_state, dq_state) -> np.ndarray:
        """Return commanded motor torque kp*(q_cmd - q) - kd*dq + tau_g + tau_bias."""
        kd = np.asarray(self.config['gains']['kd'], dtype=np.float64)
        tau_ff = self.robot_model.dynamics.get_gravity_compensation(q_state) + self._tau_bias
        return self._kp * (np.asarray(q_cmd, dtype=np.float64) - q_state) - kd * dq_state + tau_ff

    def _holds_off_a_clip(self, q, push) -> np.ndarray:
        """Return per-joint mask where push holds q away from a nearby clip limit."""
        low, high = self._q_clip_limits[:, 0], self._q_clip_limits[:, 1]
        return (
            ((push > 0.0) & (q - low < BLOCK_CLIP_BAND))
            | ((push < 0.0) & (high - q < BLOCK_CLIP_BAND))
        )

    def steady_state_step(self, threshold: float = 1e-3) -> bool:
        """Step integral steady-state hold with anti-windup and blocked-joint protection."""
        self.check_state_fresh()
        if self._steady is None:
            self.init_steady_state()
        steady = self._steady
        steady['q'] = self._lead_limited(steady['target'])
        q_state = np.asarray(self.robot_model.state['q'], dtype=np.float64)
        tau_bias_increment = steady['ki'] * (steady['q'] - q_state) * self.dt
        if self.bias_joints is not None:
            kept = np.ones(self.robot_model.num_motor, dtype=bool)
            kept[self.bias_joints] = False
            tau_bias_increment[kept] = 0.0
        self.steady_state_limited_joints = self._steady_state_limited_joints(
            q_state, tau_bias_increment, threshold
        )
        dq_state = np.asarray(self.robot_model.state['dq'], dtype=np.float64)
        blocked = self._blocked_in_hold(q_state, dq_state)
        frozen = blocked & ~self._holds_off_a_clip(q_state, tau_bias_increment)
        tau_bias_increment[frozen] = 0.0
        tau_motor = self._motor_torque(steady['q'], q_state, dq_state)
        tau_bias_increment = saturated_increment(tau_bias_increment, tau_motor, self._tau_limit)
        bleed = back_calculation(tau_motor, self._tau_limit, steady['t_track'], self.dt)
        if self.bias_joints is not None:
            kept = np.ones(self.robot_model.num_motor, dtype=bool)
            kept[self.bias_joints] = False
            bleed[kept] = 0.0
        tau_bias_increment = tau_bias_increment + bleed
        if not self.steady_state_limited_joints:
            self._tau_bias = np.clip(
                self._tau_bias + tau_bias_increment,
                -steady['tau_bias_limit'],
                steady['tau_bias_limit'],
            )
        self._bound_bias(steady['q'])
        tau = self.robot_model.dynamics.get_gravity_compensation(q_state) + self._tau_bias
        self._command(steady['q'], steady['dq'], tau)
        self.update_robot_model()
        if self.steady_state_limited_joints:
            return False
        q_error = self._steady['target'] - self.robot_model.state['q']
        return bool(np.max(np.abs(q_error[self.upper_ids])) < threshold)

    def _limit_joint_vel(self, vel: np.ndarray) -> np.ndarray:
        """Scale each arm's velocity to satisfy dq_lim, v_lim and w_lim."""
        dynamics = self.robot_model.dynamics
        vel_scaled = np.array(vel, dtype=np.float64)
        for frame, arm in (
            (self.left_ee_name, self.robot_model.left_arm_index),
            (self.right_ee_name, self.robot_model.right_arm_index),
        ):
            twist = dynamics.compute_frame_twist(frame, vel)
            scaler = min([
                1.0,
                float(np.min(self.dq_lim / (np.abs(vel[arm]) + 1e-6))),
                float(self.v_lim / (np.linalg.norm(twist[:3]) + 1e-6)),
                float(self.w_lim / (np.linalg.norm(twist[3:]) + 1e-6)),
            ])
            vel_scaled[arm] = scaler * vel[arm]
        return vel_scaled

    def _limit_joint_acc(
        self, vel: np.ndarray, vel_ik: np.ndarray, capped: bool = False
    ) -> np.ndarray:
        """Project step into ACCEL_LIMIT while keeping Pink limits and collision barrier."""
        dt = self.dt
        change = ACCEL_LIMIT * dt * dt
        mask = self.robot_model.reduced_mask
        vel = np.array(vel, dtype=np.float64)
        step = vel[mask] * dt
        remaining = np.asarray(vel_ik, dtype=np.float64)[mask] * dt
        low, high = step_bounds(remaining, self._last_step[mask], change)
        limited = None
        if np.all(low <= high):
            limited = self.ik_solver.limited_step(step, low, high, capped)
        if limited is not None:
            vel[mask] = limited / dt
            return vel
        for arm in (self.robot_model.left_arm_index, self.robot_model.right_arm_index):
            vel[arm] *= accel_scale(
                vel[arm] * dt, np.asarray(vel_ik)[arm] * dt, self._last_step[arm], change
            )
        return vel

    def _bound_bias(self, q: np.ndarray) -> None:
        """Bound integral bias so bias alone never pushes past clip + BIAS_PAST_CLIP."""
        low, high = self._q_clip_limits[:, 0], self._q_clip_limits[:, 1]
        q = np.clip(np.asarray(q, dtype=np.float64), low, high)
        q[self._held_ids] = self.low_cmd_handler.hold
        self._tau_bias = np.clip(
            self._tau_bias,
            -self._kp * (q - low + BIAS_PAST_CLIP),
            self._kp * (high - q + BIAS_PAST_CLIP),
        )

    def _apply_joint_position(self, q: np.ndarray) -> None:
        """Send position command with gravity feedforward and decaying torque bias."""
        self._asked = np.array(q, dtype=np.float64)
        q = self._lead_limited(q)
        self._bound_bias(q)
        tau = self.robot_model.dynamics.get_gravity_compensation(self.robot_model.state['q'])
        tau = tau + self._tau_bias
        if self.bias_joints is None:
            self._tau_bias *= self._tau_bias_decay
        else:
            self._tau_bias[self.bias_joints] *= self._tau_bias_decay
        self._command(q, np.zeros(self.robot_model.num_motor), tau)

    def _apply_velocity_command(self, vel: np.ndarray) -> np.ndarray:
        """Integrate Pink velocity and send resulting position command."""
        q_before = self.ik_solver.q
        self.ik_solver.integrate(vel)
        step = self.ik_solver.q - q_before
        self._apply_joint_position(self.ik_solver.q)
        if self.low_cmd_handler.following:
            self._last_step = step
        self.update_robot_model()
        return vel

    def _command(self, q: np.ndarray, dq: np.ndarray, tau: np.ndarray) -> None:
        """Forward command to LowCmdHandler and sync IK while FollowGate is shut."""
        self.low_cmd_handler.set_joint_commands(q, dq, tau)
        self._last_step = np.zeros(self.robot_model.num_motor)
        if not self.low_cmd_handler.following:
            q_cmd = self.low_cmd_handler.q_cmd.astype(np.float64)
            self.ik_solver.configuration.update(q_cmd)
            self.ik_solver.configuration_reduced.update(q_cmd[self.robot_model.reduced_mask])
            if self._steady is not None:
                self._steady['q'] = q_cmd
                self._steady['target'] = q_cmd.copy()

    def shutdown(self) -> None:
        """Send final zero-gain command, stop publisher, detach state source and close clock."""
        try:
            if self.low_cmd_handler is not None:
                self.low_cmd_handler.shutdown()
        finally:
            try:
                self.robot_model.shutdown()
            finally:
                self.clock.close()
