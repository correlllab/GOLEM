"""
Serve the unified whole-body MARL controller as whole_body_control_node.

Owns all 27 body joints (legs on /safety/lowcmd_lower_in, upper body on
/safety/lowcmd_upper_in), using GOLEM's single Pink QP IKSolver, shared ArmPipeline,
VelocitySources (/cmd_vel > /nav_cmd_vel), PreposeGate, and unified GraspTargetServer.

Interfaces (unified /control/* namespace):
- sub /lowstate (unitree_hg/LowState)
- sub /safety/heartbeat (std_msgs/Bool)
- sub /cmd_vel, /nav_cmd_vel (geometry_msgs/Twist)
- sub /nav_cmd_pose (geometry_msgs/PoseStamped), only for a policy that walks to poses
- pub /safety/lowcmd_lower_in, /safety/lowcmd_upper_in (unitree_hg/LowCmd)
- pub /control/state (std_msgs/String, latched)
- pub /control/active_policy (std_msgs/String, latched)
- srv /control/confirm_engage (std_srvs/Trigger)
- cli /elastic_band/toggle (std_srvs/Trigger)
- act /grasp_frame_target (custom_ros_messages/GraspFrameTarget)
- pub /{left,right}_grasp_frame_pose (geometry_msgs/PoseStamped, 25 Hz) + pelvis->stance TF
"""

import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import gc  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

from ament_index_python.packages import get_package_share_directory  # noqa: E402
from geometry_msgs.msg import PoseStamped, Twist  # noqa: E402
from golem_safety.console import never_wait_for_terminal  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.clock import Clock, ClockType  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from unitree_hg.msg import LowCmd, LowState  # noqa: E402

from golem_control.controllers.arm_guard import ABORT_PREFIX, GuardedArms, load_guard  # noqa: E402
from golem_control.controllers.whole_body import (  # noqa: E402
    WholeBodyController,
    WholeBodyState,
    load_whole_body_config,
    policy_key,
)
from golem_control.ik.goal_search import GoalSearchProcess  # noqa: E402
from golem_control.inputs.velocity import VelocitySources  # noqa: E402
from golem_control.inputs.way import TRAINED_AGE, WayInput  # noqa: E402
from golem_control.lifecycle.prepose import PreposeGate  # noqa: E402
from golem_control.lifecycle.timing import (  # noqa: E402
    GaitTime,
    is_catch_up,
    TICK_SECONDS,
    tick_delta,
    tick_summary,
)
from golem_control.model.profile import load_profile  # noqa: E402
from golem_control.ros.grasp_server import ARMS, GraspTargetServer, pose_error  # noqa: E402
from golem_control.sensors.imu import (  # noqa: E402
    GyroLowpass,
    load_calibration,
    StandingTiltCheck,
    still_and_loaded,
    StillThresholds,
)

__all__ = ['NODE_NAME', 'WholeBodyControlNode', 'check_calibration_key', 'main', 'make_executor']

NODE_NAME = 'whole_body_control_node'
MOTOR_ON = 1
HEARTBEAT_TIMEOUT_S = 0.5
STATE_STALE_S = 0.1         # s of wall clock: no command on an older /lowstate
STATE_LOST_S = 1.0          # s of wall clock: a /lowstate this old ends the arm goals too
TICK_REPORT_S = 60.0        # s of wall clock between two log lines of the tick times
AT_ONCE_GAP = 0.3           # periods: a tick this soon after a command was due during it
MIN_COMMAND_GAP = 0.5       # periods: a tick this soon after a late command is a catch-up
STEP_AT_ONCE = 2.0          # periods: a policy tick up to this long is followed by one at once
MIN_QUAT_NORM = 0.5         # an IMU quaternion shorter than this is no attitude
CMD_VEL_TIMEOUT_S = 0.5
CMD_VEL_DEADBAND = 0.05
WAY_FRAME = 'base_footprint'   # of the way left: on the floor under the pelvis, its heading
POSE_PUBLISH_HZ = 25.0
BAND_RELEASE_DELAY_S = 1.0
PREPOSE_RAMP_S = 6.0        # s, the shortest ramp to the pre-pose
PREPOSE_MAX_VEL = 0.25      # rad/s, the fastest joint target on that ramp
PREPOSE_SETTLE_TICKS = 10
TILT_CHECK_HOLD_S = 5.0     # s standing still before the IMU's tilt is compared, once
TILT_CHECK_TOL_DEG = 1.0    # deg from the soles' tilt; more is warned about
GRASP_TOL_M = 0.015
GRASP_TOL_RAD = 0.1
GRASP_SETTLE_S = 0.5
# s a hold of the arm guard gets to stop the arms
GUARD_SETTLE_S = 0.5
GRASP_TIMEOUT_S = 10.0
SEARCH_START_S = 60.0       # the arm goals' search process loads its model in this time

NEWEST_ONLY = QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT
)
COMMAND = QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE
)
LATCHED = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def check_calibration_key(key: str, domain: int) -> None:
    """
    Raise ValueError for a simulator's IMU calibration on domain 0, the real robot's.

    SAFETY: it leaves the real IMU's offset in, so the policy would balance on a tilted attitude.
    """
    if domain == 0 and key.endswith('_sim'):
        raise ValueError(f"calibration_key {key} is a simulator's: refused on ROS domain 0")


def _seconds(stamp) -> float:
    """Return a message's stamp in s."""
    return stamp.sec + 1e-9 * stamp.nanosec


def _planar(pose) -> tuple[float, float, float]:
    """Return a geometry_msgs/Pose's x, y (m) and yaw (rad)."""
    q = pose.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return pose.position.x, pose.position.y, yaw


class WholeBodyControlNode(Node):
    """Unified whole-body MARL + single Pink QP IK node."""

    def __init__(self, *, controller: WholeBodyController | None = None, **kwargs):
        """Load policy config, calibration, controller, grasp server, and ROS interfaces."""
        super().__init__(NODE_NAME, **kwargs)
        share = get_package_share_directory('golem_control')
        self.declare_parameter('robot', '')
        self.declare_parameter('policy_dir', '')
        self.declare_parameter('calibration_key', '')
        self.declare_parameter(
            'imu_calibration_file', os.path.join(share, 'config', 'imu_calibration.yaml')
        )
        self.declare_parameter('wait_for_confirm', True)
        self.declare_parameter('disable_elastic_band', False)
        self.declare_parameter('prepose_ramp_s', PREPOSE_RAMP_S)
        self.declare_parameter('prepose_max_vel', PREPOSE_MAX_VEL)
        self.declare_parameter('policy_name', '')

        robot = str(self.get_parameter('robot').value).strip()
        if not robot:
            raise ValueError('parameter robot is required')
        policy_dir = (
            str(self.get_parameter('policy_dir').value).strip()
            or os.path.join(share, 'policies', f'lmg_{robot}')
        )
        cal_key = str(self.get_parameter('calibration_key').value).strip() or robot
        cal_file = str(self.get_parameter('imu_calibration_file').value)
        check_calibration_key(cal_key, self.context.get_domain_id())
        self._wait_for_confirm = bool(self.get_parameter('wait_for_confirm').value)
        self._disable_band = bool(self.get_parameter('disable_elastic_band').value)
        self._prepose_ramp_s = float(self.get_parameter('prepose_ramp_s').value)
        self._prepose_max_vel = float(self.get_parameter('prepose_max_vel').value)
        if not self._prepose_max_vel > 0.0:
            raise ValueError(f'prepose_max_vel must be positive, not {self._prepose_max_vel}')
        explicit_policy_name = str(self.get_parameter('policy_name').value).strip()
        self._sim_time = bool(self.get_parameter('use_sim_time').value)

        self._profile = load_profile(robot)
        if controller is not None:
            self._ctrl = controller
        else:
            cfg = load_whole_body_config(policy_dir, robot=robot)
            cal = load_calibration(cal_file, cal_key)
            self._ctrl = WholeBodyController(
                cfg, profile=self._profile, imu_calibration=cal, make_search=GoalSearchProcess
            )
            self._ctrl.search.wait_ready(SEARCH_START_S)
        self._policy_name = explicit_policy_name or policy_key(self._ctrl.cfg.get('source'))
        if self._ctrl.cfg.get('waypoint') is not None:
            self.get_logger().warn(
                'this policy walks to poses and has not passed the deploy gate: on the real robot '
                'only with the gantry attached and the estop in hand')

        self._guard = GuardedArms(
            load_guard(self._profile),
            GUARD_SETTLE_S,
        )

        self._state_name = 'waiting_heartbeat'
        self._published_state: str | None = None
        self._published_policy: str | None = None
        self._beat_steady: float | None = None
        self._beat_false = False
        self._latest_msg: LowState | None = None
        self._latest_gyro = np.zeros(3)          # rad/s, its low-passed torso gyroscope
        self._latest_state: WholeBodyState | None = None   # of _latest_msg, once a tick asked
        self._latest_state_t = -np.inf           # monotonic s, its arrival
        self._last_tick: int | None = None
        self._ramp_start_q: np.ndarray | None = None
        self._ramp_ticks = 0
        self._ramp_dur = PREPOSE_RAMP_S
        self._last_cmd_q = self._ctrl.default.copy()
        self._engaged_at: float | None = None
        self._band_called = False
        self._band_released = not self._disable_band
        self._last_pose_pub = -1.0
        self._gait = GaitTime(self._ctrl.dt)
        self._tick_start: float | None = None    # monotonic s, the last sending tick's start
        self._sent_at: float | None = None       # monotonic s, its command's publish
        self._awaiting_state = False             # whether the next /lowstate runs a tick
        self._skipped = False
        self._tick_times: list[tuple[float, bool]] = []   # s, whether a goal was searched
        self._tick_report_at = time.monotonic() + TICK_REPORT_S

        gyro_hz = float((self._ctrl.cfg.get('imu') or {}).get('gyro_lowpass_hz', 0.0))
        self._gyro_lp = GyroLowpass(gyro_hz) if gyro_hz > 0.0 else None
        self._tilt_check = StandingTiltCheck(self._ctrl.dt, TILT_CHECK_HOLD_S, TILT_CHECK_TOL_DEG)
        self._still = StillThresholds()
        self._vel = VelocitySources(CMD_VEL_TIMEOUT_S, CMD_VEL_DEADBAND)
        waypoint = self._ctrl.cfg.get('waypoint')
        self._way = WayInput(waypoint['cap'] if waypoint else 0.0)
        self._way_ages: list[float] = []         # s, of the pose behind the way at each tick
        self._prepose = PreposeGate(
            list(self._profile.body_joints),
            self._ctrl.default,
            self._ctrl.cfg.get('prepose_ranges'),
            PREPOSE_SETTLE_TICKS,
        )

        self._lower_pub = self.create_publisher(LowCmd, '/safety/lowcmd_lower_in', COMMAND)
        self._upper_pub = self.create_publisher(LowCmd, '/safety/lowcmd_upper_in', COMMAND)
        self._state_pub = self.create_publisher(String, '/control/state', LATCHED)
        self._policy_pub = self.create_publisher(String, '/control/active_policy', LATCHED)

        self._grasp = GraspTargetServer(
            self,
            tolerance_m=GRASP_TOL_M,
            tolerance_rad=GRASP_TOL_RAD,
            settle_s=GRASP_SETTLE_S,
            default_timeout_s=GRASP_TIMEOUT_S,
            ready=self._grasp_ready_refusal,
            broadcast_stance=True,
        )

        self.create_subscription(LowState, '/lowstate', self._on_lowstate, NEWEST_ONLY)
        self.create_subscription(Bool, '/safety/heartbeat', self._on_heartbeat, 10)
        self.create_subscription(Twist, '/cmd_vel', self._on_cmd_vel, 10)
        self.create_subscription(Twist, '/nav_cmd_vel', self._on_nav_cmd_vel, 10)
        if waypoint:
            # SAFETY: only then, so that a sender sees whether its poses are taken
            self.create_subscription(PoseStamped, '/nav_cmd_pose', self._on_nav_cmd_pose, 10)
        self.create_service(Trigger, '/control/confirm_engage', self._on_confirm)
        self._band_client = self.create_client(Trigger, '/elastic_band/toggle')

        ctrl_clock = (
            self.get_clock() if self._sim_time else Clock(clock_type=ClockType.STEADY_TIME)
        )
        self.create_timer(
            self._ctrl.dt,
            self._on_tick,
            clock=ctrl_clock,
        )
        self.create_timer(
            0.05,
            self._on_watchdog,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )
        self._publish_status()

    @property
    def state_name(self) -> str:
        """Return current lifecycle state name."""
        return self._state_name

    def _now(self) -> float:
        """Return robot time (s)."""
        return (
            self.get_clock().now().nanoseconds * 1e-9 if self._sim_time else time.monotonic()
        )

    def _publish_status(self) -> None:
        """Publish latched /control/state and /control/active_policy on change."""
        if self._state_name != self._published_state:
            self._published_state = self._state_name
            self._state_pub.publish(String(data=self._state_name))
        active = self._policy_name
        if active != self._published_policy:
            self._published_policy = active
            self._policy_pub.publish(String(data=active))

    def _grasp_ready_refusal(self) -> str | None:
        """Return refusal reason if node is not ready for /grasp_frame_target, else None."""
        if self._state_name != 'engaged':
            return f'whole_body_control_node is {self._state_name}, not engaged'
        if not self._band_released:
            return 'waiting for elastic band release before accepting arm goals'
        return None

    def _on_lowstate(self, msg: LowState) -> None:
        """Keep the latest /lowstate, filter its torso gyro and run the tick that waits for it."""
        if np.linalg.norm(msg.imu_state.quaternion) < MIN_QUAT_NORM:
            # SAFETY: no attitude to balance on; the state grows old, which stops the commands
            self.get_logger().warn(
                '/lowstate has no IMU attitude (an all-zero quaternion): not used',
                throttle_duration_sec=1.0,
            )
            return
        gyro = np.asarray(msg.imu_state.gyroscope, dtype=np.float64)
        tick = int(msg.tick)
        if self._gyro_lp is not None:
            dt = (
                0.0
                if self._last_tick is None
                else tick_delta(self._last_tick, tick) * TICK_SECONDS
            )
            gyro = self._gyro_lp(gyro, dt)
        self._last_tick = tick
        self._latest_msg, self._latest_gyro, self._latest_state = msg, gyro, None
        self._latest_state_t = time.monotonic()
        if self._awaiting_state:
            self._on_tick()

    def _newest_state(self) -> tuple[WholeBodyState | None, float]:
        """Return the newest /lowstate and its arrival (monotonic s; -inf: none yet)."""
        msg = self._latest_msg
        if self._latest_state is None and msg is not None:
            motors = msg.motor_state[:len(self._profile.body_joints)]
            self._latest_state = WholeBodyState(
                q=np.array([m.q for m in motors], dtype=np.float64),
                dq=np.array([m.dq for m in motors], dtype=np.float64),
                quat=np.asarray(msg.imu_state.quaternion, dtype=np.float64),
                gyro=self._latest_gyro,
                gyro_raw=np.asarray(msg.imu_state.gyroscope, dtype=np.float64),
            )
        return self._latest_state, self._latest_state_t

    def _awaits_state(self) -> bool:
        """
        Return whether this tick leaves its policy step to the next /lowstate.

        When a tick runs past the timer's next slot, rclpy runs the timer again before it takes
        the messages that came meanwhile, and that step would use the last one's state again.
        The wait ends at the timer's next slot, which steps on the state there is.
        """
        if self._awaiting_state:
            self._awaiting_state = False
        elif self._gait.running and self._sent_at is not None:
            period = self._ctrl.dt
            overran = (
                self._sent_at - self._tick_start >= period
                or time.monotonic() - self._sent_at < AT_ONCE_GAP * period
            )
            self._awaiting_state = overran and self._latest_state_t <= self._tick_start
        return self._awaiting_state

    def _skips_tick(self, start: float) -> bool:
        """Return whether the tick at start (monotonic s) only makes up for a missed one."""
        overrun = (STEP_AT_ONCE if self._gait.running else 1.0) * self._ctrl.dt
        catch_up = is_catch_up(
            start, self._tick_start, self._sent_at, overrun, MIN_COMMAND_GAP * self._ctrl.dt
        )
        self._skipped = catch_up and not (self._gait.running and self._skipped)
        return self._skipped

    def _on_heartbeat(self, msg: Bool) -> None:
        """Track golem_safety heartbeat on steady clock."""
        if msg.data:
            self._beat_steady = time.monotonic()
        else:
            self._beat_false = True

    def _heartbeat_fault(self) -> str | None:
        """Return why golem_safety's heartbeat stops this node, else None."""
        if self._beat_false:
            return 'golem_safety heartbeat is false'
        if self._beat_steady is None:
            return None
        late = time.monotonic() - self._beat_steady > HEARTBEAT_TIMEOUT_S
        return 'golem_safety heartbeat timeout' if late else None

    def _on_cmd_vel(self, msg: Twist) -> None:
        """Accept operator /cmd_vel; any of it, zero too, ends a walk on /nav_cmd_pose."""
        self._way.close(self._clock_now())
        self._vel.receive(
            VelocitySources.OPERATOR,
            np.array([msg.linear.x, msg.linear.y, msg.angular.z]),
            self._now(),
        )

    def _on_nav_cmd_vel(self, msg: Twist) -> None:
        """Accept Nav2 /nav_cmd_vel; any of it, zero too, ends a walk on /nav_cmd_pose."""
        # SAFETY: whatever stops a drive sends zeros there
        self._way.close(self._clock_now())
        self._vel.receive(
            VelocitySources.NAV,
            np.array([msg.linear.x, msg.linear.y, msg.angular.z]),
            self._now(),
        )

    def _on_nav_cmd_pose(self, msg: PoseStamped) -> None:
        """Take the way left; msg's stamp is that of the measured pose it was worked out from."""
        now, q, refusal = self._now(), msg.pose.orientation, None
        if self._state_name != 'engaged':
            refusal = f'the controller is {self._state_name}'
        elif msg.header.frame_id != WAY_FRAME:
            refusal = f'it is in frame {msg.header.frame_id!r}, not {WAY_FRAME}'
        elif not abs(math.hypot(q.x, q.y, q.z, q.w) - 1.0) < 0.1:
            refusal = 'its orientation is no unit quaternion'
        elif self._vel.update(now)[0].any():
            # SAFETY: whoever drives on velocities keeps the robot
            refusal = 'a velocity drives the robot'
        why = self._way.receive(
            _planar(msg.pose), _seconds(msg.header.stamp), self._clock_now(), now, refusal)
        if why is not None:
            self.get_logger().warn(f'/nav_cmd_pose is not walked: {why}',
                                   throttle_duration_sec=1.0)

    def _clock_now(self) -> float:
        """Return the time (s) on the clock that stamps are made with."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _command(self, now: float) -> None:
        """Give the controller the way left in force, else the velocity."""
        clock = self._clock_now()
        age = self._way.age(clock, now)
        before, way = self._way.held, self._way.update(clock, now)
        if before:
            self._way_ages.append(age)
        if way is not None:
            self._ctrl.set_waypoint(way)
            return
        cmd_vel, _ = self._vel.update(now)
        self._ctrl.set_velocity_command(float(cmd_vel[0]), float(cmd_vel[1]), float(cmd_vel[2]))

    def _on_confirm(self, _request, response):
        """Handle /control/confirm_engage when pre-pose is settled."""
        now = self._now()
        if self._state_name != 'waiting_confirm':
            response.success = False
            response.message = (
                f'refused: state is {self._state_name}, must be waiting_confirm'
            )
            return response
        state, state_t = self._newest_state()
        age = time.monotonic() - state_t
        if age > STATE_STALE_S:
            response.success = False
            response.message = f'refused: /lowstate is {age:.2f} s old'
            return response
        self._engage(now)
        response.success = True
        response.message = 'engaged whole-body policy'
        return response

    def _engage(self, now: float, *, blend: bool = True) -> None:
        """Transition into engaged whole-body control."""
        # SAFETY: a way from before the engage must not walk the robot then
        self._way.close(self._clock_now())
        state, _ = self._newest_state()
        self._vel.restart(now)
        self._gait.reset()
        held = self._last_cmd_q[self._ctrl.leg_slots] if blend else None
        self._ctrl.reset(state, held_legs=held)
        self._state_name = 'engaged'
        self._engaged_at = now
        self._publish_status()

    def _latch(self, reason: str) -> None:
        """Transition to faulted and abort active/queued grasp goals."""
        if self._state_name == 'faulted':
            return
        self._state_name = 'faulted'
        self._publish_status()
        self.get_logger().error(f'fault: {reason}')
        self._grasp.abort_all(f'fault: {reason}')

    def _on_watchdog(self) -> None:
        """Latch on a false or silent heartbeat, on a clock that a paused sim does not stop."""
        fault = self._heartbeat_fault()
        if fault is not None:
            self._latch(fault)
        if time.monotonic() >= self._tick_report_at:
            self._report_ticks()

    def _report_ticks(self) -> None:
        """Log how long the policy's ticks took since the last report, outside the tick."""
        self._tick_report_at = time.monotonic() + TICK_REPORT_S
        ticks, self._tick_times = self._tick_times, []
        for searching, name in ((False, 'control ticks'), (True, 'ticks searching an arm goal')):
            times = [took for took, searched in ticks if searched == searching]
            if times:
                self.get_logger().info(f'{name}: {tick_summary(times, self._ctrl.dt)}')
        ages, self._way_ages = sorted(self._way_ages), []
        if ages:
            median, high, oldest = (
                1e3 * ages[round(share * (len(ages) - 1))] for share in (0.5, 0.99, 1.0))
            late = 100.0 * sum(age > TRAINED_AGE for age in ages) / len(ages)
            self.get_logger().info(
                f'age of the pose behind the way left at a tick: {median:.0f} ms median, '
                f'{high:.0f} ms 99 %, {oldest:.0f} ms oldest; {late:.1f} % over the '
                f'{1e3 * TRAINED_AGE:.0f} ms of the training')

    def _publish_body_cmd(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        """
        Publish split lower and upper LowCmd messages to /safety/*.

        SAFETY: a non-finite command latches the node silent instead of being sent.
        """
        if not all(np.isfinite(v).all() for v in (q, kp, kd)):
            self._latch(f'non-finite joint command {np.round(q, 3).tolist()}')
            return
        for slots, pub in (
            (self._ctrl.leg_slots, self._lower_pub),
            (self._ctrl.upper_slots, self._upper_pub),
        ):
            msg = LowCmd()
            msg.mode_pr = self._profile.mode_pr
            msg.mode_machine = self._profile.mode_machine
            for slot in slots:
                m = msg.motor_cmd[int(slot)]
                m.mode = MOTOR_ON
                m.q = float(q[int(slot)])
                m.dq = 0.0
                m.tau = 0.0
                m.kp = float(kp[int(slot)])
                m.kd = float(kd[int(slot)])
            pub.publish(msg)
        self._sent_at = time.monotonic()

    def _on_tick(self) -> None:
        """Run one whole-body control tick: pre-pose, confirm, band release, policy & grasp."""
        now = self._now()
        if self._state_name == 'faulted' or self._awaits_state():
            return
        start = time.monotonic()
        took = 0.0
        if self._gait.running and self._sent_at is not None:
            took = self._sent_at - self._tick_start
        fault = self._heartbeat_fault()
        if fault is not None:
            self._latch(fault)
            return
        state, state_t = self._newest_state()
        if state is not None and not all(
            np.isfinite(v).all() for v in (state.q, state.dq, state.quat, state.gyro)
        ):
            if self._state_name != 'waiting_heartbeat':
                self._latch('non-finite /lowstate')
            return
        # SAFETY: a policy step on a frozen state integrates garbage. A gap only pauses: the
        # node goes on with the next state
        age = time.monotonic() - state_t
        if age > STATE_STALE_S:
            if state is not None and self._state_name != 'waiting_heartbeat':
                self.get_logger().warn(
                    f'/lowstate is {age:.2f} s old; sending nothing',
                    throttle_duration_sec=1.0,
                )
                if age > STATE_LOST_S:
                    self._grasp.abort_all(f'/lowstate is {age:.2f} s old')
            return
        if self._last_pose_pub < 0.0 or now - self._last_pose_pub >= 1.0 / POSE_PUBLISH_HZ:
            stamp = self.get_clock().now().to_msg()
            self._grasp.poses.publish_poses(self._ctrl.grasp_poses(state.q), stamp)
            s_pos, s_quat = self._ctrl.stance_frame(state)
            self._grasp.poses.publish_stance(s_pos, s_quat, stamp)
            self._last_pose_pub = now

        if self._state_name == 'waiting_heartbeat':
            if self._beat_steady is None:
                return
            self._ramp_start_q = state.q.copy()
            self._ramp_ticks = 0
            max_delta = float(np.max(np.abs(self._ctrl.default - self._ramp_start_q)))
            # the cosine ramp's middle is pi / 2 times as fast as its mean
            self._ramp_dur = max(
                self._prepose_ramp_s, 0.5 * np.pi * max_delta / self._prepose_max_vel
            )
            self._state_name = 'prepose'
            self._publish_status()

        if self._skips_tick(start):
            return
        self._tick_start = start

        if self._state_name in ('prepose', 'not_settled', 'waiting_confirm'):
            # counted in ticks that send: a gap does not move the target on
            elapsed = self._ramp_ticks * self._ctrl.dt
            self._ramp_ticks += 1
            if elapsed < self._ramp_dur:
                alpha = 0.5 * (1.0 - np.cos(np.pi * elapsed / self._ramp_dur))
                q_cmd = (1.0 - alpha) * self._ramp_start_q + alpha * self._ctrl.default
            else:
                q_cmd = self._ctrl.default.copy()
                settled = self._prepose.update(state.q)
                if settled:
                    if self._wait_for_confirm:
                        self._state_name = 'waiting_confirm'
                        self._publish_status()
                    else:
                        self._engage(now)
                else:
                    self._state_name = 'not_settled'
                    self._publish_status()
            self._last_cmd_q = q_cmd.copy()
            self._publish_body_cmd(q_cmd, self._ctrl.kp, self._ctrl.kd)
            return

        # Engaged
        self._command(now)
        gait_now = now if self._sim_time else start
        self._guard_arms(state, now)
        searching = self._ctrl.searching
        cmd = self._ctrl.step(state, self._gait.advance(gait_now, took))
        for actor, obs in self._ctrl.last_obs.items():
            if not np.isfinite(obs).all():
                self._latch(f'non-finite {actor} observation')
                return
        self._publish_body_cmd(cmd.q, cmd.kp, cmd.kd)
        if self._state_name == 'faulted':
            return
        self._last_cmd_q = cmd.q.copy()
        # SAFETY: a fault of the arms ends their goal, never the legs' policy
        arm_fault = self._ctrl.take_arm_fault()
        if arm_fault is not None and not self._grasp.refuse_replacement(arm_fault):
            self._ctrl.hold_joints(state.q)
            self._grasp.fail_active(f'{arm_fault}; arms hold where they are')

        # Sim-only elastic band release once after delay
        if (
            self._disable_band
            and not self._band_called
            and self._engaged_at is not None
            and now - self._engaged_at >= BAND_RELEASE_DELAY_S
            and self._band_client.service_is_ready()
        ):
            self._band_called = True
            fut = self._band_client.call_async(Trigger.Request())
            fut.add_done_callback(self._on_band_reply)

        self._grasp.step(
            now,
            start_fn=self._ctrl.request_grasp_goal,
            errors_fn=lambda targets: self._grasp_errors(state.q, targets),
            hold_fn=lambda arms: self._ctrl.hold_joints(state.q, arms),
            may_start=self._guard.settled(now),
            searching=self._ctrl.searching,
        )
        self._check_tilt(state)
        self._tick_times.append((time.monotonic() - start, searching))

    def _check_tilt(self, state: WholeBodyState) -> None:
        """Compare the IMU's tilt with the soles' once, after standing still on both feet."""
        if self._tilt_check.done:
            return
        tau = np.array([m.tau_est for m in self._latest_msg.motor_state[:len(state.q)]])
        tilts = None
        if still_and_loaded(state.dq, state.gyro, tau, self._still):
            tilts = self._ctrl.standing_tilts(state)
        report = self._tilt_check.update(tilts is not None, *(tilts or (None, None)))
        if report is None:
            return
        imu, soles, diff = report['imu_tilt'], report['fk_tilt'], report['diff']
        line = (
            f'IMU tilt after {TILT_CHECK_HOLD_S:.0f} s standing: roll {imu[0]:+.2f}, pitch '
            f'{imu[1]:+.2f} deg; by the soles roll {soles[0]:+.2f}, pitch {soles[1]:+.2f} deg '
            f'(difference {diff[0]:+.2f}, {diff[1]:+.2f})'
        )
        if report['mismatch']:
            self.get_logger().warn(
                f'{line}: more than {TILT_CHECK_TOL_DEG:g} deg. Are both feet flat on level '
                "ground, and is config/imu_calibration.yaml's entry this robot's?"
            )
        else:
            self.get_logger().info(line)

    def _guard_arms(self, state: WholeBodyState, now: float) -> None:
        """Hold the arms and end their goals when one is about to touch the robot."""
        breach = self._guard.step(self._ctrl, state.q, state.dq, now)
        if breach is not None:
            self.get_logger().error(
                f'ARM GUARD: {breach}. Holding both arms; the legs go on.')
            self._grasp.abort_all(f'{ABORT_PREFIX}{breach}; the arms hold where they are')

    def _grasp_errors(
        self, q: np.ndarray, targets: dict[int, tuple[np.ndarray, np.ndarray]]
    ) -> list[tuple[float, float]]:
        """Return [(left_m, left_rad), (right_m, right_rad)] vs the active goal."""
        measured = self._ctrl.grasp_poses(q)
        out = []
        for arm in range(len(ARMS)):
            if arm not in targets:
                out.append((0.0, 0.0))
                continue
            goal = (self._ctrl.believed[arm] if self._grasp.replacing
                    else self._ctrl.goal_pose(arm))
            b_pos, b_quat = self._ctrl.wrist_to_grasp_pose(arm, goal[:3], goal[3:])
            out.append(pose_error(measured[arm][0], measured[arm][1], b_pos, b_quat))
        return out

    def _on_band_reply(self, future) -> None:
        """Restart episode cleanly once elastic band is released."""
        try:
            resp = future.result()
            released = bool(resp is not None and resp.success and resp.message != 'enabled')
        except Exception:
            released = False
        if released:
            self._band_released = True
            if self._state_name == 'engaged':
                self._grasp.abort_all('restarting episode on elastic band release')
                self._engage(self._now(), blend=False)

    def shutdown(self) -> None:
        """Shut down GraspTargetServer cleanly."""
        self._grasp.shutdown()
        self._ctrl.search.close()


def make_executor(node: Node, context=None) -> SingleThreadedExecutor:
    """
    Return the executor of the node's one thread.

    SAFETY: another thread would take Python's lock whenever the tick lets go of it, which made
    every tick about twice as long.
    """
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    return executor


def main(args=None) -> int:
    """Run whole_body_control_node until shutdown."""
    never_wait_for_terminal()
    rclpy.init(args=args)
    try:
        node = WholeBodyControlNode()
    except Exception as error:
        rclpy.logging.get_logger(NODE_NAME).error(f'not starting: {error}')
        rclpy.try_shutdown()
        return 1
    executor = make_executor(node)
    # SAFETY: a full garbage collection over everything loaded so far stops the control loop for
    # tens of ms. Frozen, those objects are left out of every later one
    gc.collect()
    gc.freeze()
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
