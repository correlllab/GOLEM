"""
Provide ROS 2 I/O primitives for upper-body and state-publishing nodes.

- StateSubscriber: keeps newest /lowstate as a RobotModel StateSource with tick lag & age.
- CommandPublisher: dedicated thread publishing upper-body LowCmd at pub_hz to /safety/*.
- SafetyOutputSubscriber: reads golem_safety's /lowcmd output for FollowGate verification.
"""

import math
import threading
from types import SimpleNamespace

import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_hg.msg import LowCmd, LowState

from golem_control.lifecycle.ik_config import SAFETY_INPUT_PREFIX, SAFETY_OUTPUT_TOPIC
from golem_control.lifecycle.timing import RobotClock, TickLag
from golem_control.model.profile import RobotProfile

__all__ = [
    'COMMAND_QOS',
    'CommandPublisher',
    'NEWEST_ONLY_QOS',
    'SafetyOutputSubscriber',
    'StaleStateError',
    'StateSubscriber',
    'TickLagTracker',
]

NEWEST_ONLY_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT
)
COMMAND_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE
)
FLOAT32_MAX = 3.402823466e+38
MAX_CATCH_UP_S = 0.02

# Alias TickLag so callers inspecting ROS state lag share the single implementation
TickLagTracker = TickLag


class StaleStateError(RuntimeError):
    """Signal that the measured state is missing or too stale to control on."""


def _own_group(callback_group):
    """Return callback_group or a fresh MutuallyExclusiveCallbackGroup."""
    if callback_group is None:
        return MutuallyExclusiveCallbackGroup()
    if not isinstance(callback_group, MutuallyExclusiveCallbackGroup):
        raise ValueError(
            'a subscriber needs a mutually exclusive callback group, not '
            f'{type(callback_group).__name__}'
        )
    return callback_group


class _ClosableSubscription:
    """Subscribe newest-only and destroy safely inside its own callback after close()."""

    def __init__(self, node, msg_type, topic: str, callback, callback_group):
        """Register subscription on node."""
        self._node = node
        self._callback = callback
        self._closed = False
        self._subscription = node.create_subscription(
            msg_type,
            topic,
            self._receive,
            NEWEST_ONLY_QOS,
            callback_group=_own_group(callback_group),
        )

    def _receive(self, msg) -> None:
        """Forward msg while open; destroy subscription once closed."""
        if not self._closed:
            self._callback(msg)
            return
        subscription, self._subscription = self._subscription, None
        if subscription is not None:
            self._node.destroy_subscription(subscription)

    def close(self) -> None:
        """Stop accepting samples; next callback destroys the subscription."""
        self._closed = True


class StateSubscriber:
    """Keep newest /lowstate for one robot as a RobotModel StateSource."""

    def __init__(
        self,
        node,
        profile: RobotProfile,
        topic: str = '/lowstate',
        callback_group=None,
        clock: RobotClock = None,
    ):
        """Subscribe to topic on node for profile.body_joints."""
        self._clock = RobotClock(node) if clock is None else clock
        self._count = len(profile.body_joints)
        self._lock = threading.Lock()
        self._latest = None
        self._sequence = 0
        self._lag = TickLag()
        self._lag_ms: float | None = None
        self._converted_sequence = 0
        self._arrays = self._at_rest()
        self._subscription = _ClosableSubscription(
            node, LowState, topic, self._receive, callback_group
        )

    def _receive(self, msg: LowState) -> None:
        """Store newest message with receive time and tick lag."""
        now = self._clock.now()
        with self._lock:
            self._lag_ms = self._lag.update(msg.tick, now)
            self._latest = (msg, now)
            self._sequence += 1

    def latest(self):
        """Return (newest LowState, receive time s) or None."""
        with self._lock:
            return self._latest

    def _at_rest(self) -> dict:
        """Return zeroed arrays before first sample."""
        zeros = np.zeros(self._count, dtype=np.float32)
        return {'q': zeros, 'dq': zeros, 'quaternion': np.zeros(4, dtype=np.float32)}

    def _convert(self, msg: LowState) -> dict:
        """Extract q, dq and IMU quaternion from LowState."""
        motors = msg.motor_state
        count = self._count
        return {
            'q': np.fromiter((motors[i].q for i in range(count)), np.float32, count),
            'dq': np.fromiter((motors[i].dq for i in range(count)), np.float32, count),
            'quaternion': np.array(msg.imu_state.quaternion, dtype=np.float32),
        }

    @property
    def state(self) -> dict:
        """Return copied arrays for the newest state sample."""
        with self._lock:
            if self._latest is not None and self._converted_sequence != self._sequence:
                self._arrays = self._convert(self._latest[0])
                self._converted_sequence = self._sequence
            arrays = self._arrays
        return {
            'q': arrays['q'].copy(),
            'dq': arrays['dq'].copy(),
            'imu_state': SimpleNamespace(quaternion=arrays['quaternion'].copy()),
        }

    @property
    def lag_ms(self) -> float | None:
        """Return latest tick arrival lag in ms, or None before first sample."""
        with self._lock:
            return self._lag_ms

    def age_s(self) -> float | None:
        """Return seconds of robot time since newest sample, or None."""
        with self._lock:
            latest = self._latest
        return None if latest is None else self._clock.now() - latest[1]

    @property
    def staleness_ms(self) -> float:
        """Return max(tick lag, sample age) in ms; inf before first sample."""
        with self._lock:
            latest, lag_ms = self._latest, self._lag_ms
        if latest is None:
            return float('inf')
        return max(lag_ms, (self._clock.now() - latest[1]) * 1000.0)

    def shutdown(self) -> None:
        """Stop receiving new /lowstate messages."""
        self._subscription.close()


class CommandPublisher:
    """Publish newest upper-body command to /safety/* at pub_hz from a dedicated thread."""

    def __init__(
        self,
        node,
        topic: str,
        pub_hz: float,
        profile: RobotProfile,
        clock: RobotClock = None,
    ):
        """Create publisher on /safety/* topic and start publishing thread."""
        if not str(topic).startswith(SAFETY_INPUT_PREFIX):
            raise ValueError(
                f"refusing to publish commands on '{topic}': the controller "
                f'writes only golem_safety inputs ({SAFETY_INPUT_PREFIX}...)'
            )
        pub_hz = float(pub_hz)
        if not math.isfinite(pub_hz) or pub_hz <= 0.0:
            raise ValueError(f'pub_hz must be a positive rate, not {pub_hz}')
        self._node = node
        self._clock = RobotClock(node) if clock is None else clock
        self._topic = topic
        self._period = 1.0 / pub_hz
        self._slots = tuple(profile.upper_slots)
        self._msg = LowCmd()
        self._msg.mode_pr = int(profile.mode_pr)
        self._msg.mode_machine = int(profile.mode_machine)
        self._publisher = node.create_publisher(LowCmd, topic, COMMAND_QOS)

        self._lock = threading.Lock()
        self._staged = None
        self._version = 0
        self._written_version = 0
        self._published_version = 0
        self._error = None
        self._stopped = False
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name='command_publisher', daemon=True
        )
        self._thread.start()

    def set(self, q, dq, tau, kp, kd, enabled=True) -> None:
        """Stage a new upper-slot command for continuous publication."""
        count = len(self._slots)
        modes = np.asarray(enabled)
        if modes.dtype != np.bool_ or modes.shape not in ((), (count,)):
            raise ValueError(
                f'enabled must be a bool or {count} bools (the upper slots), not {enabled!r}'
            )
        modes = np.broadcast_to(modes, (count,)).astype(np.int64).tolist()
        fields = []
        for label, values in (('q', q), ('dq', dq), ('tau', tau), ('kp', kp), ('kd', kd)):
            values = np.asarray(values, dtype=np.float64)
            if values.shape != (count,):
                raise ValueError(
                    f'{label} must hold {count} values (the upper slots), '
                    f'not shape {values.shape}'
                )
            if not np.all(np.abs(values) <= FLOAT32_MAX):
                raise ValueError(f'{label} must be finite float32 values, not {values}')
            fields.append(values.tolist())
        with self._lock:
            if self._error is not None:
                raise RuntimeError(
                    f'the command publisher on {self._topic} failed: {self._error!r}'
                )
            if self._stopped:
                raise RuntimeError(f'the command publisher on {self._topic} is stopped')
            self._staged = (modes, *fields)
            self._version += 1

    def _write(self, staged) -> None:
        """Populate upper slots of reused LowCmd message."""
        mode, q, dq, tau, kp, kd = staged
        motors = self._msg.motor_cmd
        for k, slot in enumerate(self._slots):
            motor = motors[slot]
            motor.mode = mode[k]
            motor.q = q[k]
            motor.dq = dq[k]
            motor.tau = tau[k]
            motor.kp = kp[k]
            motor.kd = kd[k]

    def _publish_newest(self) -> None:
        """Publish newest staged command."""
        with self._lock:
            staged, version = self._staged, self._version
        if staged is None:
            return
        if version != self._written_version:
            self._write(staged)
            self._written_version = version
        self._publisher.publish(self._msg)
        self._published_version = version

    def _run(self) -> None:
        """Publish on fixed robot-time deadlines until stopped."""
        period = self._period
        clock = self._clock
        next_at = clock.now()
        try:
            while not self._stop.is_set():
                self._publish_newest()
                next_at += period
                now = clock.now()
                if now - next_at > MAX_CATCH_UP_S:
                    next_at = now
                clock.sleep(max(0.0, next_at - now), self._stop)
        except Exception as error:
            with self._lock:
                self._error = error
            self._node.get_logger().error(
                f'the command publisher on {self._topic} stopped: {error!r}'
            )

    def stop(self) -> None:
        """Flush newest staged command once, then stop publisher thread and destroy handle."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop.set()
        self._thread.join()
        try:
            if self._error is None and self._published_version != self._version:
                self._publish_newest()
        finally:
            self._node.destroy_publisher(self._publisher)


class SafetyOutputSubscriber:
    """Read golem_safety's relayed /lowcmd output for FollowGate verification."""

    def __init__(self, node, callback_group=None, clock: RobotClock = None):
        """Subscribe to /lowcmd on node."""
        self._clock = RobotClock(node) if clock is None else clock
        self._lock = threading.Lock()
        self._latest = None
        self._subscription = _ClosableSubscription(
            node, LowCmd, SAFETY_OUTPUT_TOPIC, self._receive, callback_group
        )

    def _receive(self, msg: LowCmd) -> None:
        """Store newest relayed LowCmd with receive time."""
        now = self._clock.now()
        with self._lock:
            self._latest = (msg, now)

    def latest(self):
        """Return (newest LowCmd, receive time s) or None."""
        with self._lock:
            return self._latest

    def shutdown(self) -> None:
        """Stop receiving /lowcmd messages."""
        self._subscription.close()
