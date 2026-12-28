"""
Read /lowstate millisecond ticks (TickGrid, TickLag) and manage robot-time clocks (RobotClock).

Pure-Python tick helpers import no ROS packages; RobotClock and robot_timer import rclpy
lazily when constructed with a ROS node under use_sim_time.
"""

import threading
import time

__all__ = [
    'LAG_DRIFT_MS_PER_S',
    'RobotClock',
    'TICK_MODULO',
    'TICK_MS',
    'TICK_SECONDS',
    'TickGrid',
    'TickLag',
    'WAIT_SLICE_S',
    'robot_timer',
    'tick_delta',
    'uses_sim_time',
]

TICK_SECONDS = 0.001  # s per tick
TICK_MODULO = 2 ** 32
TICK_MS = TICK_SECONDS * 1000.0
LAG_DRIFT_MS_PER_S = 0.5
WAIT_SLICE_S = 0.01  # max steady-time sleep slice while checking stop event


def tick_delta(prev: int, now: int) -> int:
    """Return now - prev in ticks across uint32 wrap; negative if tick went back."""
    delta = (int(now) - int(prev)) % TICK_MODULO
    return delta - TICK_MODULO if delta >= TICK_MODULO // 2 else delta


class TickGrid:
    """Decide on which /lowstate ticks a periodic step is due."""

    def __init__(self, period_s: float = 0.02) -> None:
        """Step every period_s (whole number of 1 ms ticks); ValueError otherwise."""
        ticks = period_s / TICK_SECONDS
        if not (ticks >= 1.0 and abs(ticks - round(ticks)) < 1e-6):
            raise ValueError(
                f'the grid period {period_s} s must be a whole number of '
                f'{TICK_SECONDS} s ticks'
            )
        self.period_ticks = int(round(ticks))
        self._due_tick: int | None = None

    def due(self, tick: int) -> bool:
        """Return True if a step is due on tick, advancing the next grid tick."""
        period = self.period_ticks
        if self._due_tick is None:
            self._due_tick, late = int(tick), 0
        else:
            late = tick_delta(self._due_tick, tick)
            if late < 0:
                return False
        periods = (2 * late + 3 * period - 1) // (2 * period)
        self._due_tick = (self._due_tick + periods * period) % TICK_MODULO
        return True


class TickLag:
    """Measure arrival lag (ms) of samples stamped with the robot's uint32 ms tick."""

    def __init__(self) -> None:
        """Start with no baseline: first sample's lag is 0."""
        self._last_tick: int | None = None
        self._wraps = 0
        self._base_ms: float | None = None
        self._base_time = 0.0

    def update(self, tick: int, now: float) -> float:
        """Return lag (ms) of a sample with tick arriving at now (s)."""
        tick = int(tick)
        if self._last_tick is not None and tick < self._last_tick - TICK_MODULO // 2:
            self._wraps += 1
        self._last_tick = tick
        offset_ms = now * 1000.0 - (tick + self._wraps * TICK_MODULO) * TICK_MS
        if self._base_ms is None:
            self._base_ms = offset_ms
        else:
            drift_ms = LAG_DRIFT_MS_PER_S * (now - self._base_time)
            self._base_ms = min(offset_ms, self._base_ms + drift_ms)
        self._base_time = now
        return offset_ms - self._base_ms


def uses_sim_time(node) -> bool:
    """Return node's use_sim_time parameter."""
    return bool(node.get_parameter('use_sim_time').value)


def robot_timer(node, period: float, callback):
    """Return a timer on node's /clock under use_sim_time, else STEADY_TIME."""
    from rclpy.clock import Clock, ClockType

    clock = node.get_clock() if uses_sim_time(node) else Clock(clock_type=ClockType.STEADY_TIME)
    return node.create_timer(period, callback, clock=clock)


class RobotClock:
    """Monotonic robot-time clock: /clock under use_sim_time, else time.monotonic()."""

    def __init__(self, node=None):
        """Bind to node's ROS clock if use_sim_time is true, else steady monotonic clock."""
        self._ros_clock = None
        if node is not None and uses_sim_time(node):
            self._ros_clock = node.get_clock()
        self._lock = threading.Lock()
        self._last_ros_ns = None
        self._time_ns = 0
        self._closed = False
        self._wake = threading.Condition()
        self._jump_handle = None
        if self._ros_clock is not None:
            from rclpy.clock import JumpThreshold
            from rclpy.duration import Duration

            threshold = JumpThreshold(
                min_forward=Duration(nanoseconds=1),
                min_backward=Duration(nanoseconds=-1),
                on_clock_change=True,
            )
            self._jump_handle = self._ros_clock.create_jump_callback(
                threshold, post_callback=self._on_jump
            )

    def now(self) -> float:
        """Return robot time in seconds."""
        if self._ros_clock is None:
            return time.monotonic()
        with self._lock:
            ros_ns = self._ros_clock.now().nanoseconds
            if self._last_ros_ns is None:
                self._time_ns = ros_ns
            elif ros_ns > self._last_ros_ns:
                self._time_ns += ros_ns - self._last_ros_ns
            self._last_ros_ns = ros_ns
            return self._time_ns * 1e-9

    def sleep(self, seconds: float, stop: threading.Event = None) -> None:
        """Wait seconds of robot time; wakes on stop event or close() under use_sim_time."""
        if self._ros_clock is None:
            time.sleep(seconds)
            return
        deadline = self.now() + seconds
        with self._wake:
            while True:
                if self._closed:
                    raise RuntimeError('the robot clock is closed')
                if (stop is not None and stop.is_set()) or self.now() >= deadline:
                    return
                self._wake.wait(WAIT_SLICE_S)

    def wait_for_clock(self, timeout: float) -> None:
        """Wait for the first /clock up to timeout s of steady time; no-op without sim time."""
        if self._ros_clock is None:
            return
        deadline = time.monotonic() + timeout
        with self._wake:
            while self._ros_clock.now().nanoseconds == 0:
                if self._closed:
                    raise RuntimeError('the robot clock is closed')
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(
                        f'No /clock within {timeout:.1f} s of steady time (use_sim_time is '
                        'true): is the sim up and publishing /clock on this domain?'
                    )
                self._wake.wait(min(remaining, WAIT_SLICE_S))

    def close(self) -> None:
        """End every wait under use_sim_time."""
        if self._ros_clock is None:
            return
        with self._wake:
            self._closed = True
            self._wake.notify_all()

    def _on_jump(self, _jump) -> None:
        """Wake waiting threads when /clock advances."""
        with self._wake:
            self._wake.notify_all()
