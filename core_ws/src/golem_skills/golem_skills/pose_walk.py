"""
Walk a policy that takes poses: keep the target and give the way left with each measured pose.

A way is given only while the measured pose is fresh and plausible, without a pause, and while
somebody watches over the walk. Whatever ends a walk ends it for good: start() begins another.
No ROS here.
"""

from collections import deque
import math

import numpy as np

__all__ = ['BasePose', 'POSE_PAUSE_SEC', 'PoseWalk']

# SAFETY: s a measured pose may be old. The policies were trained with 0.03 to 0.12 s
POSE_MAX_AGE = 0.2
# s a pose's stamp may lie ahead of this computer's clock: two computers are never in step exactly
CLOCK_SLACK = 0.05
# SAFETY: two poses farther apart than JUMP + WALK * the seconds between them are no walk: m as in
# odom_watch, which says what it comes from; m/s a fifth over the 0.5 m/s and rad/s over the
# 0.8 rad/s that are ordered at most; the turn's are unmeasured on the real H1-2
JUMP_M, WALK_MPS = 0.15, 0.6
JUMP_RAD, TURN_RADPS = 0.3, 1.5
# s of poses each new one is compared with
KEEP_SEC = 1.0
# SAFETY: s without the walk's own checks (PoseWalk.check) after which it ends
CHECK_TIMEOUT = 0.5
# s without a way before a new walk: golem_control takes ways again after 0.5 s (inputs/way.py)
POSE_PAUSE_SEC = 0.6


def _wrap(angle: float) -> float:
    """Return angle in [-pi, pi]."""
    return math.remainder(angle, 2.0 * math.pi)


class BasePose:
    """Hold the newest measured pose (x m, y m, yaw rad, unwrapped) and tell a jump."""

    def __init__(self):
        """Start without a pose."""
        self.pose: np.ndarray | None = None
        self._stamp = self._at = -math.inf
        self._track: deque[tuple[float, np.ndarray]] = deque()

    def receive(self, pose, stamp: float, now: float) -> str | None:
        """
        Take pose, measured at stamp and here at now (s, two clocks); return what is wrong or None.

        A pose that is not finite is not taken. After a jump the later poses are compared with the
        one that jumped.
        """
        pose = np.array(pose, dtype=np.float64)
        if not np.isfinite(pose).all():
            return 'the measured pose is not finite'
        if stamp <= self._stamp:
            if self._stamp - stamp <= KEEP_SEC:
                return None   # overtaken by a newer one
            self._track.clear()   # the clock was set back
        if self.pose is not None:
            pose[2] = self.pose[2] + _wrap(pose[2] - self.pose[2])
        while self._track and self._track[0][0] < stamp - KEEP_SEC:
            self._track.popleft()
        fault = None
        for then, before in self._track:
            moved, turned = math.dist(before[:2], pose[:2]), abs(pose[2] - before[2])
            if (moved > JUMP_M + WALK_MPS * (stamp - then)
                    or turned > JUMP_RAD + TURN_RADPS * (stamp - then)):
                fault = (f'the measured pose jumped {moved:.2f} m and {turned:.2f} rad in '
                         f'{stamp - then:.2f} s')
                self._track.clear()
                break
        self._track.append((stamp, pose))
        self.pose, self._stamp, self._at = pose, stamp, now
        return fault

    @property
    def stamp(self) -> float:
        """Return the stamp of the newest pose in s, -inf before the first."""
        return self._stamp

    def age(self, clock: float, now: float) -> float:
        """Return how old (s) the pose is by its stamp on clock, or by its arrival if older."""
        return max(clock - self._stamp, now - self._at)

    def fault(self, clock: float, now: float) -> str | None:
        """Return why the pose cannot be walked with, or None."""
        if self.pose is None:
            return 'no measured pose has come'
        age = self.age(clock, now)
        if age > POSE_MAX_AGE:
            return f'the measured pose is {age:.2f} s old'
        # SAFETY: a stamp from the future would hide a pose that came late
        if clock - self._stamp < -CLOCK_SLACK:
            return (f'the measured pose is stamped {self._stamp - clock:.2f} s ahead: the '
                    "computers' clocks differ")
        return None


class PoseWalk:
    """Hold the target of one walk, in the measured poses' frame. Not thread-safe."""

    def __init__(self):
        """Start without a pose or a target."""
        self.base = BasePose()
        self.target: np.ndarray | None = None
        # why the last walk ended, or None while it goes on
        self.why: str | None = 'no walk has begun'
        self._checked = -math.inf
        self._dead = -math.inf

    def start(self, target, clock: float, now: float) -> str | None:
        """
        Walk to target (x m, y m, yaw rad) from now on; return why not, or None.

        clock: s on the clock the poses are stamped with; now: s on the one that never jumps.
        """
        self.stop()
        target = np.array(target, dtype=np.float64)
        fault = self.base.fault(clock, now)
        if fault is None and self.base.stamp <= self._dead:
            fault = 'no measured pose has come since the one that jumped'
        if fault is None and not np.isfinite(target).all():
            fault = 'the target is not finite'
        if fault is None:
            # the shorter way round, kept from here on
            target[2] = self.base.pose[2] + _wrap(target[2] - self.base.pose[2])
            self.target, self.why, self._checked = target, None, now
        return fault

    def stop(self, why: str = 'it was stopped') -> None:
        """End the walk, if one goes on, for good."""
        if self.target is not None:
            self.target, self.why = None, why

    def receive(self, pose, stamp: float, clock: float, now: float) -> np.ndarray | None:
        """
        Take a measured pose (x m, y m, yaw rad); return the way left from it to send, or None.

        The way: x ahead, y to the left (m) and the turn to the left (rad), at most half a turn.
        """
        newest = self.base.stamp
        # SAFETY: before the new pose hides it. With the last one too old the controller stood, and
        # a walk it ended is not taken up again
        self._ended(clock, now)
        fault = self.base.receive(pose, stamp, now)
        if fault is not None:
            # SAFETY: a target worked out from the poses before a jump lies somewhere else now
            self._dead = stamp + CLOCK_SLACK
            self.stop(fault)
        if self._ended(clock, now) is not None or self.base.stamp == newest:
            return None
        yaw = self.base.pose[2]
        (dx, dy, turn), c, s = self.target - self.base.pose, math.cos(yaw), math.sin(yaw)
        return np.array([c * dx + s * dy, c * dy - s * dx, min(max(turn, -math.pi), math.pi)])

    def check(self, clock: float, now: float) -> str | None:
        """Return why the walk ended, or None; whoever watches over it calls this all the time."""
        why = self._ended(clock, now)
        self._checked = now
        return why

    def _ended(self, clock: float, now: float) -> str | None:
        """End the walk if the pose or the watch over it no longer counts; return why, or None."""
        if self.target is not None:
            fault = self.base.fault(clock, now)
            if fault is None and now - self._checked > CHECK_TIMEOUT:
                fault = f'nothing watched over it for {now - self._checked:.2f} s'
            if fault is not None:
                self.stop(fault)
        return self.why
