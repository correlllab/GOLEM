"""
Keep the way left that a sender orders a policy to walk, and decide when it counts.

The sender renews the way with each measured pose. The way is walked for WAY_MAX_AGE after the
pose it was worked out from; then the order is to stay. No ROS here.
"""

import math

import numpy as np

__all__ = ['WayInput']

# SAFETY: s the measured pose behind a way may be old; then the robot stands
WAY_MAX_AGE = 0.2
# s: the oldest pose the policies were trained with
TRAINED_AGE = 0.12
# s a way's stamp may lie ahead of this computer's clock: two computers are never in step exactly
CLOCK_SLACK = 0.05
# s without a way after which a closed input opens again: the sender has made a new start
PAUSE = 0.5


class WayInput:
    """Hold the newest way left: x ahead, y left (m) and the turn to the left (rad)."""

    def __init__(self, reach: float):
        """Start without a way. reach: m, the longest way that is taken."""
        self.reach = float(reach)
        self._way: np.ndarray | None = None
        self._stamp = -math.inf    # s on the senders' clock, the pose's behind the newest way
        self._at = -math.inf       # s, its arrival
        self._heard = -math.inf    # s, the last way's arrival, taken or not
        self._closed = False
        self._dead = -math.inf     # s on the senders' clock: ways of poses until then are over

    def close(self, clock: float) -> None:
        """
        Forget the way and take none until its sender has paused, nor one from before clock.

        SAFETY: a sender that streams on does not walk the robot again by itself.
        """
        self._way = None
        self._closed = True
        self._dead = max(self._dead, clock)

    def receive(self, way, stamp: float, clock: float, now: float,
                refusal: str | None = None) -> str | None:
        """
        Take way, of the pose measured at stamp (s on clock); return why it is refused, or None.

        now: s on the clock that update() gets. refusal: the caller's own reason. A refused way
        closes the input; one that only came late is left out, told too unless a newer overtook it.
        """
        if self._closed and now - self._heard > PAUSE:
            self._closed = False
        self._heard = now
        way = np.array(way, dtype=np.float64)
        ahead = stamp - clock
        if refusal is None:
            if not (np.isfinite(way).all() and math.isfinite(stamp)):
                refusal = 'it is not finite'
            elif math.hypot(way[0], way[1]) > self.reach:
                refusal = (f'it is {math.hypot(way[0], way[1]):.2f} m long, '
                           f'over {self.reach:.2f} m')
            elif ahead > CLOCK_SLACK:
                refusal = f"it is stamped {ahead:.2f} s ahead: the computers' clocks differ"
        if refusal is not None:
            self.close(clock)
            return refusal
        if self._closed:
            return 'its sender has not paused since it was stopped'
        if -ahead > WAY_MAX_AGE:
            return f'its measured pose is {-ahead:.2f} s old'
        if stamp <= self._dead:
            return 'its measured pose is from before the last stop'
        if stamp <= self._stamp:
            return None
        self._way, self._stamp, self._at = way, stamp, now
        return None

    @property
    def held(self) -> bool:
        """Return whether a way is kept, whatever its age."""
        return self._way is not None

    def age(self, clock: float, now: float) -> float:
        """Return how old (s) the pose behind the way is by its stamp, or the way if older."""
        return max(clock - self._stamp, now - self._at)

    def update(self, clock: float, now: float) -> np.ndarray | None:
        """Return the way to walk at now, or None: stay."""
        if self._way is not None and self.age(clock, now) > WAY_MAX_AGE:
            self._way = None
        return self._way
