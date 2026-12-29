"""
Notice an odometry that has left the robot while its stamps stay fresh.

FAST-LIO can jump, or run away, and go on publishing on time, so the age of its poses does not
show it. Three things do: the base moved farther than the robot can walk, the pelvis changed its
height as no walk does, or, during a drive, the base moved where no order can have led it. The
robot follows an order late, and ahead and to the side to a different degree; walking less far than
ordered is no fault. So a drift slower than these limits is not noticed, nor one that looks like
such a walk: along the order, or against it so that the robot seems to stand.
"""

from collections import deque
import math

# SAFETY: farther than JUMP_M + WALK_MPS * the seconds between two poses is no walk. WALK_MPS lies
# over every velocity the robot is sent; golem_skills.odom_watch has the same limits and what
# they come from
JUMP_M = 0.15
WALK_MPS = 0.5
# m the pelvis changes its height within KEEP_SEC. 24 good walks of the real H1-2 stayed at or
# under 0.145 m
RISE_M = 0.2
# s of poses each new one is compared with
KEEP_SEC = 1.0
# m, and m/s times the seconds between them, that two poses of a drive may lie off every way the
# robot can have walked on its orders. Good drives in the RoboCasa sim used up to 0.85 of it.
# Unmeasured on the real robots
STRAY_M = 0.15
STRAY_MPS = 0.1
# s of a drive's poses each new one is compared with
ORDER_SEC = 3.0
# how much of an order ahead or back, and of one to the side, the robot may do: 0 to this many
# times. The two are apart because the policies follow them apart: on a diagonal order the
# whole-body stack did 0.97 of the way ahead and 0.35 of the one to the side in the sim. The split
# stack walks up to 1.7 times as far ahead as ordered; STRAY_M covers the rest
AHEAD = 1.3
SIDE = 1.0
# s an order may take to act, on starts, stops and turns back: in the sim the split stack follows
# 0.3 s late, the whole-body one 0.6 s. Once, as an order to the side changed during a turn, the
# split stack followed a second late; STRAY_M covers the rest of that
DELAYS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def off_line(x, y, ex, ey):
    """Return how far (m) the point (x, y) lies from the straight line from 0 to (ex, ey)."""
    length = ex * ex + ey * ey
    along = min(1.0, max(0.0, (x * ex + y * ey) / length)) if length else 0.0
    return math.hypot(x - along * ex, y - along * ey)


def stray(moved, ahead, side):
    """
    Return how far (m) `moved` lies from every sum of a part of `ahead` and a part of `side`.

    All are (x, y) in m in odom; the parts are 0 to AHEAD and 0 to SIDE times the way ordered.
    """
    x, y = moved
    ax, ay, sx, sy = AHEAD * ahead[0], AHEAD * ahead[1], SIDE * side[0], SIDE * side[1]
    area = ax * sy - ay * sx
    if abs(area) > 1e-9 and (0.0 <= (x * sy - y * sx) / area <= 1.0
                             and 0.0 <= (ax * y - ay * x) / area <= 1.0):
        return 0.0
    return min(off_line(x, y, ax, ay), off_line(x, y, sx, sy),
               off_line(x - sx, y - sy, ax, ay), off_line(x - ax, y - ay, sx, sy))


class OdometryWatch:
    """Compare each pose of the robot in odom with those before it and with the drive's orders."""

    def __init__(self):
        """Start without a pose."""
        # (stamp s, x, y, pelvis height or None), oldest first
        self._track = deque()
        # (stamp s, x, y, ways) since the drive began, oldest first. ways: per delay the way
        # ordered since then, (ahead x, ahead y, side x, side y) in m
        self._drive = deque()
        # (stamp s, order) of the same drive, back to the longest delay
        self._orders = deque()

    def update(self, stamp, base, height=None, order=None):
        """
        Take one pose; return why the odometry has left the robot, or ''.

        stamp: s; base: base_footprint's (x m, y m, yaw rad) in odom; height: the pelvis's (m);
        order: the velocity the robot was sent, (ahead, left) in m/s, or None outside a drive.
        After a fault the watch starts anew from the next pose.
        """
        x, y, yaw = base
        if self._track and stamp <= self._track[-1][0]:
            if stamp == self._track[-1][0]:
                return ''
            self.reset()  # the clock was set back
        why = self._leap(stamp, x, y, height) or self._stray(stamp, x, y, yaw, order)
        if why:
            self.reset()
            return why
        self._track.append((stamp, x, y, height))
        while len(self._track) > 1 and self._track[1][0] <= stamp - KEEP_SEC:
            self._track.popleft()
        return ''

    def reset(self):
        """Forget the poses."""
        self._track.clear()
        self._drive.clear()
        self._orders.clear()

    def _leap(self, stamp, x, y, height):
        """Return what the robot cannot have done since one of the last poses, or ''."""
        for t, px, py, pz in reversed(self._track):
            moved = math.dist((px, py), (x, y))
            if not moved <= JUMP_M + WALK_MPS * (stamp - t):
                return f'the odometry moved {moved:.2f} m in {stamp - t:.2f} s'
            if None not in (pz, height) and stamp - t <= KEEP_SEC and abs(height - pz) > RISE_M:
                return (f"the odometry changed the pelvis's height by {abs(height - pz):.2f} m "
                        f'in {stamp - t:.2f} s')
        return ''

    def _stray(self, stamp, x, y, yaw, order):
        """Return how the base left every way its orders can have led it, or ''."""
        if order is None:
            self._drive.clear()
            self._orders.clear()
            return ''
        ways = [(0.0, 0.0, 0.0, 0.0)] * len(DELAYS)
        self._orders.append((stamp, order))
        if self._drive:
            t, _, _, ways = self._drive[-1]
            c, s, dt = math.cos(yaw), math.sin(yaw), stamp - t
            ordered = [self._order_at(stamp - delay) for delay in DELAYS]
            ways = [(ax + c * v * dt, ay + s * v * dt, sx - s * u * dt, sy + c * u * dt)
                    for (ax, ay, sx, sy), (v, u) in zip(ways, ordered)]
        for t, px, py, before in self._drive:
            # an order late by any one of the delays explains the move
            off = min(stray((x - px, y - py), (w[0] - b[0], w[1] - b[1]),
                            (w[2] - b[2], w[3] - b[3])) for w, b in zip(ways, before))
            if not off <= STRAY_M + STRAY_MPS * (stamp - t):
                return (f'the odometry went {off:.2f} m off the way the robot was sent '
                        f'in {stamp - t:.2f} s')
        self._drive.append((stamp, x, y, ways))
        while len(self._drive) > 1 and self._drive[1][0] <= stamp - ORDER_SEC:
            self._drive.popleft()
        while len(self._orders) > 1 and self._orders[1][0] <= stamp - DELAYS[-1]:
            self._orders.popleft()
        return ''

    def _order_at(self, stamp):
        """Return the order in force at `stamp` (s), (ahead, left) m/s; before the drive none."""
        for t, order in reversed(self._orders):
            if t <= stamp + 1e-6:
                return order
        return 0.0, 0.0
