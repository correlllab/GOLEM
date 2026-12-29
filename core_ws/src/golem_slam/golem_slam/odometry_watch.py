"""
Notice an odometry that has left the robot while its stamps stay fresh.

FAST-LIO can jump, or run away, and go on publishing on time, so the age of its poses does not
show it. Three things do: the base moved farther than the robot can walk, the pelvis changed its
height as no walk does, or, during a drive, the base moved where nobody sent it. A robot that
walks less far than ordered is no fault. A drift slower than these limits is not noticed.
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
# m, and m/s times the seconds between them, that two poses of a drive may lie off the way ordered
# between them. A walk is not as exact as its order: in the RoboCasa sim good drives went up to
# 0.25 m off in 1 s and 0.48 m in 3 s, most of it on orders to the side. Unmeasured on the real
# robots
STRAY_M = 0.25
STRAY_MPS = 0.1
# s of a drive's poses each new one is compared with
ORDER_SEC = 3.0
# the robot may walk this much farther than ordered
OVERSHOOT = 1.3


def stray(moved, ordered):
    """
    Return how far (m) `moved` lies from the nearest point of the way ordered, (x, y) in m.

    The way is the straight line from the start to OVERSHOOT times `ordered`.
    """
    end = (OVERSHOOT * ordered[0], OVERSHOOT * ordered[1])
    length = end[0] ** 2 + end[1] ** 2
    along = (moved[0] * end[0] + moved[1] * end[1]) / length if length else 0.0
    along = min(1.0, max(0.0, along))
    return math.hypot(moved[0] - along * end[0], moved[1] - along * end[1])


class OdometryWatch:
    """Compare each pose of the robot in odom with those before it and with the drive's orders."""

    def __init__(self):
        """Start without a pose."""
        # (stamp s, x, y, pelvis height or None), oldest first
        self._track = deque()
        # (stamp s, x, y, ordered x, ordered y) since the drive began, oldest first
        self._drive = deque()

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
        """Return how the base left the way it was ordered, or ''."""
        if order is None:
            self._drive.clear()
            return ''
        ox, oy = 0.0, 0.0
        if self._drive:
            t, _, _, ox, oy = self._drive[-1]
            c, s, dt = math.cos(yaw), math.sin(yaw), stamp - t
            ox, oy = (ox + (c * order[0] - s * order[1]) * dt,
                      oy + (s * order[0] + c * order[1]) * dt)
        for t, px, py, pox, poy in self._drive:
            off = stray((x - px, y - py), (ox - pox, oy - poy))
            if off > STRAY_M + STRAY_MPS * (stamp - t):
                return (f'the odometry went {off:.2f} m off the way the robot was sent '
                        f'in {stamp - t:.2f} s')
        self._drive.append((stamp, x, y, ox, oy))
        while len(self._drive) > 1 and self._drive[1][0] <= stamp - ORDER_SEC:
            self._drive.popleft()
        return ''
