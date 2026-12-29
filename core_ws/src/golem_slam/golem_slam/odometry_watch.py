"""
Notice an odometry that has left the robot while its stamps stay fresh.

FAST-LIO can jump, or run away, and go on publishing on time, so the age of its poses does not
show it. Two things do: the base moved farther than the robot can walk, or the pelvis changed its
height as no walk does. A drift slower than that is not noticed.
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


class OdometryWatch:
    """Compare each pose of the robot in odom with those before it."""

    def __init__(self):
        """Start without a pose."""
        # (stamp s, x, y, pelvis height or None), oldest first
        self._track = deque()

    def update(self, stamp, base, height=None):
        """
        Take one pose; return why the odometry has left the robot, or ''.

        stamp: s; base: base_footprint's (x m, y m, yaw rad) in odom; height: the pelvis's (m).
        After a fault the watch starts anew from the next pose.
        """
        x, y, _ = base
        if self._track and stamp <= self._track[-1][0]:
            if stamp == self._track[-1][0]:
                return ''
            self.reset()  # the clock was set back
        why = self._leap(stamp, x, y, height)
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
