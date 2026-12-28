"""
Notice an odometry that has left the robot: a pose that moved farther than the robot can walk.

After a stall FAST-LIO's poses come in a burst, and one of them can be metres away. The next ones
are fresh and may stand still there, so neither their age nor their speed shows it later: the
fault is kept. A slow drift is not noticed.
"""

from collections import deque
import math
import threading

# SAFETY: two poses farther apart than JUMP_M + WALK_MPS * the seconds between them are not one
# walk. WALK_MPS lies over every command the robot is sent (0.30 m/s ahead and 0.30 m/s to the
# side together are 0.42 m/s). In 82 good stacking runs in the RoboCasa sim poses
# 0.1 s apart lay up to 0.05 m apart, 0.10 m after a stall; jumps that lasted began with 0.31 m
# or more. One of 0.19 m that was right again within 1 s is let through: a lower JUMP_M comes
# near the 1.46 m/s that good walks of the real H1-2 reach between two poses
JUMP_M = 0.15
WALK_MPS = 0.5
# s of poses each new one is compared with, before a gap the last one too
KEEP_SEC = 1.0
# s between FAST-LIO's poses, one per lidar scan
POSE_SEC = 0.1


class OdomWatch:
    """
    Hold the last poses of the base in odom, and the last good one once they have jumped.

    Known to be good again is only a pose back within JUMP_M of the last good one: the map and
    every remembered place were made with the old poses. Else the fault lasts until the node or
    the clock starts again.

    SAFETY: a watch that has just started takes the first pose for good, wherever it is: a
    restart of this node alone, without the mapping's, hides the fault. Safe to call from
    several threads.
    """

    def __init__(self):
        """Start without a pose."""
        self._lock = threading.Lock()
        # (stamp s, x, y), oldest first
        self._track = deque()
        # (x, y) of the last pose before the jump, and why no pose is used; None while good
        self._good, self._fault = None, None
        # what the jump was
        self._jump = ''

    def update(self, stamp, x, y):
        """Take the pose (x, y) [m] stamped `stamp` [s]; return fault()."""
        with self._lock:
            if self._track and stamp < self._track[-1][0]:
                if self._track[-1][0] - stamp <= KEEP_SEC:
                    return self._fault  # an older pose read by another thread
                # the clock was set back: another run
                self._track.clear()
                self._good, self._fault = None, None
            if self._fault is not None:
                self._track.clear()  # poses since the jump say nothing about a good one
                self._fault = self._why(x, y)
                if math.dist(self._good, (x, y)) <= JUMP_M:
                    self._good, self._fault = None, None
            else:
                for t, px, py in self._track:
                    moved = math.dist((px, py), (x, y))
                    if not moved <= JUMP_M + WALK_MPS * (stamp - t):
                        self._good = self._track[-1][1:]
                        self._jump = f'the odometry jumped {moved:.2f} m in {stamp - t:.2f} s'
                        self._fault = self._why(x, y)
                        self._track.clear()
                        break
            self._track.append((stamp, x, y))
            while len(self._track) > 1 and self._track[1][0] <= stamp - KEEP_SEC:
                self._track.popleft()
            return self._fault

    def _why(self, x, y):
        """Return the fault with the pose at (x, y): what happened and what to do."""
        return (f'{self._jump}, farther than the robot can walk, and is now '
                f'{math.dist(self._good, (x, y)):.2f} m from the last good place: the position '
                'is not known and the map may be wrong too. Restart the mapping, FAST-LIO '
                'included, and the skills node together; the skills node alone would take this '
                'wrong place for good')

    def unseen(self, stamp):
        """Return the stamps [s] of the poses between the last one taken and `stamp`."""
        with self._lock:
            last = self._track[-1][0] if self._track else stamp
        n = math.ceil((stamp - last) / POSE_SEC - 0.5)
        return [last + POSE_SEC * k for k in range(1, min(n, 100))]

    def fault(self):
        """Return why the position is not known, or None."""
        with self._lock:
            return self._fault
