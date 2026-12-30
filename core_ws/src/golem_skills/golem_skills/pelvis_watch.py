"""
Stop the arms when the standing base slides away under them.

The balance guard judges the leg joints' margins; a robot that creeps or topples as a whole
can leave its place without one of them warning. So while a place carries its object to the
release, the pelvis's place in the world is watched
(PelvisWatch.watch_pelvis): once it is farther than PELVIS_WALK_MAX_M or PELVIS_WALK_MAX_DEG
from where the watch began, SkillsBase.arm_halt_reason() halts the arms for the rest of the
goal. A step is a goal of its own and is never watched.
"""

import contextlib
import math

import numpy as np

# m, deg: the pelvis moving this far while the robot should stand. In the Blocks sim a reach
# leans the standing robot 7 cm and 6-12 deg at most (RobotProfile.reach_lean), and in arm work
# without a step only runs that lost their balance moved over 10 cm within 2 s. Unmeasured on
# the real H1-2.
PELVIS_WALK_MAX_M = 0.10
PELVIS_WALK_MAX_DEG = 15.0


def pelvis_walked(seen, now):
    """
    Return 'moved N cm and turned N deg' when the pelvis left its place, else None.

    `seen`, `now`: the pelvis's 4x4 poses in the world then and now; None when unknown,
    which judges nothing.
    """
    if seen is None or now is None:
        return None
    D = np.linalg.inv(seen) @ now
    moved = float(np.linalg.norm(D[:2, 3]))
    turned = abs(math.degrees(math.atan2(D[1, 0], D[0, 0])))
    if moved <= PELVIS_WALK_MAX_M and turned <= PELVIS_WALK_MAX_DEG:
        return None
    return f'moved {moved * 100:.0f} cm and turned {turned:.0f} deg'


class PelvisWatch:
    """Provide watch_pelvis() and slide_reason() to a node with _pelvis_in_world()."""

    # the pelvis's world pose (4x4) the watch measures from, None while nothing is watched
    _watched_from = None
    # why the watch halted the arms, for the rest of the goal; None while it has not
    _slid = None

    def slide_reason(self):
        """
        Return why the arms must stop because the base slid, or None.

        SAFETY: it latches until the next motion goal (MotionRun), so a robot that slides
        back does not start an arm move again. It never waits for the world TF, since the
        halt check that asks it also carries the estop; without the TF nothing is judged.
        """
        if self._slid is None and self._watched_from is not None:
            walked = pelvis_walked(self._watched_from, self._pelvis_in_world(wait_sec=0.0))
            if walked is not None:
                self._slid = (f'the base slid without a step (the pelvis {walked}): the arms '
                              'stopped; take a new stance')
                self.get_logger().error(f'arms halted: {self._slid}')
        return self._slid

    @contextlib.contextmanager
    def watch_pelvis(self, seen):
        """Watch the pelvis from its world pose `seen` (4x4; None: no watch) during the block."""
        self._watched_from = seen
        try:
            yield
        finally:
            self._watched_from = None
