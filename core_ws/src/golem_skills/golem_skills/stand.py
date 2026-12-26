"""
Choose where to stand, and with which arm, to pick an object up and set it on a target.

One stand serves the grasp, the lift and the carry. The robot faces the support squarely.
It takes the arm on the side where the target lies, seen from the object, and stands so
that the object is a little out to that arm's side: then neither the object nor the target
is across the body, and the target is not too near for the carry. The distances are the robot
profile's carry_stand.

It reads no map and checks no reach: the skills still refuse what the arm cannot do from
the stand, and /skill/step what is in the way.

This module imports no ROS package.
"""

from dataclasses import dataclass
import math

# m: a target less than this to either side of the object is in line with it, and either
# arm will do
IN_LINE_M = 0.10


@dataclass(frozen=True)
class Stand:
    """A pelvis stand in the support's frame (carry_stand), and the arm that works there."""

    # m, from the support's near edge; negative: in front of it
    x: float
    # m along the edge, to the left of a robot facing the support
    y: float
    # rad, 0 facing the support squarely, positive to the left
    yaw: float
    # 'left' or 'right'
    arm: str


def carry_stand(target_object, place_target, pelvis_y, profile):
    """
    Return the Stand to pick `target_object` up and set it on `place_target`, or None.

    The frame is the support's: the origin on its near edge, +x away from a robot in front of
    it, +y to that robot's left. `target_object`, `place_target`: (x, y) m of the centres.
    `pelvis_y`: m, where along the edge the robot is now. It decides only between the arms
    when the target is in line with the object: the nearer stand is taken, the left arm's when
    both are equally near. `profile`: the RobotProfile. None when it has no carry_stand, or when
    the target is farther to the side of the object than one stand serves; ValueError for a
    number that is not finite.
    """
    values = (*target_object[:2], *place_target[:2], pelvis_y)
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f'carry_stand: not a finite position: {values}')
    if not profile.carry_stand:
        return None
    back, aside, farthest = profile.carry_stand
    # the pelvis is to the right of an object on its left side
    y = {'left': target_object[1] - aside, 'right': target_object[1] + aside}
    beside = place_target[1] - target_object[1]
    if abs(beside) > farthest:
        return None
    if abs(beside) >= IN_LINE_M:
        arm = 'left' if beside > 0.0 else 'right'
    else:
        arm = min(('left', 'right'), key=lambda a: round(abs(y[a] - pelvis_y), 3))
    return Stand(-back, y[arm], 0.0, arm)
