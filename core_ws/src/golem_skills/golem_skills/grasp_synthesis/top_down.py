"""
Synthesize the steep grasps from above at the object's centre (the `top_down` method).

Every candidate puts the finger contact point on the object's centre (grasp_centre:
the midpoint of the cloud's robust horizontal extents, midway between its top and
the support under it when that is known) and approaches
from above and in front, pitched one of TOP_DOWN_PITCHES_DEG below horizontal
and turned one of TOP_DOWN_YAWS_DEG about the vertical, with the closing axis
horizontal in each, so a cube is held and released level. The executor checks
them on the reach model before the arm moves and takes the one whose arm stays
furthest from its joint limits (GraspMethod.rank_by_margin; skills/grasp.py),
walking them in this module's order: the pitch top_down_rule names for the
object's position first, then the other pitches nearest it, each with the yaws
in TOP_DOWN_YAWS_DEG's order. goal.top_down selects the method; it is the
small-part and block grasp, often paired with goal.visual_servo.

The family and the rule come from a sweep of the H1-2's reach model at a
0.75 m table (5 cm cubes in two rows 0.20 m apart, grasp, 10 cm lift and
place's carry, levels 1-3): the wrist pitch limits most poses, then the wrist
yaw and the shoulder roll; each pitch step shallower moves the reachable
window about 5 cm further out, and yaw restores the near end and the joint
margin. 80 deg at yaw 0 alone reaches a 2.5 cm band of stances, the family a
15 cm one.
"""

import math

import numpy as np

from .common import extent_midpoint, grasp_pose, make_candidates

# deg below horizontal (90 = straight down), steepest first. The first is the
# default approach. 40 deg is left out: in the sweep it widened no level's
# grasp-and-place range, and its pre-grasp sits low over the near row of blocks.
TOP_DOWN_PITCHES_DEG = (80.0, 70.0, 60.0, 50.0)
TOP_DOWN_PITCH_DEG = TOP_DOWN_PITCHES_DEG[0]
# deg about the vertical (pelvis +Z, positive toward +Y), in the order tried at
# each pitch; 0 approaches straight ahead (pelvis +X)
TOP_DOWN_YAWS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0)
# m, pelvis x of the object at which the rule moves to the next shallower pitch
# (80 inside the first, 70, 60, then 50), for an object whose centroid is at
# TOP_DOWN_RULE_REF_Z_M; the H1-2 sweep's level-1 cube at the 0.75 m table.
# It only orders the checks: any reachable candidate may be chosen.
TOP_DOWN_RULE_X_M = (0.29, 0.34, 0.42)
# m, pelvis z of that level-1 cube's centroid
TOP_DOWN_RULE_REF_Z_M = -0.21
# m of x per m of z the thresholds move by: 2.5 cm further out per 5 cm level
TOP_DOWN_RULE_X_PER_Z = 0.5
# candidates the executor may move the arm for, best first; the rest are only checked
TOP_DOWN_ATTEMPTS = 2
# percentile of the cloud's z taken as the object's top (grasp.object_height's)
TOP_PERCENTILE = 95


def grasp_centre(cloud, bottom_z=None):
    """
    Return (the point the contact goes to, how its height was found), pelvis frame.

    Horizontally the midpoint of the cloud's robust extents (common.extent_midpoint),
    not its mean, which leans toward the camera by the visible side face. In height
    the middle between the cloud's top (TOP_PERCENTILE) and `bottom_z` (m, the
    support under the object) when that is known, else the cloud's mean z.
    """
    pts = np.asarray(cloud, dtype=float)
    xy = extent_midpoint(pts)
    if bottom_z is None:
        return np.array([xy[0], xy[1], float(pts[:, 2].mean())]), 'the cloud mean (no bottom)'
    top = float(np.percentile(pts[:, 2], TOP_PERCENTILE))
    return (np.array([xy[0], xy[1], 0.5 * (top + bottom_z)]),
            f'midway between its top {top:.3f} and bottom {bottom_z:.3f}')


def top_down_pose(contact, pitch_deg=TOP_DOWN_PITCH_DEG, yaw_deg=0.0):
    """
    Return the gripper-base Pose (pelvis) of a grasp from above whose contact point is `contact`.

    The approach is (cos p cos a, cos p sin a, -sin p) for pitch p below
    horizontal and yaw a about the vertical; the fingers close along the
    horizontal (-sin a, cos a, 0), pelvis +Y at yaw 0.
    """
    p, a = math.radians(pitch_deg), math.radians(yaw_deg)
    z_axis = np.array([math.cos(p) * math.cos(a), math.cos(p) * math.sin(a), -math.sin(p)])
    return grasp_pose(contact, [-math.sin(a), math.cos(a), 0.0], z_axis)


def pitch_yaw(pose):
    """Return (pitch, yaw) in deg of a grasp Pose's approach (+Z): below horizontal, about +Z."""
    from ..perception_utils import pose_to_matrix
    z = pose_to_matrix(pose)[:3, 2]
    return (math.degrees(math.asin(float(np.clip(-z[2], -1.0, 1.0)))),
            math.degrees(math.atan2(float(z[1]), float(z[0]))))


def top_down_rule(contact):
    """Return the pitch (deg) the rule of thumb names for an object at `contact` (pelvis, m)."""
    shift = TOP_DOWN_RULE_X_PER_Z * (float(contact[2]) - TOP_DOWN_RULE_REF_Z_M)
    k = sum(1 for x in TOP_DOWN_RULE_X_M if float(contact[0]) >= x + shift)
    return TOP_DOWN_PITCHES_DEG[k]


def approach_order(contact, min_pitch_deg=0.0):
    """
    Return the (pitch, yaw) pairs in deg, in the order they are checked.

    The rule's pitch first, then the others by their distance from it (the
    steeper first on a tie), each with every yaw of TOP_DOWN_YAWS_DEG; pitches
    below `min_pitch_deg` are left out.
    """
    rule = top_down_rule(contact)
    pitches = sorted((p for p in TOP_DOWN_PITCHES_DEG if p >= min_pitch_deg - 1e-9),
                     key=lambda p: (abs(p - rule), -p))
    return [(p, a) for p in pitches for a in TOP_DOWN_YAWS_DEG]


def synthesize(inp):
    """Return (Candidates, None) with the family in checking order, or (None, reason)."""
    c, height = grasp_centre(inp.cloud, inp.bottom_z)
    order = approach_order(c, inp.min_pitch_deg)
    if not order:
        return None, (f'top_down grasps for {inp.obj!r} are pitched at most '
                      f'{TOP_DOWN_PITCHES_DEG[0]:.0f} deg down, below the requested '
                      f'{inp.min_pitch_deg:.0f} deg')
    inp.log.info(
        f'grasp[top_down]: {inp.obj!r} centre ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) pelvis '
        f'(the extents\' midpoint; height {height}); {len(order)} approaches, the rule names '
        f'{top_down_rule(c):.0f} deg below horizontal')
    return make_candidates([top_down_pose(c, p, a) for p, a in order],
                           [f'top_down-{p:.0f}deg-yaw{a:+.0f}' for p, a in order],
                           inp.arm, attempts=TOP_DOWN_ATTEMPTS), None
