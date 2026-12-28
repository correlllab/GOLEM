"""
Synthesize the steep grasps from above at the object's centre (the `top_down` method).

Every candidate puts the finger contact point on the object's centre (grasp_centre:
the midpoint of the cloud's robust horizontal extents, midway between its top and
the support under it when that is known) and approaches
from above and in front, pitched one of TOP_DOWN_PITCHES_DEG below horizontal
and turned about the vertical, with the closing axis horizontal in each, so a
cube is held and released level. A parallel jaw turned against a square-sided
object meets its corner, so the yaws come from the top face's footprint
(common.top_footprint) when it has an axis: first the yaws within +-45 deg that
close the jaws along one of its sides, the narrowest side first (group 0, then
1); TOP_DOWN_YAWS_DEG follow as group 2, least misaligned first. Without an
axis, TOP_DOWN_YAWS_DEG alone. The executor checks the groups in turn on the
reach model before the arm moves (GraspMethod.rank_by_margin; skills/grasp.py),
each walked in this module's order: the pitch top_down_rule names for the
object's position first, then the other pitches nearest it, each with the
group's yaws. goal.top_down selects the method; it is the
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

from .common import (above_support, extent_midpoint, grasp_pose, make_candidates,
                     top_footprint)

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
# m the open jaws may span across the object: the Magpie opens to 106 mm and a part
# wider than base.OPEN_GRIP_MIN_MM (90 mm) cannot be grasped. The G1's Dex3-1 uses the
# same bound, unmeasured.
TOP_DOWN_MAX_SPAN_M = 0.09
# m: footprint sides within this of the narrowest are as good to close across (a square)
TOP_DOWN_SPAN_TIE_M = 0.01
# percentile of the cloud's z taken as the object's top (grasp.object_height's)
TOP_PERCENTILE = 95


def grasp_centre(cloud, bottom_z=None):
    """
    Return (the point the contact goes to, how its height was found), pelvis frame.

    Horizontally the midpoint of the robust extents (common.extent_midpoint) of the cloud
    clear of its support (common.above_support), not its mean, which leans toward the
    camera by the visible side face. In height the middle between the cloud's top
    (TOP_PERCENTILE) and `bottom_z` (m, the support under the object) when that is known,
    else the cloud's mean z.
    """
    pts = np.asarray(cloud, dtype=float)
    xy = extent_midpoint(above_support(pts))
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


def approach_order(contact, min_pitch_deg=0.0, yaws=TOP_DOWN_YAWS_DEG):
    """
    Return the (pitch, yaw) pairs in deg, in the order they are checked.

    The rule's pitch first, then the others by their distance from it (the
    steeper first on a tie), each with every yaw of `yaws` in its order; pitches
    below `min_pitch_deg` are left out.
    """
    rule = top_down_rule(contact)
    pitches = sorted((p for p in TOP_DOWN_PITCHES_DEG if p >= min_pitch_deg - 1e-9),
                     key=lambda p: (abs(p - rule), -p))
    return [(p, a) for p in pitches for a in yaws]


def _wrap180(deg):
    """Return `deg` wrapped to (-90, 90]: a closing axis's direction, which has no sign."""
    return -((-deg + 90.0) % 180.0 - 90.0) + 0.0


def span_along(fp, closing_deg):
    """Return m the footprint `fp` spans along a horizontal axis at heading `closing_deg`."""
    phi = math.radians(closing_deg - fp.yaw_deg)
    return fp.size_u * abs(math.cos(phi)) + fp.size_v * abs(math.sin(phi))


def aligned_yaws(fp):
    """
    Return [(yaw deg, span m, group)] of the yaws that close the jaws along a side of `fp`.

    Yaw a closes along the horizontal axis at heading a + 90, so closing along side u
    (heading fp.yaw_deg) is a = fp.yaw_deg - 90 and along side v a = fp.yaw_deg, each
    mod 180; only yaws within TOP_DOWN_YAWS_DEG's range are kept, and only sides the
    jaws can span (TOP_DOWN_MAX_SPAN_M). Group 0 is the narrowest span (and any within
    TOP_DOWN_SPAN_TIE_M of it, so both sides of a square), group 1 the other side.
    """
    lim = max(abs(a) for a in TOP_DOWN_YAWS_DEG)
    out = []
    for a, span in ((_wrap180(fp.yaw_deg - 90.0), fp.size_u), (_wrap180(fp.yaw_deg), fp.size_v)):
        if abs(a) <= lim + 1e-9 and span <= TOP_DOWN_MAX_SPAN_M:
            out.append((a, span))
    if not out:
        return []
    narrow = min(span for _, span in out)
    return sorted(((a, span, 0 if span <= narrow + TOP_DOWN_SPAN_TIE_M else 1)
                   for a, span in out), key=lambda t: (t[2], t[1], abs(t[0])))


def misalignment(fp, yaw_deg):
    """Return deg between yaw `yaw_deg`'s closing axis and the nearest side of `fp` it may span."""
    sides = [d for d, size in ((fp.yaw_deg, fp.size_u), (fp.yaw_deg + 90.0, fp.size_v))
             if size <= TOP_DOWN_MAX_SPAN_M]
    if not sides:
        return None
    return min(abs(_wrap180(yaw_deg + 90.0 - d)) for d in sides)


def approach_family(contact, fp, min_pitch_deg=0.0):
    """
    Return [(pitch, yaw, group, misalignment deg or None, span m or None)] in checking order.

    With a footprint `fp`: its aligned yaws (aligned_yaws, groups 0 and 1) at each
    pitch, then TOP_DOWN_YAWS_DEG as group 2, least misaligned first, leaving out
    yaws the jaws cannot span the object at and those an aligned yaw already
    covers. Without one, every yaw of TOP_DOWN_YAWS_DEG as group 0, as ordered.
    """
    if fp is None:
        return [(p, a, 0, None, None) for p, a in approach_order(contact, min_pitch_deg)]
    out = []
    aligned = aligned_yaws(fp)
    for group in (0, 1):
        yaws = [a for a, _, g in aligned if g == group]
        spans = {a: span for a, span, g in aligned if g == group}
        out += [(p, a, group, 0.0, spans[a])
                for p, a in approach_order(contact, min_pitch_deg, yaws)]
    rest = [a for a in TOP_DOWN_YAWS_DEG
            if all(abs(a - b) > 1.0 for b, _, _ in aligned)
            and span_along(fp, a + 90.0) <= TOP_DOWN_MAX_SPAN_M]
    rest.sort(key=lambda a: misalignment(fp, a))
    out += [(p, a, 2, misalignment(fp, a), span_along(fp, a + 90.0))
            for p, a in approach_order(contact, min_pitch_deg, rest)]
    return out


def synthesize(inp):
    """Return (Candidates, None) with the family in checking order, or (None, reason)."""
    c, height = grasp_centre(inp.cloud, inp.bottom_z)
    fp, why = top_footprint(inp.cloud)
    family = approach_family(c, fp, inp.min_pitch_deg)
    if fp is not None and not family:
        # the jaws span none of the footprint's sides at any yaw: no axis to prefer
        why = (f'the jaws span no side of its {fp.size_u * 1000:.0f} x '
               f'{fp.size_v * 1000:.0f} mm footprint')
        fp = None
        family = approach_family(c, None, inp.min_pitch_deg)
    if not family:
        return None, (f'top_down grasps for {inp.obj!r} are pitched at most '
                      f'{TOP_DOWN_PITCHES_DEG[0]:.0f} deg down, below the requested '
                      f'{inp.min_pitch_deg:.0f} deg')
    shape = (f'footprint {fp.size_u * 1000:.0f} x {fp.size_v * 1000:.0f} mm at yaw '
             f'{fp.yaw_deg:.0f} deg (axis preference {fp.confidence:.2f}); aligned yaws '
             f'{sorted({round(a) for _, a, g, _, _ in family if g < 2})}'
             if fp is not None else f'no footprint axis ({why}): the fixed yaws')
    inp.log.info(
        f'grasp[top_down]: {inp.obj!r} centre ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) pelvis '
        f'(the extents\' midpoint; height {height}); {shape}; {len(family)} approaches, '
        f'the rule names {top_down_rule(c):.0f} deg below horizontal')
    return make_candidates(
        [top_down_pose(c, p, a) for p, a, _, _, _ in family],
        [f'top_down-{p:.0f}deg-yaw{a:+.0f}' for p, a, _, _, _ in family],
        inp.arm, attempts=TOP_DOWN_ATTEMPTS,
        rank_groups=[g for _, _, g, _, _ in family],
        misalign_deg=[m for _, _, _, m, _ in family],
        closing_widths=[w for _, _, _, _, w in family]), None
