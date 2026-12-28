"""
Hold the shared types and grasp-pose geometry of the synthesis methods.

Every method emits grasps in the GraspGenX gripper-BASE convention, in the
pelvis frame (+X forward, +Y left, +Z up): the grasp's +Z is the approach into
the object and +X the finger-closing axis. The URDF's
{left,right}_graspgenx_frame has the same axes, so the grasp skill executes
any method's output by driving that frame to the pose as given.
"""

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from geometry_msgs.msg import Pose, PoseStamped

from ..perception_utils import matrix_to_pose, pose_to_matrix


# m from the gripper base to the magpie finger contact point, along the grasp's +Z
GRIPPER_BASE_TO_CONTACT_M = 0.1146

PLANNING_FRAME = 'pelvis'

# percentile cut at each end of an object cloud's extents, against depth speckle and
# the mask's bleed (robust_extents)
EXTENT_PERCENTILE = 2.0
# the lowest share of an object cloud's height that above_support leaves out, and m: the least
# height of a cloud it cuts, below which the object is flat
SUPPORT_CUT_SHARE, SUPPORT_CUT_MIN_HEIGHT_M = 0.3, 0.02


def robust_extents(points):
    """
    Return (lo, hi): the per-axis EXTENT_PERCENTILE and 100 - EXTENT_PERCENTILE of `points`.

    `points`: (N, k) array. A cube's visible faces (its top, and the side facing
    the camera) span its whole footprint, so the extents' midpoint is its centre,
    where the points' mean leans toward the camera.
    """
    pts = np.asarray(points, dtype=float)
    return (np.percentile(pts, EXTENT_PERCENTILE, axis=0),
            np.percentile(pts, 100.0 - EXTENT_PERCENTILE, axis=0))


def above_support(cloud):
    """
    Return the points of an object's `cloud` ((N, 3) [m], z up) clear of what it stands on.

    A mask one pixel too large takes in the support around the object, and past its far top
    edge that lies centimeters behind it: few points, but they stretch the horizontal extents.
    The lowest SUPPORT_CUT_SHARE of the cloud's height is left out; what stays of a box, its
    top and the upper part of its sides, still spans its footprint. A flat cloud
    (SUPPORT_CUT_MIN_HEIGHT_M) stays whole. For extents seen from above only: the heights of
    the result are not the object's. Unmeasured with a real camera, whose depth also puts
    points between an edge and what lies behind it.
    """
    pts = np.asarray(cloud)
    if len(pts) == 0:
        return pts
    low, high = np.percentile(pts[:, 2], (EXTENT_PERCENTILE, 100.0 - EXTENT_PERCENTILE))
    if high - low < SUPPORT_CUT_MIN_HEIGHT_M:
        return pts
    return pts[pts[:, 2] > low + SUPPORT_CUT_SHARE * (high - low)]


def extent_midpoint(points):
    """Return the (x, y) midpoint of `points`' robust horizontal extents (robust_extents)."""
    lo, hi = robust_extents(np.asarray(points, dtype=float)[:, :2])
    return 0.5 * (lo + hi)


@dataclass
class SynthesisInput:
    """Carry the perception output every synthesis method consumes."""

    # object name, for log lines and failure reasons
    obj: str
    # 'left' | 'right', already resolved
    arm: str
    # (N, 3) segmented object cloud, pelvis frame [m]
    cloud: np.ndarray
    # (M, 3) whole-frame cloud, pelvis frame [m], or None
    scene: Optional[np.ndarray]
    # goal.min_downward_pitch_deg; 0 = no gate
    min_pitch_deg: float
    # SkillsBase.plan_grasp (the graspgen service)
    plan_grasp: Callable
    # rclpy logger
    log: object
    # gripper_name the graspgen service plans for (robots.RobotProfile.graspgen_gripper);
    # None on a robot GraspGenX has no gripper model of
    gripper_name: Optional[str]
    # m, pelvis z of the object's bottom (the support found under it), or None
    bottom_z: Optional[float] = None

    @property
    def centroid(self):
        """Return the object cloud's mean point (pelvis frame)."""
        return self.cloud.mean(axis=0)


@dataclass
class Candidates:
    """
    Hold grasp candidates in EXECUTION order.

    The grasp skill tries them first to last and commits to the first whose
    pre-grasp it reaches; each method owns its ordering.
    """

    # PoseStamped per candidate, in PLANNING_FRAME
    grasps: list
    # method confidence per candidate (1.0 when the method has none)
    scores: list
    # short human-readable tag per candidate
    labels: list
    # ranking.priority_tier per candidate, for logs
    tiers: list
    # size of the pool the candidates were picked from
    total: int
    # planned opening [m]; 0.0 when the method has none
    gripper_width: float
    # how many candidates the executor may move the arm for; the rest only stand in
    # for those the reach check skips (None: every one)
    attempts: Optional[int] = None
    # per candidate, the group a margin-ranked method checks it in: lower groups first,
    # a later group only when no candidate of the earlier ones is reachable (None: one)
    rank_groups: Optional[list] = None
    # per candidate, deg between its closing axis and the object's nearest side it may
    # close along, or None without a footprint
    misalign_deg: Optional[list] = None
    # per candidate, m the object spans along its closing axis, or None when unknown
    closing_widths: Optional[list] = None


def make_candidates(poses, labels, arm, scores=None, total=None,
                    gripper_width=0.0, attempts=None, rank_groups=None,
                    misalign_deg=None, closing_widths=None):
    """Wrap pelvis-frame Poses, already in execution order, as Candidates."""
    from .ranking import priority_tier
    grasps = []
    for p in poses:
        g = PoseStamped()
        g.header.frame_id = PLANNING_FRAME
        g.pose = p
        grasps.append(g)
    return Candidates(
        grasps=grasps,
        scores=list(scores) if scores is not None else [1.0] * len(poses),
        labels=list(labels),
        tiers=[priority_tier(p, arm) for p in poses],
        total=len(poses) if total is None else total,
        gripper_width=float(gripper_width),
        attempts=attempts, rank_groups=rank_groups, misalign_deg=misalign_deg,
        closing_widths=closing_widths)


def reordered(cands, order):
    """Return `cands` with only the candidates at indices `order`, in that order."""
    def pick(values):
        """Return `values` at `order`, or None."""
        return None if values is None else [values[i] for i in order]
    return Candidates(
        grasps=pick(cands.grasps), scores=pick(cands.scores), labels=pick(cands.labels),
        tiers=pick(cands.tiers), total=cands.total, gripper_width=cands.gripper_width,
        attempts=cands.attempts, rank_groups=pick(cands.rank_groups),
        misalign_deg=pick(cands.misalign_deg), closing_widths=pick(cands.closing_widths))


# m: the band below the cloud's top (its TOP_FOOTPRINT_PERCENTILE height) whose points
# are the top face top_footprint fits
FOOTPRINT_BAND_M = 0.015
TOP_FOOTPRINT_PERCENTILE = 95
# top-face points a footprint needs
FOOTPRINT_MIN_POINTS = 30
# deg between the headings top_footprint tries
FOOTPRINT_STEP_DEG = 1.0
# The axis preference: 1 - the smallest over the largest bounding-rectangle area over
# the headings: 0.5 for a square, 0.6 for a 3:8 rectangle, near 0 for a round top. It
# says how strongly one heading fits better than the others, not that the points are
# an object's top: a strip is a line, preferred at 1. Below this the top has no
# preferred axis.
FOOTPRINT_MIN_CONFIDENCE = 0.15
# m: the shortest side an object's top may have. A strip of a top (a mask cut by the
# finger links to a few pixels, or a band that caught one edge) fits a rectangle with
# a side of 0-3 mm. Block tops are 5 cm.
FOOTPRINT_MIN_SIDE_M = 0.015
# fraction of the whole cloud's robust horizontal extent, along each of the
# rectangle's sides, the top band must cover: a band that caught only an edge of a
# tilted or partially masked top covers far less
FOOTPRINT_MIN_COVER = 0.6


@dataclass
class Footprint:
    """Hold the minimum-area rectangle of an object's top face, pelvis frame."""

    # deg, heading of side u in [0, 90); side v is 90 deg on
    yaw_deg: float
    # m, the rectangle's extent along u and along v
    size_u: float
    size_v: float
    # the axis preference: 1 - smallest / largest rectangle area over the headings
    # (FOOTPRINT_MIN_CONFIDENCE)
    confidence: float


def top_footprint(cloud):
    """
    Return (Footprint, None) of the cloud's top face, or (None, why it gives no axis).

    The top face is the cloud's points within FOOTPRINT_BAND_M below its
    TOP_FOOTPRINT_PERCENTILE height; the rectangle is the smallest of the robust
    (robust_extents) bounding rectangles at headings FOOTPRINT_STEP_DEG apart. Too
    few points, a top with no preferred axis (round, irregular), a side under
    FOOTPRINT_MIN_SIDE_M, or a band covering under FOOTPRINT_MIN_COVER of the whole
    cloud's extent along a side (not an object's top: a strip of one) gives none. A
    near-square top is fine: either of its sides serves.
    """
    pts = np.asarray(cloud, dtype=float)
    if len(pts) < FOOTPRINT_MIN_POINTS:
        return None, f'{len(pts)} points'
    top = pts[pts[:, 2] > np.percentile(pts[:, 2], TOP_FOOTPRINT_PERCENTILE) - FOOTPRINT_BAND_M]
    if len(top) < FOOTPRINT_MIN_POINTS:
        return None, f'{len(top)} top-face points'
    xy = top[:, :2] - top[:, :2].mean(axis=0)
    fits = []
    for deg in np.arange(0.0, 90.0, FOOTPRINT_STEP_DEG):
        t = math.radians(deg)
        proj = xy @ np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        lo, hi = robust_extents(proj)
        size = hi - lo
        fits.append((float(size[0] * size[1]), float(deg), float(size[0]), float(size[1])))
    best, worst = min(fits), max(fits)
    if min(best[2], best[3]) < FOOTPRINT_MIN_SIDE_M:
        return None, (f'a {best[2] * 1000:.0f} x {best[3] * 1000:.0f} mm strip, '
                      'not an object\'s top')
    t = math.radians(best[1])
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    lo, hi = robust_extents((pts[:, :2] - top[:, :2].mean(axis=0)) @ rot)
    cover = min(best[2] / max(hi[0] - lo[0], 1e-9), best[3] / max(hi[1] - lo[1], 1e-9))
    if cover < FOOTPRINT_MIN_COVER:
        return None, f'the top band covers {cover:.0%} of the cloud\'s extent'
    confidence = 1.0 - best[0] / worst[0] if worst[0] > 0.0 else 0.0
    if confidence < FOOTPRINT_MIN_CONFIDENCE:
        return None, f'no preferred axis (preference {confidence:.2f})'
    return Footprint(best[1], best[2], best[3], confidence), None


def pose_at(point):
    """Return an identity-orientation Pose at `point` (x, y, z array-like)."""
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (
        float(point[0]), float(point[1]), float(point[2]))
    pose.orientation.w = 1.0
    return pose


def grasp_pose(contact, x_axis, z_axis):
    """
    Return the gripper-base Pose whose finger contact point lands on `contact`.

    `x_axis` is the closing axis and `z_axis` the approach, both in the pelvis
    frame and orthogonal; +Y completes the right-handed frame.
    """
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_axis, dtype=float)
    x = x / np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, np.cross(z, x), z
    T[:3, 3] = np.asarray(contact, dtype=float) - GRIPPER_BASE_TO_CONTACT_M * z
    return matrix_to_pose(T)


def approach_from_az_pitch(az_deg, pitch_deg):
    """
    Return the unit approach axis (pelvis frame) at an azimuth and a pitch.

    `az_deg` is in the XY plane (0 = +X forward, positive toward +Y) and
    `pitch_deg` is below horizontal.
    """
    az, pit = math.radians(az_deg), math.radians(pitch_deg)
    return np.array([math.cos(pit) * math.cos(az),
                     math.cos(pit) * math.sin(az),
                     -math.sin(pit)])


def level_pose(contact, approach_dir):
    """
    Return a grasp approaching along `approach_dir` with a LEVEL wrist.

    +X is approach x up (horizontal), its sign chosen so +Y = approach x +X
    points up; a vertical approach takes +X = pelvis +Y.
    """
    a = np.asarray(approach_dir, dtype=float)
    a = a / np.linalg.norm(a)
    x = np.cross(a, np.array([0.0, 0.0, 1.0]))
    nx = float(np.linalg.norm(x))
    x = np.array([0.0, 1.0, 0.0]) if nx < 1e-6 else x / nx
    if float(np.cross(a, x)[2]) < 0.0:
        x = -x
    return grasp_pose(contact, x, a)


def roll_to_yup(pose):
    """
    Return `pose` rolled about its own approach axis (+Z) to the most level wrist.

    Gripper +Y ends as close to pelvis +Z (up) as the approach allows.
    Position and approach are unchanged; the finger-closing direction swings
    horizontal, so this is a different grasp, not the same one re-expressed.
    """
    T = pose_to_matrix(pose)
    R = T[:3, :3]
    x_up, y_up = float(R[2, 0]), float(R[2, 1])
    # Y'.up = cos(th)*y_up - sin(th)*x_up, maximised at atan2(-x_up, y_up)
    theta = math.atan2(-x_up, y_up)
    c, s = math.cos(theta), math.sin(theta)
    Rz = np.array([[c, -s, 0.0],
                   [s,  c, 0.0],
                   [0.0, 0.0, 1.0]])
    T[:3, :3] = R @ Rz
    return matrix_to_pose(T)


def tilted_pose(contact, yaw, tilt):
    """
    Return a grasp `tilt` rad off straight down, leaning away from the robot.

    The approach leans outward along the horizontal pelvis-origin -> object
    direction, so the gripper comes in from above and behind. The fingers
    close along the pelvis-XY heading `yaw`, projected perpendicular to the
    approach.
    """
    tip = np.asarray(contact, dtype=float)
    u = np.array([tip[0], tip[1], 0.0])
    n = float(np.linalg.norm(u))
    u = u / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    z = np.array([math.sin(tilt) * u[0], math.sin(tilt) * u[1], -math.cos(tilt)])
    z /= np.linalg.norm(z)
    c = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    x = c - float(c @ z) * z
    # yaw parallel to the approach leaves no closing direction; use the perpendicular heading
    if float(np.linalg.norm(x)) < 1e-6:
        c = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        x = c - float(c @ z) * z
    return grasp_pose(tip, x, z)


# Tilts off straight down, tried in order by the top-surface methods (centroid,
# antipodal). The H1-2 wrist pitch is clamped to +/-0.4625 rad (+/-26.5 deg);
# pre-grasp convergence measured on the arm was 20 deg -> 3 mm, 30 deg ->
# 17-44 mm, straight down -> 41 mm, 45 deg -> 128 mm.
SURFACE_GRASP_TILTS = ((math.pi / 9, '20deg'), (math.pi / 6, '30deg'),
                       (0.0, 'topdown'), (math.pi / 4, '45deg'))
# m, fingertip depth below the object's top surface
FINGER_SINK_M = 0.02
# m, thickness of the top slab top_layer_pca analyses
TOP_LAYER_M = 0.025


def robust_top_z(cloud):
    """
    Return the height of the object's top surface: the 75th-percentile z.

    Not the max: mask-edge pixels pick up background depth and back-project
    into stray points well above the object (2.4 cm above a cheese wedge's
    real top in one measurement).
    """
    return float(np.percentile(cloud[:, 2], 75))


def surface_contact(xy, top_z, floor_z):
    """Return the fingertip target over `xy`: FINGER_SINK_M below `top_z`, not below `floor_z`."""
    return np.array([xy[0], xy[1], max(top_z - FINGER_SINK_M, floor_z)])


def top_layer_pca(cloud):
    """
    Return the XY principal axes of the cloud's top TOP_LAYER_M slab.

    A dict with the slab `centroid`, `top_z`, `major_yaw` / `minor_yaw`
    (closing headings across each principal axis; minor = the narrowest span)
    and `major_extent` / `minor_extent` [m]. A slab with fewer than 3 points
    falls back to the whole cloud.
    """
    top_z = robust_top_z(cloud)
    top = cloud[cloud[:, 2] > top_z - TOP_LAYER_M]
    if len(top) < 3:
        top = cloud
    xy = top[:, :2]
    mu = xy.mean(axis=0)
    cov = np.cov((xy - mu).T) if len(xy) > 2 else np.eye(2)
    vals, vecs = np.linalg.eigh(cov)
    # columns: major, minor
    vecs = vecs[:, np.argsort(vals)[::-1]]
    local = (xy - mu) @ vecs
    extents = local.max(axis=0) - local.min(axis=0)
    major_yaw = float(math.atan2(vecs[1, 0], vecs[0, 0]))
    return dict(
        centroid=np.array([mu[0], mu[1], float(top[:, 2].mean())]),
        top_z=top_z,
        major_yaw=major_yaw,
        minor_yaw=major_yaw + math.pi / 2.0,
        major_extent=float(extents[0]),
        minor_extent=float(extents[1]),
    )
