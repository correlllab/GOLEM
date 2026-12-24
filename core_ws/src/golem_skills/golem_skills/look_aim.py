"""
Compute the hand-camera look poses: where a hand must be for its camera to see a point whole.

The H1-2's Magpie finger links leave the hand camera only a band of its view (the half
away from the wrist): from the optical axis to 0.4 of the depth beside it (VISIBLE_X);
along the band (the image's v) the camera sees about 0.55 of its depth to each side.
The band is fixed to the hand, so it is kept as directions and turned into pixels with
the camera's own intrinsics (visible_u). A look pose is therefore solved, not chosen:
aim_pose() puts a pelvis-frame point in a chosen direction of that band (AIM_XY) at a
chosen depth along the optical axis, for a hand tilted `pitch` below horizontal and turned `yaw`
about the vertical (look_rotation(): the pinch frame's +X, the approach, is the
camera's optical axis; its +Y, the fingers' closing axis, stays horizontal).
cube_box() projects a cube there and says whether its box lies whole in the band.

Two looks use it (skills/hand_look.py):
- the aimed look, at a remembered point: aimed_poses() solves one pose per rung of
  the robot's aim ladder (pitch, inward yaw, depth) at each of several rolls about
  the optical axis, and the hand's pose now shifted without turning
  (look_from_pose()), for the arm on the point's side first, and keeps the poses
  that see the cube whole; the skill ranks them by how far their IK solution is
  from the arm's configuration now.
- the sweep, with nothing remembered: sweep_targets() gives the robot's sweep design
  for the support's height: per step, a point on the support per arm with the
  design's pitch, yaw and depth, steps from the nearest to the farthest; the skill
  picks the roll (sweep_steps() solves them at one roll).

This module imports no ROS package.
"""

import math

import numpy as np

from .robots import ARMS


# (x/z, y/z) in the camera's optical frame of the direction the aimed point lands in: the
# middle of the band the fingers leave visible, a little past it so a cube's side face
# toward the wrist (which a pitched camera sees) stays clear of the fingers' edge
AIM_XY = (0.224, 0.0)
# x/z in the camera's optical frame of the edges of the band the open fingers leave:
# measured on the RoboCasa hand cameras, unmeasured on the real H1-2
VISIBLE_X = (0.0, 0.40)
# px a cube's box must keep from the band's edges and the image's (place.EDGE_MARGIN_PX)
BOX_MARGIN_PX = 2
# m: the depths along the optical axis a look keeps a point at: nearer, a cube's near
# side comes within hand_look.LOOK_MIN_DEPTH_M (the fingers' reach) of the camera;
# further, a 5 cm cube nears MIN_AREA
LOOK_DEPTH_M = (0.20, 0.48)
# (x/z) * (y/z) in the camera's optical frame: the least area an object must take up to be
# counted on (min_area_px: 300 px in a 256 px, 58 deg wide picture, about 1050 px in an
# 848 px, 89 deg wide one). A smaller one is mostly hidden: behind a held cube a near-row
# block showed as a strip of half this area, its centroid 2 cm off, where a whole 5 cm
# cube at the looks' depths takes up 2 to 9 times this area
MIN_AREA = 0.0056


def look_rotation(pitch, yaw, roll=0.0):
    """
    Return the pinch frame's 3x3 rotation (pelvis frame) for a look tilted, turned and rolled.

    `pitch`: rad the pinch +X (the approach, the camera's optical axis) points below
    horizontal, pi/2 straight down; `yaw`: rad it is turned about pelvis +Z, + toward
    +Y; `roll`: rad about the pinch +X, which leaves the optical axis where it is and
    turns the image (and the band the fingers leave) about it. At roll 0 the pinch +Y
    (the closing axis) is horizontal.
    """
    cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx


def rot_to_quat(R):
    """Return the (qx, qy, qz, qw) of a 3x3 rotation, qw >= 0."""
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0,
                      R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0,
                      R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0,
                      R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return tuple(float(v) for v in q / np.linalg.norm(q))


def inward_yaw(arm, yaw_in):
    """Return the signed yaw (rad) that turns `arm`'s hand `yaw_in` rad toward the midline."""
    return -yaw_in if arm == 'left' else yaw_in


def visible_u(k):
    """Return the (left, right) image columns, px, of the band the fingers leave (VISIBLE_X)."""
    return k[2] + VISIBLE_X[0] * k[0], k[2] + VISIBLE_X[1] * k[0]


def min_area_px(k):
    """Return MIN_AREA in px of the picture with the 3x3 row-major intrinsics `k`."""
    return MIN_AREA * k[0] * k[4]


def aim_pose(point, R_pinch, depth, T_pinch_cam, aim=AIM_XY):
    """
    Return the pinch pose (x, y, z, qx, qy, qz, qw), turned `R_pinch`, seeing `point` at `aim`.

    `point`: (x, y, z) pelvis frame, m; `depth`: m along the optical axis;
    `T_pinch_cam`: the camera's 4x4 pose in the pinch frame; `aim`: the (x/z, y/z)
    direction in the camera's optical frame.
    """
    R_cam = R_pinch @ T_pinch_cam[:3, :3]
    p_cam = np.array([aim[0] * depth, aim[1] * depth, depth])
    cam = np.asarray(point, dtype=float) - R_cam @ p_cam
    pinch = cam - R_pinch @ T_pinch_cam[:3, 3]
    return tuple(float(v) for v in pinch) + rot_to_quat(R_pinch)


def look_from_pose(hand_pose, point, cam, depth=None):
    """
    Return the pinch pose with `hand_pose`'s orientation whose camera sees `point` at AIM_XY.

    `hand_pose`: the hand's pinch pose now, (x, y, z, qx, qy, qz, qw) pelvis frame;
    `point`: (x, y, z) pelvis frame, m; `cam`: (T_pinch_cam, k, size) of its camera;
    `depth`: m along the optical axis, or None for the point's depth from the hand now,
    clamped to LOOK_DEPTH_M. The hand does not turn: it only shifts, so the move to it
    needs no reconfiguration of the arm.
    """
    from .perception_utils import quat_to_rot
    T, k, _ = cam
    R = quat_to_rot(*hand_pose[3:])
    if depth is None:
        depth = project(point, hand_pose[:3], R, T, k)[2]
        depth = min(max(depth, LOOK_DEPTH_M[0]), LOOK_DEPTH_M[1])
    return aim_pose(point, R, depth, T)


def project(point, pinch_pos, R_pinch, T_pinch_cam, k):
    """Return the (u, v) px and depth (m) of pelvis-frame point(s) in a pinch pose's camera."""
    R_cam = R_pinch @ T_pinch_cam[:3, :3]
    cam = np.asarray(pinch_pos, dtype=float) + R_pinch @ T_pinch_cam[:3, 3]
    p = (np.atleast_2d(np.asarray(point, dtype=float)) - cam) @ R_cam
    u, v = k[0] * p[:, 0] / p[:, 2] + k[2], k[4] * p[:, 1] / p[:, 2] + k[5]
    if np.ndim(point) == 1:
        return float(u[0]), float(v[0]), float(p[0, 2])
    return u, v, p[:, 2]


def cube_box(centre, half, pose, T_pinch_cam, k, size, min_depth):
    """
    Return (box [u1, v1, u2, v2] px, whole) of an upright cube seen from pinch `pose`.

    `centre`: the cube's centre, pelvis frame, m; `half`: its half side, m, its faces
    along the pelvis axes (a turn about the vertical of up to 45 deg stays inside the
    box of the cube's circumscribed corners, which cube_box does not test); `pose`:
    (x, y, z, qx, qy, qz, qw). Whole: every corner deeper than `min_depth` (m), the box
    inside the band (visible_u) and the image by BOX_MARGIN_PX and its outline at least
    min_area_px. The box is the corners' extent; other objects hiding it are not
    tested.
    """
    from .perception_utils import quat_to_rot
    offs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    corners = np.asarray(centre, dtype=float) + half * offs
    u, v, d = project(corners, pose[:3], quat_to_rot(*pose[3:]), T_pinch_cam, k)
    if np.any(d <= min_depth):
        return None, False
    box = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
    w, h = size
    m = BOX_MARGIN_PX
    left, right = visible_u(k)
    inside = (box[0] > max(left, 0) + m and box[2] < min(right, w - 1) - m
              and box[1] > m and box[3] < h - 1 - m)
    return box, bool(inside and _outline_area(u, v) >= min_area_px(k))


def _outline_area(u, v):
    """Return the area (px) of the convex hull of image points (u, v)."""
    pts = sorted(set(zip(np.round(u, 3), np.round(v, 3))))
    if len(pts) < 3:
        return 0.0

    def half_hull(points):
        """Return one monotone chain of the hull."""
        chain = []
        for p in points:
            while len(chain) >= 2 and ((chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                                       - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])
                                       ) <= 0:
                chain.pop()
            chain.append(p)
        return chain

    hull = half_hull(pts)[:-1] + half_hull(pts[::-1])[:-1]
    x, y = np.array([p[0] for p in hull]), np.array([p[1] for p in hull])
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2.0)


def arm_order(point, arms=ARMS):
    """Return `arms` in the order to aim with: the arm on the point's side first."""
    first = 'left' if float(point[1]) >= 0.0 else 'right'
    return sorted(arms, key=lambda a: a != first)


def aimed_poses(point, half, ladder, cams, min_depth, rolls=(0.0,), hands=None):
    """
    Return the aimed look's (arm, pose, rung) tries at `point`, per arm in arm_order().

    `point`: the remembered centre, pelvis frame, m; `half`: m, the half side of the
    cube assumed around it; `ladder`: (pitch deg, inward yaw deg, depth m) rungs;
    `cams`: arm -> (T_pinch_cam, k, size) of the arms that may look; `rolls`: deg about
    the optical axis each rung is tried at; `hands`: arm -> its pinch pose now, for
    the no-turn tries (look_from_pose: at the point's depth from the hand, and at each
    rung's depth), or None. A rung is (pitch, yaw, depth, roll), a no-turn try
    ('here', depth). Tries that do not frame the cube whole (cube_box) are left out.
    """
    tries = []
    for arm in arm_order(point, list(cams)):
        T, k, size = cams[arm]
        cands = []
        if hands and hands.get(arm) is not None:
            for depth in (None,) + tuple(sorted({r[2] for r in ladder})):
                pose = look_from_pose(hands[arm], point, cams[arm], depth)
                cands.append((pose, ('here', None if depth is None else depth)))
        for (pitch, yaw_in, depth), roll in ((r, o) for r in ladder for o in rolls):
            R = look_rotation(math.radians(pitch), inward_yaw(arm, math.radians(yaw_in)),
                              math.radians(roll))
            cands.append((aim_pose(point, R, depth, T), (pitch, yaw_in, depth, roll)))
        for pose, rung in cands:
            if cube_box(point, half, pose, T, k, size, min_depth)[1]:
                tries.append((arm, pose, rung))
    return tries


def sweep_design(designs, support_z):
    """
    Return the sweep design (aim xs, aim y out, pitch deg, inward yaw deg, depth) for a support.

    `designs`: ((support z, aim xs, aim y out, pitch, inward yaw, depth), ...) by
    ascending support z, pelvis frame, m; `support_z`: the support's height, m, pelvis
    frame. Between two designs each value is interpolated linearly in the support's
    height (the aim xs element-wise; designs of one length); outside them, the nearest
    design's.
    """
    designs = sorted(designs, key=lambda d: d[0])
    if support_z <= designs[0][0]:
        return designs[0][1:]
    if support_z >= designs[-1][0]:
        return designs[-1][1:]
    for lo, hi in zip(designs, designs[1:]):
        if lo[0] <= support_z <= hi[0]:
            t = (support_z - lo[0]) / (hi[0] - lo[0])
            xs = tuple(a + t * (b - a) for a, b in zip(lo[1], hi[1]))
            return (xs,) + tuple(a + t * (b - a) for a, b in zip(lo[2:], hi[2:]))
    return designs[-1][1:]


def sweep_targets(designs, support_z, half, arms, near_steps=()):
    """
    Return the sweep's steps at `support_z`: [{arm: (point, (pitch, yaw), depth, roll)}].

    `designs`: as sweep_design; `half`: m, the half side of the cube the poses aim at
    the centre of, resting on the support; `arms`: the looking arms; `near_steps`:
    (aim x m, aim y m out to the arm's side (negative: across the midline), pitch deg,
    inward yaw deg, depth m, roll deg) steps for the table's near edge, which go
    first, then the design's steps (roll 0), nearest first. A step across the midline
    goes only when one arm looks: with both, the hands would cross. The point is
    pelvis frame, m; angles rad; a roll is the left arm's, mirrored (negated) for the
    right.
    """
    xs, y_out, pitch, yaw_in, depth = sweep_design(designs, support_z)
    specs = [tuple(n) for n in near_steps if len(arms) == 1 or n[1] >= 0.0]
    specs += [(x, y_out, pitch, yaw_in, depth, 0.0) for x in xs]
    steps = []
    for x, yo, p, yi, d, roll in specs:
        step = {}
        for arm in arms:
            side = 1.0 if arm == 'left' else -1.0
            step[arm] = ((x, side * yo, support_z + half),
                         (math.radians(p), inward_yaw(arm, math.radians(yi))), d,
                         side * math.radians(roll))
        steps.append(step)
    return steps


def sweep_steps(designs, support_z, half, cams, near_steps=()):
    """
    Return the sweep's steps for a support at `support_z`: [{arm: pose}], nearest first.

    As sweep_targets, each solved (aim_pose) for `cams` (arm -> (T_pinch_cam, k,
    size)) at its step's roll.
    """
    out = []
    for step in sweep_targets(designs, support_z, half, list(cams), near_steps):
        solved = {}
        for arm, (point, (pitch, yaw), depth, roll) in step.items():
            T = cams[arm][0]
            solved[arm] = aim_pose(point, look_rotation(pitch, yaw, roll), depth, T)
        out.append(solved)
    return out


def support_height(points, x_range, y_range, z_range, bin_m=0.01, min_points=200):
    """
    Return the height (m) of the most populated horizontal layer of `points`, or None.

    `points`: (N, 3) pelvis frame, m (a scene cloud); only those inside the ranges
    ((lo, hi) m each) count; the layer is a `bin_m` slice in z with at least
    `min_points` points. A table top seen from above fills one slice; the objects on
    it, standing up, spread over several.
    """
    if points is None or len(points) == 0:
        return None
    p = np.asarray(points, dtype=float)
    keep = ((p[:, 0] >= x_range[0]) & (p[:, 0] <= x_range[1])
            & (p[:, 1] >= y_range[0]) & (p[:, 1] <= y_range[1])
            & (p[:, 2] >= z_range[0]) & (p[:, 2] <= z_range[1]))
    z = p[keep, 2]
    if len(z) < min_points:
        return None
    edges = np.arange(z_range[0], z_range[1] + bin_m, bin_m)
    counts, edges = np.histogram(z, bins=edges)
    i = int(np.argmax(counts))
    if counts[i] < min_points:
        return None
    layer = z[(z >= edges[i]) & (z <= edges[i + 1])]
    return float(np.median(layer))
