"""
Choose the hand-camera look pose that puts a remembered point in the image's visible band.

The H1-2's Magpie finger links hide the hand image's columns left of about 0.5 and
right of about 0.86 of its width (measured on the RoboCasa hand cameras, 256 px wide:
u < 127 and u > 220). The arm reaches a hand pointing down only in a small region
(the wrist yaw sits at its limit there), so the aimed look does not solve a free pose:
it scores the profile's look_poses, each reached in the sim, by where the remembered
point projects in that pose's camera (project()), and tries them best first: the arm
on the point's side first, then within an arm the pose whose projection is nearest
AIM_PIXEL, leaving out a pose that puts the point outside the band
(aimed_candidates()).

This module imports no ROS package.
"""

import numpy as np

from .perception_utils import quat_to_rot
from .robots import ARMS


# (u, v) as fractions of the image's width and height the point is aimed at: the middle
# of the band the fingers leave visible
AIM_PIXEL = (0.68, 0.50)
# fractions of the image width and height a projected point must fall within: the
# band the fingers leave, and in v clear of the image's edges by about half a cube
# (19 px of 256 at 0.30 m), so the whole cube is in the image
VISIBLE_U = (0.50, 0.86)
VISIBLE_V = (0.10, 0.90)


def project(point, pinch_pos, R_pinch, T_pinch_cam, k):
    """Return the (u, v) px and depth (m) of a pelvis-frame `point` in a pinch pose's camera."""
    R_cam = R_pinch @ T_pinch_cam[:3, :3]
    cam = np.asarray(pinch_pos, dtype=float) + R_pinch @ T_pinch_cam[:3, 3]
    p = R_cam.T @ (np.asarray(point, dtype=float) - cam)
    return k[0] * p[0] / p[2] + k[2], k[4] * p[1] / p[2] + k[5], p[2]


def aim_error(point, pose, T_pinch_cam, k, size):
    """
    Return how far `point` lands from AIM_PIXEL in `pose`'s camera, in image fractions.

    `pose`: a posture entry (x, y, z, qx, qy, qz, qw), pelvis frame. Infinite when the
    point falls outside VISIBLE_U / VISIBLE_V or behind the camera.
    """
    u, v, d = project(point, pose[:3], quat_to_rot(*pose[3:]), T_pinch_cam, k)
    fu, fv = u / size[0], v / size[1]
    if d <= 0.0 or not (VISIBLE_U[0] <= fu <= VISIBLE_U[1]
                        and VISIBLE_V[0] <= fv <= VISIBLE_V[1]):
        return float('inf')
    return float(np.hypot(fu - AIM_PIXEL[0], fv - AIM_PIXEL[1]))


def arm_order(point, arms=ARMS):
    """Return `arms` in the order to aim with: the arm on the point's side first."""
    first = 'left' if float(point[1]) >= 0.0 else 'right'
    return sorted(arms, key=lambda a: a != first)


def aimed_candidates(point, poses, error):
    """
    Return the (arm, pose) tries in order: every pose that sees the point.

    `poses`: arm -> its look poses; `error(arm, pose)`: aim_error for that arm's camera.
    The arms in arm_order(), within an arm the poses by ascending error; poses with an
    infinite error are left out.
    """
    tries = []
    for arm in arm_order(point, list(poses)):
        scored = sorted((error(arm, p), i, p) for i, p in enumerate(poses[arm]))
        tries += [(arm, p) for e, _, p in scored if np.isfinite(e)]
    return tries
