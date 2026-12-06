"""
Place a hand camera so a remembered point falls in the unoccluded part of its image.

aimed_pinch_position() solves where the arm's pinch frame goes, at a fixed orientation
(the profile's look orientation), for the point to project at AIM_PIXEL (fractions of
the image width and height) at a range of `depth` along the optical axis. The H1-2's
Magpie finger links hide the image's columns left of about 0.5 and right of about 0.86
of its width (measured on the RoboCasa hand cameras, 256 px wide: u < 127 and u > 220),
so AIM_PIXEL sits in the middle of the band between them. aimed_candidates() orders the
tries: each depth of AIM_DEPTHS_M for the arm on the point's side, then for the other.

This module imports no ROS package.
"""

import numpy as np

from .robots import ARMS


# (u, v) as fractions of the image's width and height: the middle of the band the
# fingers leave visible, so a point off by up to target_memory.AIM_MARGIN_M at the first
# depth still lands in it (45 px of 256 at fx 231 px and 0.30 m is 5.8 cm)
AIM_PIXEL = (0.68, 0.50)
# m along the optical axis from the camera to the point, in the order tried: about 38 px
# per 5 cm cube edge at the first (fx 231 px), resolved well by SAM and the depth; the
# others for when the IK does not reach it
AIM_DEPTHS_M = (0.30, 0.26, 0.34)


def pixel_ray(k, size, pixel):
    """Return the optical-frame ray (x, y, 1) through `pixel` (fractions of `size`, w x h)."""
    fx, cx, fy, cy = k[0], k[2], k[4], k[5]
    u, v = pixel[0] * size[0], pixel[1] * size[1]
    return np.array([(u - cx) / fx, (v - cy) / fy, 1.0])


def aimed_pinch_position(point, R_pinch, T_pinch_cam, k, size, depth, pixel=AIM_PIXEL):
    """
    Return the pinch frame's position (pelvis, m) that puts `point` at `pixel` at `depth`.

    `point`: (x, y, z) pelvis frame, m; `R_pinch`: 3x3 pinch-frame orientation in the
    pelvis frame; `T_pinch_cam`: 4x4 camera optical frame in the pinch frame; `k`: the
    camera's row-major intrinsics; `size`: (width, height) px.
    """
    R_cam = R_pinch @ T_pinch_cam[:3, :3]
    cam = np.asarray(point, dtype=float) - R_cam @ (depth * pixel_ray(k, size, pixel))
    return cam - R_pinch @ T_pinch_cam[:3, 3]


def project(point, pinch_pos, R_pinch, T_pinch_cam, k):
    """Return the (u, v) px and depth (m) of a pelvis-frame `point` in the camera."""
    R_cam = R_pinch @ T_pinch_cam[:3, :3]
    cam = np.asarray(pinch_pos, dtype=float) + R_pinch @ T_pinch_cam[:3, 3]
    p = R_cam.T @ (np.asarray(point, dtype=float) - cam)
    return k[0] * p[0] / p[2] + k[2], k[4] * p[1] / p[2] + k[5], p[2]


def arm_order(point, arms=ARMS):
    """Return `arms` in the order to aim with: the arm on the point's side first."""
    first = 'left' if float(point[1]) >= 0.0 else 'right'
    return sorted(arms, key=lambda a: a != first)


def aimed_candidates(point, arms=ARMS, depths=AIM_DEPTHS_M):
    """Return the (arm, depth) tries in order: every depth on one arm, then the other."""
    return [(arm, d) for arm in arm_order(point, arms) for d in depths]
