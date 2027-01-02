"""
Predict where a remembered object lies in a camera picture, and check what is found there.

A name does not say which of two like objects is meant, the place where one was seen does.
target_memory keeps the corners of the box around an object's points; project_box puts them
into any camera's picture as the pixel box SAM gets beside the name, and same_object_place
says whether the points found with it are that object's. The box is kept tight: SAM's
answer is chosen by its overlap with it (model_server.mask_choice).
"""

import numpy as np

from .grasp_synthesis.common import robust_extents
from .target_memory import AIM_MARGIN_M


# m, a corner nearer the camera than this has no useful projection
MIN_CORNER_DEPTH_M = 0.05
# least part of the projected box inside the picture; SAM's mask is cut by the same edge, but
# a sliver says little about what it belongs to
MIN_IN_PICTURE = 0.25
# an object found is at most this many times as long as remembered. A camera above sees the
# top of what one in front saw the side of, so a found object may look smaller; one much
# larger has taken in its support or its neighbour
MAX_GROWTH = 2.0


def cloud_corners(cloud, bottom_z=None):
    """
    Return the (8, 3) corners of the axis-aligned box around an (N, 3) z-up cloud, m.

    Its robust extents; down to `bottom_z` where the support under the object is known.
    """
    lo, hi = robust_extents(np.asarray(cloud, dtype=float))
    if bottom_z is not None:
        lo[2] = min(lo[2], bottom_z)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                     for z in (lo[2], hi[2])])


def corners_size(corners):
    """Return the (3,) edge lengths of cloud_corners' box in any frame, m, x, y and z edge."""
    c = np.asarray(corners, dtype=float)
    return np.array([np.linalg.norm(c[4] - c[0]), np.linalg.norm(c[2] - c[0]),
                     np.linalg.norm(c[1] - c[0])])


def project_box(corners, k, width, height):
    """
    Return the pixel [x1, y1, x2, y2] around (8, 3) optical-frame corners, or None.

    `k`: the intrinsics, row by row. Clipped to the picture; None when a corner is not in
    front of the camera or less than MIN_IN_PICTURE of the box lies in the picture.
    """
    c = np.asarray(corners, dtype=float)
    if c[:, 2].min() < MIN_CORNER_DEPTH_M:
        return None
    u, v = k[0] * c[:, 0] / c[:, 2] + k[2], k[4] * c[:, 1] / c[:, 2] + k[5]
    whole = np.array([u.min(), v.min(), u.max(), v.max()])
    box = np.clip(whole, 0.0, [width, height, width, height])
    wide, high = box[2] - box[0], box[3] - box[1]
    if wide * high < MIN_IN_PICTURE * (whole[2] - whole[0]) * (whole[3] - whole[1]):
        return None
    return [float(b) for b in box] if wide > 0.0 and high > 0.0 else None


def where_outside(corners, k, width, height):
    """
    Return where (8, 3) optical-frame corners without a project_box lie: 'below the picture'.

    `k`, `width`, `height`: as in project_box. By the corners' middle, in the picture's own
    directions, whichever way the camera is turned.
    """
    c = np.asarray(corners, dtype=float)
    if c[:, 2].min() < MIN_CORNER_DEPTH_M:
        return 'behind the camera or too near it'
    x, y, z = c.mean(axis=0)
    u, v = k[0] * x / z + k[2], k[4] * y / z + k[5]
    sides = [word for word, beyond in (('above', v < 0.0), ('below', v > height),
                                       ('left of', u < 0.0), ('right of', u > width)) if beyond]
    return f'{" and ".join(sides)} the picture' if sides else 'cut by the edge of the picture'


def same_object_place(cloud, corners):
    """
    Return None when an (N, 3) cloud can be the object at `corners` (same frame), else why not.

    Its centre may lie off by the drift of the world frame (AIM_MARGIN_M) and by half the
    object, since each camera sees another side; it is at most MAX_GROWTH times as long.
    """
    longest = float(corners_size(corners).max())
    lo, hi = robust_extents(np.asarray(cloud, dtype=float))
    off = float(np.linalg.norm(0.5 * (lo + hi) - np.mean(corners, axis=0)))
    if off > AIM_MARGIN_M + 0.5 * longest:
        return f'what fits lies {off * 100:.0f} cm from there'
    found = float((hi - lo).max())
    if found > MAX_GROWTH * longest + AIM_MARGIN_M:
        return f'what fits is {found * 100:.0f} cm long, not {longest * 100:.0f}'
    return None
