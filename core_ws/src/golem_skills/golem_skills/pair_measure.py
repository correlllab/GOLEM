"""
Measure a held block against its place target in one head-camera frame (place's pair correction).

At the pre-release pose the head camera sees the target's top face whole when the target
stands far enough ahead (PAIR_MIN_TARGET_X_M), and of the held block only the side faces
toward it: the palm hides its top. So the target's centre is the midpoint of its top face's
extents, and the held block's is placed from its visible side faces and the block's size.
Both come from one frame, so the camera's error is common to them and cancels in their
difference. Points are (N, 3) arrays in the pelvis frame (x forward, z up), metres.

This module imports no ROS package.
"""

import math

import numpy as np

# m: the most a pair correction may move the release; more is a misdetection
PAIR_MAX_CORRECTION_M = 0.03
# m: the pelvis-frame x of the target's top below which the head does not see it whole at
# the pre-release pose (the image's bottom edge, the held block and the hand hide it; a
# geometry check of the H1-2 head camera over the Blocks table at pitch 70-80 deg)
PAIR_MIN_TARGET_X_M = 0.43
# m: (least, most) span of a whole face of a 5 cm block seen from any yaw: under the least
# it is cut (by the image edge or what stands in front of it), over the most it is not one block
PAIR_FACE_SPAN_M = (0.04, 0.075)
# m: points within this of the top (TOP_PERCENTILE of z) are the top face; the near side
# faces' upper rows inside the band shift the extents' midpoint toward the camera
PAIR_TOP_BAND_M = 0.005
# percentile of z taken as the top's height, and of the extents (and 100 minus it)
TOP_PERCENTILE = 95.0
EXTENT_PCT = 1.0
# points a face needs to be measured
PAIR_MIN_POINTS = 20


def top_centre(cloud):
    """
    Return (xy centre of the top face, None) of a target's cloud, or (None, why).

    The top face is the points within PAIR_TOP_BAND_M of the cloud's top; its centre is
    the midpoint of their x and y extents, which is the face's centre for a whole square
    face at any yaw. A face whose x or y span is outside PAIR_FACE_SPAN_M is refused.
    """
    if cloud is None or len(cloud) < PAIR_MIN_POINTS:
        return None, 'too few target points'
    pts = np.asarray(cloud, dtype=float)
    top = np.percentile(pts[:, 2], TOP_PERCENTILE)
    face = pts[pts[:, 2] >= top - PAIR_TOP_BAND_M]
    if len(face) < PAIR_MIN_POINTS:
        return None, f'{len(face)} top-face points'
    lo = np.percentile(face[:, :2], EXTENT_PCT, axis=0)
    hi = np.percentile(face[:, :2], 100.0 - EXTENT_PCT, axis=0)
    span = hi - lo
    if np.any(span < PAIR_FACE_SPAN_M[0]) or np.any(span > PAIR_FACE_SPAN_M[1]):
        return None, f'top face spans {span[0] * 100:.1f} x {span[1] * 100:.1f} cm: not whole'
    return 0.5 * (lo + hi), None


def side_centre(cloud, camera_xy):
    """
    Return (xy centre, None) of a held block from its camera-facing side faces, or (None, why).

    `camera_xy`: the camera's pelvis-frame x, y. In a frame turned so u points from the
    camera toward the block, the visible faces span the block's whole silhouette across
    (v), whose midpoint is the centre's v; the nearest point along u is the near corner
    or face, and the centre lies half the silhouette's width behind it (exact for a square
    footprint at any yaw). A silhouette outside PAIR_FACE_SPAN_M is refused.
    """
    if cloud is None or len(cloud) < PAIR_MIN_POINTS:
        return None, 'too few held-block points'
    pts = np.asarray(cloud, dtype=float)[:, :2]
    d = np.median(pts, axis=0) - np.asarray(camera_xy, dtype=float)[:2]
    a = math.atan2(d[1], d[0])
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, -s], [s, c]])            # pelvis <- view
    uv = pts @ R                                # rows: R.T @ p
    lo = np.percentile(uv, EXTENT_PCT, axis=0)
    hi = np.percentile(uv, 100.0 - EXTENT_PCT, axis=0)
    width = hi[1] - lo[1]
    if not PAIR_FACE_SPAN_M[0] <= width <= PAIR_FACE_SPAN_M[1]:
        return None, f'held block silhouette {width * 100:.1f} cm wide: cut or not one block'
    centre_uv = np.array([lo[0] + 0.5 * width, 0.5 * (lo[1] + hi[1])])
    return R @ centre_uv, None


def pair_correction(target_xy, held_xy, aim_shift_xy=(0.0, 0.0)):
    """
    Return ((dx, dy) to move the release by, None) or (None, why) when it is implausible.

    The plan holds the block's centre over the target's top centre plus `aim_shift_xy`
    (the tower bias); the correction is what moves the measured held centre there, at
    most PAIR_MAX_CORRECTION_M.
    """
    c = (np.asarray(target_xy, dtype=float) + np.asarray(aim_shift_xy, dtype=float)
         - np.asarray(held_xy, dtype=float))
    n = float(np.linalg.norm(c))
    if n > PAIR_MAX_CORRECTION_M:
        return None, (f'a correction of {n * 100:.1f} cm is past '
                      f'{PAIR_MAX_CORRECTION_M * 100:.0f} cm')
    return c, None
