"""
Find which way an object's surface faces, from its depth points.

surface_axes() fits a plane to the points around one spot. A caller pushes or pulls along
its x axis (skills/locate.py returns it).

This module imports no ROS package.
"""

import math

import numpy as np

# m around the spot whose points are fitted: a drawer front or a fridge handle fills it, and a
# hand camera puts hundreds of points in it at look distance
PATCH_RADIUS_M = 0.03
MIN_PATCH_POINTS = 30
# m: a patch whose narrower side spreads less (standard deviation; a strip 17 mm wide) says
# nothing about the tilt around its long side
MIN_SPREAD_M = 0.005
# rad: a direction less sure than this is not given; an edge or a tight curve gives more
MAX_ERROR_RAD = 0.2


def surface_axes(points, spot, camera):
    """
    Return ((3x3 rotation, error in rad), None) of the surface at `spot`, or (None, why).

    `points` (N, 3), `spot` and `camera`, where the points were seen from, are in m in one
    frame whose z points up. The rotation's columns are the axes: x straight out of the
    surface toward the camera, z as near up as x allows (on a level surface: straight ahead,
    the frame's x). The error is how far the points stray from the plane over how far they
    spread in it: one standard deviation of x's direction.
    """
    points = np.asarray(points, dtype=float)
    away = np.linalg.norm(points - np.asarray(spot, dtype=float), axis=1)
    # the middle of a curved object's points lies behind its surface: start from the surface
    start = points[np.argmin(away)]
    patch = points[np.linalg.norm(points - start, axis=1) <= PATCH_RADIUS_M]
    if len(patch) < MIN_PATCH_POINTS:
        return None, f'only {len(patch)} depth points there'
    middle = patch.mean(axis=0)
    _, sizes, axes = np.linalg.svd(patch - middle, full_matrices=False)
    stray, spread = sizes[2] / math.sqrt(len(patch)), sizes[1] / math.sqrt(len(patch))
    if spread < MIN_SPREAD_M:
        return None, 'the surface there is too narrow'
    error = math.atan2(stray, spread)
    if error > MAX_ERROR_RAD:
        return None, f'the surface there is not flat ({math.degrees(error):.0f} deg unsure)'
    x = axes[2]
    if x @ (np.asarray(camera, dtype=float) - middle) < 0.0:
        x = -x
    up = np.array([0.0, 0.0, 1.0])
    if abs(x @ up) > math.cos(MAX_ERROR_RAD):
        # up would turn with the noise of x
        up = np.array([1.0, 0.0, 0.0])
    z = up - (up @ x) * x
    z /= np.linalg.norm(z)
    return (np.stack([x, np.cross(z, x), z], axis=1), error), None
