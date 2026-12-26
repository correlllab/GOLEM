"""
Find what a short straight walk of the base would bring the body into (pure, no ROS).

/skill/step's clearances look straight ahead, straight behind and straight beside. A move that goes
back and to the side at once, or turns, sweeps places none of them sees. Here the body's outline is
moved along the whole way and compared with the map's occupied cells.

Frames: base_footprint where the way begins (x forward, y left, z up from the floor), m and rad.
"""

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np

# m and rad between the poses the outline is set to along the way
SWEEP_M = 0.02
SWEEP_RAD = 0.05
# m a cell must come nearer to the outline than it is at the start to count: what the body only
# leaves behind, as the table it steps back from, blocks nothing
NEARER_M = 0.02


@dataclass(frozen=True)
class Outline:
    """Hold how far (m) the body reaches ahead of, behind, left and right of the pelvis."""

    ahead: float
    behind: float
    left: float
    right: float

    def grown(self, clearance):
        """Return the outline with `clearance` (m) more behind and beside; ahead as it is."""
        return Outline(self.ahead, self.behind + clearance, self.left + clearance,
                       self.right + clearance)


class Hit(NamedTuple):
    """Hold the first cell (x, y, z) on a way, the last pose (x, y, yaw) free of any, all cells."""

    cell: tuple
    free: tuple
    cells: tuple


def arms_outline(ahead, behind, beside, elbows, size):
    """
    Return the Outline of the arms and the torso.

    `elbows`: the left and the right elbow's (x, y), or None for one that is not known, which
    counts as reaching `behind` and `beside`; `size`: m the arm reaches past the elbow's frame.
    """
    left, right = elbows
    return Outline(
        ahead, max(behind if e is None else size - e[0] for e in elbows),
        beside if left is None else size + left[1],
        beside if right is None else size - right[1])


def poses_along(way):
    """Return (N, 3) poses (x, y, yaw) along the straight pieces from the start through `way`."""
    out, last = [np.zeros((1, 3))], np.zeros(3)
    for point in way:
        point = np.asarray(point, dtype=float)
        delta = point - last
        n = max(1, math.ceil(max(math.hypot(delta[0], delta[1]) / SWEEP_M,
                                 abs(delta[2]) / SWEEP_RAD)))
        out.append(last + delta * (np.arange(1, n + 1) / n)[:, None])
        last = point
    return np.concatenate(out)


def signed_gaps(xy, poses, outline):
    """Return (poses, cells) the m from each cell to the outline there, negative inside it."""
    c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
    dx, dy = xy[None, :, 0] - poses[:, None, 0], xy[None, :, 1] - poses[:, None, 1]
    x, y = c * dx + s * dy, -s * dx + c * dy
    over_x = np.maximum(x - outline.ahead, -outline.behind - x)
    over_y = np.maximum(y - outline.left, -outline.right - y)
    outside = np.hypot(np.maximum(over_x, 0.0), np.maximum(over_y, 0.0))
    return np.where(outside > 0.0, outside, np.maximum(over_x, over_y))


def cell_in_the_way(points, way, legs, arms, split_z, offset=0.0):
    """
    Return the Hit of the first cell the body would be brought into on the way, or None.

    `points`: (N, 3) occupied cell centres, those of the floor left out; `way`: the poses
    (dx, dy, dyaw) the base goes through one after another in straight lines; `legs`, `arms`: the
    Outline below and above `split_z`; `offset`: m a cell starts nearer than its centre. A cell
    inside the outline at the start counts only where the way takes the body deeper into it.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    poses = poses_along(way)
    first, cells = None, []
    for outline, part in ((legs, points[points[:, 2] < split_z]),
                          (arms, points[points[:, 2] >= split_z])):
        reach = offset + math.hypot(max(outline.ahead, outline.behind),
                                    max(outline.left, outline.right))
        near = part[np.hypot(part[:, 0], part[:, 1])
                    <= reach + np.hypot(poses[:, 0], poses[:, 1]).max()]
        if len(near) == 0:
            continue
        gaps = signed_gaps(near, poses, outline) - offset
        hit = (gaps < 0.0) & (gaps < gaps[0] - NEARER_M)
        at = np.flatnonzero(hit.any(axis=1))
        cells += [tuple(float(v) for v in cell) for cell in near[hit.any(axis=0)]]
        if len(at) and (first is None or at[0] < first[0]):
            first = at[0], near[np.where(hit[at[0]], gaps[at[0]], np.inf).argmin()]
    if first is None:
        return None
    # the start itself is never a hit, so there is a pose before the first one
    return Hit(tuple(float(v) for v in first[1]), tuple(float(v) for v in poses[first[0] - 1]),
               tuple(cells))
