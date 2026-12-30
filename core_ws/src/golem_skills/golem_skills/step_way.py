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
# m a cell of the map reaches above and below its centre
CELL_HALF_M = 0.05
# m to the side of a hand's or an arm's middle what is mapped lower counts as under it
UNDER_M = 0.10
# m more round a hand that may hold something nobody measured
HELD_UNKNOWN_M = 0.15
# m added to what was measured: a camera sees one side, and the grip can slip
HELD_SPARE_M = 0.03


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
    """Hold the first cell (x, y, z) on a way and the last pose (x, y, yaw) free of any."""

    cell: tuple
    free: tuple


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


def hand_radius(size, empty, reach):
    """
    Return the m a hand and what it holds reach from the pinch point, whichever way it is turned.

    `size`: m the empty hand reaches from there; `empty`: whether the hand surely holds nothing;
    `reach`: m the held object was measured to reach from the pinch point, or None.
    """
    if empty:
        return size
    if reach is None:
        return size + HELD_UNKNOWN_M
    return max(size, reach + HELD_SPARE_M)


def arm_balls(line, size, radius, full=False):
    """
    Return (N, 5) balls (x, y, z, radius, low) that cover an arm along `line` and what it holds.

    `line`: the (x, y, z) of the shoulder, the joints after it and the pinch point last;
    `size`: m the arm reaches past that line; `radius`: the hand's (hand_radius); `full`: whether
    it may hold something. `low`: m something may hang below a ball's middle, 0.0 but for a full
    hand, whose object may hang as far down as it reaches.
    """
    line = [np.asarray(p, dtype=float) for p in line]
    balls = []
    for a, b in zip(line, line[1:]):
        n = max(1, math.ceil(np.linalg.norm(b - a) / size))
        balls.extend((*(a + (b - a) * k / n), size, 0.0) for k in range(n))
    balls.append((*line[-1], radius, radius if full else 0.0))
    return np.array(balls)


def ball_gaps(points, poses, balls, leaves=False):
    """
    Return (poses, points) the level m from each cell to the nearest ball at its height, or inf.

    SAFETY: a cell counts CELL_HALF_M up and down from its centre, for it is taken by whatever is
    in it. A surface a ball is over at the start does not count for that ball, nor does anything
    mapped as low: it already clears that height, and a hand held over a table must be able to
    draw back over it. For something held that is only the cell straight below it: it may hang
    beside a block, as low as the block's foot. What stands higher than that surface counts,
    except with `leaves`, on a step straight back: there only what reaches the ball's middle
    does, or as low as something in the hand may hang. A robot at a table must be able to step
    away with its empty hands over what lies there, but not drag an object through it.
    """
    x, y, z = points.T
    over = balls[None, :, 2] - z[:, None]
    beside = np.where(balls[:, 4] > 0.0, CELL_HALF_M * math.sqrt(2.0), UNDER_M)
    under = (np.hypot(x[:, None] - balls[None, :, 0], y[:, None] - balls[None, :, 1])
             <= beside[None, :]) & (over > CELL_HALF_M)
    surface = np.where(under, z[:, None], -np.inf).max(axis=0)
    away = np.maximum(np.abs(over) - CELL_HALF_M, 0.0)
    near = (away < balls[None, :, 3]) & (z[:, None] > surface[None, :])
    if leaves:
        near &= over <= balls[None, :, 4] + CELL_HALF_M
    wide = np.sqrt(np.maximum(balls[None, :, 3] ** 2 - away ** 2, 0.0))
    c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
    bx = poses[:, 0][:, None] + c * balls[None, :, 0] - s * balls[None, :, 1]
    by = poses[:, 1][:, None] + s * balls[None, :, 0] + c * balls[None, :, 1]
    gaps = np.hypot(x[None, :, None] - bx[:, None, :], y[None, :, None] - by[:, None, :]) - wide
    return np.where(near[None], gaps, np.inf).min(axis=2)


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


def cell_in_the_way(points, way, legs, arms, split_z, offset=0.0, balls=None,
                    ball_clearance=0.0, top_z=math.inf, leaves=False):
    """
    Return the Hit of the first cell the body would be brought into on the way, or None.

    `points`: (N, 3) occupied cell centres, those of the floor left out; `way`: the poses
    (dx, dy, dyaw) the base goes through one after another in straight lines; `legs`, `arms`: the
    Outline below and above `split_z`; `offset`: m a cell starts nearer than its centre;
    `balls`: arm_balls() of both arms, None without; `ball_clearance`: m kept from them to the
    side; `top_z`: m from which up only the balls count; `leaves`: as ball_gaps has
    it. A cell inside the body at the start counts only where the way takes the body deeper into
    it.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    poses = poses_along(way)
    travel = np.hypot(poses[:, 0], poses[:, 1]).max()
    checks = []
    low = points[:, 2] < split_z
    for outline, part in ((legs, points[low]), (arms, points[~low & (points[:, 2] < top_z)])):
        reach = offset + math.hypot(max(outline.ahead, outline.behind),
                                    max(outline.left, outline.right))
        near = part[np.hypot(part[:, 0], part[:, 1]) <= reach + travel]
        if len(near):
            checks.append((near, signed_gaps(near, poses, outline)))
    if balls is not None and len(balls):
        reach = offset + ball_clearance + (np.hypot(balls[:, 0], balls[:, 1]) + balls[:, 3]).max()
        near = points[np.hypot(points[:, 0], points[:, 1]) <= reach + travel]
        if len(near):
            checks.append((near, ball_gaps(near, poses, balls, leaves) - ball_clearance))
    first = None
    for near, gaps in checks:
        gaps = gaps - offset
        hit = (gaps < 0.0) & (gaps < gaps[0] - NEARER_M)
        at = np.flatnonzero(hit.any(axis=1))
        if len(at) and (first is None or at[0] < first[0]):
            first = at[0], near[np.where(hit[at[0]], gaps[at[0]], np.inf).argmin()]
    if first is None:
        return None
    # the start itself is never a hit, so there is a pose before the first one
    return Hit(tuple(float(v) for v in first[1]), tuple(float(v) for v in poses[first[0] - 1]))
