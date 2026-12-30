"""
Check and measure the workspace polygon that bounds where the robot may drive.

A Workspace is a simple polygon in the map frame with the robot's footprint and the stop
margin: the m kept free between the footprint and the edge, so a robot that starts to stop
there comes to rest inside. Three limits follow from it, from the edge inwards:

  the footprint's    the footprint stays stop_margin inside; past it the drive is stopped
  the controller's   BUFFER further in, a keepout in the local costmap. In practice it holds
                     the robot's centre and not the footprint: MPPI checks the footprint only
                     where the centre's own cell has a cost, and nothing inflates a keepout
  the planner's      the footprint's radius further in, a keepout for the robot's centre in
                     the global costmap, whose planner looks at the centre's cell alone. It
                     is what leaves the footprint room at every heading

No ROS here: golem_slam's workspace_node publishes the masks and the state, and other
packages read the state (from_json) and ask fits() with the same code.
"""
from dataclasses import dataclass
import json
import math

import numpy as np

# m between the controller's limit and where the drive is stopped
BUFFER = 0.10
# cells of the keepout masks (nav_msgs/OccupancyGrid): forbidden, and no say (Nav2's
# KeepoutFilter leaves such a cell as the other layers have it; 0 would clear unknown space)
FORBIDDEN, NO_SAY = 100, -1
# m of forbidden cells around the polygon: wide enough that no path crosses it
MASK_BORDER = 2.0
# m round a robot past the planner's limit that stay open: covers its cell of the costmap
START_RADIUS = 0.1


def _segments(polygon):
    """Return a polygon's edges as (n, 2) starts and (n, 2) ends."""
    return polygon, np.roll(polygon, -1, axis=0)


def _crosses(a0, a1, b0, b1):
    """Return whether segments a and b meet, touching and overlap included."""
    def side(p, q, r):
        """Return the sign of r's side of the line p-q, 0 on it."""
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 0 if abs(v) < 1e-12 else math.copysign(1, v)

    def within(p, q, r):
        """Return whether r, on the line p-q, lies between p and q."""
        return (min(p[0], q[0]) <= r[0] <= max(p[0], q[0])
                and min(p[1], q[1]) <= r[1] <= max(p[1], q[1]))

    d1, d2 = side(b0, b1, a0), side(b0, b1, a1)
    d3, d4 = side(a0, a1, b0), side(a0, a1, b1)
    if d1 != d2 and d3 != d4:
        return True
    return ((d1 == 0 and within(b0, b1, a0)) or (d2 == 0 and within(b0, b1, a1))
            or (d3 == 0 and within(a0, a1, b0)) or (d4 == 0 and within(a0, a1, b1)))


def contains(polygon, x, y):
    """Return, per point (x, y arrays, m), whether it is inside polygon (even-odd rule)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    inside = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(*_segments(polygon)):
        if y0 != y1:
            inside ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return inside


def edge_distance(polygon, x, y):
    """Return each point's distance (m) to the nearest edge of polygon."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    nearest = np.full(np.broadcast(x, y).shape, np.inf)
    for (x0, y0), (x1, y1) in zip(*_segments(polygon)):
        dx, dy = x1 - x0, y1 - y0
        length2 = dx * dx + dy * dy
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / length2, 0.0, 1.0) if length2 else 0.0
        nearest = np.minimum(nearest, np.hypot(x - x0 - t * dx, y - y0 - t * dy))
    return nearest


def polygon_error(points):
    """Return why points ([[x, y], ...], m) are not a polygon to drive in, or ''."""
    try:
        polygon = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return 'its points are not all numbers'
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        return f'it needs at least 3 [x, y] points, not {len(points)}'
    if not np.all(np.isfinite(polygon)):
        return 'a point is not finite'
    starts, ends = _segments(polygon)
    if np.any(np.hypot(*(ends - starts).T) < 0.01):
        return 'two neighbouring points are the same'
    n = len(polygon)
    for i in range(n):
        for j in range(i + 1, n):
            if j - i in (1, n - 1):
                continue
            if _crosses(starts[i], ends[i], starts[j], ends[j]):
                return f'edges {i + 1} and {j + 1} cross'
    if abs(np.sum(starts[:, 0] * ends[:, 1] - ends[:, 0] * starts[:, 1])) < 1e-6:
        return 'its points are on one line'
    return ''


@dataclass(frozen=True)
class Workspace:
    """Hold a valid polygon (map frame), the footprint (robot frame) and the margin, all m."""

    polygon: np.ndarray
    footprint: np.ndarray
    stop_margin: float

    def __post_init__(self):
        """Check the values; ValueError says what is wrong."""
        error = polygon_error(self.polygon)
        if error:
            raise ValueError(f'the polygon is not valid: {error}')
        if not (math.isfinite(self.stop_margin) and self.stop_margin >= 0.0):
            raise ValueError(f'the stop margin must be finite and not negative: '
                             f'{self.stop_margin}')
        error = polygon_error(self.footprint)
        if error:
            raise ValueError(f'the footprint is not valid: {error}')
        object.__setattr__(self, 'polygon', np.asarray(self.polygon, dtype=float))
        object.__setattr__(self, 'footprint', np.asarray(self.footprint, dtype=float))

    @property
    def radius(self):
        """Return the distance (m) from the robot's origin to its footprint's far corner."""
        return float(np.hypot(*self.footprint.T).max())

    @property
    def centre_margin(self):
        """Return how far (m) inside the edge the planner keeps the robot's centre."""
        return self.stop_margin + BUFFER + self.radius

    def clearance(self, x, y, yaw):
        """Return the m between the footprint at a pose and the edge; negative when outside."""
        c, s = math.cos(yaw), math.sin(yaw)
        placed = self.footprint @ np.array([[c, s], [-s, c]]) + (x, y)
        corners = edge_distance(self.polygon, *placed.T)
        out = ~contains(self.polygon, *placed.T)
        if np.any(out):
            return -float(corners[out].max())
        for a0, a1 in zip(*_segments(placed)):
            for b0, b1 in zip(*_segments(self.polygon)):
                if _crosses(a0, a1, b0, b1):
                    return -0.0
        # the corners are inside and no edges meet, so the nearest points include a corner
        return float(min(corners.min(), edge_distance(placed, *self.polygon.T).min()))

    def fits(self, x, y, yaw, start=None, step=0.05):
        """
        Return (True, '') when the footprint may be at a pose (map, m and rad), or (False, why).

        With start, (x, y, yaw), the straight move from there is checked every `step` m (and
        0.1 rad) as well. A start already past the margin allows a move that never brings the
        footprint nearer the edge, so the robot can get back in.
        """
        poses, floor = [(x, y, yaw)], self.stop_margin
        if start is not None:
            turn = math.atan2(math.sin(yaw - start[2]), math.cos(yaw - start[2]))
            n = max(1, math.ceil(max(math.hypot(x - start[0], y - start[1]) / step,
                                     abs(turn) / 0.1)))
            poses = [(start[0] + (x - start[0]) * k / n, start[1] + (y - start[1]) * k / n,
                      start[2] + turn * k / n) for k in range(1, n + 1)]
            floor = min(floor, self.clearance(*start))
        for pose in poses:
            clearance = self.clearance(*pose)
            if clearance < floor - 1e-6:
                return False, (
                    f'at ({pose[0]:.2f}, {pose[1]:.2f}) the footprint would be '
                    + (f'{-clearance:.2f} m outside the workspace' if clearance <= 0.0 else
                       f'{clearance:.2f} m from its edge, less than the {self.stop_margin:.2f} '
                       'm it needs to stop'))
            # on the way back in, the ground gained may not be given up again
            floor = max(floor, min(self.stop_margin, clearance))
        return True, ''

    def mask(self, margin, resolution, start=None):
        """
        Return ((x0, y0) m, HxW int8 rows y): the cells less than margin m inside are FORBIDDEN.

        The others are NO_SAY. The mask reaches MASK_BORDER past the polygon. `start`: the
        robot's (x, y) when it stands less than margin m inside. A way back in is left open
        there: the START_RADIUS round it, and up to the nearest free cell those that are no
        nearer the edge than the robot is.
        """
        low = np.floor((self.polygon.min(axis=0) - MASK_BORDER) / resolution)
        size = np.ceil((self.polygon.max(axis=0) + MASK_BORDER) / resolution) - low
        x = (low[0] + np.arange(int(size[0])) + 0.5) * resolution
        y = (low[1] + np.arange(int(size[1])) + 0.5) * resolution
        x, y = np.meshgrid(x, y)
        inside, distance = contains(self.polygon, x, y), edge_distance(self.polygon, x, y)
        free = inside & (distance >= margin)
        if start is not None and free.any():
            away = np.hypot(x - start[0], y - start[1])
            here = float(edge_distance(self.polygon, np.array([start[0]]),
                                       np.array([start[1]]))[0])
            free |= inside & (away <= away[free].min() + START_RADIUS) & (
                (distance >= here) | (away <= START_RADIUS))
        return tuple(low * resolution), np.where(free, NO_SAY, FORBIDDEN).astype(np.int8)


@dataclass(frozen=True)
class WorkspaceState:
    """
    Hold what workspace_node says: whether the robot may search, and in what.

    ready: the workspace is confirmed and nothing has put it in doubt; reason: why it is not
    ready; workspace: the bounds in force, also while not ready after a map jump, or None;
    stopped: why a drive was stopped a moment ago, or cannot go on where it is, or '';
    arms_block: whether that is where the arms are, which ends a drive to any other goal too.
    """

    ready: bool
    reason: str
    workspace: Workspace = None
    stopped: str = ''
    arms_block: bool = False

    def to_json(self):
        """Return the state as the text workspace_node publishes."""
        w = self.workspace
        return json.dumps({
            'ready': self.ready, 'reason': self.reason, 'stopped': self.stopped,
            'arms_block': self.arms_block,
            'workspace': None if w is None else {
                'polygon': w.polygon.tolist(), 'footprint': w.footprint.tolist(),
                'stop_margin': w.stop_margin}})

    @classmethod
    def from_json(cls, text):
        """Return the state in text; a text that is not one gives a state that is not ready."""
        try:
            given = json.loads(text)
            workspace = given['workspace']
            return cls(given['ready'] is True and workspace is not None, str(given['reason']),
                       None if workspace is None else Workspace(**workspace),
                       str(given['stopped']), given.get('arms_block') is True)
        except (ValueError, TypeError, KeyError) as error:
            return cls(False, f'the workspace state cannot be read: {error}')
