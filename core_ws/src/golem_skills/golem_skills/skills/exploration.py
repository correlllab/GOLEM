"""
Choose where to stand next so that the head camera sees all the space the robot can reach.

What is to be seen (targets) is the floor of /map that is free, inside the workspace and
connected to the robot, and the obstacle cells that border it: a counter's front stands for
what is on the counter. golem_object_memory's observed grid says what a recorded frame
showed. Where the map ends in reachable space (a frontier) the robot goes near enough to
extend it, so space not mapped yet becomes a target in turn.

A viewpoint is worth the area it would newly show over the time to get there, more so where
the visual memory's frames look like the object's surroundings (relevance).

Cells a viewpoint should have shown twice and did not are given up, so the search ends.

No ROS here. x, y in m and yaw in rad in the map frame, angles anticlockwise.
"""

from collections import namedtuple
from dataclasses import dataclass
import math

from golem_slam.workspace import contains, edge_distance
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .frontier_explore import (
    cell_centres, EIGHT, footprint_fits, FREE_BELOW, frontier_mask, OCCUPIED_FROM,
    reachable_mask, sample, walkable_mask,
)

# where to stand, the m2 it should newly show, and the (N, 2) ids (TRY_CELL) of the cells to be
# seen from there and of the map edges to be extended
Viewpoint = namedtuple('Viewpoint', 'x y yaw gain cells edges')
# m, side of the cells given up on: /map's own cells move when the map grows
TRY_CELL = 0.10
# m between two rays' samples and rad between rays
RAY_STEP, RAY_ANGLE = 0.05, math.radians(2.5)


@dataclass(frozen=True)
class ExploreSettings:
    """Hold how viewpoints are made and compared; unmeasured on the real robots."""

    # m from the camera: the memory counts up to 3.0, and Nav2 stops up to 0.25 m off
    near: float = 0.7
    far: float = 2.7
    # m: a map edge is extended from here, and stands for this much unknown space behind it
    frontier_range: float = 1.5
    frontier_depth: float = 1.0
    # rad off the image's side: Nav2's heading tolerance costs part of the view
    side_loss: float = 0.10
    # m between the positions tried, and how many headings at each
    spacing: float = 0.4
    headings: int = 12
    # m2: a viewpoint that shows less is not worth a walk
    min_gain: float = 0.15
    # cells of /map: a shorter map edge is noise
    min_frontier: int = 6
    # m/s and rad/s of a walk, and s spent at each viewpoint, for comparing only
    speed: float = 0.25
    turn_rate: float = 0.4
    dwell: float = 10.0
    # how much more a view of the most relevant surroundings is worth than any other
    relevance_weight: float = 1.0
    # m over which a remembered frame's relevance fades
    relevance_range: float = 1.5
    # times a cell may fail to be seen
    max_tries: int = 2
    # m around a viewpoint Nav2 failed to reach
    failed_radius: float = 0.4


def relevance(frames, x, y, yaw, fade, ahead=1.5):
    """
    Return 0..1: how much what is seen from a pose resembles the object's surroundings.

    frames: ((x, y, yaw), score) of the visual memory for the object, the best scored 1 and
    the worst 0. Each counts by the distance (m, faded over `fade`) between the points
    `ahead` m in front of the two poses.
    """
    if len(frames) < 2:
        return 0.0
    scores = np.array([s for _, s in frames], dtype=float)
    if np.ptp(scores) < 1e-9:
        return 0.0
    poses = np.array([p for p, _ in frames], dtype=float)
    seen = poses[:, :2] + ahead * np.stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])), axis=1)
    here = (x + ahead * math.cos(yaw), y + ahead * math.sin(yaw))
    distance = np.hypot(*(seen - here).T)
    weight = (scores - scores.min()) / np.ptp(scores)
    return float(np.max(weight * np.exp(-distance / fade)))


def path_lengths(mask, resolution, row, col):
    """Return the m walked from (row, col) to each cell of mask, inf where there is no way."""
    ids = np.full(mask.shape, -1)
    ids[mask] = np.arange(np.count_nonzero(mask))
    rows, cols, weights = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = ids[:mask.shape[0] - dr, max(0, -dc):mask.shape[1] - max(0, dc)]
        b = ids[dr:, max(0, dc):mask.shape[1] - max(0, -dc)]
        joined = (a >= 0) & (b >= 0)
        rows.append(a[joined])
        cols.append(b[joined])
        weights.append(np.full(np.count_nonzero(joined), resolution * math.hypot(dr, dc)))
    n = int(ids.max()) + 1
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n, n)).tocsr()
    out = np.full(mask.shape, np.inf)
    out[mask] = dijkstra(graph, directed=False, indices=int(ids[row, col]))
    return out


class Explorer:
    """Hold one search's progress: what was tried without being seen, and failed walks."""

    def __init__(self, workspace, half_view, settings=None):
        """`workspace`: golem_slam's Workspace; `half_view`: rad, half the image's width."""
        self.workspace = workspace
        self.settings = settings or ExploreSettings()
        self.half_view = max(0.1, half_view - self.settings.side_loss)
        self._tries, self._edge_tries = {}, {}
        self._failed = []
        # share of the targets observed, by area, at the last next_viewpoint(); None before
        self.share = None
        # m2 given up on, at the last next_viewpoint()
        self.given_up = 0.0

    def tried(self, viewpoint, observed):
        """
        Count what the viewpoint was for as tried once more: its cells `observed` still lacks.

        A map edge counts each time: one that was extended is no longer an edge.
        """
        x, y = ((viewpoint.cells + 0.5) * TRY_CELL).T
        # the observed grid's cells are as large and may lie half a cell off
        unseen = sample(observed, x, y) < 100
        for cell in map(tuple, viewpoint.cells[unseen].tolist()):
            self._tries[cell] = self._tries.get(cell, 0) + 1
        for cell in map(tuple, viewpoint.edges.tolist()):
            self._edge_tries[cell] = self._edge_tries.get(cell, 0) + 1

    def failed(self, viewpoint):
        """Try no viewpoint near this one again: Nav2 did not get there."""
        self._failed.append((viewpoint.x, viewpoint.y))

    @property
    def failures(self):
        """Return how many viewpoints Nav2 did not reach."""
        return len(self._failed)

    def _given_up(self, tries, x, y):
        """Return, per point, whether its cell was tried max_tries times, by `tries`."""
        done = {c for c, n in tries.items() if n >= self.settings.max_tries}
        if not done:
            return np.zeros(np.shape(x), dtype=bool)
        cells = np.stack((np.floor(x / TRY_CELL), np.floor(y / TRY_CELL)), axis=-1).astype(int)
        return np.array([tuple(c) in done for c in cells.reshape(-1, 2).tolist()],
                        dtype=bool).reshape(np.shape(x))

    def _wanted(self, grid, walkable, observed):
        """Return (cells still to be seen, map edges still to be extended), masks of grid."""
        rows, cols = np.indices(grid.data.shape)
        x, y = cell_centres(grid, rows, cols)
        inside = contains(self.workspace.polygon, x, y)
        free = (grid.data >= 0) & (grid.data < FREE_BELOW) & inside
        labels, _ = ndimage.label(free, structure=EIGHT)
        joined = np.unique(labels[walkable & free])
        floor = np.isin(labels, joined[joined > 0])
        targets = floor | (ndimage.binary_dilation(floor, EIGHT)
                           & (grid.data >= OCCUPIED_FROM) & inside)
        seen = sample(observed, x, y) >= 100
        left = targets & ~seen
        lost = np.zeros_like(left)
        lost[left] = self._given_up(self._tries, x[left], y[left])
        self.share = np.count_nonzero(targets & seen) / max(1, np.count_nonzero(targets))
        self.given_up = np.count_nonzero(lost) * grid.res ** 2
        edge = frontier_mask(grid) & walkable
        labels, n = ndimage.label(edge, structure=EIGHT)
        sizes = np.bincount(labels.ravel(), minlength=n + 1)
        edge &= sizes[labels] >= self.settings.min_frontier
        edge[edge] = ~self._given_up(self._edge_tries, x[edge], y[edge])
        return left & ~lost, edge

    def _views(self, grid, x, y, left, edge):
        """Yield (yaw, flat indices of the left and edge cells shown) per heading from (x, y)."""
        s = self.settings
        angles = np.arange(0.0, 2 * math.pi, RAY_ANGLE)
        reach = np.arange(RAY_STEP, s.far, RAY_STEP)
        px = x + np.outer(np.cos(angles), reach)
        py = y + np.outer(np.sin(angles), reach)
        col = np.floor((px - grid.origin[0]) / grid.res).astype(int)
        row = np.floor((py - grid.origin[1]) / grid.res).astype(int)
        height, width = grid.data.shape
        on = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        flat = np.where(on, row * width + col, 0)
        occupied = on & (grid.data.ravel()[flat] >= OCCUPIED_FROM)
        # up to and with the first obstacle on each ray
        clear = np.cumsum(occupied, axis=1) - occupied == 0
        shown = on & clear & (reach >= s.near) & left.ravel()[flat]
        shown |= on & clear & (reach <= s.frontier_range) & edge.ravel()[flat]
        if not shown.any():
            return
        for yaw in np.arange(s.headings) * 2 * math.pi / s.headings:
            off = np.abs(np.angle(np.exp(1j * (angles - yaw))))
            rays = off <= self.half_view
            yield yaw, np.unique(flat[rays][shown[rays]])

    def next_viewpoint(self, grid, costmap, observed, robot, frames=()):
        """
        Return the Viewpoint to go to next, or None when none is worth a walk.

        grid, costmap, observed: frontier_explore Grids of /map, the global costmap and the
        memory's observed cells; robot: (x, y, yaw); frames: relevance()'s. Raises
        ValueError when the robot does not stand on walkable space.
        """
        s = self.settings
        rows, cols = np.indices(grid.data.shape)
        x, y = cell_centres(grid, rows, cols)
        polygon = self.workspace.polygon
        walkable = walkable_mask(grid, costmap) & contains(polygon, x, y)
        walkable &= edge_distance(polygon, x, y) >= self.workspace.centre_margin
        # Nav2 lets the robot leave a tight spot, so it may start a little off this space
        reachable = reachable_mask(walkable, grid, robot[:2])
        if reachable is None:
            raise ValueError(f'the robot at ({robot[0]:.2f}, {robot[1]:.2f}) is not on walkable '
                             'space of the map inside the workspace')
        left, edge = self._wanted(grid, reachable, observed)
        if not (left.any() or edge.any()):
            return None
        rr, cc = np.nonzero(reachable)
        start = np.argmin(np.hypot(x[rr, cc] - robot[0], y[rr, cc] - robot[1]))
        lengths = path_lengths(reachable, grid.res, rr[start], cc[start])
        # one position per spacing: the lattice's cells, and where the robot stands
        every = max(1, round(s.spacing / grid.res))
        lattice = reachable & (rows % every == 0) & (cols % every == 0)
        lattice[rr[start], cc[start]] = True
        options = []
        for r, c in zip(*np.nonzero(lattice)):
            px, py = float(x[r, c]), float(y[r, c])
            if any(math.hypot(px - fx, py - fy) < s.failed_radius for fx, fy in self._failed):
                continue
            for yaw, cells in self._views(grid, px, py, left, edge):
                behind = np.count_nonzero(edge.ravel()[cells])
                gain = (np.count_nonzero(left.ravel()[cells]) * grid.res ** 2
                        + behind * grid.res * s.frontier_depth)
                if gain < s.min_gain:
                    continue
                turn = abs(math.atan2(math.sin(yaw - robot[2]), math.cos(yaw - robot[2])))
                seconds = s.dwell + lengths[r, c] / s.speed + turn / s.turn_rate
                worth = 1.0 + s.relevance_weight * relevance(frames, px, py, yaw,
                                                             s.relevance_range)
                options.append((gain * worth / seconds, px, py, float(yaw), gain, cells))
        for _, px, py, yaw, gain, cells in sorted(options, key=lambda o: -o[0]):
            if (self.workspace.fits(px, py, yaw)[0]
                    and footprint_fits(costmap, px, py, yaw, self.workspace.footprint)):
                shown = np.stack((x.ravel()[cells], y.ravel()[cells]), axis=1)
                ids = np.floor(shown / TRY_CELL).astype(int)
                return Viewpoint(px, py, yaw, gain, *(
                    np.unique(ids[mask.ravel()[cells]], axis=0).reshape(-1, 2)
                    for mask in (left, edge)))
        return None
