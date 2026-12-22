"""Test the choice of viewpoints in a simulated flat, with a simulated lidar and camera."""

import math

from golem_slam.workspace import Workspace
import numpy as np
import pytest

from golem_skills.skills.exploration import Explorer, path_lengths, relevance
from golem_skills.skills.frontier_explore import Grid

FOOTPRINT = [(0.45, 0.275), (0.45, -0.275), (-0.2, -0.275), (-0.2, 0.275)]
RES = 0.05
HALF_VIEW = 0.6


class Flat:
    """
    Two 5 x 5 m rooms side by side, joined by a 1.4 m door, seen as the robot goes.

    The true map is 11 x 6 m from (-0.5, -0.5); /map holds what the lidar has reached, and
    the observed grid what the camera has shown.
    """

    def __init__(self, door=True, blind=None):
        """`door`: whether there is one; `blind`: (x0, y0, x1, y1) m the camera never shows."""
        self.truth = np.full((120, 220), 100, dtype=np.int16)
        self._fill(0.0, 0.0, 4.95, 5.0)
        self._fill(5.05, 0.0, 10.0, 5.0)
        if door:
            self._fill(4.9, 1.8, 5.1, 3.2)
        self.map = np.full_like(self.truth, -1)
        self.observed = np.zeros_like(self.truth)
        self.blind = blind
        self.pose = (1.5, 2.5, 0.0)
        self.look()

    def _fill(self, x0, y0, x1, y1):
        """Free a rectangle (m)."""
        self.truth[round((y0 + .5) / RES):round((y1 + .5) / RES),
                   round((x0 + .5) / RES):round((x1 + .5) / RES)] = 0

    def _cast(self, reach, half=math.pi, near=0.0):
        """Return the (rows, cols) seen from the pose up to `reach` m, walls included."""
        x, y, yaw = self.pose
        rows, cols = [], []
        for a in np.arange(yaw - half, yaw + half, math.radians(0.5)):
            for r in np.arange(0.0, reach, RES / 2):
                row = int((y + r * math.sin(a) + 0.5) / RES)
                col = int((x + r * math.cos(a) + 0.5) / RES)
                if r >= near:
                    rows.append(row)
                    cols.append(col)
                if self.truth[row, col]:
                    break
        return np.array(rows), np.array(cols)

    def look(self):
        """Let the lidar extend the map and the camera record what it sees."""
        seen = self._cast(3.0)
        self.map[seen] = self.truth[seen]
        rows, cols = self._cast(3.0, HALF_VIEW, near=0.5)
        if self.blind:
            x, y = cols * RES - 0.5, rows * RES - 0.5
            x0, y0, x1, y1 = self.blind
            keep = ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
            rows, cols = rows[keep], cols[keep]
        self.observed[rows, cols] = 100

    def grids(self):
        """Return /map, the costmap and the observed cells as Grids."""
        cost = np.where(self.map == 100, 100, np.where(self.map < 0, -1, 0)).astype(np.int16)
        # the inscribed radius around obstacles
        wall = np.argwhere(self.map == 100)
        near = np.zeros(self.map.shape, dtype=bool)
        for dr in range(-4, 5):
            for dc in range(-4, 5):
                if math.hypot(dr, dc) * RES <= 0.2:
                    r = np.clip(wall[:, 0] + dr, 0, 119)
                    c = np.clip(wall[:, 1] + dc, 0, 219)
                    near[r, c] = True
        cost[near & (cost == 0)] = 99
        return [Grid(d, RES, (-0.5, -0.5), 0.0) for d in (self.map, cost, self.observed)]

    def explore(self, explorer, frames=(), limit=60):
        """Go from viewpoint to viewpoint until none is left; return them."""
        went = []
        while len(went) < limit:
            point = explorer.next_viewpoint(*self.grids(), self.pose, frames)
            if point is None:
                return went
            went.append(point)
            self.pose = (point.x, point.y, point.yaw)
            self.look()
            explorer.tried(point, self.grids()[2])
        raise AssertionError(f'still exploring after {limit} viewpoints')


def workspace(x0=-0.5, y0=-0.5, x1=10.5, y1=5.5, margin=0.1):
    """Return a rectangular Workspace, by default as wide as the walls allow."""
    return Workspace([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], FOOTPRINT, margin)


def test_it_finds_and_observes_both_rooms():
    """A room the map does not show yet is found through its door, and nearly all is observed."""
    flat, explorer = Flat(), Explorer(workspace(), HALF_VIEW)
    went = flat.explore(explorer)
    assert max(p.x for p in went) > 6.0
    assert explorer.share > 0.9
    floor = flat.truth == 0
    assert np.count_nonzero(flat.observed[floor]) > 0.9 * np.count_nonzero(floor)
    assert explorer.failures == 0


def test_it_never_stands_outside_the_workspace():
    """With the polygon round the first room, the open door is not used, and it still ends."""
    bounds = workspace(x1=4.5)
    went = (flat := Flat()).explore(explorer := Explorer(bounds, HALF_VIEW))
    assert went and all(bounds.fits(p.x, p.y, p.yaw)[0] for p in went)
    assert max(p.x for p in went) < 4.5 - bounds.centre_margin + 1e-6
    assert explorer.share > 0.9
    assert not np.any(flat.map[:, 160:] == 0)


def test_a_map_edge_that_stays_is_given_up():
    """A gap the lidar never closes does not keep the robot looking at it."""
    flat = Flat(door=False)
    flat.truth[45:75, 105:112] = 0
    reveal = flat.look

    def look():
        """Extend the map, but never past the end of the first room."""
        reveal()
        flat.map[:, 108:] = -1

    flat.look = look
    explorer = Explorer(workspace(), HALF_VIEW)
    flat.explore(explorer)
    assert explorer.share > 0.9


def test_cells_that_cannot_be_seen_are_given_up():
    """A patch the camera never shows ends the search and is reported, not looked at for ever."""
    flat = Flat(door=False, blind=(3.0, 1.0, 4.5, 2.5))
    explorer = Explorer(workspace(x1=5.2), HALF_VIEW)
    flat.explore(explorer)
    assert 1.0 < explorer.given_up < 3.0 and explorer.share < 0.95


def test_a_viewpoint_nav2_failed_to_reach_is_not_offered_again():
    """The next viewpoint is elsewhere, and failures alone end the search."""
    flat, explorer = Flat(door=False), Explorer(workspace(x1=5.2), HALF_VIEW)
    failed = []
    while (point := explorer.next_viewpoint(*flat.grids(), flat.pose)) is not None:
        assert all(math.hypot(point.x - x, point.y - y) >= 0.4 for x, y in failed)
        failed.append((point.x, point.y))
        explorer.failed(point)
        assert len(failed) < 200
    assert explorer.failures == len(failed) > 1


def test_relevant_surroundings_are_seen_first():
    """Of two equal sides, the one the memory's best frame looks at comes first."""
    first = {}
    for side in (1, -1):
        flat = Flat(door=False)
        flat.pose = (2.5, 2.5, 0.0)
        flat.map[:] = flat.truth
        flat.observed[:] = 0
        frames = [((2.5, 2.5, side * math.pi / 2), 0.05), ((2.5, 2.5, 0.0), 0.01),
                  ((2.5, 2.5, -side * math.pi / 2), 0.01)]
        point = Explorer(workspace(x1=5.2), HALF_VIEW).next_viewpoint(
            *flat.grids(), flat.pose, frames)
        first[side] = math.sin(point.yaw)
    assert first[1] > 0.4 and first[-1] < -0.4


def test_relevance_needs_a_difference():
    """Frames that all score alike, or a single one, say nothing about where to go."""
    a, b = ((0.0, 0.0, 0.0), 0.05), ((3.0, 0.0, 0.0), 0.01)
    assert relevance([a], 0.0, 0.0, 0.0, 1.5) == 0.0
    assert relevance([a, (b[0], 0.05)], 0.0, 0.0, 0.0, 1.5) == 0.0
    assert relevance([a, b], 0.0, 0.0, 0.0, 1.5) == pytest.approx(1.0)
    assert relevance([a, b], 0.0, 0.0, math.pi, 1.5) < 0.2


def test_paths_go_round_walls():
    """The way to a cell behind a wall is its length walked, and none is inf."""
    mask = np.ones((20, 20), dtype=bool)
    mask[0:19, 10] = False
    lengths = path_lengths(mask, 0.1, 0, 8)
    assert lengths[0, 8] == 0.0 and lengths[3, 8] == pytest.approx(0.3)
    assert lengths[0, 12] > 3.5
    mask[19, 10] = False
    assert np.isinf(path_lengths(mask, 0.1, 0, 8)[0, 12])


def test_a_robot_off_walkable_space_is_an_error():
    """Standing outside the workspace is said, not explored from."""
    flat = Flat()
    with pytest.raises(ValueError, match='not on walkable space'):
        Explorer(workspace(x0=6.0), HALF_VIEW).next_viewpoint(*flat.grids(), flat.pose)
