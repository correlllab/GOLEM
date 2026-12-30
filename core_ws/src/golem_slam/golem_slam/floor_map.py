"""
Keep a map of the floor's height, and of the drops below it.

FAST-LIO's idea of the robot's tilt drifts by a degree or more, so the floor of a room leaves
z = 0 by 5 cm at 3 m and more farther off. The floor seen beside a thing carries the same error,
so the thing's height over that floor does not. What stands on the floor is OctoMap's to keep: it
also clears what was moved away. No ROS here: golem_slam.floor_map_node feeds it.
"""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# what a cell of the map is; the numbers go out in /floor_map
FLOOR, ASSUMED, DROP, LOADED = 0, 1, 2, 3
# octomap_server's log-odds of a hit and a miss and its clamps (config/<robot>/octomap.yaml)
HIT, MISS = np.log(0.7 / 0.3), np.log(0.4 / 0.6)
LEAST, MOST = np.log(0.12 / 0.88), np.log(0.9 / 0.1)
# m: the floor's points lie this far off its plane (the lidar's noise and FAST-LIO's)
NOISE = 0.05
# m from the robot within which the floor to start from is looked for, and how far off the last
# known floor it may be
NEAR, JUMP = 1.6, 0.25
# m between two floor cells that may still join: the lidar's rings leave gaps on the floor
GAP = 0.36
# m round the robot whose floor gives the slope for places without floor beside them
AROUND = 4.0
# m beside known floor over which its own height gives way to that slope
FADE = 0.5
# SAFETY: points a cell needs below the floor to be a drop, and m from the robot within which they
# count. In 60 simulated kitchens without a drop fewer points or a longer way raised false ones
DROP_POINTS, DROP_RANGE = 3, 3.0
# log-odds from which a drop counts: one look below the edge is enough, but not after two looks at
# floor there, as when FAST-LIO's height moves
DROP_SURE = 0.5
# log-odds from which a drop also blocks: three looks below the edge. Single looks were wrong for a
# second or two in simulated runs, and one blocked cell before the robot ends a drive
DROP_BLOCKS = 2.0
# m from known floor beyond which nothing is said of the floor's height
REACH = 2.0
# m: a robot stands on floor the lidar cannot see; it is taken for floor this far out
BLIND = 1.3


class FloorMap:
    """A square grid of floor heights and of drops, centred on the map's origin."""

    def __init__(self, cell=0.1, size=40.0, drop_max=0.08, slope_max=np.radians(8.0)):
        """
        Start with nothing known.

        cell: m, a cell's edge; size: m, the grid's; drop_max: m under the floor from which a point
        belongs to a drop; slope_max: rad, the steepest the floor may be.
        """
        self.cell, self.half = cell, int(round(size / 2.0 / cell))
        self.drop_max, self.slope = drop_max, np.tan(slope_max)
        shape = (2 * self.half, 2 * self.half)
        self.floor = np.full(shape, np.nan)   # m in map: seen floor, or assumed
        self.assumed = np.zeros(shape, bool)
        self.loaded = np.zeros(shape, bool)   # from a saved place and not seen since
        self.beside = np.full(shape, np.nan)  # m in map: the floor a drop was judged by
        self.drop = np.zeros(shape)           # log-odds
        self.edge = np.zeros(shape, bool)     # drops seen often, until floor is seen there again
        self._started = False
        self._plane_at = np.zeros(3), np.zeros(2)   # the last _plane, and the robot's place

    def index(self, xy):
        """Return the cells (n, 2) of places (n, 2) in m, and which of them are on the grid."""
        ij = np.floor(np.asarray(xy) / self.cell).astype(int) + self.half
        return ij, ((ij >= 0) & (ij < 2 * self.half)).all(axis=1)

    def centre(self, ij):
        """Return the places (n, 2) in m of the centres of cells (n, 2)."""
        return (np.asarray(ij) - self.half + 0.5) * self.cell

    def add(self, points, robot):
        """
        Take one cloud without the robot's own body; return whether it showed floor.

        points: (n, 3) m in map; robot: (x, y) m in map, where it stands. A cloud without floor
        near the robot is judged by the floor known so far.
        """
        robot = np.asarray(robot, dtype=float)
        ij, on = self.index(points[:, :2])
        points, ij = points[on], ij[on]
        found = self._grow(points, ij, robot) if len(points) else None
        if not len(points):
            return False
        if found is None:
            known = np.argwhere(np.isfinite(self.floor))
            xy, low = self.centre(known), self.floor[known[:, 0], known[:, 1]]
            if not len(known):   # level_odom put the floor under the robot at 0
                xy, low = robot[None], np.zeros(1)
        else:
            cells, xy, low = found
            i, j = cells.T
            old = np.where(self.assumed[i, j] | self.loaded[i, j], np.nan, self.floor[i, j])
            self.floor[i, j] = np.where(np.isfinite(old), 0.5 * (old + low), low)
            self.assumed[i, j] = self.loaded[i, j] = False
        plane = self._plane(xy, low, robot)
        self._plane_at = plane, robot
        if found is not None and not self._started:
            self._started = True
            self._assume(xy, low, plane, robot)
        self._judge(points, ij, xy, low, plane, robot)
        return found is not None

    def start_from(self, cells, robot=None):
        """
        Take the floor of a saved place, (n, 3): x, y, height in m in map, as the start.

        robot: (x, y) m in map, where it stands: the floor round it gives heights() its slope.

        It is marked, as nobody has seen it in this run, and the first look replaces it.
        """
        ij, on = self.index(cells[:, :2])
        i, j = ij[on].T
        self.floor[i, j], self.loaded[i, j] = cells[on, 2], True
        if robot is not None:
            robot = np.asarray(robot, dtype=float)
            self._plane_at = self._plane(cells[on, :2], cells[on, 2], robot), robot

    def cells(self):
        """Return (places (n, 2) m, floor heights (n,) m, kinds (n,)) of every known cell."""
        kind = np.full(self.floor.shape, -1)
        kind[np.isfinite(self.floor)] = FLOOR
        kind[self.assumed] = ASSUMED
        kind[self.loaded] = LOADED
        kind[self.drop > DROP_SURE] = DROP
        ij = np.argwhere(kind >= 0)
        i, j = ij.T
        return (self.centre(ij),
                np.where(np.isfinite(self.floor[i, j]), self.floor[i, j], self.beside[i, j]),
                kind[i, j])

    def heights(self):
        """
        Return the floor's height (m) in every cell, NaN more than REACH from known floor.

        Beside known floor it is that floor's height, farther off the slope round the robot.
        """
        known = np.isfinite(self.floor)
        if not known.any():
            return np.full(self.floor.shape, np.nan)
        way, (i, j) = ndimage.distance_transform_edt(~known, self.cell, return_indices=True)
        plane, robot = self._plane_at
        side = self.centre(np.arange(2 * self.half))
        level = (plane[0] * (side - robot[0]))[:, None] + plane[1] * (side - robot[1]) + plane[2]
        beside = (self.floor - level)[i, j]
        return np.where(way <= REACH, level + beside * np.exp(-way / FADE), np.nan)

    def stands_on_floor(self, voxels, low, high):
        """
        Return (cells where something stands on the floor, cells whose floor is known): masks.

        voxels: (n, 3) m in map, the centres of OctoMap's occupied voxels; low, high: m over the
        floor between which a centre must lie.
        """
        floor = self.heights()
        ij, on = self.index(voxels[:, :2])
        i, j = ij[on].T
        over = voxels[on, 2] - floor[i, j]
        stands = np.zeros(floor.shape, bool)
        up = (over > low) & (over < high)
        stands[i[up], j[up]] = True
        return stands, np.isfinite(floor)

    def edges(self):
        """
        Return the mask of the drops that block: three looks saw them, and one beside them.

        A single cell is the lidar's noise at a piece of furniture's foot: a real edge is longer.
        """
        beside = ndimage.convolve(self.edge.astype(np.uint8), np.ones((3, 3), np.uint8),
                                  mode='constant')
        return self.edge & (beside > 1)

    def _grow(self, points, ij, robot):
        """Return (cells, places, heights) of the floor joined to where the robot stands."""
        width = 2 * self.half
        key = ij[:, 0] * width + ij[:, 1]
        order = np.lexsort((points[:, 2], key))
        cells, first, count = np.unique(key[order], return_index=True, return_counts=True)
        # not the lowest point, which may be a mirror's
        low = points[order, 2][first + count // 5]
        cells = np.column_stack([cells // width, cells % width])
        xy = self.centre(cells)
        near = np.hypot(*(xy - robot).T) < NEAR
        base = self._height_at(robot)
        near &= np.abs(low - base) < JUMP
        if near.sum() < 8:
            return None
        counts, edges = np.histogram(low[near], np.arange(base - JUMP, base + JUMP + 0.03, 0.03))
        start = edges[counts.argmax()] + 0.015
        floor = near & (np.abs(low - start) < NOISE)
        a, b = cKDTree(xy).query_pairs(GAP, output_type='ndarray').T
        way = np.hypot(*(xy[a] - xy[b]).T)
        joins = np.abs(low[a] - low[b]) < 0.6 * NOISE + self.slope * way
        links = coo_array((joins[joins], (a[joins], b[joins])), shape=2 * (len(cells),))
        _, patch = connected_components(links, directed=False)
        floor = np.isin(patch, patch[floor])
        # cell by cell the floor could climb onto a foot or a plate: it must fit its neighbours too
        cells, xy, low = cells[floor], xy[floor], low[floor]
        way, beside = cKDTree(xy).query(xy, k=min(12, len(xy)), distance_upper_bound=GAP)
        heights = np.where(np.isfinite(way), np.append(low, np.nan)[beside], np.nan)
        fits = np.abs(low - np.nanmedian(heights, axis=1)) < NOISE
        return cells[fits], xy[fits], low[fits]

    def _height_at(self, robot):
        """Return the height (m) of the known floor round the robot; 0, level_odom's, without."""
        (i, j), = self.index(robot[None])[0]
        reach = int(np.ceil(1.2 / self.cell))
        patch = self.floor[max(i - reach, 0):max(i + reach + 1, 0),
                           max(j - reach, 0):max(j + reach + 1, 0)]
        patch = patch[np.isfinite(patch)]
        return float(np.median(patch)) if len(patch) > 5 else 0.0

    def _plane(self, xy, low, robot):
        """Return (slope x, slope y, height at the robot) of the floor round the robot."""
        near = np.hypot(*(xy - robot).T) < AROUND
        level = np.array([0.0, 0.0, np.median(low[near] if near.any() else low)])
        if near.sum() < 20:
            return level
        a, b = np.column_stack([xy[near] - robot, np.ones(near.sum())]), low[near]
        keep, plane = np.ones(len(b), bool), level
        for _ in range(4):
            plane = np.linalg.lstsq(a[keep], b[keep], rcond=None)[0]
            keep = np.abs(b - a @ plane) < NOISE
            if keep.sum() < 20:
                return level
        return plane if np.hypot(*plane[:2]) <= self.slope else level

    def _assume(self, xy, low, plane, robot):
        """
        Take the unseen ring round a standing robot for floor, where the floor beyond goes on so.

        SAFETY: nobody has seen this ring. It is marked, and the first real look replaces it.
        """
        side = np.arange(-BLIND, BLIND + self.cell, self.cell)
        ring = robot + np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)
        ij, on = self.index(ring)
        way = np.hypot(*(ring - robot).T)

        def sector(offset):
            """Return which eighth round the robot offsets (n, 2) lie in."""
            return np.floor(np.arctan2(offset[:, 1], offset[:, 0]) / (np.pi / 4.0)).astype(int) % 8

        beyond = np.hypot(*(xy - robot).T) < 2.5
        fits = np.abs(low - np.column_stack([xy - robot, np.ones(len(xy))]) @ plane) < NOISE
        seen = np.bincount(sector(xy[beyond & fits] - robot), minlength=8)
        ring_ok = on & (way < BLIND) & (seen[sector(ring - robot)] >= 3)
        i, j = ij[ring_ok].T
        height = np.column_stack([ring[ring_ok] - robot, np.ones(ring_ok.sum())]) @ plane
        new = ~np.isfinite(self.floor[i, j])
        self.floor[i[new], j[new]] = height[new]
        self.assumed[i[new], j[new]] = True

    def _judge(self, points, ij, xy, low, plane, robot):
        """Count for the cells near the robot whether their points lie on the floor or below it."""
        def on_plane(places):
            """Return the plane's height (m) at places (n, 2)."""
            return np.column_stack([places - robot, np.ones(len(places))]) @ plane

        close = np.hypot(*(points[:, :2] - robot).T) < DROP_RANGE
        points, ij = points[close], ij[close]
        if not len(points):
            return
        way, nearest = cKDTree(xy).query(points[:, :2], k=min(5, len(xy)))
        way, nearest = way.reshape(len(points), -1), nearest.reshape(len(points), -1)
        weight = 1.0 / (way + NOISE)
        beside = ((low - on_plane(xy))[nearest] * weight).sum(axis=1) / weight.sum(axis=1)
        floor = on_plane(points[:, :2]) + beside * np.exp(-way[:, 0] / FADE)
        over = points[:, 2] - floor
        deep = self._count(ij, over < -self.drop_max) >= DROP_POINTS
        flat = (self._count(ij, np.abs(over) <= self.drop_max) >= 1) & ~deep
        self.drop[deep] = np.minimum(self.drop[deep] + HIT, MOST)
        self.drop[flat] = np.maximum(self.drop[flat] + MISS, LEAST)
        self.edge = (self.edge | (self.drop > DROP_BLOCKS)) & (self.drop > DROP_SURE)
        self.beside[ij[:, 0], ij[:, 1]] = floor

    def _count(self, ij, which):
        """Return how many of the points in cells ij that `which` marks lie in each cell."""
        width = 2 * self.half
        return np.bincount(ij[which, 0] * width + ij[which, 1],
                           minlength=width * width).reshape(width, width)
