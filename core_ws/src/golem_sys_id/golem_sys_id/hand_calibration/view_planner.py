"""
Choose the next camera poses that make a hand-eye calibration set complete.

ViewPlanner lays a grid of views round the board when the first look from home has told how far it
is, and keeps those that show the whole board beside the open fingertips, clear of them and large
enough to detect. A view need not look at the board's centre: an arm cannot get round a board that
is far off, but it can turn its camera and see the board elsewhere in the image. What a solve
learns the mount from is how the camera is turned, so tilts are the optical axis's. propose()
takes the views near enough to the camera's place at home and ranks them by

    needed * chance the board is framed * chance the arm accepts the pose - cost of the move

- needed: what the view adds to the coverage still missing, plus how new its direction is.
- framed: a mount error is constant in the camera's frame, so it shifts the board more the
  further the camera turns from the views the belief rests on. The slack round the board is
  compared with that shift, not with one fixed margin.
- accepted: estimated from the refusals and views nearby. A refused view and its close
  neighbours are never proposed again.

Coverage is judged on measured views only, and by epochs: the views taken while the board stood
still in the caller's fixed frame. A solve learns the mount from how the views of one epoch
differ, since each epoch has a board pose of its own to find, so only epochs of at least
epoch_views views count. An attempt is one propose() that was acted on: the
candidates refused since it and the view taken after them count once.

Poses are 4x4, lengths metres, angles radians unless a name says otherwise. The optical frame is
OpenCV's (+X right, +Y down, +Z forward); board.py has the board's. This module imports no ROS
package.
"""

from dataclasses import dataclass, fields
import math

import cv2
from golem_sys_id.hand_calibration.belief import PRIOR_SPREAD_M, recency_weights
from golem_sys_id.hand_calibration.board import camera_matrices
from golem_sys_id.hand_calibration.reach import inverse
import numpy as np
from scipy.special import erf

# the board's sides, by the azimuth (deg) of a camera in the middle of each
SIDES = (('+X', 0.0), ('+Y', 90.0), ('-X', 180.0), ('-Y', 270.0))


@dataclass(frozen=True)
class PlannerConfig:
    """Hold every tunable; ValueError for values that cannot plan."""

    # -- what complete means
    min_views: int = 20
    max_attempts: int = 40
    # an epoch with fewer views counts for nothing. From a linearised solve of 20 views of the
    # grid: epochs of 1 determine nothing, and epochs of 2, 3 and 4 leave the mount's position
    # 57, 22 and 9 % less certain than a single epoch does
    epoch_views: int = 4
    # a view counts for a side when tilted at least this much
    side_tilt_deg: float = 35.0
    # sides (90 deg sectors of azimuth round the board's +X, +Y, -X, -Y) with side_views views
    # each. The wrist turns the camera about 30 deg from home whichever way the board faces, so
    # a board turned 25 deg itself has a third side in reach only now and then
    sides: int = 2
    side_views: int = 2
    # the least angle between two of the tilts' axes: neighbouring sectors alone could hold
    # nearly parallel ones, which leave the mount's offset along the axis unsolved
    min_axis_angle_deg: float = 45.0
    # the least angle between the optical axes of the two views turned furthest apart: two sides
    # of a turned board alone could both be near the view from home
    axis_span_deg: float = 45.0
    roll_span_deg: float = 90.0
    # views in the nearest and in the farthest third of the usable distances
    distance_views: int = 3

    # -- which views are possible
    # m nearer to and farther from the board's centre than the camera is at home
    nearer_m: float = 0.25
    farther_m: float = 0.10
    # m and deg the camera may be from its pose at home. Turned further, the shortest turn to
    # another view may wind the wrist on instead of back, and no straight way leads home
    reach_m: float = 0.30
    reach_deg: float = 90.0
    # the shortest side of a square: rendered 256x256 images give 100 % detection from about
    # 4.7 px at 45 deg of tilt, 90 % at 4.2 px
    min_square_px: float = 4.7
    # where the open fingertips show: x/z between the first two with |y/z| above the third, and
    # what the board keeps from there
    fingertip_x: tuple = (-0.045, 0.125)
    fingertip_y: float = 0.44
    fingertip_margin: float = 0.01
    # px kept from the image's edges
    image_margin_px: float = 6.0
    # m kept round the printed squares, for the white border the detector needs
    border_m: float = 0.003
    # m the fingertips reach ahead of the camera, and what they keep from the board besides the
    # belief's spread
    fingertip_reach_m: float = 0.15
    finger_clearance_m: float = 0.05

    # -- the grid
    tilts_deg: tuple = (0.0, 13.0, 26.0, 38.0, 44.0)
    azimuth_step_deg: float = 30.0
    roll_step_deg: float = 30.0
    distance_steps: int = 6
    # x/z and y/z between the places in the image the board's centre is put at
    aim_step: float = 0.25

    # -- the ranking
    # the least chance that the board is framed
    min_framed: float = 0.35
    # m of framing error whatever the mount: tracking and sway
    framing_floor_m: float = 0.005
    side_gain: float = 1.0
    roll_gain: float = 0.7
    distance_gain: float = 0.5
    novelty_gain: float = 0.5
    # gain lost per metre and per radian of camera motion
    cost_per_m: float = 0.6
    cost_per_rad: float = 0.15
    # how far from home, and how far its axis turned, the camera is less and less likely to get:
    # fitted to 10000 poses given to the H1-2's IK
    easy_m: float = 0.20
    easy_deg: float = 40.0
    # how far one refusal or view speaks for its neighbours
    likeness_m: float = 0.06
    likeness_deg: float = 25.0
    # nearer than both to a refused view: never proposed
    refused_m: float = 0.025
    refused_deg: float = 12.0
    # nearer than both to a view taken: the same view, which is neither proposed nor counted
    same_m: float = 0.01
    same_deg: float = 4.0

    def __post_init__(self):
        """Refuse values outside their range."""
        for field in fields(self):
            value = getattr(self, field.name)
            for item in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(item, bool) or not isinstance(item, (int, float)) \
                        or not math.isfinite(item) or item < 0 and field.name != 'fingertip_x':
                    raise ValueError(f'{field.name} must be finite and at least 0, not {value!r}')
        if len(self.fingertip_x) != 2 or self.fingertip_x[0] >= self.fingertip_x[1]:
            raise ValueError('fingertip_x must be two numbers, the lower first')
        if not 1 <= self.sides <= len(SIDES):
            raise ValueError('sides must be 1 to 4')
        if self.distance_steps < 2 or min(
                self.min_views, self.max_attempts, self.epoch_views) < 1:
            raise ValueError('distance_steps must be at least 2, min_views, max_attempts and '
                             'epoch_views 1')
        for name in ('nearer_m', 'reach_m', 'azimuth_step_deg', 'roll_step_deg', 'aim_step',
                     'likeness_m', 'likeness_deg', 'easy_m', 'easy_deg', 'framing_floor_m',
                     'min_square_px'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be more than 0')
        if not self.tilts_deg or max(self.tilts_deg) >= 90.0:
            raise ValueError('tilts_deg must hold angles below 90')


@dataclass(frozen=True)
class View:
    """
    Describe where a camera is and how it is turned, against the board.

    `distance_m`: camera to board centre. `tilt_rad`: between the board's normal and the optical
    axis. `azimuth_rad`: the side the camera would be on if it looked at the centre, in the
    board's plane, from +X towards +Y. `roll_rad`: the camera's turn about its axis, against the
    camera brought there from face on by the shortest turn. `centre_x`, `centre_y`: x/z and y/z
    of the board's centre in the image. Angles are in (-pi, pi].
    """

    distance_m: float
    tilt_rad: float
    azimuth_rad: float
    roll_rad: float
    centre_x: float = 0.0
    centre_y: float = 0.0


@dataclass(frozen=True)
class Candidate:
    """Hold one proposed camera pose; the larger the gain, the better."""

    # 4x4 optical frame, m
    T_fixed_cam: np.ndarray
    view: View
    gain: float


def view_of(T_cam_board):
    """Return the View of a measured 4x4 T_cam_board."""
    x, y, z = T_cam_board[2, :3]
    t = T_cam_board[:3, 3]
    sideways = math.hypot(x, y)
    azimuth = math.atan2(-y, -x) if sideways > 1e-9 else 0.0
    # what is left of the turn once the axis is brought back to the normal
    turn = _leaned(np.array([[x, y, z]]))[0].T @ T_cam_board[:3, :3].T
    return View(float(np.linalg.norm(t)), math.atan2(sideways, z), azimuth,
                math.atan2(turn[1, 0], turn[0, 0]), float(t[0] / t[2]), float(t[1] / t[2]))


def _leaned(axes):
    """Return the shortest rotations (N, 3, 3) that take +Z to unit vectors (N, 3), not to -Z."""
    x, y, z = axes.T
    k = 1.0 / (1.0 + z)
    return np.stack([np.stack([1.0 - k * x * x, -k * x * y, x], axis=-1),
                     np.stack([-k * x * y, 1.0 - k * y * y, y], axis=-1),
                     np.stack([-x, -y, z], axis=-1)], axis=-2)


def _poses_of(views):
    """Return the (N, 4, 4) T_cam_board of `views`, (N, 6) numbers in View's order."""
    distance, tilt, azimuth, roll, x, y = np.asarray(views, dtype=float).reshape(-1, 6).T
    side, c, s, zero = np.sin(tilt), np.cos(roll), np.sin(roll), np.zeros(len(roll))
    turn = _leaned(np.stack([-side * np.cos(azimuth), -side * np.sin(azimuth), np.cos(tilt)],
                            axis=-1))
    rolled = np.stack([np.stack([c, -s, zero], axis=-1), np.stack([s, c, zero], axis=-1),
                       np.stack([zero, zero, zero + 1.0], axis=-1)], axis=-2)
    line = np.stack([x, y, zero + 1.0], axis=-1)
    T = np.zeros((len(roll), 4, 4))
    T[:, :3, :3] = (turn @ rolled).transpose(0, 2, 1)
    T[:, :3, 3] = line * (distance / np.linalg.norm(line, axis=1))[:, None]
    T[:, 3, 3] = 1.0
    return T


def pose_of(view):
    """Return the 4x4 T_cam_board of a View."""
    return _poses_of([list(vars(view).values())])[0]


def _axes(views):
    """Return the unit vectors (N, 3) of Views' optical axes in the board's frame."""
    tilt = np.array([view.tilt_rad for view in views])
    azimuth = np.array([view.azimuth_rad for view in views])
    return np.stack([-np.sin(tilt) * np.cos(azimuth), -np.sin(tilt) * np.sin(azimuth),
                     np.cos(tilt)], axis=-1)


def _widest(axes, others):
    """Return the largest angle (deg) between unit vectors (N, 3) and each of (M, 3) `others`."""
    return np.degrees(np.arccos(np.clip(axes @ others.T, -1.0, 1.0))).max(axis=0)


def _span(angles):
    """Return the shortest arc (rad) that holds all `angles`."""
    if len(angles) < 2:
        return 0.0
    angles = np.sort(np.mod(angles, 2.0 * math.pi))
    gaps = np.diff(np.append(angles, angles[0] + 2.0 * math.pi))
    return float(2.0 * math.pi - gaps.max())


def _side(azimuth):
    """Return the index in SIDES of an azimuth (rad)."""
    return int(round(math.degrees(azimuth) / 90.0)) % len(SIDES)


class _Cameras:
    """Hold cameras in the board's frame, to compare views by how alike they are to the arm."""

    def __init__(self, T_cam_board):
        """Take the (N, 4, 4) board poses the cameras see."""
        self.R = T_cam_board[:, :3, :3].transpose(0, 2, 1)
        self.p = -np.einsum('nij,nj->ni', self.R, T_cam_board[:, :3, 3])

    def gaps(self, other):
        """Return ((n, m) distances m, (n, m) angles rad) from these to `other`'s."""
        trace = np.einsum('nij,mij->nm', self.R, other.R)
        return (np.linalg.norm(self.p[:, None] - other.p[None], axis=2),
                np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def _cameras(views):
    """Return the _Cameras of a list of Views."""
    return _Cameras(_poses_of([list(vars(view).values()) for view in views]))


class _Grid:
    """Hold possible views, one row each."""

    def __init__(self, views, T, slack, depth):
        """
        Take the (N, 6) `views` in View's order and what is known of them.

        `T`: their (N, 4, 4) T_cam_board. `slack`: (N, 2) m the board may shift along the
        image's x and y and still be in view. `depth`: (N,) m its nearest part is beyond what
        the fingertips must keep.
        """
        self.views, self.T, self.slack, self.depth = views, T, slack, depth
        self.cameras = _Cameras(T)

    def __len__(self):
        """Return how many views there are."""
        return len(self.views)

    def __getitem__(self, rows):
        """Return the _Grid of some rows."""
        return _Grid(self.views[rows], self.T[rows], self.slack[rows], self.depth[rows])

    def usable_m(self):
        """Return the distances (m) at which a view is likely framed and clear of the fingers."""
        return self.views[(self.slack.min(axis=1) >= PRIOR_SPREAD_M / 2.0)
                          & (self.depth >= PRIOR_SPREAD_M), 0]


class ViewPlanner:
    """Propose views of one board for one camera until the coverage is complete."""

    def __init__(self, spec, K, D, size, config):
        """
        Take the board and the camera.

        `spec`: the board.BoardSpec. `K`, `D`: the camera's matrix and distortion. `size`: its
        (width, height), px. `config`: a PlannerConfig. ValueError when the camera cannot see
        the board whole and tilted at two distances, wherever it is.
        """
        self.spec, self.config, self.size = spec, config, tuple(size)
        self.K, self.D = camera_matrices(K, D)
        self._band = self._visible_band()
        # m: nearer the fingertips would touch, and farther the squares are too small
        self._nearest = config.fingertip_reach_m + config.finger_clearance_m
        self._farthest = min(self.K[0, 0], self.K[1, 1]) * spec.square_m / config.min_square_px
        possible = self._lay(np.linspace(self._nearest, self._farthest, config.distance_steps + 2))
        usable = possible.usable_m()
        if not len(usable) or np.ptp(usable) < 1e-6 \
                or possible.views[:, 1].max() < math.radians(config.side_tilt_deg):
            raise ValueError(
                f'the {spec.cols}x{spec.rows} board of {spec.square_m * 1e3:g} mm squares cannot '
                f'be seen whole, tilted and at two distances from {self._nearest:g} m on by this '
                'camera: use another board')
        # laid at the first view, whose distance is the one at home
        self._grid, self.near_m, self.far_m = None, None, None
        # measured: Views, the epoch of each, and the board's rotation in the camera
        self._views, self._epochs, self._turns = [], [], []
        self._refused = []
        # (epoch, the View asked for) of the measured ones that were proposed
        self._went = []
        self._attempts = 0
        # whether nothing has come of the last propose() yet, and whether it had no proposal
        self._open, self._empty = False, False

    # -- the possible views -----------------------------------------------------------

    def _visible_band(self):
        """Return (x0, x1, y0, y1), x/z and y/z the board must stay within for the image."""
        width, height = self.size
        m = self.config.image_margin_px
        u, v = np.linspace(m, width - 1 - m, 33), np.linspace(m, height - 1 - m, 33)

        def rays(px):
            """Return the (N, 2) x/z, y/z of pixels, the lens undone."""
            return cv2.undistortPoints(np.array(px, dtype=float).reshape(-1, 1, 2), self.K,
                                       self.D).reshape(-1, 2)

        left, right = (rays([(edge, i) for i in v])[:, 0] for edge in (u[0], u[-1]))
        top, bottom = (rays([(i, edge) for i in u])[:, 1] for edge in (v[0], v[-1]))
        return left.max(), right.min(), top.max(), bottom.min()

    def _lay(self, distances):
        """Return the _Grid of the views from `distances` (m) that show the whole board."""
        c = self.config
        turns = [(0.0, 0.0)] if 0.0 in c.tilts_deg else []
        turns += [(math.radians(tilt), azimuth) for tilt in c.tilts_deg if tilt > 0.0
                  for azimuth in np.radians(np.arange(-180.0, 180.0, c.azimuth_step_deg))]
        rolls = np.radians(np.arange(-180.0, 180.0, c.roll_step_deg))
        x0, x1, y0, y1 = self._band
        # the middle of the image is one of the places
        xs, ys = (c.aim_step * np.arange(math.ceil(low / c.aim_step),
                                         math.floor(high / c.aim_step) + 1)
                  for low, high in ((x0, x1), (y0, y1)))
        axes = np.meshgrid(distances, np.arange(len(turns)), rolls, xs, ys, indexing='ij')
        distance, turn, roll, x, y = (axis.ravel() for axis in axes)
        views = np.column_stack([distance, np.array(turns)[turn], roll, x, y])
        T = _poses_of(views)
        outline = self.spec.outline(c.border_m)
        points = self._seen(T, outline)
        z = points[..., 2]
        depth = z.min(axis=1) - self._nearest
        slack = np.stack([
            np.minimum(points[..., 0] - x0 * z, x1 * z - points[..., 0]).min(axis=1),
            np.minimum(points[..., 1] - y0 * z, y1 * z - points[..., 1]).min(axis=1)], axis=1)
        # its printed side faces the camera: far off the axis, a tilted board may show its back
        front = np.einsum('ni,ni->n', T[:, :3, 2], T[:, :3, 3]) > 0.0
        grid = _Grid(views, T, slack, depth)[(slack.min(axis=1) > 0.0) & (depth > 0.0) & front]
        grid = grid[self._square_px(grid.T) >= c.min_square_px]
        grid.slack = np.minimum(grid.slack, self._fingertip_slack(grid.T, outline)[:, None])
        return grid[grid.slack.min(axis=1) > 0.0]

    @staticmethod
    def _seen(T_cam_board, points):
        """Return the (N, M, 3) places in N cameras of board-frame `points` (M, 3), m."""
        return points @ T_cam_board[:, :3, :3].transpose(0, 2, 1) + T_cam_board[:, None, :3, 3]

    def _fingertip_slack(self, T_cam_board, outline):
        """Return the least shifts (m) that bring the `outline` in front of a fingertip."""
        c = self.config
        share = np.linspace(0.0, 1.0, 12, endpoint=False)[:, None, None]
        edges = (outline + share * (np.roll(outline, -1, axis=0) - outline)).reshape(-1, 3)
        x, y, z = np.moveaxis(self._seen(T_cam_board, edges), -1, 0)
        # hidden only when past all three limits, so the largest distance to one keeps it clear
        return np.maximum(np.maximum((c.fingertip_x[0] - c.fingertip_margin) * z - x,
                                     x - (c.fingertip_x[1] + c.fingertip_margin) * z),
                          (c.fingertip_y - c.fingertip_margin) * z - np.abs(y)).min(axis=1)

    def _square_px(self, T_cam_board):
        """Return each view's shortest distance (px) between neighbouring corners, lens undone."""
        points = self._seen(T_cam_board, self.spec.object_points())
        px = (points[..., :2] / points[..., 2:] * [self.K[0, 0], self.K[1, 1]]).reshape(
            -1, self.spec.rows, self.spec.cols, 2)
        return np.minimum(*(np.linalg.norm(np.diff(px, axis=axis), axis=3).min(axis=(1, 2))
                            for axis in (1, 2)))

    def _start(self, home_m):
        """Lay the grid for a board `home_m` from the camera at home, and set near and far."""
        c = self.config
        low = max(self._nearest, home_m - c.nearer_m)
        high = max(low, min(self._farthest, home_m + c.farther_m))
        self._grid = self._lay(np.linspace(low, high, c.distance_steps))
        usable = self._grid.usable_m()
        if len(usable):
            low, high = usable.min(), usable.max()
        self.near_m = float(low + (high - low) / 3.0)
        self.far_m = float(high - (high - low) / 3.0)

    # -- what happened ----------------------------------------------------------------

    def add_view(self, detection, epoch=0, candidate=None):
        """
        Take the board.Detection of an accepted view: only its measured pose counts.

        `epoch`: which board pose in the fixed frame it was taken at. The newest view's is the
        one that later views are proposed for. The first view is the one from home: the
        distances follow from its. `candidate`: the Candidate it was taken for, if any.
        """
        T = np.asarray(detection.T_cam_board, dtype=float)
        self._views.append(view_of(T))
        if self._grid is None:
            self._start(self._views[0].distance_m)
        self._epochs.append(epoch)
        if candidate is not None:
            self._went.append((epoch, candidate.view))
        self._turns.append(T[:3, :3].copy())
        self._close_round()

    def add_refusal(self, candidate, reason, tried=True):
        """
        Take a proposed Candidate that gave no view; `reason` is for the caller's records.

        `tried`: whether it was more than found out of reach beforehand, which is no attempt.
        """
        self._refused.append(candidate.view)
        if tried:
            self._close_round()

    def _close_round(self):
        """Count the last propose() as an attempt, once."""
        self._attempts += self._open
        self._open = False

    @property
    def attempts(self):
        """Return how many propose() calls were acted on."""
        return self._attempts

    @property
    def exhausted(self):
        """Return whether the attempts are used up or no view is left to propose."""
        return self._attempts >= self.config.max_attempts or self._empty

    # -- coverage ---------------------------------------------------------------------

    def _distinct(self):
        """Return {epoch: its measured Views without repeats of an earlier one}, in order."""
        kept = {}
        for epoch in dict.fromkeys(self._epochs):
            views = [view for view, at in zip(self._views, self._epochs) if at == epoch]
            cameras = _cameras(views)
            metres, angles = cameras.gaps(cameras)
            same = (metres < self.config.same_m) & (angles < math.radians(self.config.same_deg))
            first = []
            for i in range(len(views)):
                if not same[i, first].any():
                    first.append(i)
            kept[epoch] = [views[i] for i in first]
        return kept

    def _counted(self, open_too=False):
        """
        Return the distinct Views of the epochs with enough of them.

        `open_too`: with the newest epoch's, which may still get enough.
        """
        newest = self._epochs[-1] if self._epochs else None
        return [view for epoch, views in self._distinct().items() for view in views
                if len(views) >= self.config.epoch_views or open_too and epoch == newest]

    def _tilted(self, views):
        """Return those of `views` tilted enough to count for a side."""
        return [v for v in views if v.tilt_rad >= math.radians(self.config.side_tilt_deg)]

    def coverage(self):
        """
        Return what the measured views cover, as plain numbers for a report.

        `epochs` lists each with its number of distinct views and whether it `counts`;
        everything else is over those that do.
        """
        return dict(self._covered(self._counted()), epochs=[
            {'epoch': epoch, 'views': len(views),
             'counts': len(views) >= self.config.epoch_views}
            for epoch, views in self._distinct().items()])

    def _covered(self, views):
        """Return coverage()'s numbers of the given distinct Views."""
        tilted = self._tilted(views)
        sides = {name: 0 for name, _ in SIDES}
        for view in tilted:
            sides[SIDES[_side(view.azimuth_rad)][0]] += 1
        # the axis a camera is tilted about is square to its azimuth, and has no direction
        lines = np.array([view.azimuth_rad for view in tilted])
        apart = np.abs(np.mod(lines[:, None] - lines[None] + math.pi / 2.0, math.pi)
                       - math.pi / 2.0) if len(lines) else np.zeros(1)
        distances = [view.distance_m for view in views]
        axes = _axes(views)
        return {'views': len(views), 'sides': sides,
                'axis_angle_deg': math.degrees(apart.max()),
                'axis_span_deg': float(_widest(axes, axes).max()) if views else 0.0,
                'roll_span_deg': math.degrees(_span([view.roll_rad for view in views])),
                'near': sum(d <= self.near_m for d in distances) if distances else 0,
                'far': sum(d >= self.far_m for d in distances) if distances else 0}

    def gaps(self):
        """Return what is still missing, one text each; empty when complete."""
        c, have = self.config, self.coverage()
        gaps = []
        if have['views'] < c.min_views:
            alone = sum(epoch['views'] for epoch in have['epochs'] if not epoch['counts'])
            gaps.append(f"{have['views']} of {c.min_views} different views" + (
                f' ({alone} more in epochs of fewer than {c.epoch_views} count for nothing)'
                if alone else ''))
        full = [name for name, count in have['sides'].items() if count >= c.side_views]
        if len(full) < c.sides:
            short = ', '.join(f'{name} ({count})' for name, count in have['sides'].items()
                              if name not in full)
            gaps.append(f'{len(full)} of {c.sides} sides with {c.side_views} views tilted '
                        f"{c.side_tilt_deg:g} deg or more; short on the board's {short}")
        if have['axis_angle_deg'] < c.min_axis_angle_deg:
            gaps.append(f"the tilts' axes are {have['axis_angle_deg']:.0f} deg apart, not "
                        f'{c.min_axis_angle_deg:g}')
        if have['axis_span_deg'] < c.axis_span_deg:
            gaps.append(f"the views' axes span {have['axis_span_deg']:.0f} of "
                        f'{c.axis_span_deg:g} deg')
        if have['roll_span_deg'] < c.roll_span_deg:
            gaps.append(f"rolls span {have['roll_span_deg']:.0f} of {c.roll_span_deg:g} deg")
        for name, bound, side in (('near', self.near_m, 'nearer'), ('far', self.far_m, 'farther')):
            if have[name] < c.distance_views:
                gaps.append(f'{have[name]} of {c.distance_views} {name} views' + (
                    f' from {bound:.2f} m or {side}' if bound else ''))
        return gaps

    @property
    def done(self):
        """Return whether the measured views are complete."""
        return not self.gaps()

    # -- proposing --------------------------------------------------------------------

    def propose(self, T_fixed_board, spread, T_fixed_cam_now, T_fixed_cam_home, count):
        """
        Return up to `count` Candidates, best first; none when no possible view is left.

        `T_fixed_board`: the believed board pose. `spread`: BoardBelief.spread(), (m, rad).
        `T_fixed_cam_now`, `T_fixed_cam_home`: the camera's nominal optical pose now, and with
        the arm at home. There is none before the first view. Candidates after the first lie
        away from those before them, since a refusal often holds for its neighbours.
        """
        c = self.config
        self._open, self._empty = True, True
        if self._grid is None:
            return []
        T_board = np.asarray(T_fixed_board, dtype=float)
        now, home = (_Cameras((inverse(np.asarray(T, dtype=float)) @ T_board)[None])
                     for T in (T_fixed_cam_now, T_fixed_cam_home))
        # SAFETY: the fingertips stay clear of the board however far the belief is off
        lever = float(np.linalg.norm(self.spec.outline()[0]))
        metres, angles = self._grid.cameras.gaps(home)
        grid = self._grid[
            (metres[:, 0] <= c.reach_m) & (angles[:, 0] <= math.radians(c.reach_deg))
            & (self._grid.depth
               >= spread[0] + lever * math.sin(min(spread[1], math.pi / 2.0)))]
        framed = self._framed(grid, spread)
        grid, framed = grid[framed >= c.min_framed], framed[framed >= c.min_framed]
        allowed = np.ones(len(grid), dtype=bool)
        # before any view or refusal nearby the arm is taken to accept 1 / 1.6 of the poses near
        # home, and fewer the further the camera is from there
        metres, _ = grid.cameras.gaps(home)
        lean = np.arccos(np.clip(grid.cameras.R[:, :, 2] @ home.R[0, :, 2], -1.0, 1.0))
        novelty, likely = np.ones(len(grid)), 1.0
        unlikely = 0.6 * np.exp(0.5 * ((metres[:, 0] / c.easy_m) ** 2
                                       + (lean / math.radians(c.easy_deg)) ** 2))
        if self._refused:
            metres, angles = grid.cameras.gaps(_cameras(self._refused))
            allowed &= ~((metres < c.refused_m)
                         & (angles < math.radians(c.refused_deg))).any(axis=1)
            unlikely = unlikely + self._alike(metres, angles).sum(axis=1)
        if self._views:
            likely = likely + self._alike(
                *grid.cameras.gaps(_cameras(self._views))).sum(axis=1)
        # what an epoch that ended with too few views saw is new again
        useful = self._counted(open_too=True)
        if useful:
            metres, angles = grid.cameras.gaps(_cameras(useful))
            allowed &= ~((metres < c.same_m) & (angles < math.radians(c.same_deg))).any(axis=1)
            novelty = 1.0 - self._alike(metres, angles).max(axis=1)
        # a wrong mount makes the measured view another one than asked for, and would again
        went = [view for epoch, view in self._went if epoch == self._epochs[-1]]
        if went:
            metres, angles = grid.cameras.gaps(_cameras(went))
            allowed &= ~((metres < c.same_m) & (angles < math.radians(c.same_deg))).any(axis=1)
        accepted = likely / (likely + unlikely)
        worth = self._needed(grid)
        if len(useful) >= c.min_views:
            # any other view would use up an attempt for nothing
            allowed &= worth > 0.0
        worth = worth + c.novelty_gain * novelty
        metres, angles = grid.cameras.gaps(now)
        cost = (c.cost_per_m * metres + c.cost_per_rad * angles)[:, 0]
        chosen, crowd = [], np.ones(len(grid))
        for _ in range(count):
            if not allowed.any():
                break
            gain = np.where(allowed, worth * framed * accepted * crowd - cost, -np.inf)
            best = int(np.argmax(gain))
            chosen.append(Candidate(T_board @ inverse(grid.T[best]),
                                    View(*grid.views[best].tolist()), float(gain[best])))
            allowed[best] = False
            alike = self._alike(*grid.cameras.gaps(grid[[best]].cameras))
            crowd *= 1.0 - 0.8 * alike[:, 0]
        # crowding lowers gains as the list grows, so the order of choice is already best first
        self._empty = not chosen
        return chosen

    def _alike(self, metres, angles):
        """Return 1 for equal poses down to 0 for ones that say nothing about each other."""
        c = self.config
        return np.exp(-0.5 * ((metres / c.likeness_m) ** 2
                              + (angles / math.radians(c.likeness_deg)) ** 2))

    def _framed(self, grid, spread):
        """
        Return the chance of each view of a _Grid that the whole board is in view.

        A camera-fixed error b puts the belief off by the weighted mean of R_i b over the views
        it rests on; seen from a camera turned R, the board is off by (R^T mean(R_i) - I) b.
        """
        turns = grid.T[:, :3, :3]
        # the belief rests on the newest epoch's views
        seen = [turn for turn, epoch in zip(self._turns, self._epochs)
                if epoch == self._epochs[-1]]
        weights = recency_weights(len(seen))
        mean = np.einsum('i,iab->ab', weights, np.array(seen).transpose(0, 2, 1))
        shift = turns @ mean - np.eye(3)
        # a turned mount moves the board sideways by its distance times the turn
        error = np.hypot(spread[0], spread[1] * grid.views[:, 0])
        sigma = np.hypot(self.config.framing_floor_m,
                         error[:, None] * np.linalg.norm(shift[:, :2], axis=2))
        return erf(grid.slack / sigma / math.sqrt(2.0)).prod(axis=1)

    def _needed(self, grid):
        """Return what each view of a _Grid would add to the coverage that is missing."""
        c, views = self.config, self._counted(open_too=True)
        distance, tilt, azimuth, roll = grid.views[:, :4].T
        have = self._covered(views)
        counts = list(have['sides'].values())
        # a side is worth going for while it is short, also beyond the number asked for: one
        # side may turn out to be out of reach
        side = np.array([c.side_gain * max(0, c.side_views - n) / c.side_views for n in counts])
        if sum(n >= c.side_views for n in counts) >= c.sides:
            side /= 4.0
        need = side[np.round(np.degrees(azimuth) / 90.0).astype(int) % len(SIDES)]
        lines = np.array([view.azimuth_rad for view in self._tilted(views)])
        if len(lines) and have['axis_angle_deg'] < c.min_axis_angle_deg:
            need = need + c.side_gain * np.abs(np.sin(azimuth[:, None] - lines)).max(axis=1)
        need = np.where(tilt >= math.radians(c.side_tilt_deg), need, 0.0)
        if len(views) and have['axis_span_deg'] < c.axis_span_deg:
            # past it by what the mount's error may take from the span of the measured views
            goal = c.axis_span_deg + 5.0
            wider = np.minimum(goal, _widest(_axes(views), grid.cameras.R[:, :, 2]))
            need += c.side_gain * np.maximum(0.0, wider - have['axis_span_deg']) \
                / (goal - have['axis_span_deg'])
        # aims a little past the span asked for, as the measured roll differs from the planned
        goal = math.radians(c.roll_span_deg + 10.0)
        rolls = [view.roll_rad for view in views]
        span = _span(rolls)
        if have['roll_span_deg'] < c.roll_span_deg:
            each, which = np.unique(roll, return_inverse=True)
            wider = np.array([min(goal, _span(rolls + [one])) for one in each])
            need += c.roll_gain * np.maximum(0.0, wider - span)[which] / (goal - span)
        margin = (self.far_m - self.near_m) / 8.0
        need += c.distance_gain * (
            (have['near'] < c.distance_views) & (distance <= self.near_m - margin)
            | (have['far'] < c.distance_views) & (distance >= self.far_m + margin))
        return need
