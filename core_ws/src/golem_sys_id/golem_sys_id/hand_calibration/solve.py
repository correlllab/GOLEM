"""
Solve where a hand's camera sits in its mount from the views of one hand.

In every view the chain foot - mount - camera - board must end at the same board. The unknowns
are the camera's pose in the mount, X, the board's pose in the foot at the first view, B, and
five numbers of the camera. A view's error is the small motion between B and the board as the
view has it, six numbers in the board's frame:

    e = log(inverse(B) * T_foot_mount * X * T_cam_board)

Generalised least squares weighs these errors by what is expected to cause them: the corners'
noise; the arm's reading, off by a random turn at the mount; and the standing foot, which creeps,
a random walk in time that makes near views agree better than distant ones. Restricted
likelihood picks the sizes of the last two, and whether the foot jumped where the collector lost
the board's place, from the views themselves.

A constant error of the wrist's last joint is the same as a turned camera, so no view shows it.

Motions are (m, m, m, rad, rad, rad), applied on the right. This module imports no ROS package.
"""

from dataclasses import dataclass
import itertools

import cv2
from golem_sys_id.hand_calibration.board import project
from golem_sys_id.hand_calibration.reach import inverse
import numpy as np
from scipy.spatial.transform import Rotation

# the sizes tried. Creep: m per root second along the floor, and the share of it in height and tilt
CREEP = (0.0, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3)
CREEP_LIFT = (0.1, 0.3, 1.0)
# rad the arm's reading is off by, in each axis at the mount
ARM_RAD = tuple(np.radians((0.0, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)))
# m from the mount to where the arm's reading errors turn about: its share of position error
ARM_LEVER_M = 0.4
# m of creep that go with 1 rad of turning: about 0.1 deg for each mm
CREEP_LEVER_M = 0.57
# m and rad a foot may jump where the collector lost the board's place: larger than any step
JUMP = np.array([0.5, 0.5, 0.1, 0.3, 0.3, 1.0])

# standard deviations allowed to the camera's numbers around camera_info's: focal length (share),
# image centre x and y (px), and k1 and k2 on top of its lens (assumed, not measured)
CAMERA_SIGMA = np.array([0.003, 2.0, 2.0, 0.05, 0.05])
# rounds of solving and correcting the corners by the camera's numbers, and the change, in
# standard deviations, that ends them
ROUNDS = 8
SETTLED = 0.01
# steps of least squares in one fit, at most
STEPS = 25
# times the noise sizes are picked at most, each time from the fit the last ones gave: a big jump
# of the foot spoils the first fit
PICKS = 4

# a view's squared distance (6 numbers) from what the others predict that marks it as wrong:
# the 99.9 % point. At most this share of the views is dropped
OUTLIER = 22.46
MAX_DROPPED = 0.2
# fewer views do not settle the unknowns
FEWEST_VIEWS = 4


class SolveError(Exception):
    """Say why a hand's views give no camera pose."""


@dataclass(frozen=True)
class HandViews:
    """Hold one hand's usable frames, F of them, in time order."""

    # (F, 4, 4), m
    T_foot_mount: np.ndarray
    T_cam_board: np.ndarray
    # (F, N, 2) px as the camera saw them, and the same corners on the board (N, 3), m
    corners: np.ndarray
    points: np.ndarray
    # (F,) the view and the board epoch of each frame, and its time, s
    view: np.ndarray
    epoch: np.ndarray
    stamp: np.ndarray
    # camera_info's matrix and distortion coefficients
    K: np.ndarray
    D: np.ndarray
    # 4x4, the camera's pose in the mount to start from
    T_mount_cam: np.ndarray


@dataclass(frozen=True)
class Solution:
    """Hold a hand's solved camera pose and what the views say about it."""

    # 4x4, m
    T_mount_cam: np.ndarray
    # (6, 6), m and rad, of a motion in the camera's frame
    covariance: np.ndarray
    # the five numbers CAMERA_SIGMA lists, relative to camera_info's
    camera: np.ndarray
    # m per root second; rad; whether the foot jumped between board epochs
    creep: float
    arm_rad: float
    jumped: bool
    # the numbers of the views used and of those dropped as wrong
    views: tuple
    dropped: tuple
    # the largest squared distance left among the views used
    worst: float
    # 4x4, the board in the foot at the first and at the last view used, and those views' stamps
    T_foot_board: tuple
    stamps: tuple

    @property
    def error_m(self):
        """Return the predicted error of the camera's place, m."""
        return float(np.sqrt(np.trace(self.covariance[:3, :3])))

    @property
    def error_rad(self):
        """Return the predicted error of the camera's direction, rad."""
        return float(np.sqrt(np.trace(self.covariance[3:, 3:])))


# -- motions --------------------------------------------------------------------------


def _hat(p):
    """Return the (..., 3, 3) matrices of the cross products with `p` (..., 3)."""
    out = np.zeros(p.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -p[..., 2], p[..., 1], -p[..., 0]
    return out - np.swapaxes(out, -1, -2)


def _motion(T):
    """Return poses `T` (F, 4, 4) as motions (F, 6)."""
    return np.concatenate([T[:, :3, 3], Rotation.from_matrix(T[:, :3, :3]).as_rotvec()], axis=1)


def _pose(motion):
    """Return the 4x4 pose of a `motion`."""
    T = np.eye(4)
    T[:3, 3], T[:3, :3] = motion[:3], Rotation.from_rotvec(motion[3:]).as_matrix()
    return T


def _into(T):
    """Return the (F, 6, 6) that turn a small motion before poses `T` into the same after them."""
    R = np.swapaxes(T[:, :3, :3], 1, 2)
    out = np.zeros((len(T), 6, 6))
    out[:, :3, :3] = out[:, 3:, 3:] = R
    out[:, :3, 3:] = -R @ _hat(T[:, :3, 3])
    return out


# -- the views, linearised ------------------------------------------------------------


def _camera_matrix(K, camera):
    """Return `K` with the `camera` numbers' focal length and centre."""
    out = np.array(K, dtype=float)
    out[[0, 1], [0, 1]] *= 1.0 + camera[0]
    out[:2, 2] += camera[1:3]
    return out


class _Chain:
    """
    Hold the views' errors as they change with the unknowns, for given camera numbers.

    F frames of V views: T_cam_board (F, 4, 4), weight (F, 6, 6); views (V,), their numbers; first
    (V,), each one's first frame; index (F,), each frame's view; stamp (V,), s; epoch (V,);
    mean_covariance and corner_noise (V, 6, 6); by_mount (V, 6, 6) and by_camera (V, 6, 5), how the
    errors change with X and with the camera's numbers.
    """

    def __init__(self, hand, camera):
        """Find the board in every frame with the corners corrected by `camera`."""
        self.hand = hand
        self.camera = camera
        flat = cv2.undistortPoints(hand.corners.reshape(-1, 1, 2), hand.K, hand.D, P=hand.K)
        flat = cv2.undistortPoints(flat, _camera_matrix(hand.K, camera),
                                   np.r_[camera[3:], 0.0, 0.0], P=hand.K)
        corners = flat.reshape(hand.corners.shape)
        self.T_cam_board = np.array([_refined(hand.points, px, hand.K, T)
                                     for px, T in zip(corners, hand.T_cam_board)])
        errors = np.array([project(hand.points, T, hand.K, None) - px
                           for px, T in zip(corners, self.T_cam_board)])
        # px, in each axis: 2N numbers of a frame less the pose's 6
        count = 2 * len(hand.points)
        sigma = max(np.sqrt((errors ** 2).sum(axis=(1, 2)).mean() / (count - 6)), 1e-6)
        self.views, self.first, self.index, frames = np.unique(
            hand.view, return_index=True, return_inverse=True, return_counts=True)
        by_board, by_camera = self._corner_slopes()
        # what a frame's corners know of the board's motion, and how the camera's numbers shift it
        known = np.einsum('fnia,fnib->fab', by_board, by_board)
        shift = -np.linalg.solve(known, np.einsum('fnia,fnib->fab', by_board, by_camera))
        self.weight = known / sigma ** 2
        self.mean_covariance = np.linalg.inv(self._sum(self.weight))
        # frames of a still view repeat one error: more of them do not make it smaller
        self.corner_noise = self.mean_covariance * frames[:, None, None]
        self.by_camera = self._mean(shift)
        self.by_mount = self._mean(_into(self.T_cam_board))
        self.stamp = self._sum(hand.stamp) / frames
        self.epoch = hand.epoch[self.first]

    def _corner_slopes(self):
        """Return how the corners move, px, with the board (F, N, 2, 6) and with the camera."""
        fx, fy = self.hand.K[0, 0], self.hand.K[1, 1]
        R = self.T_cam_board[:, :3, :3]
        p = np.einsum('fij,nj->fni', R, self.hand.points) + self.T_cam_board[:, None, :3, 3]
        x, y, z = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2], p[..., 2]
        none, one, r2 = np.zeros_like(x), np.ones_like(x), x ** 2 + y ** 2
        by_point = np.stack([np.stack([fx / z, none, -fx * x / z], axis=-1),
                             np.stack([none, fy / z, -fy * y / z], axis=-1)], axis=-2)
        by_place = np.einsum('fnij,fjk->fnik', by_point, R)
        by_turn = -np.einsum('fnij,njk->fnik', by_place, _hat(self.hand.points))
        by_camera = np.stack([np.stack([fx * x, one, none, fx * x * r2, fx * x * r2 ** 2], -1),
                              np.stack([fy * y, none, one, fy * y * r2, fy * y * r2 ** 2], -1)],
                             axis=-2)
        return np.concatenate([by_place, by_turn], axis=-1), by_camera

    def _sum(self, values):
        """Return the per-view sums of per-frame `values`."""
        out = np.zeros((len(self.views),) + values.shape[1:])
        np.add.at(out, self.index, values)
        return out

    def _mean(self, values):
        """Return the per-view means of per-frame (F, 6, k) `values`, weighed by the corners."""
        return self.mean_covariance @ self._sum(self.weight @ values)

    def errors(self, X, B):
        """Return each view's error, (V, 6), for camera pose `X` and board pose `B`."""
        ends = inverse(B) @ self.hand.T_foot_mount @ X @ self.T_cam_board
        return self._mean(_motion(ends)[..., None])[..., 0]

    def covariance(self, use, X, B, noise):
        """Return the errors' covariance, (6V, 6V), of the views `use` under `noise`."""
        creep, lift, arm_rad, jump = noise
        count = len(use)
        # the arm's error is before the camera, the foot's before the board
        at_mount = _into(X @ self.T_cam_board[self.first[use]])
        arm = np.repeat([arm_rad * ARM_LEVER_M, arm_rad], 3)
        alone = self.corner_noise[use] + (at_mount * arm ** 2) @ np.swapaxes(at_mount, 1, 2)
        turn = creep / CREEP_LEVER_M
        steps = np.array([creep, creep, lift * creep, lift * turn, lift * turn, turn])
        at_foot = _into(B[None])[0]
        shared = np.multiply.outer(_since(self.stamp[use]), (at_foot * steps ** 2) @ at_foot.T)
        if jump:
            shared += np.multiply.outer(_since(self.epoch[use]),
                                        (at_foot * JUMP ** 2) @ at_foot.T)
        out = shared.transpose(0, 2, 1, 3)
        views = np.arange(count)
        out[views, :, views, :] += alone
        return out.reshape(6 * count, 6 * count)


def _refined(points, px, K, T):
    """Return the board pose (4x4) that fits the undistorted corners `px`, from pose `T`."""
    rvec, tvec = cv2.solvePnPRefineLM(points, px, K, None, cv2.Rodrigues(T[:3, :3])[0],
                                      T[:3, 3].reshape(3, 1).copy())
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return out


def _since(values):
    """Return the (V, V) covariance of a random walk seen at `values` since the first."""
    values = values - values.min()
    return np.minimum.outer(values, values)


# -- least squares --------------------------------------------------------------------


@dataclass
class _Fit:
    """Hold a fit of the views `use` under `noise` (creep, lift, arm rad, jump)."""

    use: np.ndarray
    noise: tuple
    X: np.ndarray
    B: np.ndarray
    camera: np.ndarray
    covariance: np.ndarray = None


def _slopes(chain, use):
    """Return how the errors of the views `use` change with X, B and the camera, (6V, 17)."""
    board = np.broadcast_to(-np.eye(6), (len(use), 6, 6))
    return np.concatenate([chain.by_mount[use], board, chain.by_camera[use]],
                          axis=2).reshape(6 * len(use), -1)


def _step(chain, fit, noise):
    """Return (step, its covariance, minus log restricted likelihood) from `fit` under `noise`."""
    errors = chain.errors(fit.X, fit.B)[fit.use] + chain.by_camera[fit.use] @ fit.camera
    root = np.linalg.cholesky(chain.covariance(fit.use, fit.X, fit.B, noise))
    white = np.linalg.solve(root, np.c_[_slopes(chain, fit.use), errors.ravel()])
    # the camera's numbers stay near camera_info's
    prior = np.c_[np.zeros((5, 12)), np.diag(1.0 / CAMERA_SIGMA),
                  (chain.camera + fit.camera) / CAMERA_SIGMA]
    white = np.r_[white, prior]
    normal = white[:, :-1].T @ white[:, :-1]
    scale = np.sqrt(np.diag(normal))
    scaled = normal / np.outer(scale, scale)
    covariance = np.linalg.inv(scaled) / np.outer(scale, scale)
    step = -covariance @ (white[:, :-1].T @ white[:, -1])
    rest = white[:, -1] + white[:, :-1] @ step
    cost = (rest @ rest / 2.0 + np.log(np.diag(root)).sum() + np.linalg.slogdet(scaled)[1] / 2.0
            + np.log(scale).sum())
    return step, covariance, cost


def _solve(chain, fit, noise):
    """Return the _Fit under `noise` that starts from `fit`."""
    fit = _Fit(fit.use, noise, fit.X, fit.B, fit.camera)
    for _ in range(STEPS):
        step, fit.covariance, _ = _step(chain, fit, noise)
        fit.X, fit.B = fit.X @ _pose(step[:6]), fit.B @ _pose(step[6:12])
        fit.camera = fit.camera + step[12:]
        if np.abs(step).max() < 1e-8:
            break
    return fit


def _fit(chain, use, start):
    """Return the _Fit of the views `use` from camera pose `start`, noise sizes picked."""
    frame = chain.first[use[0]]
    B = chain.hand.T_foot_mount[frame] @ start @ chain.T_cam_board[frame]
    fit = _solve(chain, _Fit(use, (), start, B, np.zeros(5)),
                 (1e-4, CREEP_LIFT[0], np.radians(0.02), False))
    jumps = (False, True) if len(np.unique(chain.epoch[use])) > 1 else (False,)
    sizes = [noise for noise in itertools.product(CREEP, CREEP_LIFT, ARM_RAD, jumps)
             # without creep its lift says nothing
             if noise[0] > 0.0 or noise[1] == CREEP_LIFT[0]]
    for _ in range(PICKS):
        noise = min(sizes, key=lambda noise: _step(chain, fit, noise)[2])
        if noise == fit.noise:
            break
        fit = _solve(chain, fit, noise)
    return fit


def _left_out(chain, fit):
    """Return each view's squared distance (6 numbers) from what the others predict for it."""
    errors = chain.errors(fit.X, fit.B)[fit.use] + chain.by_camera[fit.use] @ fit.camera
    slopes = _slopes(chain, fit.use)
    inverted = np.linalg.inv(chain.covariance(fit.use, fit.X, fit.B, fit.noise))
    normal = slopes.T @ inverted @ slopes
    normal[12:, 12:] += np.diag(1.0 / CAMERA_SIGMA ** 2)
    rest = inverted - inverted @ slopes @ np.linalg.solve(normal, slopes.T @ inverted)
    count, views = len(fit.use), np.arange(len(fit.use))
    pull = (rest @ errors.ravel()).reshape(count, 6)
    own = rest.reshape(count, 6, count, 6)[views, :, views, :]
    return np.einsum('va,va->v', pull, np.linalg.solve(own, pull[..., None])[..., 0])


def _without_outliers(chain, start):
    """Return the _Fit without the views that disagree, worst first, and the worst left over."""
    use = np.arange(len(chain.views))
    fewest = max(FEWEST_VIEWS, len(use) - int(MAX_DROPPED * len(use)))
    while True:
        fit = _fit(chain, use, start)
        far = _left_out(chain, fit)
        worst = int(np.argmax(far))
        if far[worst] <= OUTLIER or len(use) <= fewest:
            return fit, float(far[worst])
        use = np.delete(use, worst)


def solve(hand):
    """Return the Solution of a HandViews; SolveError when its views do not settle one."""
    count = len(np.unique(hand.view))
    if count < FEWEST_VIEWS:
        raise SolveError(f'only {count} usable views, at least {FEWEST_VIEWS} are needed')
    camera = np.zeros(5)
    try:
        for _ in range(ROUNDS):
            chain = _Chain(hand, camera)
            fit, worst = _without_outliers(chain, hand.T_mount_cam)
            camera = camera + fit.camera
            if np.abs(fit.camera / CAMERA_SIGMA).max() < SETTLED:
                break
    except (np.linalg.LinAlgError, cv2.error) as error:
        raise SolveError(f'the views do not settle the camera pose: {error}') from None
    if not np.isfinite(fit.covariance).all() or not np.isfinite(fit.X).all():
        raise SolveError('the views do not settle the camera pose')
    used = chain.views[fit.use]
    ends = chain.errors(fit.X, fit.B)[fit.use[[0, -1]]]
    creep, _, arm_rad, jumped = fit.noise
    return Solution(
        T_mount_cam=fit.X, covariance=fit.covariance[:6, :6], camera=camera, creep=creep,
        arm_rad=float(arm_rad), jumped=jumped, views=tuple(int(n) for n in used),
        dropped=tuple(int(n) for n in np.setdiff1d(chain.views, used)), worst=worst,
        T_foot_board=tuple(fit.B @ _pose(end) for end in ends),
        stamps=tuple(float(chain.stamp[i]) for i in fit.use[[0, -1]]))
