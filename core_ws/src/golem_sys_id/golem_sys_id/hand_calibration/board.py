"""
Find a checkerboard in one image, with its corners in a fixed order and its pose.

The board frame has its origin at the board's centre, +X along the columns, +Y along the rows
and +Z into the board, away from a camera that sees it. OpenCV may start a checkerboard from
either end, so detect() reads the squares' shades: the first corner is the one whose outer
diagonal square is dark. This needs an odd (cols + rows): an even board looks the same after a
half turn.

A flat board seen small and nearly face on fits two poses, tilted to opposite sides of the line
of sight. detect() solves both and refuses the frame when neither fits clearly better.

Pixels follow OpenCV: whole numbers are pixel centres. This module imports no ROS package.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np

# px: images lower than this are searched enlarged first
LOW_IMAGE_PX = 400
# enlargements searched in turn, for images below and from LOW_IMAGE_PX. The saddle detector
# misses squares below about 10 px of the searched image.
LOW_SCALES = (3, 2, 4)
HIGH_SCALES = (2, 1, 3)
# px a square's shortest side is enlarged to for the final corners: the detector's corner error
# is largest with squares of 14-19 px and settles from about 22 px
FINE_SQUARE_PX = 24.0
MAX_SCALE = 8
# squares kept around the outermost corners in the final search
CROP_SQUARES = 2.5
# share of the corners whose four squares must agree on which end is first
MIN_AGREEMENT = 0.9
# grey levels between dark and light squares below which the shades say nothing
MIN_CONTRAST = 12.0
# px, and share of the shortest square side: a worse fit has misplaced corners
MAX_RMS_PX = 1.0
MAX_RMS_SQUARES = 0.12
# px, plus a share of the shortest square side: one corner further off than this is misplaced,
# which the mean of all of them can hide
MAX_CORNER_PX = 0.4
MAX_CORNER_SQUARES = 0.1
# the second pose's error over the best's below which either may be the true one, unless the
# two are nearer than SAME_POSE_RAD and the choice hardly matters
MIN_AMBIGUITY = 1.5
SAME_POSE_RAD = math.radians(3.0)
# px: errors below this count as this in the ratio, so a perfect fit has a finite one
RMS_FLOOR_PX = 0.005


@dataclass(frozen=True)
class BoardSpec:
    """Describe a checkerboard by its inner corners; ValueError for an unusable one."""

    cols: int
    rows: int
    # m
    square_m: float

    def __post_init__(self):
        """Refuse a board that cannot be found or whose ends cannot be told apart."""
        for name in ('cols', 'rows'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 3:
                raise ValueError(f'{name} must be a whole number of at least 3, not {value!r}')
        if not math.isfinite(self.square_m) or self.square_m <= 0.0:
            raise ValueError(f'square_m must be more than 0, not {self.square_m!r}')
        if (self.cols + self.rows) % 2 == 0:
            raise ValueError(f'a board of {self.cols}x{self.rows} inner corners looks the same '
                             'turned by 180 deg: cols + rows must be odd')

    def object_points(self):
        """Return the inner corners (N, 3), m, board frame, row by row from the first corner."""
        return self.grid(self.cols, self.rows)

    def grid(self, cols, rows):
        """Return a centred (cols * rows, 3) grid of points one square apart, m, row by row."""
        x, y = np.meshgrid((np.arange(cols) - (cols - 1) / 2.0) * self.square_m,
                           (np.arange(rows) - (rows - 1) / 2.0) * self.square_m)
        return np.column_stack([x.ravel(), y.ravel(), np.zeros(cols * rows)])

    def outline(self, border_m=0.0):
        """Return the printed squares' four outer corners (4, 3), m, grown by `border_m`."""
        x = (self.cols + 1) * self.square_m / 2.0 + border_m
        y = (self.rows + 1) * self.square_m / 2.0 + border_m
        return np.array([[-x, -y, 0.0], [x, -y, 0.0], [x, y, 0.0], [-x, y, 0.0]])


@dataclass(frozen=True)
class Detection:
    """Hold one board found in one image."""

    # (N, 2) px, in object_points() order
    corners: np.ndarray
    # 4x4, m
    T_cam_board: np.ndarray
    # root mean square distance of the corners from the pose's projection, px
    rms_px: float
    # the second-best planar pose's error over the best's; inf when there is no second pose
    ambiguity: float
    # the shortest distance between neighbouring corners, px
    square_px: float
    # px from the printed squares' outline to the nearest image edge, negative when cut off
    edge_margin_px: float


def camera_matrices(K, D):
    """Return `K` as 3x3 and `D` as a flat array of coefficients (four zeros when empty)."""
    K = np.asarray(K, dtype=float).reshape(3, 3)
    D = np.zeros(0) if D is None else np.asarray(D, dtype=float).ravel()
    return K, D if D.size else np.zeros(4)


def project(points, T_cam_board, K, D):
    """Return the (N, 2) px of board-frame `points` through the lens."""
    K, D = camera_matrices(K, D)
    rvec, _ = cv2.Rodrigues(T_cam_board[:3, :3])
    px, _ = cv2.projectPoints(np.asarray(points, dtype=float), rvec, T_cam_board[:3, 3], K, D)
    return px.reshape(-1, 2)


def detect(gray, K, D, spec):
    """
    Return (Detection, None) for the board in uint8 image `gray`, or (None, why not).

    `K`, `D`: the camera's matrix and distortion coefficients as camera_info has them.
    """
    K, D = camera_matrices(K, D)
    corners = _find(gray, spec)
    if corners is None:
        return None, 'no board found'
    grid = corners.reshape(spec.rows, spec.cols, 2)
    if _area(grid) < 0.0:
        # a camera in front of the board sees +X to +Y turn clockwise in the image
        grid = grid[:, ::-1]
    corners = grid.reshape(-1, 2)
    square_px = float(min(_sides(grid)))
    poses = _planar_poses(corners, K, D, spec)
    if not poses:
        return None, 'the corners give no pose'
    turned = _starts_at_wrong_end(gray, poses[0][1], K, D, spec)
    if turned is None:
        return None, "the squares' shades do not settle which end is first"
    if turned:
        corners = corners[::-1].copy()
        poses = _planar_poses(corners, K, D, spec)
        if not poses:
            return None, 'the corners give no pose'
    rms, T = poses[0]
    if rms > min(MAX_RMS_PX, MAX_RMS_SQUARES * square_px):
        return None, f'the corners do not fit a flat board ({rms:.2f} px)'
    worst = np.linalg.norm(project(spec.object_points(), T, K, D) - corners, axis=1).max()
    if worst > MAX_CORNER_PX + MAX_CORNER_SQUARES * square_px:
        return None, f'a corner does not fit a flat board ({worst:.2f} px off)'
    ambiguity = math.inf
    if len(poses) > 1:
        ambiguity = max(poses[1][0], RMS_FLOOR_PX) / max(rms, RMS_FLOOR_PX)
        apart = _angle(T, poses[1][1])
        if ambiguity < MIN_AMBIGUITY and apart > SAME_POSE_RAD:
            return None, (f'two poses {math.degrees(apart):.0f} deg apart fit alike '
                          f'(error ratio {ambiguity:.2f})')
    height, width = gray.shape[:2]
    # the outline is where the squares end; its sides are straight on the board, not in the image
    edge = project(spec.outline(), T, K, D)
    margin = min(edge.min(), (width - 1 - edge[:, 0]).min(), (height - 1 - edge[:, 1]).min())
    return Detection(corners, T, float(rms), float(ambiguity), square_px, float(margin)), None


def _saddles(gray, spec, scale):
    """Return the corners (N, 2) px found in `gray` enlarged `scale` times, or None."""
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    found, corners = cv2.findChessboardCornersSB(gray, (spec.cols, spec.rows),
                                                 flags=cv2.CALIB_CB_ACCURACY)
    if not found:
        return None
    return (corners.reshape(-1, 2).astype(float) + 0.5) / scale - 0.5


def _find(gray, spec):
    """Return the corners (N, 2) px in the detector's order, or None: search, then refine."""
    for scale in LOW_SCALES if gray.shape[0] < LOW_IMAGE_PX else HIGH_SCALES:
        corners = _saddles(gray, spec, scale)
        if corners is not None:
            break
    else:
        return None
    sides = _sides(corners.reshape(spec.rows, spec.cols, 2))
    pad = CROP_SQUARES * max(sides)
    low = np.maximum(np.floor(corners.min(axis=0) - pad), 0).astype(int)
    high = np.ceil(corners.max(axis=0) + pad).astype(int) + 1
    fine = min(MAX_SCALE, max(1, math.ceil(FINE_SQUARE_PX / max(min(sides), 1e-3))))
    again = _saddles(gray[low[1]:high[1], low[0]:high[0]], spec, fine)
    return corners if again is None else again + low


def _sides(grid):
    """Return the (shortest, longest) distance between neighbours in a (rows, cols, 2) grid."""
    sides = np.concatenate([np.linalg.norm(np.diff(grid, axis=axis), axis=2).ravel()
                            for axis in (0, 1)])
    return float(sides.min()), float(sides.max())


def _area(grid):
    """Return the signed area (px^2) turned through from the columns' to the rows' direction."""
    a, b = grid[-1, -1] - grid[0, 0], grid[-1, 0] - grid[0, -1]
    return float(a[0] * b[1] - a[1] * b[0]) / 2.0


def _planar_poses(corners, K, D, spec):
    """Return [(rms px, T_cam_board)], best first: the one or two poses of a flat board."""
    points = spec.object_points()
    count, rvecs, tvecs, _ = cv2.solvePnPGeneric(points, corners, K, D,
                                                 flags=cv2.SOLVEPNP_IPPE)
    poses = []
    for rvec, tvec in zip(rvecs[:count], tvecs[:count]):
        rvec, tvec = cv2.solvePnPRefineLM(points, corners, K, D, rvec.copy(), tvec.copy())
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        # in front of the camera, and seen from its printed side
        if not np.isfinite(T).all() or T[2, 3] <= 0.0 or T[:3, 2] @ T[:3, 3] <= 0.0:
            continue
        error = project(points, T, K, D) - corners
        poses.append((float(np.sqrt((error ** 2).sum(axis=1).mean())), T))
    poses.sort(key=lambda pose: pose[0])
    # both may refine to one pose: then there is no second one
    if len(poses) == 2 and _angle(poses[0][1], poses[1][1]) < 1e-3:
        poses.pop()
    return poses


def _angle(A, B):
    """Return the angle (rad) between the rotations of two poses."""
    return float(np.linalg.norm(cv2.Rodrigues(A[:3, :3].T @ B[:3, :3])[0]))


def _starts_at_wrong_end(gray, T_cam_board, K, D, spec):
    """
    Return whether the corners of `T_cam_board` run from the wrong end; None when unsettled.

    Each corner compares its two dark squares with its two light ones, so uneven light does not
    matter. Nearly all must agree. The two outer squares the order is defined by must besides
    look like the square across their corner, not like the other two there.
    """
    centres = spec.grid(spec.cols + 1, spec.rows + 1)
    offsets = 0.2 * spec.square_m * np.array([[0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]])
    points = (centres[:, None] + np.pad(offsets, ((0, 0), (0, 1)))).reshape(-1, 3)
    px = project(points, T_cam_board, K, D).astype(np.float32)
    height, width = gray.shape[:2]
    if (px < 0).any() or (px > [width - 1, height - 1]).any():
        return None
    shades = cv2.remap(gray.astype(np.float32), px[:, :1], px[:, 1:], cv2.INTER_LINEAR)
    shades = shades.reshape(spec.rows + 1, spec.cols + 1, -1).mean(axis=2)
    sign = (-1.0) ** np.add.outer(np.arange(spec.rows), np.arange(spec.cols))
    # positive where the squares on the corner's main diagonal are the darker ones
    darker = sign * (shades[:-1, 1:] + shades[1:, :-1] - shades[:-1, :-1] - shades[1:, 1:]) / 2.0
    if abs(np.median(darker)) < MIN_CONTRAST:
        return None
    right = np.sign(np.median(darker))
    if np.mean(darker * right > 0.0) < MIN_AGREEMENT:
        return None
    for end in (shades[:2, :2], shades[::-1, ::-1][:2, :2]):
        if abs(end[0, 0] - end[1, 1]) >= abs(end[0, 0] - (end[0, 1] + end[1, 0]) / 2.0):
            return None
    return bool(right < 0.0)
