"""
Keep a running estimate of where the fixed board is, from views through a doubtful camera mount.

A mount error is constant in the camera's frame, so it moves each view's board pose by a
different amount as the camera turns: averaging many views does not remove it, and a view's pose
predicts best where the board shows up in views turned little from it. BoardBelief therefore
weighs its newest views most, and its spread stays about as large as the mount error rather than
shrinking with the number of views.

It works in any frame that stays fixed with respect to the board; the caller chooses one. This
module imports no ROS package.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation

# each view weighs this share of the one after it
RECENCY = 0.5
# m, rad: the spread assumed before views show one, a mount wrong by 3 cm and 5 deg. Seen from
# farther than 0.34 m the turn alone moves the board by more than that
PRIOR_SPREAD_M = 0.03
PRIOR_SPREAD_RAD = math.radians(5.0)
# views the assumed spread weighs as much as
PRIOR_VIEWS = 3.0
# rad: a view turned further from the belief is no view of the same board
OUTLIER_RAD = math.radians(30.0)


def recency_weights(count):
    """Return the weights of `count` views, oldest first, that sum to 1."""
    weights = RECENCY ** np.arange(count - 1, -1, -1.0)
    return weights / weights.sum()


def outlier_m(distance_m, believed_m):
    """
    Return how far (m) from the belief a view of the same board may put it.

    `distance_m`: the camera's from the board, and `believed_m`: that of the views the belief
    rests on. Two views turned half round from each other differ by both their mount errors.
    """
    return 2.0 * PRIOR_SPREAD_M + PRIOR_SPREAD_RAD * (distance_m + believed_m)


class BoardBelief:
    """Estimate the board's pose in the caller's fixed frame."""

    def __init__(self):
        """Start without a view."""
        self._positions, self._rotations, self._weights = [], [], []
        self._distances = []

    def add(self, T_fixed_board, distance_m, weight=1.0):
        """
        Take one view's 4x4 board pose (m); return False when it is rejected as an outlier.

        `distance_m`: the camera's from the board. `weight`: its share besides its age, more
        than 0. The first view is always taken; a rejected one changes nothing.
        """
        T = np.asarray(T_fixed_board, dtype=float)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError('T_fixed_board must be a finite 4x4 pose')
        for name, value in (('distance_m', distance_m), ('weight', weight)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f'{name} must be more than 0, not {value!r}')
        rotation = Rotation.from_matrix(T[:3, :3])
        if self._positions:
            pose = self.pose
            turn = (Rotation.from_matrix(pose[:3, :3]).inv() * rotation).magnitude()
            limit = outlier_m(distance_m, np.average(self._distances, weights=self._shares()))
            if np.linalg.norm(T[:3, 3] - pose[:3, 3]) > limit or turn > OUTLIER_RAD:
                return False
        self._positions.append(T[:3, 3].copy())
        self._rotations.append(rotation.as_quat())
        self._weights.append(float(weight))
        self._distances.append(float(distance_m))
        return True

    def _shares(self):
        """Return the views' weights, by age and by what add() was given."""
        return recency_weights(self.count) * self._weights

    @property
    def count(self):
        """Return how many views were taken."""
        return len(self._positions)

    @property
    def pose(self):
        """Return where the board is, 4x4 in the fixed frame (m); None before the first view."""
        if not self._positions:
            return None
        weights = self._shares()
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(self._rotations).mean(weights).as_matrix()
        T[:3, 3] = np.average(self._positions, axis=0, weights=weights)
        return T

    def spread(self):
        """
        Return (m, rad): how far the views' board poses typically lie from the belief.

        All views count alike, blended with the assumed mount error, which is all there is
        before the views have turned. From far off that error's turn is what moves the board.
        """
        if not self._positions:
            return PRIOR_SPREAD_M, PRIOR_SPREAD_RAD
        pose = self.pose
        away = np.linalg.norm(np.array(self._positions) - pose[:3, 3], axis=1)
        turns = (Rotation.from_matrix(pose[:3, :3]).inv()
                 * Rotation.from_quat(self._rotations)).magnitude()

        def blend(prior, values):
            """Return the root mean square of `values` and PRIOR_VIEWS times `prior`."""
            total = PRIOR_VIEWS * prior ** 2 + float((np.asarray(values) ** 2).sum())
            return math.sqrt(total / (PRIOR_VIEWS + len(values)))

        prior_m = max(PRIOR_SPREAD_M, PRIOR_SPREAD_RAD * max(self._distances))
        return blend(prior_m, away), blend(PRIOR_SPREAD_RAD, turns)
