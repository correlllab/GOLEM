"""Test how the board belief weighs, spreads and rejects views."""

import math

from golem_sys_id.hand_calibration.belief import (
    BoardBelief, PRIOR_SPREAD_M, PRIOR_SPREAD_RAD)
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def pose(rotvec_deg, position):
    """Return a 4x4 pose from a rotation vector (deg) and a position (m)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix()
    T[:3, 3] = position
    return T


def test_an_empty_belief_has_no_pose():
    """Without a view there is no pose, and the spread is the assumed mount error."""
    belief = BoardBelief()
    assert belief.pose is None and belief.count == 0
    assert belief.spread() == (PRIOR_SPREAD_M, PRIOR_SPREAD_RAD)


def test_the_first_view_is_the_belief():
    """One view is taken as it is, and its spread is still about the assumed one."""
    belief, T = BoardBelief(), pose([170.0, 20.0, 5.0], [0.5, 0.1, -0.2])
    assert belief.add(T, 0.35)
    assert belief.count == 1 and np.allclose(belief.pose, T)
    assert 0.8 * PRIOR_SPREAD_M < belief.spread()[0] <= PRIOR_SPREAD_M


def test_the_newest_views_weigh_most():
    """The belief lies nearer the last view, more so with a larger weight."""
    light, heavy = BoardBelief(), BoardBelief()
    for belief, weight in ((light, 1.0), (heavy, 5.0)):
        belief.add(pose([0, 0, 0], [0, 0, 0]), 0.35)
        assert belief.add(pose([0, 0, 6], [0.03, 0, 0]), 0.35, weight)
    assert light.pose[0, 3] == pytest.approx(0.02)
    assert light.pose[0, 3] < heavy.pose[0, 3] < 0.03
    turn = Rotation.from_matrix(light.pose[:3, :3]).magnitude()
    assert math.degrees(turn) == pytest.approx(4.0, abs=0.05)


def test_an_outlier_changes_nothing():
    """A view far off in place or turn is rejected and leaves pose, count and spread alone."""
    belief = BoardBelief()
    belief.add(pose([0, 0, 0], [0, 0, 0]), 0.35)
    before = belief.pose, belief.spread()
    assert not belief.add(pose([0, 0, 0], [0.3, 0, 0]), 0.35)
    assert not belief.add(pose([50, 0, 0], [0, 0, 0]), 0.35)
    assert belief.count == 1
    assert np.allclose(belief.pose, before[0]) and belief.spread() == before[1]


def test_the_spread_follows_the_mount_error():
    """Views that agree shrink the spread; a mount error seen from many turns keeps it up."""
    agree, wrong = BoardBelief(), BoardBelief()
    mount = pose([3, 3, 3], [0.03, -0.02, 0.0])
    for turn in range(0, 360, 30):
        # a camera 0.3 m from a board at the origin, turned about its optical axis
        camera = pose([0, 0, turn], [0, 0, -0.3])
        assert agree.add(np.eye(4), 0.3)
        assert wrong.add(camera @ mount @ np.linalg.inv(camera), 0.3)
    assert agree.spread()[0] < 0.6 * PRIOR_SPREAD_M
    assert wrong.spread()[0] > PRIOR_SPREAD_M


def test_a_mount_error_seen_from_far_off_is_no_outlier():
    """The assumed mount error moves a board 1 m away by 0.12 m, and one 0.35 m away by 0.06 m."""
    for distance, taken in ((1.0, True), (0.35, False)):
        belief = BoardBelief()
        belief.add(np.eye(4), distance)
        # both views wrong by nearly all of it, to opposite sides
        assert belief.add(pose([0, 0, 0], [0.21, 0, 0]), distance) == taken
        assert not belief.add(pose([0, 0, 0], [0.5, 0, 0]), distance)


def test_a_board_far_off_starts_with_a_wider_spread():
    """SAFETY: the clearances are padded by what 5 deg of mount error does over the distance."""
    near, far = BoardBelief(), BoardBelief()
    near.add(np.eye(4), 0.3)
    far.add(np.eye(4), 1.0)
    assert near.spread()[0] == pytest.approx(PRIOR_SPREAD_M * math.sqrt(3 / 4))
    assert far.spread()[0] == pytest.approx(PRIOR_SPREAD_RAD * math.sqrt(3 / 4))


@pytest.mark.parametrize('T, distance, weight', [
    (np.full((4, 4), np.nan), 0.3, 1.0), (np.eye(3), 0.3, 1.0), (np.eye(4), 0.3, 0.0),
    (np.eye(4), 0.3, math.nan), (np.eye(4), 0.0, 1.0), (np.eye(4), math.inf, 1.0)])
def test_unusable_input_raises(T, distance, weight):
    """A pose that is not finite and 4x4, or a distance or weight not above 0, is an error."""
    with pytest.raises(ValueError):
        BoardBelief().add(T, distance, weight)
