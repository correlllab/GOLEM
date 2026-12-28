"""Check how far the arms' joint solutions may go, without ROS."""

import numpy as np
import pytest

from golem_control.model.arm_range import solution_ranges

NAMES = ['torso_joint', 'left_elbow_joint', 'left_wrist_roll_joint']
BOUNDS = (np.full(3, -1.0), np.full(3, 1.0))
SOLVE = (np.array([-0.5, -0.99, -0.7]), np.array([0.5, 0.99, 0.7]))


def ranges(arm_range=None):
    """Return the ranges of three made-up joints with a posture margin of 0.05 rad."""
    return solution_ranges(NAMES, BOUNDS, SOLVE, 0.05, arm_range)


def test_the_solve_stays_within_the_posture():
    """A solution the posture is then cut from would leave the hand off a solved goal."""
    (low, high), (posture_low, posture_high) = ranges()
    np.testing.assert_allclose(low, [-0.5, -0.95, -0.7])
    np.testing.assert_allclose(high, [0.5, 0.95, 0.7])
    np.testing.assert_allclose(posture_low, -0.95)
    np.testing.assert_allclose(posture_high, 0.95)


def test_a_named_joint_goes_to_its_margin_at_the_named_end():
    """Move only the named end of the named joint, for the solve and the posture alike."""
    (low, high), (posture_low, posture_high) = ranges({'left_wrist_roll_joint': [0.03, None]})
    assert low[2] == posture_low[2] == pytest.approx(-0.97)
    assert high[2] == pytest.approx(0.7) and posture_high[2] == pytest.approx(0.95)
    np.testing.assert_allclose(low[:2], [-0.5, -0.95])


@pytest.mark.parametrize('arm_range', [
    {'torso_joint': [0.0, 0.0]},             # not an elbow or a wrist
    {'left_knee_joint': [0.0, 0.0]},         # not of the upper body
    {'left_elbow_joint': 0.05},              # not a pair
    {'left_elbow_joint': [-0.01, None]},     # past the bounds
    {'left_elbow_joint': [0.2, None]},       # less room than without it
])
def test_a_wrong_range_is_refused(arm_range):
    """SAFETY: refuse an entry that would pass the bounds, take room or name another joint."""
    with pytest.raises(ValueError):
        ranges(arm_range)
