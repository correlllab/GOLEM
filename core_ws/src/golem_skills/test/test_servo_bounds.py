"""
Test the world-frame servo's bounds on a blocked hand: the no-progress stop and the target shift.

No ROS graph is needed; importing the skill needs the workspace's messages.
"""

import numpy as np
import pytest

from golem_skills.base import bounded_shift, servo_stalled
from golem_skills.skills.grasp import CONTACT_MAX_SHIFT_M, CONTACT_PROGRESS_M


def test_a_fix_that_does_not_approach_stalls():
    """A drift fix that leaves the error within CONTACT_PROGRESS_M of the best stalls the servo."""
    assert servo_stalled(0.0232, 0.0208, CONTACT_PROGRESS_M)
    assert servo_stalled(0.0200, 0.0208, CONTACT_PROGRESS_M)


def test_a_fix_that_approaches_does_not_stall():
    """A drift fix that closes more than CONTACT_PROGRESS_M on the best goes on."""
    assert not servo_stalled(0.0150, 0.0208, CONTACT_PROGRESS_M)


def test_the_default_servo_never_stalls():
    """Without progress_min, or before a best exists, nothing stalls (pick_place's servo)."""
    assert not servo_stalled(0.05, 0.01, None)
    assert not servo_stalled(0.05, None, CONTACT_PROGRESS_M)


def test_a_walked_target_is_held_within_the_shift():
    """A target 30 mm off the first one is pulled back to CONTACT_MAX_SHIFT_M, along its shift."""
    anchor = np.array([0.406, 0.443, -0.036])
    walked = anchor + np.array([0.020, -0.020, -0.010])
    held = bounded_shift(walked, anchor, CONTACT_MAX_SHIFT_M)
    assert np.linalg.norm(held - anchor) == pytest.approx(CONTACT_MAX_SHIFT_M)
    direction = (walked - anchor) / np.linalg.norm(walked - anchor)
    assert np.allclose((held - anchor) / CONTACT_MAX_SHIFT_M, direction)


def test_a_target_within_the_shift_and_the_default_are_untouched():
    """A target already within max_shift, or any target without one, stays where it is."""
    anchor = np.array([0.4, 0.4, 0.0])
    near = anchor + np.array([0.005, 0.0, 0.0])
    assert np.allclose(bounded_shift(near, anchor, CONTACT_MAX_SHIFT_M), near)
    far = anchor + np.array([0.5, 0.0, 0.0])
    assert np.allclose(bounded_shift(far, anchor, None), far)
