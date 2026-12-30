"""Test the pelvis watch that halts the arms when the standing base slides (pelvis_watch.py)."""

import math

from golem_skills.pelvis_watch import pelvis_walked, PelvisWatch
import numpy as np
import pytest


def base_at(x=0.0, y=0.0, yaw_deg=0.0):
    """Return the pelvis's 4x4 world pose at `x`, `y` m, turned `yaw_deg`."""
    a, T = math.radians(yaw_deg), np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T[:2, 3] = x, y
    return T


class _Node(PelvisWatch):
    """Stand in for the node: a base the test moves and a logger that counts the errors."""

    def __init__(self):
        """Stand at the origin."""
        self.base, self.errors, self.waits = base_at(), [], []

    def _pelvis_in_world(self, when=None, wait_sec=0.5):
        """Return the base's pose."""
        self.waits.append(wait_sec)
        return self.base

    def get_logger(self):
        """Return the error collector."""
        return type('Log', (), {'error': lambda _, text: self.errors.append(text)})()


@pytest.mark.parametrize('now, walked', [
    (base_at(0.09, 0.0, 14.0), False), (base_at(-0.08, 0.08), True),
    (base_at(yaw_deg=-16.0), True), (None, False)])
def test_a_place_left_by_10_cm_or_15_deg_is_a_slide(now, walked):
    """In any direction and either turn; nothing is judged without a pose."""
    assert (pelvis_walked(base_at(), now) is not None) == walked
    assert pelvis_walked(None, base_at(1.0)) is None


def test_the_distance_is_measured_from_where_the_watch_began():
    """A base far from the world's origin that stays where it is has not slid."""
    node = _Node()
    node.base = base_at(3.0, -2.0, 120.0)
    with node.watch_pelvis(node.base):
        assert node.slide_reason() is None
        node.base = base_at(3.0, -1.88, 120.0)
        assert 'moved 12 cm and turned 0 deg' in node.slide_reason()


def test_a_slide_latches_and_is_told_once_and_never_waits_for_the_tf():
    """SAFETY: sliding back does not free the arms, and the halt check never blocks."""
    node = _Node()
    node.base = base_at(0.5)
    assert node.slide_reason() is None  # nothing watched
    with node.watch_pelvis(base_at(0.5)):
        node.base = base_at(0.62)
        first = node.slide_reason()
        node.base = base_at(0.5)
        assert first and node.slide_reason() == first
    assert node.slide_reason() == first and len(node.errors) == 1
    assert set(node.waits) == {0.0}


def test_without_a_pose_to_start_from_nothing_is_watched():
    """A place that never knew the pelvis's pose is not halted."""
    node = _Node()
    with node.watch_pelvis(None):
        node.base = base_at(1.0)
        assert node.slide_reason() is None
