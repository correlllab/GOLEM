"""Tests for place's aim at the tower: tower_aim_shift and PlaceSkill._tower_aim."""

from types import SimpleNamespace

import numpy as np
import pytest

from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.skills.place import (PlaceSkill, TOWER_AIM_MAX_SHIFT_M,
                                       TOWER_SUPPORT_MAX_XY_M, tower_aim_shift)
from golem_skills.target_memory import ObjectMemory


def test_no_support_leaves_the_aim_on_the_target():
    """Nothing known under the target: no shift."""
    assert np.allclose(tower_aim_shift((0.4, 0.2), None), 0.0)


def test_the_aim_moves_halfway_back_toward_the_support():
    """A target 1.2 cm off its support in +x: the aim moves 0.6 cm in -x."""
    assert np.allclose(tower_aim_shift((0.412, 0.2), (0.400, 0.2)), (-0.006, 0.0))


def test_the_shift_is_capped():
    """A target 2.8 cm off: the aim moves at most TOWER_AIM_MAX_SHIFT_M, toward the support."""
    s = tower_aim_shift((0.428, 0.2), (0.400, 0.2))
    assert np.linalg.norm(s) == pytest.approx(TOWER_AIM_MAX_SHIFT_M)
    assert s[0] < 0.0 and s[1] == pytest.approx(0.0)


def test_a_support_too_far_off_is_not_under_the_target():
    """Past TOWER_SUPPORT_MAX_XY_M the remembered top is another block's: no shift."""
    assert np.allclose(tower_aim_shift((0.4, 0.2), (0.4 + TOWER_SUPPORT_MAX_XY_M + 0.005, 0.2)),
                       0.0)


def test_the_b8_collapse_keeps_the_pair_over_the_bottom_block():
    """Yellow 1.8 cm off red, green released 1.9 cm off its aim the same way: CoM inside red."""
    red, yellow = np.array([0.0, 0.0]), np.array([0.018, 0.0])
    aim = yellow + tower_aim_shift(yellow, red)
    green = aim + [0.019, 0.0]
    assert np.linalg.norm(0.5 * (yellow + green) - red) < 0.025
    # without the shift the pair's centre of mass is past red's 2.5 cm edge
    assert np.linalg.norm(0.5 * (yellow + yellow + [0.019, 0.0]) - red) > 0.025


class _AimNode:
    """Stand in for the memory, the pelvis frame and the log, everything in the pelvis frame."""

    _support_top = PlaceSkill._support_top
    _tower_aim = PlaceSkill._tower_aim

    def __init__(self):
        """Start with an empty memory."""
        self.object_memory = ObjectMemory()
        self.world_frame = 'pelvis'
        self.infos = []

    def memory_point_in_pelvis(self, entry, point=None):
        """Return the point as it is: the memory is in the pelvis frame."""
        return np.asarray(entry.point if point is None else point, dtype=float)

    def _transform_pose(self, pose, source, target):
        """Return the pose unchanged (one frame)."""
        return pose

    def get_logger(self):
        """Keep INFO lines."""
        return SimpleNamespace(info=self.infos.append, warn=lambda m: None)


def test_the_aim_biases_toward_a_remembered_support():
    """Yellow on red, 1.8 cm off in +x: the aim on yellow moves 0.9 cm toward red."""
    node = _AimNode()
    node.object_memory.remember('red block', (0.40, 0.2, -0.105), 'pelvis', 0.0, 'head',
                                top=(0.40, 0.2, -0.08))
    node.object_memory.remember('yellow block', (0.418, 0.2, -0.055), 'pelvis', 0.0, 'placed',
                                top=(0.418, 0.2, -0.03))
    top = np.array([0.418, 0.2, -0.03])
    aim_p, aim_w = node._tower_aim('yellow block', top, None)
    assert aim_p == pytest.approx([0.409, 0.2, -0.03])
    assert aim_w is None and 'red block' in node.infos[0]


def test_a_target_on_the_table_is_aimed_at_its_centre():
    """No remembered top under the target (a block beside it at the same height): no shift."""
    node = _AimNode()
    node.object_memory.remember('blue block', (0.42, 0.2, -0.055), 'pelvis', 0.0, 'head',
                                top=(0.42, 0.2, -0.03))
    top = np.array([0.40, 0.2, -0.03])
    aim_p, _ = node._tower_aim('red block', top, None)
    assert aim_p is top and node.infos == []


class _SwayedAimNode(_AimNode):
    """Stand on a base that has swayed 3 cm forward since the target was seen."""

    SWAY = 0.03

    def __init__(self):
        """Keep the memory in the world, the pelvis 3 cm ahead of the world's origin."""
        super().__init__()
        self.world_frame = 'camera_init'

    def memory_point_in_pelvis(self, entry, point=None):
        """Return the remembered world point in the pelvis now."""
        return super().memory_point_in_pelvis(entry, point) - [self.SWAY, 0.0, 0.0]

    def _world_point_in_pelvis(self, pose):
        """Return a world pose's position in the pelvis now."""
        return np.array([pose.position.x - self.SWAY, pose.position.y, pose.position.z])

    def _transform_pose(self, pose, source, target):
        """Return a pelvis pose of now in the world."""
        return pose_at((pose.position.x + self.SWAY, pose.position.y, pose.position.z))


def test_the_aim_is_the_same_place_after_the_base_swayed():
    """A target seen before a 3 cm sway is compared with its support in one pelvis pose."""
    node = _SwayedAimNode()
    node.object_memory.remember('red block', (0.40, 0.2, -0.105), 'camera_init', 0.0, 'head',
                                top=(0.40, 0.2, -0.08))
    seen = np.array([0.418, 0.2, -0.03])
    aim_p, aim_w = node._tower_aim('yellow block', seen, pose_at(seen))
    assert aim_p == pytest.approx([0.409 - node.SWAY, 0.2, -0.03])
    assert aim_w.position.x == pytest.approx(0.409)
