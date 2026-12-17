"""
Test what a grasp records about the object it holds: its bottom point, in the hand's frame.

Synthetic clouds of a 5 cm cube on a table, seen as the head camera sees it (the top face
and the upper part of the front face). No ROS graph is needed; importing the skill needs the
workspace's messages.
"""

from types import SimpleNamespace

from geometry_msgs.msg import Point, Pose, Quaternion
import numpy as np
import pytest

from golem_skills.robots import robot_profile, SLAM_FRAME
from golem_skills.skills.grasp import (GraspSkill, held_object_bottom, object_height,
                                       point_in_hand)

# m, pelvis frame: the cube's centre on the table, its edge, the table top
CUBE = np.array([0.45, -0.15, -0.075])
EDGE = 0.05
TABLE_Z = CUBE[2] - EDGE / 2
STEP = 0.004


def _grid(xs, ys, z):
    """Return points on a horizontal grid at height z."""
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)


def _cube_cloud(seen_front=0.6):
    """Return the cube's top face and the top `seen_front` of its front (-x) face."""
    h = EDGE / 2
    top = _grid(np.arange(-h, h, STEP), np.arange(-h, h, STEP), h)
    zs = np.arange(h - seen_front * EDGE, h, STEP)
    gy, gz = np.meshgrid(np.arange(-h, h, STEP), zs)
    front = np.stack([np.full(gy.size, -h), gy.ravel(), gz.ravel()], axis=1)
    return np.concatenate([top, front]) + CUBE


def _table(z=TABLE_Z, half=0.20):
    """Return a table top around the cube, without the points under it."""
    span = np.arange(-half, half, STEP)
    t = _grid(span, span, z) + [CUBE[0], CUBE[1], 0.0]
    under = (np.abs(t[:, 0] - CUBE[0]) < EDGE / 2) & (np.abs(t[:, 1] - CUBE[1]) < EDGE / 2)
    return t[~under]


def test_the_bottom_is_the_table_under_the_cubes_centre():
    """The bottom point is the table height, under the footprint's centre, not the mean."""
    cloud = _cube_cloud()
    bottom = held_object_bottom(cloud, np.concatenate([_table(), cloud]))
    np.testing.assert_allclose(bottom, [CUBE[0], CUBE[1], TABLE_Z], atol=0.003)
    # the mean of the visible faces leans toward the camera (-x)
    assert cloud.mean(axis=0)[0] < CUBE[0] - 0.005


def test_a_cube_seen_only_from_above_has_the_table_for_its_bottom():
    """A hand camera's cloud of the top face alone still finds the table under it."""
    cloud = _cube_cloud(seen_front=0.0)
    bottom = held_object_bottom(cloud, np.concatenate([_table(), cloud]))
    np.testing.assert_allclose(bottom, [CUBE[0], CUBE[1], TABLE_Z], atol=0.003)


def test_a_support_far_below_the_seen_cube_is_not_its_bottom():
    """A cube on a block of its own footprint: the table seen around it is too low, so None."""
    cloud = _cube_cloud()
    assert held_object_bottom(cloud, np.concatenate([_table(TABLE_Z - EDGE), cloud])) is None


def test_no_scene_means_no_bottom():
    """Without scene points around the object the bottom is unknown."""
    cloud = _cube_cloud()
    assert held_object_bottom(cloud, None) is None
    assert held_object_bottom(cloud, cloud) is None


def test_the_point_in_the_hand_has_no_offset_along_the_closing_axis():
    """The jaws centre the object along +X; the other axes keep the offset."""
    hand = Pose(position=Point(x=0.4, y=-0.1, z=0.0),
                orientation=Quaternion(x=0.0, y=0.0, z=0.7071068, w=0.7071068))
    v = point_in_hand([0.43, -0.12, -0.05], hand)
    # hand +X is pelvis +Y, hand +Y is pelvis -X
    np.testing.assert_allclose(v, [0.0, -0.03, -0.05], atol=1e-6)


class _Node:
    """Stand in for the skills node: the profile and a measured hand pose."""

    def __init__(self, hand):
        """`hand`: the GraspGenX frame's measured pelvis pose, or None."""
        self.robot = robot_profile('h12')
        self.world_frame = SLAM_FRAME
        self.hand = hand

    def _frame_pose_in_pelvis(self, frame):
        """Return the stand-in's measured hand pose."""
        return self.hand

    def get_logger(self):
        """Return a logger that drops what it is told."""
        return SimpleNamespace(info=lambda text: None, warn=lambda text: None)


def test_the_bottom_is_recorded_in_the_measured_hand_frame():
    """A pelvis-anchored bottom point is restated in the hand's frame at the close."""
    hand = Pose(position=Point(x=0.45, y=-0.15, z=0.05), orientation=Quaternion(w=1.0))
    v = GraspSkill._bottom_in_hand(_Node(hand), 'right', (np.array([0.45, -0.15, -0.1]), 'pelvis'))
    np.testing.assert_allclose(v, [0.0, 0.0, -0.15], atol=1e-9)


def test_an_unknown_bottom_or_hand_records_none():
    """No bottom point, or no hand pose, leaves the outcome's bottom None."""
    hand = Pose(orientation=Quaternion(w=1.0))
    assert GraspSkill._bottom_in_hand(_Node(hand), 'right', (None, None)) is None
    assert GraspSkill._bottom_in_hand(_Node(None), 'right', (np.zeros(3), 'pelvis')) is None


def test_the_objects_height_is_its_top_above_its_bottom():
    """A cube's height is its visible top above the support found under it; None without one."""
    cloud = _cube_cloud()
    bottom = held_object_bottom(cloud, np.concatenate([_table(), cloud]))
    assert object_height(cloud, bottom) == pytest.approx(EDGE, abs=0.003)
    assert object_height(cloud, None) is None


class _MemNode:
    """Stand in for the grasp reading a memory entry: the world frame is the pelvis frame."""

    def memory_point_in_pelvis(self, entry):
        """Return the entry's point as is."""
        return np.asarray(entry.point, dtype=float)


def test_a_fresh_entry_gives_the_grasp_its_top_centre_bottom_and_height():
    """_memory_target: the top-face centre at the top's height, its bottom, top minus bottom."""
    from golem_skills.target_memory import Entry
    e = Entry('cube', (0.39, -0.1, -0.17), 'camera_init', 0.0, 'right_hand', (0, 0, 0), None,
              (0.4, -0.1, -0.16), (0.4, -0.1, -0.21))
    cloud, bottom, height, err = GraspSkill._memory_target(_MemNode(), e)
    assert err is None and cloud.shape == (1, 3)
    np.testing.assert_allclose(cloud[0], e.top)
    np.testing.assert_allclose(bottom, e.bottom)
    assert height == pytest.approx(0.05)
    # without a bottom: the top-face centre horizontally, the entry's point in height
    no_bottom = Entry('cube', e.point, e.frame, 0.0, 'right_hand', (0, 0, 0), None, e.top)
    cloud, bottom, height, _ = GraspSkill._memory_target(_MemNode(), no_bottom)
    assert (bottom, height) == (None, None)
    np.testing.assert_allclose(cloud[0], (0.4, -0.1, -0.17))


def test_a_held_cube_s_bottom_from_its_visible_faces():
    """Top and near face of a held 5 cm cube: the bottom under its centre, within 2 mm."""
    from golem_skills.skills.grasp import held_bottom
    rng = np.random.default_rng(0)
    c = np.array([0.30, -0.25, 0.10])
    top = (rng.random((2000, 3)) - 0.5) * [0.05, 0.05, 0.0] + c + [0, 0, 0.025]
    side = (rng.random((2000, 3)) - 0.5) * [0.0, 0.05, 0.05] + c + [-0.025, 0, 0]
    b = held_bottom(np.vstack([top, side]), 0.05)
    np.testing.assert_allclose(b, c - [0, 0, 0.025], atol=0.002)
    # top face only: the bottom is the top less the height
    b = held_bottom(top, 0.05)
    np.testing.assert_allclose(b, c - [0, 0, 0.025], atol=0.002)
