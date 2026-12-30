"""Test the pose /skill/locate returns, on a stand-in for the skills node."""

import math
from types import SimpleNamespace

from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.perception_utils import matrix_to_pose, pose_to_matrix
from golem_skills.skills.locate import LocateSkill
import numpy as np

WORLD = np.eye(4)
WORLD[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
WORLD[:3, 3] = (2.0, 1.0, 0.0)


class _Node:
    """Stand in for the skills node: the head camera 0.7 m over the pelvis."""

    _surface_of = LocateSkill._surface_of

    def latest_caminfo(self):
        """Return the head's intrinsics' frame."""
        return SimpleNamespace(header=SimpleNamespace(frame_id='head_camera'))

    def _transform_pose(self, pose, source, target):
        """Return `pose` seen from the head camera or the pelvis."""
        if source == 'head_camera':
            return pose_at((0.0, 0.0, 0.7))
        return matrix_to_pose(WORLD @ pose_to_matrix(pose))


def _found(frame='camera_init', seen_from=None):
    """Return a drawer front 0.6 m ahead, facing the robot."""
    y, z = (v.ravel() for v in np.meshgrid(np.linspace(-0.1, 0.1, 40), np.linspace(0, 0.1, 40)))
    cloud = np.stack([np.full(y.size, 0.6), y, z], axis=1)
    point = tuple(WORLD[:3, :3] @ cloud.mean(axis=0) + WORLD[:3, 3])
    return SimpleNamespace(obj_cloud=cloud, arm=None, seen_from=seen_from,
                           entry=SimpleNamespace(frame=frame, point=point))


def test_the_pose_is_the_remembered_point_with_x_out_of_the_front():
    """The front faces the robot, whose pelvis is turned by 90 deg in the world frame."""
    for seen_from in (WORLD, None):
        found = _found(seen_from=seen_from)
        (pose, error), why = _Node()._surface_of(found, found.obj_cloud.mean(axis=0))
        assert why is None and error < math.radians(1.0)
        assert np.allclose(pose[:3, 3], found.entry.point)
        assert np.allclose(pose[:3, 0], (0.0, -1.0, 0.0), atol=1e-6)
        assert np.allclose(pose[:3, 2], (0.0, 0.0, 1.0), atol=1e-6)


def test_no_pose_in_a_frame_that_walks_with_the_robot():
    """Without the world frame the direction would turn with the robot."""
    found = _found(frame='pelvis')
    pose, why = _Node()._surface_of(found, found.obj_cloud.mean(axis=0))
    assert pose is None and 'walks' in why
