"""
Test the place skill's use of lmg_deploy's goal pool: which trained orientations it picks.

No ROS graph is needed; the shipped pool is read from lmg_deploy's share directory when
that package is installed.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from golem_skills.goal_pool import GoalPool, load_pool_files
from golem_skills.perception_utils import pose_quat, pose_xyz
from golem_skills.robots import ARMS
from golem_skills.skills.place import (PLACE_HEIGHT_STEP, PLACE_HEIGHT_TRIES, POOL_NEAR_M,
                                       POOL_ORIENTATIONS, pool_release_poses)


def _wxyz(rotation):
    """Return a scipy Rotation as the pool's w x y z quaternion."""
    x, y, z, w = rotation.as_quat()
    return [w, x, y, z]


def _pool(rows, standing=None, offset=np.eye(4)):
    """Return a GoalPool whose arms both have the wrist rows given: [(xyz, Rotation)]."""
    poses = np.array([[*xyz, *_wxyz(rotation)] for xyz, rotation in rows], dtype=float)
    mask = np.ones(len(rows), dtype=bool) if standing is None else np.array(standing)
    return GoalPool({arm: poses for arm in ARMS}, {arm: mask for arm in ARMS},
                    {arm: offset for arm in ARMS})


LEVEL = Rotation.identity()
PITCHED = Rotation.from_euler('y', 0.4)
ROLLED = Rotation.from_euler('x', 0.9)


def test_the_pinch_pose_is_the_wrist_pose_through_the_hands_offset():
    """A row's pinch point and orientation are its wrist pose times the wrist -> pinch offset."""
    offset = np.eye(4)
    offset[:3, 3] = [0.1, 0.0, 0.0]
    offset[:3, :3] = Rotation.from_euler('z', 0.3).as_matrix()
    yawed = Rotation.from_euler('z', np.pi / 2)
    pool = _pool([((0.4, 0.2, 0.0), yawed)], offset=offset)
    # the wrist's x axis points along +y, so the pinch point is 0.1 m along +y
    np.testing.assert_allclose(pool.positions['left'], [[0.4, 0.3, 0.0]], atol=1e-12)
    (quat,) = pool.orientations_near('left', (0.4, 0.3, 0.0), (0, 0, 0, 1), 0.01, 5)
    expected = (yawed * Rotation.from_euler('z', 0.3)).as_quat()
    np.testing.assert_allclose(quat, expected, atol=1e-12)


def test_only_goals_near_the_point_count_and_the_least_turned_come_first():
    """Rows beyond the radius are left out; the rest are ordered by their turn from prefer."""
    pool = _pool([((0.50, 0.20, 0.00), ROLLED), ((0.51, 0.20, 0.00), PITCHED),
                  ((0.50, 0.21, 0.01), LEVEL), ((0.60, 0.20, 0.00), LEVEL)])
    quats = pool.orientations_near('left', (0.5, 0.2, 0.0), LEVEL.as_quat(), 0.03, 5)
    assert len(quats) == 3
    turned = [(LEVEL.inv() * Rotation.from_quat(q)).magnitude() for q in quats]
    np.testing.assert_allclose(turned, [0.0, 0.4, 0.9], atol=1e-9)
    assert len(pool.orientations_near('left', (0.5, 0.2, 0.0), LEVEL.as_quat(), 0.03, 2)) == 2
    assert pool.orientations_near('left', (0.9, 0.9, 0.9), LEVEL.as_quat(), 0.03, 5) == []


def test_goals_reached_only_with_the_pelvis_lowered_are_left_out():
    """A row without the standing bit is no release pose: the place asks for no crouch."""
    pool = _pool([((0.5, 0.2, 0.0), LEVEL), ((0.5, 0.2, 0.0), PITCHED)], standing=[False, True])
    (quat,) = pool.orientations_near('left', (0.5, 0.2, 0.0), LEVEL.as_quat(), 0.03, 5)
    np.testing.assert_allclose(quat, PITCHED.as_quat(), atol=1e-12)


def test_release_poses_put_the_contact_point_over_the_target_with_trained_orientations():
    """Per height: the contact point right above the top, with nearby goals' orientations."""
    top, height = np.array([0.5, 0.2, -0.2]), 0.10
    # goals near the first and third heights only
    pool = _pool([((0.51, 0.20, -0.10), PITCHED), ((0.50, 0.19, -0.09), LEVEL),
                  ((0.50, 0.20, -0.11), ROLLED), ((0.50, 0.21, 0.00), ROLLED)])
    poses = pool_release_poses(pool, 'left', top, height, LEVEL.as_quat())
    assert len(poses) == POOL_ORIENTATIONS + 1
    for pose, label in poses[:POOL_ORIENTATIONS]:
        np.testing.assert_allclose(pose_xyz(pose), top + [0, 0, height], atol=1e-12)
        assert label == 'trained orientation, 10cm above'
    np.testing.assert_allclose(pose_quat(poses[0][0]), LEVEL.as_quat(), atol=1e-12)
    np.testing.assert_allclose(pose_quat(poses[1][0]), PITCHED.as_quat(), atol=1e-12)
    last, label = poses[-1]
    above = height + (PLACE_HEIGHT_TRIES - 1) * PLACE_HEIGHT_STEP
    np.testing.assert_allclose(pose_xyz(last), top + [0, 0, above], atol=1e-12)
    assert label == f'trained orientation, {above * 100:.0f}cm above'


def test_the_shipped_pool_has_goals_near_its_own_rows():
    """lmg_deploy's shipped H1-2 pool loads, and a standing row's own point finds that row."""
    ament = pytest.importorskip('ament_index_python.packages')
    try:
        share = ament.get_package_share_directory('lmg_deploy')
    except ament.PackageNotFoundError:
        pytest.skip('lmg_deploy is not installed')
    wrists, poses, standing = load_pool_files(share, 'h12')
    assert wrists == {'left': 'left_wrist_yaw_link', 'right': 'right_wrist_yaw_link'}
    pool = GoalPool(poses, standing, {arm: np.eye(4) for arm in ARMS})
    for arm in ARMS:
        assert poses[arm].shape[1] == 7 and standing[arm].any()
        point, rotation = pool.positions[arm][0], pool.rotations[arm][0]
        (quat,) = pool.orientations_near(arm, point, rotation.as_quat(), 1e-6, 1)
        assert (rotation.inv() * Rotation.from_quat(quat)).magnitude() < 1e-9
        # the pool is dense enough for the place skill's radius
        centre = np.median(pool.positions[arm], axis=0)
        assert len(pool.orientations_near(arm, centre, (0, 0, 0, 1), POOL_NEAR_M, 100)) >= 3
