"""Test the aimed look's choice: a remembered point lands in the hand image's visible band."""

import numpy as np
import pytest

from golem_skills.look_aim import (
    AIM_PIXEL, VISIBLE_U, aim_error, aimed_candidates, arm_order, project)
from golem_skills.perception_utils import quat_to_rot
from golem_skills.robots import H12

# the RoboCasa hand camera: 256 px, fx 231 px
K = [230.918, 0.0, 127.5, 0.0, 230.918, 127.5, 0.0, 0.0, 1.0]
SIZE = (256, 256)
# <arm>_grasp_frame -> <arm>_hand_color_optical_frame, as TF has it in the sim
T_PINCH_CAM = np.eye(4)
T_PINCH_CAM[:3, :3] = quat_to_rot(0.7071068, 0.0, 0.7071068, 0.0)
T_PINCH_CAM[:3, 3] = (-0.103, 0.0, -0.004)


def error(arm, pose, point):
    """Return aim_error of `point` in the sim's camera model."""
    return aim_error(point, pose, T_PINCH_CAM, K, SIZE)


@pytest.mark.parametrize('yaw_deg', [-10, -5, 0, 5, 10])
@pytest.mark.parametrize('x, y', [(0.27, 0.2), (0.37, 0.2), (0.27, -0.2), (0.37, -0.2)])
def test_every_side_column_cube_has_an_aimed_pose_on_its_arm(yaw_deg, x, y):
    """Within 10 deg of stance yaw, a cube of either side column lands in its arm's band."""
    yaw = np.radians(yaw_deg)
    point = (np.cos(yaw) * x - np.sin(yaw) * y, np.sin(yaw) * x + np.cos(yaw) * y, -0.19)
    tries = aimed_candidates(point, H12.look_poses, lambda a, p: error(a, p, point))
    side = 'left' if y > 0 else 'right'
    assert tries and tries[0][0] == side
    u, v, _ = project(point, tries[0][1][:3], quat_to_rot(*tries[0][1][3:]), T_PINCH_CAM, K)
    assert VISIBLE_U[0] * SIZE[0] <= u <= VISIBLE_U[1] * SIZE[0] and 0 <= v <= SIZE[1]


def test_the_pose_nearest_the_aim_pixel_comes_first_and_blind_poses_are_left_out():
    """Poses rank by the projection's distance to AIM_PIXEL; one that misses is dropped."""
    point = (0.27, 0.2, -0.19)
    errs = [error('left', p, point) for p in H12.look_poses['left']]
    tries = aimed_candidates(point, {'left': H12.look_poses['left']},
                             lambda a, p: error(a, p, point))
    assert [error('left', p, point) for _, p in tries] == sorted(e for e in errs
                                                                 if np.isfinite(e))
    behind = (-0.5, 0.2, -0.19)
    assert aimed_candidates(behind, H12.look_poses, lambda a, p: error(a, p, behind)) == []


def test_a_point_at_the_aim_pixel_has_no_error():
    """The error is zero exactly at AIM_PIXEL."""
    pose = H12.look_poses['right'][0]
    R = quat_to_rot(*pose[3:])
    cam = np.asarray(pose[:3]) + R @ T_PINCH_CAM[:3, 3]
    ray = np.array([(AIM_PIXEL[0] * SIZE[0] - K[2]) / K[0],
                    (AIM_PIXEL[1] * SIZE[1] - K[5]) / K[4], 1.0])
    point = cam + R @ T_PINCH_CAM[:3, :3] @ (0.3 * ray)
    assert error('right', pose, point) == pytest.approx(0.0, abs=1e-6)


def test_the_arm_on_the_point_side_aims_first():
    """A point right of the midline aims the right arm first."""
    assert arm_order((0.3, -0.2, 0.0)) == ['right', 'left']
    assert arm_order((0.3, 0.05, 0.0)) == ['left', 'right']


def test_a_cube_turned_closer_than_the_look_poses_reach_gets_no_pose():
    """At 15 deg of yaw the turned near-row cube is behind every left look pose's fingers."""
    yaw = np.radians(15)
    point = (np.cos(yaw) * 0.27 - np.sin(yaw) * 0.2, np.sin(yaw) * 0.27 + np.cos(yaw) * 0.2,
             -0.19)
    tries = aimed_candidates(point, H12.look_poses, lambda a, p: error(a, p, point))
    assert all(arm != 'left' for arm, _ in tries)
