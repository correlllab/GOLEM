"""Test the aimed look's pose: the remembered point lands in the image's unoccluded band."""

import numpy as np
import pytest

from golem_skills.look_aim import (
    AIM_DEPTHS_M, AIM_PIXEL, aimed_candidates, aimed_pinch_position, arm_order, project)
from golem_skills.perception_utils import quat_to_rot
from golem_skills.robots import H12

# the RoboCasa hand camera: 256 px, fx 231 px
K = [230.918, 0.0, 127.5, 0.0, 230.918, 127.5, 0.0, 0.0, 1.0]
SIZE = (256, 256)
# <arm>_grasp_frame -> <arm>_hand_color_optical_frame, as TF has it in the sim
T_PINCH_CAM = np.eye(4)
T_PINCH_CAM[:3, :3] = quat_to_rot(0.7071068, 0.0, 0.7071068, 0.0)
T_PINCH_CAM[:3, 3] = (-0.103, 0.0, -0.004)
# u px the Magpie fingers leave visible
U_VISIBLE = (127, 220)


@pytest.mark.parametrize('arm', ['left', 'right'])
@pytest.mark.parametrize('yaw_deg', [-20, -10, 0, 10, 20])
@pytest.mark.parametrize('depth', AIM_DEPTHS_M)
def test_a_remembered_point_lands_in_the_visible_band(arm, yaw_deg, depth):
    """Every Blocks cube, at any stance yaw, projects at AIM_PIXEL at the asked depth."""
    R = quat_to_rot(*H12.look_postures[arm][3:])
    yaw = np.radians(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    for x, y in ((0.27, 0.2), (0.37, 0.2), (0.27, 0.0), (0.37, 0.0), (0.27, -0.2)):
        point = (c * x - s * y, s * x + c * y, -0.19)
        pos = aimed_pinch_position(point, R, T_PINCH_CAM, K, SIZE, depth)
        u, v, d = project(point, pos, R, T_PINCH_CAM, K)
        assert u == pytest.approx(AIM_PIXEL[0] * SIZE[0], abs=1e-3)
        assert v == pytest.approx(AIM_PIXEL[1] * SIZE[1], abs=1e-3)
        assert d == pytest.approx(depth, abs=1e-3)
        assert U_VISIBLE[0] + 40 < u < U_VISIBLE[1]


def test_a_point_5_cm_off_still_lands_in_the_visible_band():
    """The aim keeps the memory's error margin inside the unoccluded columns."""
    R = quat_to_rot(*H12.look_postures['left'][3:])
    point = np.array([0.27, 0.2, -0.19])
    pos = aimed_pinch_position(point, R, T_PINCH_CAM, K, SIZE, AIM_DEPTHS_M[0])
    for off in ((0.05, 0, 0), (-0.05, 0, 0), (0, 0.05, 0), (0, -0.05, 0)):
        u, _, _ = project(point + off, pos, R, T_PINCH_CAM, K)
        assert U_VISIBLE[0] <= u <= U_VISIBLE[1]


def test_the_arm_on_the_point_side_aims_first_then_the_other():
    """Every depth on the near arm comes before the other arm."""
    tries = aimed_candidates((0.3, -0.2, 0.0))
    assert [a for a, _ in tries] == ['right'] * 3 + ['left'] * 3
    assert arm_order((0.3, 0.05, 0.0)) == ['left', 'right']
    assert aimed_candidates((0.3, 0.2, 0.0), arms=['right']) == [
        ('right', d) for d in AIM_DEPTHS_M]
