"""Check GraspFrameTargetGUI's slider-to-pose conversions."""
import math
import types

import pytest

from golem_bringup.grasp_frame_target_gui import (
    matrix_to_values, pose_to_values, quaternion_to_rpy, rpy_to_quaternion, values_to_pose)


def _pose():
    """Return an empty stand-in for geometry_msgs/Pose."""
    return types.SimpleNamespace(
        position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
        orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))


@pytest.mark.parametrize('rpy', [(0.0, 0.0, 0.0), (0.3, -0.5, 1.2), (-2.0, 1.0, -3.0)])
def test_rpy_round_trip(rpy):
    """roll, pitch, yaw survive a quaternion and back."""
    assert quaternion_to_rpy(*rpy_to_quaternion(*rpy)) == pytest.approx(rpy)


def test_yaw_is_about_z():
    """A 90 deg yaw is a quarter turn about the pelvis z axis."""
    q = rpy_to_quaternion(0.0, 0.0, math.pi / 2)
    assert q == pytest.approx((0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)))


def test_pose_values_round_trip():
    """Slider values give a pose that gives the same slider values."""
    values = {'x': 0.35, 'y': -0.25, 'z': 0.1, 'roll': 10.0, 'pitch': -20.0, 'yaw': 45.0}
    pose = values_to_pose(values, _pose())
    q = pose.orientation
    assert math.hypot(math.hypot(q.x, q.y), math.hypot(q.z, q.w)) == pytest.approx(1.0)
    assert pose_to_values(pose) == pytest.approx(values)


@pytest.mark.parametrize('rpy', [(0.0, 0.0, 0.0), (0.3, -0.5, 1.2), (3.0, 0.2, -1.0),
                                 (math.pi / 2, 0.0, 0.0), (0.0, 0.0, math.pi)])
def test_matrix_values(rpy):
    """A 4x4 pose gives its translation and the roll, pitch, yaw it was built from."""
    x, y, z, w = rpy_to_quaternion(*rpy)
    rot = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    values = matrix_to_values([rot[0] + [0.1], rot[1] + [0.2], rot[2] + [0.3], [0, 0, 0, 1]])
    back = rpy_to_quaternion(*(math.radians(values[a]) for a in ('roll', 'pitch', 'yaw')))
    assert abs(sum(a * b for a, b in zip(back, (x, y, z, w)))) == pytest.approx(1.0)
    assert (values['x'], values['y'], values['z']) == pytest.approx((0.1, 0.2, 0.3))
