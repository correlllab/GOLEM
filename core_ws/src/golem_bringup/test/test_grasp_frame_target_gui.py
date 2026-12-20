"""Check GraspFrameTargetGUI's slider-to-pose conversions and its skill goal sampling."""
import math
import os
import random
import types

import pytest

from golem_bringup.grasp_frame_target_gui import (
    ARMS, RANGES, load_skill_goals, matrix_to_values, pose_to_values, quaternion_to_rpy,
    rpy_to_quaternion, sample_skill_goal, skill_goals_path, values_to_pose)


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


TABLE = os.path.join(os.path.dirname(__file__), '..', 'config', 'h12', 'skill_goal_poses.csv')


def test_skill_goal_table_loads_inside_slider_ranges():
    """Every shipped skill goal has at least one arm, and its values fit the sliders unclipped."""
    goals = load_skill_goals(TABLE)
    assert len(goals) > 1000
    for goal in goals:
        assert goal['arms'] and set(goal['arms']) <= set(ARMS)
        for values in goal['arms'].values():
            for axis, (lo, hi) in RANGES.items():
                assert lo <= values[axis] <= hi, (goal['name'], axis)


def test_skill_goal_table_keeps_one_arm_goals():
    """A goal that moves one arm leaves the other out, so Sample pose unticks it."""
    goals = load_skill_goals(TABLE)
    assert any(set(g['arms']) == {'left'} for g in goals)
    assert any(set(g['arms']) == {'right'} for g in goals)
    assert any(set(g['arms']) == set(ARMS) for g in goals)


def test_skill_goal_values_match_table_row(tmp_path):
    """A row's position and quaternion become its arm's slider values; empty columns drop it."""
    x, y, z, w = rpy_to_quaternion(0.1, 0.4, -0.3)
    path = tmp_path / 'goals.csv'
    path.write_text(
        '# comment\n'
        'run,goal_idx,phase,left_x,left_y,left_z,left_qx,left_qy,left_qz,left_qw,'
        'right_x,right_y,right_z,right_qx,right_qy,right_qz,right_qw\n'
        f'r-1,3,grasp,,,,,,,,0.3,-0.2,0.05,{x},{y},{z},{w}\n')
    (goal,) = load_skill_goals(path)
    assert goal['name'] == 'r-1 goal 3 (grasp)'
    assert set(goal['arms']) == {'right'}
    assert goal['arms']['right'] == pytest.approx(
        {'x': 0.3, 'y': -0.2, 'z': 0.05, 'roll': math.degrees(0.1),
         'pitch': math.degrees(0.4), 'yaw': math.degrees(-0.3)})


def test_sample_skill_goal_draws_from_table():
    """Sampling returns table goals, varies between draws and repeats for a seeded generator."""
    goals = load_skill_goals(TABLE)
    draws = [sample_skill_goal(goals, random.Random(7)) for _ in range(2)]
    assert draws[0] is draws[1]
    names = {sample_skill_goal(goals, random.Random(s))['name'] for s in range(20)}
    assert len(names) > 1 and all(any(g['name'] == n for g in goals) for n in names)


def test_skill_goals_path_per_robot():
    """The H1-2 has a shipped table; the G1 has none (its button is off)."""
    share = os.path.join(os.path.dirname(__file__), '..')
    assert skill_goals_path('h12', share) is not None
    assert skill_goals_path('g1', share) is None
