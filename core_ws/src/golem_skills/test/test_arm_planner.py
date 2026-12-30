"""Test golem_skills.arm_planner: waypoint subsampling, FK conversion, and PlanArmTrajectory."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

from builtin_interfaces.msg import Time
from custom_ros_messages.srv import PlanArmTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from golem_skills.arm_planner import (
    ArmPlanClient, OBSTACLES_UNKNOWN, joint_travel, obstacles_unknown,
    sample_trajectory_poses, trajectory_to_poses,
)
from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.perception_utils import pose_quat, pose_xyz, quat_geodesic
import numpy as np
import pytest


def _turned(xyz, q):
    """Return a Pose at `xyz` with quaternion `q` (x, y, z, w)."""
    pose = pose_at(xyz)
    o = pose.orientation
    o.x, o.y, o.z, o.w = q
    return pose


def test_sample_trajectory_poses_keeps_spacing_and_final_pose():
    """Subsampling bounds each waypoint step and always ends on the final trajectory pose."""
    pts = [{'left': pose_at((0.2 + 0.01 * i, 0.2, 0.1))} for i in range(36)]
    sampled = sample_trajectory_poses(pts, max_lin=0.10, max_ang=0.35)
    assert len(sampled) == 4
    assert sampled[-1] is pts[-1]
    prev = pts[0]
    for wp in sampled:
        assert float(np.linalg.norm(pose_xyz(wp['left']) - pose_xyz(prev['left']))) <= 0.10 + 1e-9
        prev = wp


def test_sample_trajectory_poses_respects_rotation_limit():
    """Pure rotation trajectories are subsampled by max_ang."""
    pts = []
    for i in range(21):
        ang = 1.0 * i / 20.0
        pts.append({'right': _turned((0.3, -0.2, 0.1), (0.0, math.sin(ang / 2), 0.0,
                                                        math.cos(ang / 2)))})
    sampled = sample_trajectory_poses(pts, max_lin=0.10, max_ang=0.35)
    assert len(sampled) >= 3
    assert sampled[-1] is pts[-1]
    prev = pts[0]
    for wp in sampled:
        assert quat_geodesic(pose_quat(prev['right']), pose_quat(wp['right'])) <= 0.35 + 1e-6
        prev = wp


def test_trajectory_to_poses_runs_fk_on_planned_joints():
    """trajectory_to_poses merges planned joints into measured_q and evaluates FK per arm."""
    class _FakeModel:
        """Minimal stand-in for golem_control RobotModel."""

        body_joints = ('torso_joint', 'left_j0', 'right_j0')

        def get_frame_transformation_body(self, frame, q):
            """Return a 4x4 pose whose x equals torso plus the frame's joint."""
            T = np.eye(4)
            T[0, 3] = q[0] + (q[1] if frame == 'left_grasp_frame' else q[2])
            return T

    points = [SimpleNamespace(positions=[0.1, 0.2]), SimpleNamespace(positions=[0.3, 0.5])]
    poses = trajectory_to_poses(
        _FakeModel(), np.array([0.0, 0.0, 0.9]),
        ['torso_joint', 'left_j0'], points, ('left',),
        {'left': 'left_grasp_frame', 'right': 'right_grasp_frame'})
    assert len(poses) == 2
    assert poses[0]['left'].position.x == pytest.approx(0.3)
    assert poses[1]['left'].position.x == pytest.approx(0.8)


def test_joint_travel_is_the_farthest_from_the_start_and_shares_the_torso():
    """A joint that swings out and back counts at its farthest, the torso for both arms."""
    points = [SimpleNamespace(positions=q) for q in (
        [0.0, 1.0, 0.0], [0.1, 0.2, 0.0], [0.3, 1.0, 0.05])]
    names = ['torso_joint', 'left_elbow_joint', 'right_elbow_joint']
    assert joint_travel(names, points, ('left', 'right')) == pytest.approx(
        {'left': 0.8, 'right': 0.3})


def test_a_refusal_for_missing_obstacles_is_told_from_one_for_an_obstacle():
    """Only missing or stale clouds are worth asking the planner again."""
    assert obstacles_unknown(OBSTACLES_UNKNOWN + 'no cloud yet')
    assert not obstacles_unknown('goal brings left_wrist within 0.02 m of an obstacle')


def test_arm_plan_client_retries_once_on_obstacles_unknown():
    """Retry once when golem_ompl refuses for missing obstacle clouds."""
    Resp = PlanArmTrajectory.Response
    node = Mock()
    node.robot_now.return_value = 0.0
    node._sleep_robot = Mock(return_value=False)
    node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    node.get_logger.return_value = Mock()

    profile = SimpleNamespace(
        body_joints=('torso_joint', 'left_j0'),
        enabled_joints=('left_j0',),
        grasp_frames=(SimpleNamespace(name='left_grasp_frame'),
                      SimpleNamespace(name='right_grasp_frame')),
    )

    class _FakeModel:
        """Minimal stand-in for golem_control RobotModel."""

        body_joints = ('torso_joint', 'left_j0')

        def get_frame_transformation_body(self, _frame, q):
            """Return a 4x4 pose with x set to the left joint position."""
            T = np.eye(4)
            T[0, 3] = q[1]
            return T

    calls = []

    def _call_async(_req):
        """Return OBSTACLES_UNKNOWN on the first call, then a valid trajectory."""
        calls.append(1)
        resp = Resp()
        if len(calls) == 1:
            resp.outcome = Resp.ERROR
            resp.message = OBSTACLES_UNKNOWN + 'no cloud on /octomap_point_cloud_centers yet'
        else:
            resp.outcome = Resp.PLANNED
            resp.success = True
            resp.message = 'direct path'
            resp.trajectory.joint_names = ['left_j0']
            resp.trajectory.points = [
                JointTrajectoryPoint(positions=[0.0]),
                JointTrajectoryPoint(positions=[0.15]),
                JointTrajectoryPoint(positions=[0.30]),
            ]
        fut = Mock()
        fut.result.return_value = resp
        fut.add_done_callback = lambda cb: cb(fut)
        return fut

    client_mock = Mock()
    client_mock.service_is_ready.return_value = True
    client_mock.call_async.side_effect = _call_async
    node.create_client.return_value = client_mock

    planner = ArmPlanClient(node, 'h12', model=_FakeModel(), profile=profile)
    js = SimpleNamespace(name=['torso_joint', 'left_j0'], position=[0.0, 0.0])
    target = {'left': pose_at((0.30, 0.0, 0.0))}
    out = planner.plan(target, js, deadline=10.0, max_lin=0.10, max_ang=0.35)
    assert out.ok and not out.approximate
    assert len(calls) == 2
    assert len(out.poses) >= 2
    assert out.poses[-1]['left'] is target['left']


def test_arm_plan_client_ensure_model_loads_golem_control():
    """_ensure_model loads the profile and RobotModel from golem_control."""
    node = Mock()
    planner = ArmPlanClient(node, 'h12')
    profile, model = planner._ensure_model()
    assert profile.robot == 'h12'
    assert tuple(model.body_joints) == tuple(profile.body_joints)


def test_a_goal_in_joints_is_the_only_change_to_a_request():
    """
    Hand poses go out as ever; with joints the same request carries those and no pose.

    The planner refuses a request with both kinds of goal.
    """
    node = Mock()
    node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    profile = SimpleNamespace(body_joints=('torso_joint', 'left_j0', 'right_j0'),
                              enabled_joints=('left_j0', 'right_j0'))
    client = ArmPlanClient.__new__(ArmPlanClient)
    client._node = node
    targets, measured = {'left': pose_at((0.3, 0.1, 0.2))}, np.array([0.0, 0.1, 0.2])
    by_pose = client._build_request(targets, profile, measured)
    assert by_pose.left_pose.header.frame_id == 'pelvis' and not by_pose.goal_joints.name
    assert by_pose.left_pose.pose == targets['left'] and not by_pose.right_pose.header.frame_id

    by_joints = client._build_request(targets, profile, measured, {'left_j0': -0.4})
    assert by_joints.goal_joints.name == ['left_j0']
    assert list(by_joints.goal_joints.position) == [-0.4]
    assert not by_joints.left_pose.header.frame_id and not by_joints.right_pose.header.frame_id
    by_joints.goal_joints, by_joints.left_pose = by_pose.goal_joints, by_pose.left_pose
    assert by_joints == by_pose, 'everything else is the same'
