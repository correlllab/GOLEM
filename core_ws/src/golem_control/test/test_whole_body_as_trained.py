"""
Test that WholeBodyController does what the policy trained with (no ROS nodes).

Ported from lmg_deploy's test_controller.py. The actors are stand-ins; the export, the robot
model and the IK are the shipped ones.
"""

from golem_control.sensors.rotations import compute_pose_error, quat_apply, quat_mul
import numpy as np
from whole_body_harness import make_controller, state_at, term_slice, UPPER

# m, link frame: <inertial> of left_wrist_yaw_link and right_wrist_yaw_link in h1_2_magpie.urdf
WRIST_COMS = ([2.7967e-2, 9.6e-5, 7.39e-4], [2.7967e-2, -9.6e-5, 7.39e-4])


def rest_goal(ctrl, arms=(0, 1)):
    """Return the grasp goal at the default joints for arms, {arm: (position, quaternion)}."""
    poses = ctrl.grasp_poses(ctrl.default)
    return {arm: poses[arm] for arm in arms}


def test_the_joint_speeds_are_observed_as_reported():
    """The motor drivers low-pass the hip, knee and torso speeds already: no second filter."""
    ctrl = make_controller()
    dq = np.linspace(-1.0, 1.0, 27)
    ctrl.reset(state_at(ctrl.default))
    ctrl.step(state_at(ctrl.default))
    ctrl.step(state_at(ctrl.default, dq=dq))
    for actor, net in (('legs', ctrl.legs_net), ('arms', ctrl.arms_net)):
        seen = net.inputs[-1][term_slice(ctrl.cfg, actor, 'joint_vel')]
        np.testing.assert_allclose(seen, dq, atol=1e-9)


def test_the_integral_follows_the_wrists_errors_not_the_joints():
    """Once arrived it adds the weighted damped step on both wrists' pose errors."""
    ctrl = make_controller(torque_headroom=None)
    q = ctrl.default.copy()
    q[UPPER] += 0.004
    ctrl.reset(state_at(ctrl.default))
    ctrl.request_grasp_goal(rest_goal(ctrl))
    for _ in range(20):
        ctrl.step(state_at(ctrl.default))
    ctrl.arm_pipeline.integral[:] = 0.0
    ctrl.step(state_at(q))
    c = ctrl.cfg['arm_ik']['integral']
    weight = np.tile([1.0, 1.0, 1.0] + [c['rot_weight']] * 3, 2)
    rows, errors = [], []
    for arm, frame in enumerate(ctrl.ee_frames):
        pose = ctrl.robot_model.get_frame_pose_body(frame, q)
        errors.append(np.concatenate(compute_pose_error(
            *pose, ctrl.believed[arm, :3], ctrl.believed[arm, 3:])))
        columns = []
        for joint in range(12, 27):
            moved = q.copy()
            moved[joint] += 1e-6
            there = ctrl.robot_model.get_frame_pose_body(frame, moved)
            column = np.concatenate(compute_pose_error(*pose, *there)) / 1e-6
            column[:3] += np.cross(column[3:], quat_apply(pose[1], WRIST_COMS[arm]))
            columns.append(column)
        rows.append(np.stack(columns, axis=1))
    jac = np.vstack(rows) * weight[:, None]
    jac_q = jac * np.r_[c['torso_weight'], np.ones(14)][None, :]
    err = np.concatenate(errors) * weight
    want = c['gain'] * jac_q.T @ np.linalg.solve(
        jac_q @ jac.T + c['damping'] ** 2 * np.eye(12), err)
    np.testing.assert_allclose(ctrl.arm_pipeline.integral, want, atol=2e-6)


def test_the_arms_go_to_the_default_posture_after_a_reset():
    """An arm that sags at the engage is raised: the goal is the default, the start measured."""
    ctrl = make_controller(torque_headroom=None)
    q = ctrl.default.copy()
    q[UPPER] += 0.04
    ctrl.reset(state_at(q))
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q, q[UPPER])
    for _ in range(200):
        ctrl.step(state_at(q))
    want = np.clip(ctrl.default[UPPER], ctrl.arm_pipeline.cfg.ik_lower,
                   ctrl.arm_pipeline.cfg.ik_upper)
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q, want, atol=1e-3)


def test_a_torso_that_lags_does_not_turn_the_gravity_the_arms_are_held_against():
    """The arms' gravity offset takes the pelvis from the measured torso angle, not the target."""
    ctrl = make_controller(torque_headroom=None)
    tilt = np.array([np.cos(0.1), 0.0, np.sin(0.1), 0.0])   # the pelvis pitched by 0.2 rad
    offsets = []
    for torso in (0.0, 0.4):
        q = ctrl.default.copy()
        q[12] = torso
        _, imu = ctrl.robot_model.get_frame_pose_body(ctrl.robot_model.imu_frame, q)
        state = state_at(q)
        state.quat = quat_mul(tilt, imu)
        ctrl.reset(state)
        ctrl.arm_pipeline.reset(ctrl.default[UPPER])
        ctrl.arm_pipeline.integral[:] = 0.0
        command = ctrl.step(state).q[UPPER]
        offsets.append(command - ctrl.arm_pipeline.ik_q - ctrl.arm_pipeline.integral)
    np.testing.assert_allclose(offsets[1], offsets[0], atol=1e-6)
