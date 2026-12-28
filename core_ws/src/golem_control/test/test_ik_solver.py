"""Verify GOLEM's single Pink QP IKSolver across H1-2 (14/15-DoF) and G1 (14-DoF)."""

from golem_control.ik.solver import (
    ANGULAR_THRESHOLD,
    IKSolver,
    LINEAR_THRESHOLD,
)
from golem_control.model.profile import load_profile
from golem_control.model.robot_model import FixedState, RobotModel
import numpy as np
import pinocchio as pin
import pytest


@pytest.mark.parametrize('robot', ['h12', 'g1'])
def test_pink_ik_solves_reachable_grasp_pose_and_stays_collision_free(robot):
    """Verify Pink QP IK converges on reachable grasp targets and respects collision barrier."""
    profile = load_profile(robot)
    model = RobotModel(profile)
    q_home = np.zeros(model.num_motor)
    q_home[model.reduced_mask] = profile.named_configs['home']
    model.state_subscriber = FixedState(q_home)

    # Perturb left arm slightly from home to synthesize a guaranteed reachable target
    q_target = q_home.copy()
    q_target[model.left_arm_index[0]] -= 0.2
    q_target[model.left_arm_index[3]] -= 0.15
    target_tf = model.get_frame_transformation_body(profile.grasp_frames[0].name, q_target)

    solver = IKSolver(model, profile.named_configs, dt=1.0 / 30.0, d_min=0.02)
    solver.add_frame_task('left', profile.grasp_frames[0].name, target=pin.SE3(target_tf))
    res = solver.solve_ik_reduced(alpha=0.1, timeout=2.0)

    assert res.success is True
    assert res.linear_error < LINEAR_THRESHOLD
    assert res.angular_error < ANGULAR_THRESHOLD
    q_red = res.q[model.reduced_mask]
    assert model.check_within_limits_reduced(q_red)
    assert model.check_collision_free_reduced(q_red)


def test_pink_ik_unlocked_torso_centering_and_warm_steps():
    """Verify unlocked 15-DoF H1-2 Pink IK keeps torso centered and tracks in warm solve_steps."""
    profile = load_profile('h12')
    upper = profile.held_joints + profile.enabled_joints
    model = RobotModel(profile, enabled_joints=upper)
    q0 = np.zeros(model.num_motor)
    model.state_subscriber = FixedState(q0)

    # Target reachable by arms alone (zero torso angle)
    q_goal = q0.copy()
    q_goal[model.left_arm_index[0]] = -0.25
    q_goal[model.left_arm_index[3]] = -0.2
    l_tf = model.get_frame_transformation_body(profile.ee_frames[0], q_goal)
    r_tf = model.get_frame_transformation_body(profile.ee_frames[1], q0)

    solver = IKSolver(model, profile.named_configs, dt=0.01, d_min=0.02, torso_center_cost=2.0)
    assert solver.torso_task is not None
    solver.add_frame_task('arm_0', profile.ee_frames[0], target=pin.SE3(l_tf))
    solver.add_frame_task('arm_1', profile.ee_frames[1], target=pin.SE3(r_tf))

    res = solver.solve_ik_reduced(alpha=0.1, timeout=2.0)
    assert res.success is True
    torso_slot = profile.body_joints.index('torso_joint')
    assert abs(res.q[torso_slot]) < 0.05

    # Warm-started solve_steps refines from a nearby configuration quickly
    warm = solver.solve_steps(res.q, iters=3, alpha=0.05)
    assert warm.linear_error < 2e-3
    assert model.check_within_limits_reduced(warm.q[model.reduced_mask])
