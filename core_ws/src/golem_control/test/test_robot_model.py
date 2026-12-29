"""Verify Pinocchio RobotModel, RobotDynamics, reduced torso unlock, and stance frame."""

from golem_control.model.profile import load_profile
from golem_control.model.robot_model import FixedState, RobotModel, compute_stance_frame
import numpy as np
import pytest


@pytest.mark.parametrize('robot', ['h12', 'g1'])
def test_robot_model_fk_dynamics_and_collision(robot):
    """Verify RobotModel builds free-flyer, body, reduced and sphere collision models."""
    profile = load_profile(robot)
    model = RobotModel(profile)
    assert model.num_motor == len(profile.body_joints)
    assert model.model_body_reduced.nq == len(profile.enabled_joints)
    assert model.has_collision

    q = np.zeros(model.num_motor)
    model.state_subscriber = FixedState(q, imu_quaternion=[1.0, 0.0, 0.0, 0.0])
    model.update_kinematics()

    # Both grasp frames exist and return finite poses in pelvis frame
    for gf in profile.grasp_frames:
        pos, quat = model.get_frame_pose_body(gf.name, q)
        assert pos.shape == (3,) and np.all(np.isfinite(pos))
        assert quat.shape == (4,) and quat[0] >= 0.0
        assert np.isclose(np.linalg.norm(quat), 1.0, atol=1e-6)

    # Gravity compensation returns finite body-slot torques
    tau_g = model.dynamics.get_gravity_compensation(q)
    assert tau_g.shape == (model.num_motor,)
    assert np.all(np.isfinite(tau_g))
    assert np.linalg.norm(tau_g) > 0.0

    # Home posture is collision-free and inside limits
    q_home = profile.named_configs['home']
    assert model.check_within_limits_reduced(q_home)
    assert model.check_collision_free_reduced(q_home)
    assert len(model.closest_collision_pairs(q_home, count=3)) == 3


def test_robot_model_supports_unlocked_torso_and_stance_frame():
    """Verify RobotModel supports 15-DoF unlocked torso for H1-2 and computes stance frame."""
    profile = load_profile('h12')
    upper = profile.held_joints + profile.enabled_joints
    model = RobotModel(profile, enabled_joints=upper)
    assert model.model_body_reduced.nq == 15

    q = np.zeros(model.num_motor)
    pos, quat = compute_stance_frame(model, q, np.array([1.0, 0.0, 0.0, 0.0]), stance_height=0.95)
    assert pos.shape == (3,) and np.all(np.isfinite(pos))
    # Level IMU -> upright stance quaternion is identity
    np.testing.assert_allclose(quat, [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    # Pelvis z at q=0 is around 0.95-1.0 m above soles, so stance z is small and finite
    assert abs(pos[0]) < 1e-6 and abs(pos[1]) < 1e-6 and abs(pos[2]) < 0.3
