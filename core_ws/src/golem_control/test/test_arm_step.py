"""Check the speed and acceleration limits every arm step is held to."""

from golem_control.ik.arm_step import ACCEL_LIMIT, ArmStepLimits
from golem_control.ik.solver import IKSolver
from golem_control.lifecycle.ik_config import load_ik_config
from golem_control.model.profile import load_profile
from golem_control.model.robot_model import FixedState, RobotModel
import numpy as np
import pinocchio as pin
import pytest


@pytest.mark.parametrize('robot, config_name', [('h12', 'safety_split'), ('g1', 'sim_split')])
def test_a_move_keeps_the_speeds_and_the_acceleration_and_arrives(robot, config_name):
    """A hand sent 15 cm away starts from rest, stays within every limit and gets there."""
    config = load_ik_config(robot, config_name)
    controller = config['controller']
    profile = load_profile(robot)
    model = RobotModel(profile, imu_frame=controller['imu_frame'])
    model.set_position_limits(config['limits']['q_clip_limits'])
    q = np.zeros(model.num_motor)
    q[model.reduced_mask] = profile.named_configs['home']
    model.state_subscriber = FixedState(q)
    model.update_kinematics()
    dt = 1.0 / config['frequency']['ctrl_hz']
    solver = IKSolver(model, profile.named_configs, dt=dt, d_min=controller['d_min'])
    solver.update_configurations(q)
    limits = ArmStepLimits(model, solver, profile.ee_frames, controller['dq_lim'],
                           controller['v_lim'], controller['w_lim'])
    frame = profile.grasp_frames[0].name
    target = model.get_frame_transformation_body(frame, q)
    target[:3, 3] += (0.09, 0.09, 0.09)
    solver.add_frame_task('left', frame, target=pin.SE3(target))
    steps = [np.zeros(model.num_motor)]
    for _ in range(200):
        vel = solver.ik_step_reduced()
        before = solver.q
        solver.integrate(limits.limited(vel, vel))
        limits.last_step = solver.q - before
        steps.append(limits.last_step)
        model.state_subscriber = FixedState(solver.q)
        model.update_kinematics()
    steps = np.array(steps)
    assert np.max(np.abs(steps)) <= controller['dq_lim'] * dt * (1.0 + 1e-6)
    assert np.max(np.abs(np.diff(steps, axis=0))) <= ACCEL_LIMIT * dt * dt * 1.05
    end = model.get_frame_transformation_body(frame, solver.q)
    assert np.linalg.norm(end[:3, 3] - target[:3, 3]) < 0.002
    limits.rest()
    assert not limits.last_step.any()
