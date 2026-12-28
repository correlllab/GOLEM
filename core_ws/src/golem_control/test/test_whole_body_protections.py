"""
Test what the whole-body controller must bound, hold and refuse (no ROS nodes).

Ported from lmg_deploy's test_controller.py and test_node_config.py. The actors are stand-ins;
the export, the robot model and the IK are the shipped ones.
"""

import numpy as np
import pytest
from whole_body_harness import Actor, make_controller, state_at, term_slice


def rest_goal(ctrl, arms=(0, 1)):
    """Return the grasp goal at the default joints for arms, {arm: (position, quaternion)}."""
    poses = ctrl.grasp_poses(ctrl.default)
    return {arm: poses[arm] for arm in arms}


# -- point 11: an arm solve that fails -----------------------------------------------------

@pytest.mark.parametrize('when', ['at_the_goal', 'on_the_way'])
def test_a_qp_without_a_solution_keeps_the_last_arm_target(monkeypatch, when):
    """SAFETY: legs and arms go on with finite targets when the arms' QP has no solution."""
    from golem_control.ik import solver
    ctrl = make_controller()
    state = state_at(ctrl.default)
    ctrl.reset(state)
    goal = rest_goal(ctrl, [0])
    goal = {0: (goal[0][0] + [0.05, 0.0, 0.05], goal[0][1])}

    def fail(*args, **kwargs):
        """Fail as Pink does when the solver finds nothing."""
        raise solver.pink.exceptions.NoSolutionFound(None, None)

    if when == 'on_the_way':
        ctrl.request_grasp_goal(goal)
        ctrl.step(state)
    kept = ctrl.seed_q.copy()
    monkeypatch.setattr(solver.pink, 'solve_ik', fail)
    if when == 'at_the_goal':
        ctrl.request_grasp_goal(goal)
    for _ in range(4):   # one for each start posture
        assert np.isfinite(ctrl.step(state).q).all()
    np.testing.assert_allclose(ctrl.seed_q, kept, atol=1e-9)
    assert 'NoSolutionFound' in ctrl.take_arm_fault()


# -- point 21: the arms' integral ----------------------------------------------------------

def test_an_unreachable_goal_winds_nothing_up():
    """SAFETY: at rest short of a goal out of reach the integral adds nothing."""
    ctrl = make_controller(torque_headroom=None)
    ctrl.reset(state_at(ctrl.default))
    goal = rest_goal(ctrl)
    ctrl.request_grasp_goal({a: (p + [1.5, 0.0, 0.0], o) for a, (p, o) in goal.items()})
    for _ in range(150):
        ctrl.step(state_at(ctrl.default))
    assert ctrl.seed_error > 0.5
    np.testing.assert_allclose(ctrl.arm_pipeline.integral, 0.0, atol=1e-9)
    assert not ctrl.arm_pipeline.frozen


# -- point 6 and the bounds on what is sent ------------------------------------------------

@pytest.mark.parametrize('command', [(3.0, -3.0, 5.0), (-3.0, 3.0, -5.0)])
def test_the_velocity_command_stays_in_the_trained_range(command):
    """SAFETY: the actors never see more than the export's command_ranges (point 6)."""
    ctrl = make_controller()
    ctrl.reset(state_at(ctrl.default))
    ctrl.set_velocity_command(*command)
    for _ in range(600):
        ctrl.step(state_at(ctrl.default))
    ranges = ctrl.cfg['command_ranges']
    side = 1 if command[0] > 0 else 0
    want = [ranges['lin_vel_x'][side], ranges['lin_vel_y'][1 - side], ranges['ang_vel_z'][side]]
    seen = ctrl.legs_net.inputs[-1][term_slice(ctrl.cfg, 'legs', 'velocity_commands')]
    np.testing.assert_allclose(seen, want, atol=1e-3)


def saturated(sign=1.0, **overrides):
    """Return a controller whose actors ask for far too much."""
    return make_controller(legs=Actor(np.full(12, 1e3)), arms=Actor(np.full(15, sign * 1e3)),
                           arm_residual_scales=[1.0] * 15, **overrides)


def test_targets_stay_inside_the_exports_limits():
    """SAFETY: saturated actions leave every target inside target_limits and the profile's."""
    ctrl = saturated(torque_headroom=None)
    ctrl.reset(state_at(ctrl.default))
    for _ in range(100):
        cmd = ctrl.step(state_at(ctrl.default))
    limits = np.array([ctrl.cfg['target_limits'][name] for name in ctrl.profile.body_joints])
    low = np.maximum(limits[:, 0], ctrl.profile.q_low)
    high = np.minimum(limits[:, 1], ctrl.profile.q_high)
    assert np.all(cmd.q <= high + 1e-12) and np.all(cmd.q >= low - 1e-12)
    assert np.abs(cmd.q - ctrl.default).max() > 0.3        # the actors did pull


def test_torque_headroom_bounds_the_pd_demand():
    """SAFETY: each target's PD torque at the measured state is within the headroom's share."""
    ctrl = saturated(-1.0)
    dq = np.random.default_rng(0).normal(scale=2.0, size=27)
    ctrl.reset(state_at(ctrl.default))
    cmd = ctrl.step(state_at(ctrl.default, dq=dq))
    demand = ctrl.kp * (cmd.q - ctrl.default) - ctrl.kd * dq
    assert np.all(np.abs(demand) <= ctrl.cfg['torque_headroom'] * ctrl.effort_limits + 1e-9)


def test_a_reset_resets_both_recurrent_actors():
    """SAFETY: an episode never starts on the last one's hidden state."""
    ctrl = make_controller()
    before = ctrl.legs_net.resets, ctrl.arms_net.resets
    ctrl.reset(state_at(ctrl.default))
    assert (ctrl.legs_net.resets, ctrl.arms_net.resets) == (before[0] + 1, before[1] + 1)


def test_the_engage_blend_moves_the_legs_from_the_held_target():
    """SAFETY: with engage_blend_s the legs go linearly from the held target to the policy's."""
    ctrl = make_controller(legs=Actor(np.ones(12)), engage_blend_s=0.1, torque_headroom=None,
                           target_limits=None)
    held = ctrl.default[:12] - 0.1
    policy = ctrl.default[:12] + ctrl.leg_scales
    ctrl.reset(state_at(ctrl.default), held_legs=held)
    for k in range(12):
        cmd = ctrl.step(state_at(ctrl.default))
        want = held + min(1.0, (k + 1) / 10) * (policy - held)
        np.testing.assert_allclose(cmd.q[:12], np.clip(want, ctrl.lower[:12], ctrl.upper[:12]))


def test_the_legs_lowpass_starts_at_the_held_target():
    """SAFETY: with leg_action_lowpass_hz the legs leave the held target without a step."""
    ctrl = make_controller(legs=Actor(np.ones(12)), leg_action_lowpass_hz=8.0,
                           torque_headroom=None, target_limits=None)
    y = ctrl.default[:12] - 0.1
    policy = ctrl.default[:12] + ctrl.leg_scales
    alpha = 1.0 - np.exp(-2.0 * np.pi * 8.0 * ctrl.dt)
    ctrl.reset(state_at(ctrl.default), held_legs=y)
    for _ in range(5):
        y = y + alpha * (policy - y)
        cmd = ctrl.step(state_at(ctrl.default))
        np.testing.assert_allclose(cmd.q[:12], np.clip(y, ctrl.lower[:12], ctrl.upper[:12]))
