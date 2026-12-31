"""Verify shared ArmPipeline trajectory limiting, gravity offset, integral and residual RL."""

from golem_control.ik.arm_pipeline import ArmPipeline, ArmPipelineConfig
import numpy as np
import pytest


def _pipeline(residual_scales=None, torque_headroom=0.85, **limits) -> ArmPipeline:
    """Build a 3-joint test ArmPipeline."""
    cfg = ArmPipelineConfig(
        dt=0.01,
        lower=np.array([-1.0, -1.0, -1.0]),
        upper=np.array([1.0, 1.0, 1.0]),
        ik_lower=np.array([-0.9, -0.9, -0.9]),
        ik_upper=np.array([0.9, 0.9, 0.9]),
        kp=np.array([100.0, 100.0, 100.0]),
        kd=np.array([2.0, 2.0, 2.0]),
        effort_limits=np.array([40.0, 40.0, 40.0]),
        **{'trajectory_max_vel': 1.0, 'trajectory_max_acc': 5.0, **limits},
        residual_scales=residual_scales,
        freeze_settle_s=0.03,
        torque_headroom=torque_headroom,
    )
    pipe = ArmPipeline(cfg)
    pipe.reset(np.zeros(3))
    return pipe


def test_arm_pipeline_trajectory_and_gravity_offset():
    """Verify ArmPipeline respects velocity/acceleration limits and adds tau_g / kp."""
    pipe = _pipeline(torque_headroom=None)
    # First step accelerates by at most 5.0 * 0.01 = 0.05 rad/s -> dx <= 5e-4 rad
    target = pipe.step(
        seed_q=np.array([0.5, 0.0, 0.0]),
        q_measured=np.zeros(3),
        dq_measured=np.zeros(3),
        gravity_tau=np.array([10.0, 0.0, 0.0]),  # 10 / 100 = 0.1 rad gravity offset
    )
    assert pipe.ik_q[0] == pytest.approx(5e-4, abs=1e-6)
    assert target[0] == pytest.approx(0.1 + 5e-4, abs=1e-5)


def _order(pipe, seed):
    """Step pipe once toward seed (rad) and return its ordered joints (rad)."""
    pipe.step(seed_q=np.array(seed), q_measured=pipe.ik_q.copy(), dq_measured=np.zeros(3),
              gravity_tau=np.zeros(3))
    return pipe.ik_q.copy()


def _limited(gentle, **limits):
    """Return a pipeline with the shipped 2 rad/s and 10 rad/s^2, and gentle (rad/s^2)."""
    return _pipeline(**{'trajectory_max_vel': 2.0, 'trajectory_max_acc': 10.0,
                        'trajectory_gentle_acc': gentle, **limits})


@pytest.mark.parametrize('gentle, limit', [(3.0, 10.0), (3.0, 1.5)])
def test_a_move_starts_and_arrives_gently(gentle, limit):
    """Verify a single move keeps the lower of both accelerations and does not pass its goal."""
    pipe = _limited(gentle, trajectory_max_acc=limit)
    q = np.array([_order(pipe, [0.3, -0.2, 0.1]) for _ in range(150)])
    acc = np.diff(q, 2, axis=0) / pipe.cfg.dt ** 2
    # up to a tenth more: the speed that still stops in time is reckoned once a tick
    assert np.abs(acc).max() <= 1.1 * min(gentle, limit)
    assert q[:, 0].max() <= 0.3 + 1e-3
    np.testing.assert_allclose(q[-1], [0.3, -0.2, 0.1], atol=1e-3)


@pytest.mark.parametrize('ahead', [-0.3, 0.0, 0.05, 0.15])
def test_a_new_goal_behind_or_near_brakes_as_hard_as_ever(ahead):
    """
    SAFETY: at top speed a joint runs past a new goal hardly further than without the bound.

    ahead: where the new goal is from the joint (rad), against its motion if negative.
    """
    past = {}
    for gentle in (np.inf, 3.0):
        pipe = _limited(gentle)
        pipe.ik_q[0], pipe.traj_v[0] = -0.5, 2.0
        goal = [-0.5 + ahead, 0.0, 0.0]
        past[gentle] = max(_order(pipe, goal)[0] for _ in range(200)) - goal[0]
        assert np.abs(pipe.ik_q[0] - goal[0]) < 1e-3
    assert past[3.0] <= past[np.inf] + 0.025


def test_a_row_of_goals_is_passed_without_braking_to_a_stop():
    """
    Verify goals 0.05 rad apart, one every 0.13 s, are one motion that ends at the last goal.

    SAFETY: the row may break off at any goal, so none is passed before the next one comes.
    """
    slowest = {}
    for gentle in (np.inf, 3.0):
        pipe, speeds = _limited(gentle), []
        for goal in 0.05 * np.arange(1, 11):
            for _ in range(13):
                assert _order(pipe, [goal, 0.0, 0.0])[0] <= goal + 1e-3
                speeds.append(pipe.traj_v[0])
        slowest[gentle] = min(speeds[39:]) / max(speeds[39:])
        for _ in range(100):
            assert _order(pipe, [goal, 0.0, 0.0])[0] <= goal + 1e-3
        assert pipe.ik_q[0] == pytest.approx(goal, abs=1e-3)
    assert slowest[np.inf] < 0.2, 'the row no longer shows what the bound is for'
    assert slowest[3.0] > 0.5


def test_arm_pipeline_integral_adds_the_given_step_once_arrived():
    """Verify the caller's step is integrated within its clamp, and only at the posture."""
    pipe = _pipeline(torque_headroom=None)
    still = {'q_measured': np.zeros(3), 'dq_measured': np.zeros(3), 'gravity_tau': np.zeros(3)}
    pipe.step(seed_q=np.array([0.5, 0.0, 0.0]), integral_step=np.ones(3), **still)
    np.testing.assert_array_equal(pipe.integral, 0.0)
    pipe.reset(np.zeros(3))
    pipe.step(seed_q=np.zeros(3), integral_step=np.array([0.1, -0.2, 100.0]), **still)
    np.testing.assert_allclose(pipe.integral, [0.001, -0.002, pipe.cfg.integral_clamp])


def test_arm_pipeline_residual_rl_hook_and_freeze_latch():
    """Verify residual RL action integrates into target and freezes after settle_s on goal."""
    pipe = _pipeline(residual_scales=np.array([0.2, 0.2, 0.2]), torque_headroom=0.85)
    for _ in range(3):
        t = pipe.step(
            seed_q=np.zeros(3),
            q_measured=np.zeros(3),
            dq_measured=np.zeros(3),
            gravity_tau=np.zeros(3),
            residual_action=np.array([1.0, 0.0, 0.0]),
            wrist_errors=[(0.0001, 0.001), (0.0001, 0.001)],
            arm_mode=True,
        )
    assert pipe.frozen is True
    frozen_res = pipe.residual.copy()
    assert frozen_res[0] > 0.0 and t[0] > 0.0

    # Once frozen, further residual actions do not change residual
    pipe.step(
        seed_q=np.zeros(3),
        q_measured=np.zeros(3),
        dq_measured=np.zeros(3),
        gravity_tau=np.zeros(3),
        residual_action=np.array([1.0, 1.0, 1.0]),
        wrist_errors=[(0.0001, 0.001), (0.0001, 0.001)],
        arm_mode=True,
    )
    np.testing.assert_array_equal(pipe.residual, frozen_res)
