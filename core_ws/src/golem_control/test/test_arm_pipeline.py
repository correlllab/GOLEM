"""Verify shared ArmPipeline trajectory limiting, gravity offset, integral and residual RL."""

from golem_control.ik.arm_pipeline import ArmPipeline, ArmPipelineConfig
import numpy as np
import pytest


def _pipeline(residual_scales=None, torque_headroom=0.85) -> ArmPipeline:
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
        trajectory_max_vel=1.0,
        trajectory_max_acc=5.0,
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
