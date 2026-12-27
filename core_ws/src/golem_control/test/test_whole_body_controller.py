"""Verify WholeBodyController with exported H1-2 MARL LSTM actors and single Pink QP IK."""

import os

from ament_index_python.packages import get_package_share_directory
from golem_control.controllers.whole_body import (
    Mode,
    WholeBodyController,
    WholeBodyState,
    load_whole_body_config,
)
from golem_control.model.profile import load_profile
from golem_control.sensors.imu import load_calibration
import numpy as np
import pytest


def test_whole_body_controller_steps_nav_and_pink_arm_goal(torch_threads):
    """Verify WholeBodyController runs LSTM actors + single Pink IK cleanly in NAV & ARM modes."""
    pytest.importorskip('torch', reason='WholeBodyController runs TorchScript actors')
    share = get_package_share_directory('golem_control')
    policy_dir = os.path.join(share, 'policies', 'lmg_h12')
    cfg = load_whole_body_config(policy_dir, robot='h12')
    cal = load_calibration(os.path.join(share, 'config', 'imu_calibration.yaml'), 'h12_sim')
    profile = load_profile('h12')

    ctrl = WholeBodyController(cfg, profile=profile, imu_calibration=cal)
    assert ctrl.robot_model.model_body_reduced.nq == 15
    assert ctrl.ik_solver.torso_task is not None

    state = WholeBodyState(
        q=ctrl.default.copy(),
        dq=np.zeros(27, dtype=np.float64),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        gyro=np.zeros(3, dtype=np.float64),
    )
    ctrl.reset(state)
    ctrl.set_velocity_command(0.2, 0.0, 0.0)
    for _ in range(10):
        cmd = ctrl.step(state)
        assert cmd.q.shape == (27,)
        assert np.all(np.isfinite(cmd.q))
        assert np.all(cmd.q >= ctrl.lower - 1e-6)
        assert np.all(cmd.q <= ctrl.upper + 1e-6)

    # Request a reachable left grasp target slightly shifted from current grasp pose
    left_pos, left_quat = ctrl.grasp_poses(state.q)[0]
    target_pos = left_pos + np.array([0.03, 0.0, 0.02])
    ctrl.request_grasp_goal({0: (target_pos, left_quat)})
    assert ctrl.mode is Mode.ARM
    assert ctrl.seed_error < 0.02

    for _ in range(5):
        cmd = ctrl.step(state)
        assert np.all(np.isfinite(cmd.q))

    # hold_joints freezes upper-body trajectory cleanly
    ctrl.hold_joints(state.q, [0])
    assert ctrl.joint_hold is True
    cmd_hold = ctrl.step(state)
    assert np.all(np.isfinite(cmd_hold.q))
