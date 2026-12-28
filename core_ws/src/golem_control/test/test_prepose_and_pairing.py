"""Verify PreposeGate, FollowGate, config pairing, ActionLowpass and torque_bounds."""

from golem_control.inference.action_map import ActionLowpass, torque_bounds
from golem_control.lifecycle.follow_gate import FollowGate, relays_commands
from golem_control.lifecycle.pairing import (
    config_stem,
    default_controller_config,
    is_sim_config,
    pairing_refusal,
    safety_torque_limits,
)
from golem_control.lifecycle.prepose import PREPOSE_TOL, PreposeGate
import numpy as np
import pytest


def test_prepose_gate_settling_and_ranges():
    """Verify PreposeGate requires settle_ticks consecutive ticks inside per-joint bounds."""
    gate = PreposeGate(['j0', 'j1'], np.zeros(2), {'j0': [-0.25, 0.25]}, settle_ticks=2)
    assert gate.low[0] == -0.25 and gate.high[1] == PREPOSE_TOL
    assert not gate.update(np.array([0.2, 0.3]))
    assert 'j1' in gate.off()
    assert not gate.update(np.array([0.2, 0.1]))
    assert gate.update(np.array([0.2, 0.1])) is True
    assert gate.off() == ''
    with pytest.raises(ValueError):
        PreposeGate(['j0'], np.zeros(1), {'missing': [-0.2, 0.2]}, 2)


def test_follow_gate_and_relays_commands():
    """Verify FollowGate clips gated joints until open() and relays_commands needs kp > 0."""
    gate = FollowGate([1, 2], tolerance=0.1)
    cmd = gate.limit(np.array([1.0, 1.0, -1.0]), np.zeros(3))
    np.testing.assert_allclose(cmd, [1.0, 0.1, -0.1])
    gate.open()
    np.testing.assert_allclose(
        gate.limit(np.array([1.0, 1.0, -1.0]), np.zeros(3)), [1.0, 1.0, -1.0]
    )

    assert relays_commands([0.0, 0.1], [0.0, 50.0], [0.0, 0.12], [1], 0.05) is True
    assert relays_commands([0.0, 0.1], [0.0, 0.0], [0.0, 0.1], [1], 0.05) is False


def test_pairing_rules_and_safety_torque_limits():
    """Pairing rules accept valid pairs, reject mismatches/sim-on-real, and read torque limits."""
    assert config_stem('foo/bar/sim_split.yaml') == 'sim_split'
    assert is_sim_config('sim_split.yaml') is True
    assert default_controller_config('h12', 'default_safety_split') == 'safety_split'
    assert default_controller_config('g1', 'sim_split') == 'sim_split'
    assert pairing_refusal('h12', 'safety_split', 'default_safety_split', sim=True) is None
    assert pairing_refusal('h12', 'safety_full', 'default_safety_split', sim=True) is not None
    assert pairing_refusal('g1', 'sim_split', 'sim_split', sim=False) is not None
    assert pairing_refusal('g1', 'g1_split', 'split', sim=True) is not None

    limits = safety_torque_limits('h12', 'default_safety_split')
    assert limits.shape == (27,) and np.all(limits > 0.0)


def test_action_lowpass_and_torque_bounds():
    """Verify ActionLowpass smooths step inputs and torque_bounds clamps PD torque."""
    lp = ActionLowpass(cutoff_hz=10.0, dt=0.01)
    np.testing.assert_allclose(lp(np.zeros(2)), [0.0, 0.0])
    step = lp(np.ones(2))
    assert np.all((step > 0.0) & (step < 1.0))

    bounded = torque_bounds(
        target=np.array([10.0, -10.0]),
        q=np.zeros(2),
        dq=np.zeros(2),
        kp=np.array([100.0, 100.0]),
        kd=np.zeros(2),
        effort_limits=np.array([50.0, 50.0]),
        headroom=0.8,
    )
    # 0.8 * 50 / 100 = 0.4 rad
    np.testing.assert_allclose(bounded, [0.4, -0.4])
