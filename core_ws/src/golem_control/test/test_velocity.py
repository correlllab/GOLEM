"""Verify VelocitySources arbitration (/cmd_vel > /nav_cmd_vel) and CommandProcessor."""

from golem_control.inputs.velocity import CommandProcessor, VelocityInput, VelocitySources
from golem_control.lifecycle.policy_spec import CommandSpec, HeightSpec, OnsetReset
from golem_control.lifecycle.run_config import Commands
import numpy as np
import pytest


def test_velocity_input_deadband_and_non_finite():
    """Verify VelocityInput zeroes residues below deadband and non-finite commands."""
    gate = VelocityInput(0.05)
    np.testing.assert_array_equal(gate.receive(np.array([0.03, 0.0, 0.0])), np.zeros(3))
    np.testing.assert_array_equal(gate.receive(np.array([np.nan, 0.0, 0.0])), np.zeros(3))
    np.testing.assert_allclose(gate.receive(np.array([0.2, 0.0, 0.0])), [0.2, 0.0, 0.0])
    with pytest.raises(ValueError):
        VelocityInput(-0.1)


def test_velocity_sources_operator_preempts_nav_and_restart_gate():
    """Verify /cmd_vel preempts /nav_cmd_vel and restart() ignores stale senders."""
    src = VelocitySources(timeout=0.5, deadband=0.05)
    src.receive(VelocitySources.NAV, np.array([0.3, 0.0, 0.0]), now=1.0)
    cmd, note = src.update(1.1)
    np.testing.assert_allclose(cmd, [0.3, 0.0, 0.0])
    assert note == 'nav'

    # Operator zero preempts Nav2
    src.receive(VelocitySources.OPERATOR, np.zeros(3), now=1.2)
    cmd, note = src.update(1.25)
    np.testing.assert_array_equal(cmd, np.zeros(3))
    assert note == 'operator'

    # Operator times out -> falls back to live Nav2
    src.receive(VelocitySources.NAV, np.array([0.4, 0.0, 0.0]), now=1.6)
    cmd, note = src.update(1.8)
    np.testing.assert_allclose(cmd, [0.4, 0.0, 0.0])
    assert note == 'nav'

    # Restart ignores pre-existing senders until zero or timeout
    src.restart(2.0)
    src.receive(VelocitySources.OPERATOR, np.array([0.5, 0.0, 0.0]), now=2.1)
    cmd, note = src.update(2.1)
    np.testing.assert_array_equal(cmd, np.zeros(3))
    assert src.ignoring(2.1) == 'operator'
    src.receive(VelocitySources.OPERATOR, np.zeros(3), now=2.2)
    assert src.ignoring(2.2) is None
    src.receive(VelocitySources.OPERATOR, np.array([0.5, 0.0, 0.0]), now=2.3)
    cmd, _ = src.update(2.3)
    np.testing.assert_allclose(cmd, [0.5, 0.0, 0.0])


def test_command_processor_stages_and_onset_reset():
    """Verify CommandProcessor applies limits, gain, clip, smoothing, onset, accel and height."""
    spec = CommandSpec(
        trained_range=((-1.0, 1.0), (-0.5, 0.5), (-0.8, 0.8)),
        gain=(1.5, 1.0, 2.0),
        clip=1.0,
        smooth_alpha=0.2,
        onset_reset=OnsetReset(rise=0.1, fall=0.05),
        height=HeightSpec(default=0.74, range=(0.24, 0.74)),
    )
    limits = Commands(
        timeout=0.5,
        vx=(-0.8, 1.2),
        vy=(-0.5, 0.5),
        yaw=(-0.8, 0.8),
        accel=(2.0, 2.0, 4.0),
        height_rate=0.5,
    )
    proc = CommandProcessor(spec, limits)
    # First large command triggers onset reset and accel-limits to 2.0 * 0.02 = 0.04
    out = proc.process([0.5, 0.0, 0.0], dt=0.02)
    assert proc.onset is True
    np.testing.assert_allclose(out, [0.04, 0.0, 0.0], atol=1e-9)
    # Height rate limits downward move by 0.5 * 0.02 = 0.01
    assert proc.process_height(0.30, dt=0.02) == pytest.approx(0.73)
    with pytest.raises(ValueError):
        proc.process([np.nan, 0.0, 0.0], dt=0.02)
