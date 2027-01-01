"""Verify observation term registry and history."""

from ament_index_python.packages import get_package_share_directory
from golem_control.lifecycle.policy_spec import GroupSpec, TermSpec
from golem_control.model.profile import load_profile
from golem_control.observations.registry import (
    Observation,
    PolicyInput,
    StepData,
    TermContext,
)
import numpy as np
import pytest


def test_observation_keeps_history_and_refuses_non_finite_input():
    """Frames run oldest first, zero-filled; a NaN raises and leaves the history unchanged."""
    profile = load_profile('h12')
    ctx = TermContext(
        profile=profile,
        observed_slots=profile.slots(profile.legs),
        defaults=np.zeros(12, dtype=np.float32),
        action_size=12,
        share_dir=get_package_share_directory('golem_control'),
    )
    groups = (
        GroupSpec(
            history=2,
            terms=(
                TermSpec('ang_vel', {'scale': 0.5}),
                TermSpec('projected_gravity', {}),
            ),
        ),
    )
    obs = Observation(groups, ctx)
    frame_size = 3 + 3
    assert obs.size == 2 * frame_size

    inp = PolicyInput(
        t=1.0,
        q=np.zeros(27),
        dq=np.zeros(27),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        gyro=np.array([2.0, 0.0, 0.0]),
        cmd=np.zeros(3),
    )
    step = StepData(
        inp=inp,
        command=np.zeros(3),
        height=1.0,
        phase_time=0.0,
        last_action=np.zeros(12),
        last_action_clipped=np.zeros(12),
    )
    first = obs.build(step)
    assert first.dtype == np.float32
    # Oldest frame is zero-filled; newest frame holds scaled ang_vel [1, 0, 0] and gravity
    np.testing.assert_array_equal(first[:frame_size], np.zeros(frame_size))
    np.testing.assert_allclose(first[frame_size:frame_size + 3], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(first[-3:], [0.0, 0.0, -1.0])

    # Non-finite input raises and leaves history unchanged
    bad_inp = PolicyInput(
        t=1.02,
        q=np.zeros(27),
        dq=np.zeros(27),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        gyro=np.array([np.nan, 0.0, 0.0]),
        cmd=np.zeros(3),
    )
    bad_step = StepData(
        inp=bad_inp,
        command=np.zeros(3),
        height=1.0,
        phase_time=0.02,
        last_action=np.zeros(12),
        last_action_clipped=np.zeros(12),
    )
    with pytest.raises(ValueError, match="observation term 'ang_vel'"):
        obs.build(bad_step)
    np.testing.assert_array_equal(obs.build(step)[:frame_size], first[frame_size:])
