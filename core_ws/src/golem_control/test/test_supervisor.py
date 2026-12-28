"""Verify LegSupervisor phases, readiness, /control/confirm_engage, /cmd_vel and faults."""

from dataclasses import replace
from types import SimpleNamespace

from golem_control.controllers.lower_policy import LegTargets
from golem_control.lifecycle.run_config import load_run_config
from golem_control.lifecycle.supervisor import CONFIRM_CALL, LegSupervisor, Phase, StateSample
from golem_control.model.profile import load_profile
import numpy as np


class FakeRunner:
    """Deterministic stub LegPolicy recording every PolicyInput and reset."""

    def __init__(self, legs: int = 12):
        """Initialize stub gains and spec."""
        self.spec = SimpleNamespace(
            rate_hz=50.0,
            reset_on=('engage', 'band_release'),
            command=SimpleNamespace(height=SimpleNamespace(default=1.0)),
        )
        self.kp = np.full(legs, 200.0)
        self.kd = np.full(legs, 2.5)
        self.inputs = []
        self.resets = []

    def step(self, inp):
        """Record inp and return zero leg targets."""
        self.inputs.append(inp)
        return LegTargets(q=np.zeros(12, dtype=np.float32), kp=self.kp.copy(), kd=self.kd.copy())

    def reset(self, seed_cmd=None):
        """Record reset seed."""
        self.resets.append(seed_cmd)


def _sample(tick_ms: int, q=None, quat=(1.0, 0.0, 0.0, 0.0)):
    """Build an upright 27-joint H1-2 StateSample."""
    return StateSample(
        tick=tick_ms,
        q=np.zeros(27, dtype=np.float32) if q is None else q,
        dq=np.zeros(27, dtype=np.float32),
        quat_wxyz=np.array(quat, dtype=np.float32),
        gyro=np.zeros(3, dtype=np.float32),
    )


def _engage_supervisor(wait_for_confirm: bool = True):
    """Drive a fresh LegSupervisor from WAITING through RAMPING/HOLDING to RUNNING."""
    profile = load_profile('h12')
    run = load_run_config('h12', 'sim')
    run = replace(
        run,
        startup=replace(
            run.startup,
            wait_for_confirm=wait_for_confirm,
            ramp_seconds=0.1,
            settle_ticks=2,
            steady_seconds=0.2,
        ),
        band=replace(run.band, release=False),
    )
    runner = FakeRunner()
    logs = []
    sup = LegSupervisor(
        run, profile, np.zeros(12), runner, lambda lvl, msg: logs.append((lvl, msg))
    )
    assert '/control/confirm_engage' in CONFIRM_CALL
    sup.on_heartbeat(True, 0.0)
    t = 0.0
    for step in range(40):
        t = step * 0.02
        sup.on_heartbeat(True, t)
        sup.on_upper_cmd(t)
        sup.on_state(_sample(int(round(t * 1000))), t, t, t)
        if sup.phase is Phase.HOLDING and sup.wait_reason == 'the operator has not confirmed yet':
            ok, _ = sup.confirm(t)
            assert ok is True
            break
    assert sup.phase is Phase.RUNNING
    return sup, runner, logs, t


def test_supervisor_stands_when_cmd_vel_goes_quiet():
    """SAFETY: /cmd_vel moves the legs only until it is older than commands.timeout."""
    sup, runner, _, t = _engage_supervisor(wait_for_confirm=True)
    # Step continuously past commands.timeout (0.5 s) so post-engage ignore clears cleanly
    for _ in range(30):
        t += 0.02
        sup.on_heartbeat(True, t)
        sup.on_state(_sample(int(round(t * 1000))), t, t, t)
    t += 0.02
    sup.on_heartbeat(True, t)
    sup.on_cmd(0.4, 0.0, 0.0, t)
    assert sup.on_state(_sample(int(round(t * 1000))), t, t, t) is not None
    np.testing.assert_allclose(runner.inputs[-1].cmd, [0.4, 0.0, 0.0])

    sent = t
    while t < sent + 0.7:
        t += 0.02
        sup.on_heartbeat(True, t)
        assert sup.on_state(_sample(int(round(t * 1000))), t, t, t) is not None
        # one step either side of the 0.5 s is left out: robot time is rounded to 1 ms
        if t - sent < 0.48:
            np.testing.assert_allclose(runner.inputs[-1].cmd, [0.4, 0.0, 0.0])
        elif t - sent > 0.52:
            np.testing.assert_array_equal(runner.inputs[-1].cmd, np.zeros(3))


def test_supervisor_faults_on_false_heartbeat_or_fall():
    """False heartbeat or fall latches FAULTED and stops emitting commands."""
    sup, _, _, t = _engage_supervisor(wait_for_confirm=False)
    sup.on_heartbeat(False, t + 0.01)
    assert sup.phase is Phase.FAULTED
    assert sup.on_state(
        _sample(int(round((t + 0.02) * 1000))), t + 0.02, t + 0.02, t + 0.02
    ) is None

    sup2, _, _, t2 = _engage_supervisor(wait_for_confirm=False)
    # Upside-down quaternion -> gravity_z = +1 > FALLEN_GRAVITY_Z
    out = sup2.on_state(
        _sample(int(round((t2 + 0.02) * 1000)), quat=(0.0, 1.0, 0.0, 0.0)),
        t2 + 0.02,
        t2 + 0.02,
        t2 + 0.02,
    )
    assert out is None and sup2.phase is Phase.FAULTED and 'fell' in sup2.fault
