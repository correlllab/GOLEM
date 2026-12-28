"""
Supervise the lower-body control node's phases, readiness gates, band release and faults.

Phases (Phase):
- WAITING: silent until golem_safety's first true heartbeat and a finite, upright /lowstate.
- RAMPING: cosine blend to pre-pose over startup.ramp_seconds, then wait to settle.
- HOLDING: hold pre-pose until steady timing, arm controller liveness, optional arm pose,
  and /control/confirm_engage (or elastic band release with release_before_policy).
- RUNNING: step the leg policy on TickGrid; /cmd_vel preempts /nav_cmd_vel; stale or
  pre-existing velocity commands are zeroed until zero/silent once.
- FAULTED: silent for good on any heartbeat loss, stale/reversed/non-finite /lowstate,
  fall, late sample (when max_latency set), or policy failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Callable, Protocol

import numpy as np

from golem_control.controllers.lower_policy import LegTargets, PolicyError
from golem_control.lifecycle.band import BandRelease
from golem_control.lifecycle.run_config import RunConfig
from golem_control.lifecycle.timing import TICK_MS, TICK_SECONDS, TickGrid, TickLag, tick_delta
from golem_control.model.profile import RobotProfile
from golem_control.observations.registry import PolicyInput
from golem_control.sensors.imu import gravity_z

__all__ = ['COMMANDED', 'CONFIRM_CALL', 'LegPolicy', 'LegSupervisor', 'Phase', 'StateSample']

UPRIGHT_GRAVITY_Z = -0.9
FALLEN_GRAVITY_Z = -0.5
QUAT_NORM_TOLERANCE = 0.05
WAIT_LOG_SECONDS = 5.0
CONFIRM_REMINDER_SECONDS = 5.0
REST_CMD = 0.05
STATS_SECONDS = 10.0
BAND_ON = 'enabled'
CONFIRM_CALL = 'ros2 service call /control/confirm_engage std_srvs/srv/Trigger'
ARM_POSE_MISSING = 'the arm controller is not up yet (no /left_grasp_frame_pose)'
UPPER_KIND = 'no recent command from the arm controller'
STEADY_FILLING = '/lowstate has not been steady for long enough yet'
LATCH_TAIL = (
    'Stopped commanding the legs for good; golem_safety keeps relaying their last '
    'command, which does not balance the robot (it estops instead when /lowstate '
    "has a non-finite joint value, a joint past limits.estop or another robot's "
    'mode_machine). Keep the robot supported and restart the bringup: this node, '
    'restarted alone, moves the legs at once'
)
HEARTBEAT_TAIL = 'Stopped commanding the legs for good. Restart the bringup to clear'


class Phase(Enum):
    """Name the lower-body supervisor's lifecycle phases."""

    WAITING = 'waiting'
    RAMPING = 'ramping'
    HOLDING = 'holding'
    RUNNING = 'running'
    FAULTED = 'faulted'


COMMANDED = (Phase.RAMPING, Phase.HOLDING, Phase.RUNNING)


@dataclass(frozen=True)
class StateSample:
    """Hold one /lowstate sample with IMU quaternion already trimmed."""

    tick: int
    q: np.ndarray
    dq: np.ndarray
    quat_wxyz: np.ndarray
    gyro: np.ndarray


class LegPolicy(Protocol):
    """Protocol for what LegSupervisor uses of a PolicyRunner."""

    spec: Any
    kp: np.ndarray
    kd: np.ndarray

    def step(self, inp: PolicyInput) -> LegTargets:
        """Return one step's leg targets; raise on failure."""

    def reset(self, seed_cmd=None) -> None:
        """Reset the policy; None re-seeds from the last command."""


class LegSupervisor:
    """Run the lower-body control state machine, safety checks and command arbitration."""

    def __init__(
        self,
        run: RunConfig,
        profile: RobotProfile,
        prepose: np.ndarray,
        runner: LegPolicy,
        log: Callable[[str, str], None],
    ):
        """Supervise runner's policy on profile.legs under run config."""
        legs = len(profile.legs)
        self._prepose = np.asarray(prepose, dtype=np.float64)
        # SAFETY: pre-pose and gains must be finite before any leg is driven
        if self._prepose.shape != (legs,) or not np.all(np.isfinite(self._prepose)):
            raise ValueError(
                f'the pre-pose must be {legs} finite angles, not {self._prepose.tolist()}'
            )
        self._kp = np.array(runner.kp, dtype=np.float64)
        self._kd = np.array(runner.kd, dtype=np.float64)
        for label, gains in (('kp', self._kp), ('kd', self._kd)):
            if gains.shape != (legs,) or not np.all(np.isfinite(gains)):
                raise ValueError(
                    f'the policy {label} must be {legs} finite gains, not {gains.tolist()}'
                )
        self._run = run
        self._profile = profile
        self._runner = runner
        self._log = log
        self._legs = legs
        self._leg_slots = profile.slots(profile.legs)
        self._body = len(profile.body_joints)
        rate_hz = float(runner.spec.rate_hz)
        self._grid = TickGrid(1.0 / rate_hz)
        self._ramp_steps = max(1, int(round(run.startup.ramp_seconds * rate_hz)))
        self._steady_ticks = int(round(run.startup.steady_seconds / TICK_SECONDS))
        self._reset_on = tuple(runner.spec.reset_on)
        self._default_height = float(runner.spec.command.height.default)
        self._band = BandRelease(run.band.release, run.band.max_wait)
        self._release_first = run.band.release_before_policy
        self._band_asked: float | None = None
        self._band_failed: str | None = None

        self._phase = Phase.WAITING
        self._fault: str | None = None
        self._beat_steady: float | None = None
        self._last_tick: int | None = None
        self._last_t: float | None = None
        self._lag = TickLag()
        self._wait_reason = 'no /lowstate sample yet'
        self._logged: dict[str, float] = {}

        self._ramp_start = np.zeros(legs)
        self._ramp_step = 0
        self._settle_count = 0
        self._holding_since: float | None = None
        self._posed_note = ''
        self._reminded: float | None = None

        self._window: tuple[int, float] | None = None
        self._ready_reason: str | None = STEADY_FILLING
        self._rate_verdict: str | None = STEADY_FILLING
        self._rate = 0.0
        self._upper_t: float | None = None
        self._ee_seen = False
        self._ee_wait_over = False

        self._running_since: float | None = None
        # Operator (/cmd_vel) preempts Nav2 (/nav_cmd_vel) while fresh
        self._cmd = np.zeros(3)
        self._cmd_t: float | None = None
        self._cmd_ignored: float | None = None
        self._nav_cmd = np.zeros(3)
        self._nav_cmd_t: float | None = None
        self._nav_ignored: float | None = None
        self._height = self._default_height
        self._band_missing_logged = False

        self._last_step_tick: int | None = None
        self._step_gaps: list[int] = []
        self._lags: list[float] = []
        self._stats_start: float | None = None

    @property
    def phase(self) -> Phase:
        """Return the current lifecycle phase."""
        return self._phase

    @property
    def fault(self) -> str | None:
        """Return the latched fault reason, or None."""
        return self._fault

    @property
    def wait_reason(self) -> str | None:
        """Return why startup is waiting, or None while running or faulted."""
        if self._phase is Phase.WAITING:
            return self._wait_reason
        if self._phase not in (Phase.RAMPING, Phase.HOLDING):
            return None
        if self._ready_reason is not None:
            return self._ready_reason
        if self._phase is Phase.RAMPING:
            return 'the legs are still pre-posing'
        if self._release_first:
            return self._band_wait()
        return 'the operator has not confirmed yet'

    def on_heartbeat(self, value: bool, steady: float) -> None:
        """Take golem_safety's /safety/heartbeat at steady clock time (s)."""
        if self._phase is Phase.FAULTED:
            return
        # SAFETY: a false beat means golem_safety's estop has latched
        if not value:
            self._latch(
                "golem_safety's /safety/heartbeat is false: its estop has latched",
                HEARTBEAT_TAIL,
            )
            return
        self._beat_steady = steady

    def on_cmd(self, vx: float, vy: float, yaw: float, now: float) -> None:
        """Take an operator /cmd_vel (m/s, m/s, rad/s) at robot time now (s)."""
        cmd = np.array([vx, vy, yaw], dtype=np.float64)
        # SAFETY: a non-finite command always becomes zero velocity
        if not np.all(np.isfinite(cmd)):
            self._log_every('warn', f'/cmd_vel is not finite ({cmd.tolist()}): zero velocity', now)
            cmd = np.zeros(3)
        if self._cmd_ignored is not None:
            if (now - self._cmd_ignored > self._run.commands.timeout
                    or np.linalg.norm(cmd) < REST_CMD):
                self._cmd_ignored = None
            else:
                self._cmd_ignored = now
                self._log_every(
                    'warn',
                    'IGNORING /cmd_vel: it was being sent already when the policy engaged. '
                    'The robot stands until it sends zero, or nothing for '
                    f'{self._run.commands.timeout:.1f} s, once',
                    now,
                )
                cmd = np.zeros(3)
        self._cmd, self._cmd_t = cmd, now

    def on_nav_cmd(self, vx: float, vy: float, yaw: float, now: float) -> None:
        """Take a Nav2 /nav_cmd_vel (m/s, m/s, rad/s) at robot time now (s)."""
        cmd = np.array([vx, vy, yaw], dtype=np.float64)
        if not np.all(np.isfinite(cmd)):
            self._log_every(
                'warn', f'/nav_cmd_vel is not finite ({cmd.tolist()}): zero velocity', now
            )
            cmd = np.zeros(3)
        if self._nav_ignored is not None:
            if (now - self._nav_ignored > self._run.commands.timeout
                    or np.linalg.norm(cmd) < REST_CMD):
                self._nav_ignored = None
            else:
                self._nav_ignored = now
                self._log_every(
                    'warn',
                    'IGNORING /nav_cmd_vel: it was being sent already when the policy engaged. '
                    'The robot stands until it sends zero, or nothing for '
                    f'{self._run.commands.timeout:.1f} s, once',
                    now,
                )
                cmd = np.zeros(3)
        self._nav_cmd, self._nav_cmd_t = cmd, now

    def on_height(self, h: float, now: float) -> None:
        """Take a /control/height value in policy units; ignore non-finite values."""
        if not math.isfinite(h):
            self._log_every('warn', f'ignoring a height command that is not finite ({h})', now)
            return
        self._height = float(h)

    def on_upper_cmd(self, now: float) -> None:
        """Note receipt of a /safety/lowcmd_upper_in message at robot time now (s)."""
        self._upper_t = now

    def on_arm_pose(self, now: float) -> None:
        """Note receipt of /left_grasp_frame_pose: upper controller finished startup."""
        self._ee_seen = True

    def check(self, now: float, steady: float) -> None:
        """Latch fault if heartbeat or /lowstate timed out."""
        if self._phase is Phase.FAULTED or self._heartbeat_silent(steady):
            return
        if self._phase not in COMMANDED or self._last_t is None:
            return
        age = now - self._last_t
        max_gap = self._run.faults.max_state_gap
        if age > max_gap:
            self._latch(
                f'/lowstate stale: no sample for {age * 1000:.0f} ms '
                f'(> {max_gap * 1000:.0f} ms)'
            )

    def _heartbeat_silent(self, steady: float) -> bool:
        """Latch and return True if no heartbeat arrived within heartbeat.timeout."""
        timeout = self._run.heartbeat.timeout
        if self._beat_steady is not None and steady - self._beat_steady > timeout:
            silent_ms = (steady - self._beat_steady) * 1000
            self._latch(
                f'no /safety/heartbeat for {silent_ms:.0f} ms '
                f'(> {timeout * 1000:.0f} ms): golem_safety has stopped or cannot keep up',
                HEARTBEAT_TAIL,
            )
            return True
        return False

    def confirm(self, now: float) -> tuple[bool, str]:
        """Handle /control/confirm_engage; return (accepted, message)."""
        if self._phase is not Phase.HOLDING:
            return False, (
                f'refused: the node is {self._phase.value}; the policy starts on '
                'a confirm only while the legs hold the pre-pose '
                f'({Phase.HOLDING.value})'
            )
        if self._ready_reason is not None:
            return False, f'refused: the policy cannot start yet: {self._ready_reason}'
        self._start(now)
        if self._phase is not Phase.RUNNING:
            return False, f'refused: the policy could not start: {self._fault}'
        return True, 'confirmed: the policy starts on the next policy step'

    def band_due(self, now: float, service_ready: bool = True) -> str | None:
        """Return reason to call /elastic_band/toggle once now, else None."""
        if self._release_first:
            return self._band_due_first(now, service_ready)
        if self._phase is not Phase.RUNNING:
            return None
        reason = self._band.poll(now, self._running_since, self._ee_seen, service_ready)
        if self._band.service_missing and not self._band_missing_logged:
            self._band_missing_logged = True
            self._log(
                'warn',
                'the elastic band is due for release, but /elastic_band/toggle '
                'is not there yet: waiting for it',
            )
        if reason is not None:
            self._log('info', f'releasing the elastic band: {reason}')
        return reason

    def _band_due_first(self, now: float, service_ready: bool) -> str | None:
        """Run band_due under band.release_before_policy."""
        if (self._band.awaiting and self._band_asked is not None
                and now - self._band_asked >= self._run.band.max_wait):
            self._log_every(
                'warn',
                'the elastic band has not answered the release '
                f'({now - self._band_asked:.0f} s since the call): the legs '
                'hold the pre-pose and the policy waits for it',
                now,
            )
        may_start = self._phase is Phase.HOLDING and self._ready_reason is None
        if not self._band.poll_first(may_start, service_ready):
            if self._band.service_missing and not self._band_missing_logged:
                self._band_missing_logged = True
                self._log(
                    'warn',
                    'the elastic band is due for release, but /elastic_band/toggle '
                    'is not there yet: waiting for it',
                )
            return None
        self._band_asked = now
        reason = (
            'the legs hold the pre-pose and the policy may start; it starts once the band '
            'has let go (band.release_before_policy)'
        )
        self._log('info', f'releasing the elastic band: {reason}')
        return reason

    def _band_wait(self) -> str:
        """Return why the held legs wait for band release."""
        if self._band_failed is not None:
            return (
                f'the elastic band was not released ({self._band_failed}): the policy does '
                'not start under the band'
            )
        if self._band.awaiting:
            return 'waiting for the elastic band to let go'
        return 'the elastic band has not been asked to let go yet'

    def _on_band_reply_first(self, success: bool, message: str) -> None:
        """Handle reply for release_before_policy."""
        if not success or message == BAND_ON:
            self._band_failed = (
                message if not success else f'/elastic_band/toggle answered "{BAND_ON}"'
            )
            self._log(
                'error',
                f'elastic band release failed: {self._band_failed}. The legs '
                'hold the pre-pose under the band and the policy does not start; '
                'the node does not call /elastic_band/toggle again',
            )
            return
        released = f'elastic band released (/elastic_band/toggle: {message})'
        if self._phase is not Phase.HOLDING:
            self._log('info', released)
            return
        self._log('info', f'{released}: the policy starts on the next step')

    def on_band_reply(self, success: bool, message: str) -> None:
        """Handle the single /elastic_band/toggle reply."""
        if not self._band.result(success and message != BAND_ON):
            return
        if self._release_first:
            self._on_band_reply_first(success, message)
            return
        if not success:
            self._log(
                'error',
                f'elastic band release failed: {message}. The band stays on; '
                'the node does not call /elastic_band/toggle again',
            )
            return
        if message == BAND_ON:
            self._log(
                'warn',
                f'/elastic_band/toggle answered "{BAND_ON}": the elastic band '
                'was already off and is now ON, and the robot hangs from it '
                'again. The node does not call the toggle again',
            )
            return
        released = f'elastic band released (/elastic_band/toggle: {message})'
        if self._phase is Phase.RUNNING:
            self._ignore_sent_cmd(self._last_t)
        if self._phase is not Phase.RUNNING or 'band_release' not in self._reset_on:
            self._log('info', released)
            return
        if self._reset(np.zeros(3)):
            self._log('info', f'{released}: the policy restarts from an empty history')

    def latch(self, reason: str) -> None:
        """Stop commanding the legs for good."""
        if self._phase is not Phase.FAULTED:
            self._latch(reason)

    def on_state(
        self, sample: StateSample, now: float, node_t: float, steady: float
    ) -> LegTargets | None:
        """Process one /lowstate sample; return LegTargets when a grid step is due."""
        try:
            return self._on_state(sample, now, node_t, steady)
        except Exception as exc:  # noqa: BLE001 - never leave legs to an unhandled error
            self.latch(f'unexpected error: {exc!r}')
            return None

    def _on_state(
        self, sample: StateSample, now: float, node_t: float, steady: float
    ) -> LegTargets | None:
        """Run state checks and advance phase machine."""
        tick = int(sample.tick)
        delta = None if self._last_tick is None else tick_delta(self._last_tick, tick)
        if delta == 0:
            return None
        gap = None if self._last_t is None else now - self._last_t
        previous = self._last_tick
        self._last_tick, self._last_t = tick, now
        went_back = delta is not None and delta < 0
        if went_back and self._phase is Phase.WAITING:
            self._lag = TickLag()
        lag_ms = self._lag.update(tick, now)
        if self._phase is Phase.FAULTED or self._heartbeat_silent(steady):
            return None
        if self._phase is Phase.WAITING:
            return self._wait(sample, tick, now, node_t, gap)

        max_gap = self._run.faults.max_state_gap
        if went_back:
            return self._stop(f'/lowstate tick went back from {previous} to {tick}')
        if gap is not None and gap > max_gap:
            return self._stop(
                f'/lowstate stale: {gap * 1000:.0f} ms between samples '
                f'(> {max_gap * 1000:.0f} ms)'
            )
        problem = self._state_problem(sample)
        if problem is not None:
            return self._stop(problem)
        gz = gravity_z(sample.quat_wxyz)
        if gz > FALLEN_GRAVITY_Z:
            return self._stop(
                f'fell: gravity z {gz:.2f} in the IMU frame (> {FALLEN_GRAVITY_Z})'
            )
        max_latency = self._run.faults.max_latency
        if (self._phase is Phase.RUNNING and max_latency is not None
                and lag_ms > max_latency * 1000.0):
            return self._stop(
                f'/lowstate late: tick lag {lag_ms:.1f} ms '
                f'(> {max_latency * 1000:.0f} ms)'
            )
        if self._phase is not Phase.RUNNING:
            self._track_ready(tick, now, node_t, gap)
        if not self._grid.due(tick):
            return None
        self._note_step(tick, lag_ms)
        out: LegTargets | None
        if self._phase is Phase.RAMPING:
            out = self._ramp(sample, now)
        elif self._phase is Phase.HOLDING:
            out = self._hold_step(sample, now, node_t)
        else:
            out = self._run_step(sample, now, node_t)
        if out is not None:
            self._log_timing(now)
        return out

    def _state_problem(self, sample: StateSample) -> str | None:
        """Return why sample is unusable (shape, non-finite, non-unit quat), or None."""
        for field, size in (('q', self._body), ('dq', self._body), ('quat_wxyz', 4), ('gyro', 3)):
            values = np.asarray(getattr(sample, field), dtype=np.float64)
            if values.shape != (size,):
                return f'/lowstate {field} has shape {values.shape}, not ({size},)'
            bad = np.flatnonzero(~np.isfinite(values))
            if bad.size:
                where: list = bad.tolist()
                if field in ('q', 'dq'):
                    where = [self._profile.body_joints[i] for i in bad]
                label = 'quat' if field == 'quat_wxyz' else field
                return f'/lowstate {label} is not finite (at {where})'
        norm = float(np.linalg.norm(np.asarray(sample.quat_wxyz, dtype=np.float64)))
        if abs(norm - 1.0) > QUAT_NORM_TOLERANCE:
            return f'the /lowstate IMU quaternion is not a unit quaternion (norm {norm:.3f})'
        return None

    def _wait(
        self, sample: StateSample, tick: int, now: float, node_t: float, gap: float | None
    ) -> LegTargets | None:
        """Transition WAITING -> RAMPING on first usable upright sample after first beat."""
        reason = self._state_problem(sample)
        if reason is None:
            gz = gravity_z(sample.quat_wxyz)
            if gz >= UPRIGHT_GRAVITY_Z:
                reason = (
                    f'the robot is not upright (gravity z {gz:.2f} in the IMU frame, '
                    f'needs < {UPRIGHT_GRAVITY_Z})'
                )
        if reason is None and self._beat_steady is None:
            reason = 'no /safety/heartbeat yet (golem_safety beats once it can relay)'
        if reason is not None:
            self._wait_reason = reason
            self._log_every('info', f'waiting to pre-pose the legs: {reason}', now)
            return None
        self._phase = Phase.RAMPING
        self._grid.due(tick)
        self._note_step(tick, 0.0)
        self._ramp_start = np.asarray(sample.q, dtype=np.float64)[self._leg_slots].copy()
        self._log(
            'info',
            'pre-posing the legs: a cosine ramp from where they are to the '
            f'pre-pose over {self._ramp_steps / self._run_rate():.1f} s',
        )
        self._track_ready(tick, now, node_t, gap)
        return self._ramp(sample, now)

    def _run_rate(self) -> float:
        """Return policy rate in Hz."""
        return float(self._runner.spec.rate_hz)

    def _targets(self, q: np.ndarray) -> LegTargets:
        """Wrap leg angles q with policy gains."""
        return LegTargets(
            q=np.asarray(q, dtype=np.float32), kp=self._kp.copy(), kd=self._kd.copy()
        )

    def _ramp(self, sample: StateSample, now: float) -> LegTargets:
        """Step cosine pre-pose ramp and check settle tolerance."""
        step = self._ramp_step
        self._ramp_step += 1
        n = self._ramp_steps
        if step < n:
            alpha = 0.5 * (1.0 - math.cos(math.pi * step / n))
            return self._targets((1.0 - alpha) * self._ramp_start + alpha * self._prepose)
        legs = np.asarray(sample.q, dtype=np.float64)[self._leg_slots]
        err = float(np.max(np.abs(legs - self._prepose)))
        startup = self._run.startup
        self._settle_count = self._settle_count + 1 if err < startup.settle_tolerance else 0
        after = step - n + 1
        if self._settle_count >= startup.settle_ticks:
            self._enter_hold(f'settled, max error {err:.3f} rad', 'info', now)
        elif after >= startup.settle_max_ticks:
            self._enter_hold(
                f'NOT SETTLED: max error {err:.3f} rad after {after} steps', 'warn', now
            )
        return self._targets(self._prepose)

    def _enter_hold(self, note: str, level: str, now: float) -> None:
        """Transition RAMPING -> HOLDING."""
        self._phase = Phase.HOLDING
        self._holding_since = now
        self._reminded = now
        self._posed_note = note
        until = (
            f'until the operator confirms ({CONFIRM_CALL})'
            if self._run.startup.wait_for_confirm else 'until the policy may start'
        )
        self._log(level, f'legs pre-posed ({note}) — holding {until}')

    def _hold_step(
        self, sample: StateSample, now: float, node_t: float
    ) -> LegTargets | None:
        """Hold pre-pose or auto-start policy once ready when confirm is disabled."""
        ready = self._ready_reason is None
        if self._release_first and not self._band.released:
            ready = False
        if ready and not self._run.startup.wait_for_confirm:
            self._start(now)
            if self._phase is not Phase.RUNNING:
                return None
            return self._run_step(sample, now, node_t)
        if ready and self._run.startup.wait_for_confirm and (
            self._reminded is None or now - self._reminded >= CONFIRM_REMINDER_SECONDS
        ):
            self._reminded = now
            self._log(
                'info',
                f'legs pre-posed ({self._posed_note}) — holding; the policy may '
                f'start: {CONFIRM_CALL}',
            )
        return self._targets(self._prepose)

    def _track_ready(self, tick: int, now: float, node_t: float, gap: float | None) -> None:
        """Update readiness reason based on /lowstate cadence, arm liveness and arm pose."""
        max_gap = self._run.faults.max_state_gap
        reason = None
        if gap is not None and gap > max_gap:
            reason = (
                f'/lowstate is not steady ({gap * 1000:.0f} ms between samples, '
                f'max {max_gap * 1000:.0f} ms)'
            )
            self._window = None
            self._rate_verdict = STEADY_FILLING
        elif self._window is None:
            self._window = (tick, node_t)
        elif (tick_delta(self._window[0], tick) >= self._steady_ticks
              or node_t - self._window[1] >= self._run.startup.steady_seconds):
            self._judge_window(self._window, tick, node_t)
        if reason is None:
            reason = self._upper_reason(now)
        if reason is None:
            reason = self._arm_pose_reason(now)
        if reason is None:
            reason = self._rate_verdict
            if reason == STEADY_FILLING:
                self._ready_reason = reason
                return
        if reason is not None:
            self._log_every('info', f'the policy waits: {reason}', now)
        elif self._ready_reason is not None:
            self._log(
                'info',
                f"the policy may start (/lowstate's tick ran at {self._rate:.3f} "
                "s per s of the node's clock)",
            )
        self._ready_reason = reason

    def _judge_window(self, window: tuple[int, float], tick: int, node_t: float) -> None:
        """Judge tick rate over the completed steady window and open the next window."""
        window_tick, window_t = window
        ticks = tick_delta(window_tick, tick)
        elapsed = node_t - window_t
        low, high = self._run.startup.tick_rate
        self._window = (tick, node_t)
        if elapsed <= 0.0:
            self._rate_verdict = (
                f"the node's clock is not advancing (it stood still over {ticks * TICK_MS:.0f} "
                'ms of /lowstate tick: with use_sim_time, nothing publishes /clock?)'
            )
            return
        self._rate = ticks * TICK_SECONDS / elapsed
        if low <= self._rate <= high:
            self._rate_verdict = None
        else:
            self._rate_verdict = (
                f"/lowstate's tick is off the node's clock ({self._rate:.3f} s of tick per s, "
                f"needs {low:.3f}-{high:.3f}: the tick must count ms of the node's clock)"
            )

    def _upper_reason(self, now: float) -> str | None:
        """Return why the arm controller is not yet live, or None."""
        fresh = self._run.startup.upper_fresh_seconds
        if self._upper_t is None:
            return f'{UPPER_KIND} (none yet)'
        age = now - self._upper_t
        if age > fresh:
            return f'{UPPER_KIND} (the last {age:.2f} s ago, max {fresh:.2f} s)'
        return None

    def _arm_pose_reason(self, now: float) -> str | None:
        """Return why the policy waits for /left_grasp_frame_pose under the band, or None."""
        band = self._run.band
        if not band.release or self._ee_seen or self._ee_wait_over:
            return None
        held = None if self._holding_since is None else now - self._holding_since
        if held is not None and held >= band.max_wait:
            self._ee_wait_over = True
            self._log(
                'warn',
                f'{ARM_POSE_MISSING} {held:.0f} s after the legs were pre-posed: '
                'the policy no longer waits for it (band.max_wait)',
            )
            return None
        return ARM_POSE_MISSING

    def _log_every(self, level: str, message: str, now: float) -> None:
        """Throttle repeated messages by kind prefix to WAIT_LOG_SECONDS."""
        kind = message.split(' (')[0]
        last = self._logged.get(kind)
        if last is None or now - last >= WAIT_LOG_SECONDS:
            self._logged[kind] = now
            self._log(level, message)

    def _start(self, now: float) -> None:
        """Engage the policy at zero velocity and default height."""
        self._phase = Phase.RUNNING
        self._running_since = now
        self._ignore_sent_cmd(now)
        self._height = self._default_height
        if 'engage' in self._reset_on and not self._reset(np.zeros(3)):
            return
        self._log(
            'info',
            f'policy started at zero velocity and the default height {self._height:.2f}',
        )

    def _ignore_sent_cmd(self, now: float | None) -> None:
        """Zero both velocity sources and ignore pre-existing publishers until zero/silent."""
        self._cmd, self._cmd_t, self._cmd_ignored = np.zeros(3), None, now
        self._nav_cmd, self._nav_cmd_t, self._nav_ignored = np.zeros(3), None, now

    def _reset(self, seed_cmd) -> bool:
        """Reset policy runner; latch fault on exception."""
        try:
            self._runner.reset(seed_cmd)
        except Exception as exc:  # noqa: BLE001 - a policy that cannot reset cannot run
            self._latch(f'policy reset failed: {exc!r}')
            return False
        return True

    def _command(self, now: float) -> np.ndarray:
        """Return active velocity command: fresh /cmd_vel > fresh /nav_cmd_vel > zero."""
        timeout = self._run.commands.timeout
        if self._cmd_t is not None and now - self._cmd_t <= timeout:
            return self._cmd.copy()
        if self._nav_cmd_t is not None and now - self._nav_cmd_t <= timeout:
            return self._nav_cmd.copy()
        return np.zeros(3)

    def _run_step(
        self, sample: StateSample, now: float, node_t: float
    ) -> LegTargets | None:
        """Execute one policy step; latch fault on any error or non-finite target."""
        inp = PolicyInput(
            t=node_t,
            q=sample.q,
            dq=sample.dq,
            quat_wxyz=sample.quat_wxyz,
            gyro=sample.gyro,
            cmd=self._command(now),
            height=self._height,
        )
        try:
            out = self._runner.step(inp)
        except PolicyError as exc:
            return self._stop(f'policy step failed: {exc}')
        except Exception as exc:  # noqa: BLE001 - any policy failure stops the legs
            return self._stop(f'policy step failed: {exc!r}')
        q = np.asarray(out.q, dtype=np.float64)
        if q.shape != (self._legs,) or not np.all(np.isfinite(q)):
            return self._stop(
                f'policy output is not {self._legs} finite targets: {q.tolist()}'
            )
        return out

    def _note_step(self, tick: int, lag_ms: float) -> None:
        """Record step spacing and tick lag for periodic timing telemetry."""
        if self._last_step_tick is not None:
            self._step_gaps.append(tick_delta(self._last_step_tick, tick))
        self._last_step_tick = tick
        self._lags.append(lag_ms)

    def _log_timing(self, now: float) -> None:
        """Log step spacing and tick lag summary once every STATS_SECONDS."""
        if self._stats_start is None:
            self._stats_start = now
            return
        if now - self._stats_start < STATS_SECONDS or not self._step_gaps:
            return
        gaps = np.array(self._step_gaps, dtype=np.float64) * TICK_MS
        lags = np.array(self._lags, dtype=np.float64)
        max_latency = self._run.faults.max_latency
        limit = 'unchecked' if max_latency is None else f'limit {max_latency * 1000:.0f} ms'
        self._log(
            'info',
            f'timing over the last {now - self._stats_start:.0f} s: '
            f'{lags.size} steps, {gaps.min():.0f}-{gaps.max():.0f} ms of '
            f'/lowstate tick apart (mean {gaps.mean():.1f} ms); tick lag median '
            f'{np.median(lags):.1f} ms, max {lags.max():.1f} ms ({limit})',
        )
        self._step_gaps, self._lags, self._stats_start = [], [], now

    def _latch(self, reason: str, tail: str = LATCH_TAIL) -> None:
        """Latch FAULTED for good and log once."""
        self._phase = Phase.FAULTED
        self._fault = reason
        self._log('error', f'fault: {reason}. {tail}')

    def _stop(self, reason: str) -> LegTargets | None:
        """Latch reason and return None."""
        self._latch(reason)
        return None
