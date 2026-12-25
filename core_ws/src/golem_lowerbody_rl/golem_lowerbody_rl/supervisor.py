"""
Decide when the leg node commands the legs, and with what, for every robot, with no ROS.

The node hands LegSupervisor every /lowstate sample (a StateSample with its tick), every
/safety/heartbeat beat, /cmd_vel, the height command, the arm controller's commands, the
first /left_grasp_frame_pose, the operator's confirm and the band toggle's reply. on_state returns
the leg targets to publish for a sample, or None to stay silent. What differs between
robots, and between a sim and a real robot, comes only from the run config, the robot
profile and the policy's spec.

Phases (Phase):

- WAITING: silent until golem_safety's first true heartbeat and a finite, upright
  /lowstate (gravity z in the IMU frame below UPRIGHT_GRAVITY_Z, a unit quaternion).
- RAMPING: the legs blend from their measured pose to the pre-pose along a cosine over
  startup.ramp_seconds, then hold it until they settle (every leg within
  startup.settle_tolerance for startup.settle_ticks steps) or startup.settle_max_ticks
  steps have passed (logged NOT SETTLED; held all the same).
- HOLDING: the pre-pose every step until the policy may start. It may start once ready:
  /lowstate's tick advancing at the node clock's rate (within startup.tick_rate) over the
  last full window (startup.steady_seconds of tick or of the node's clock, whichever comes
  first; each window starts where the last ended, and its verdict stands while the next
  fills), no gap over faults.max_state_gap,
  the arm controller commanding within startup.upper_fresh_seconds and, with band.release,
  a first /left_grasp_frame_pose or band.max_wait since HOLDING began. With
  startup.wait_for_confirm it then also waits for the operator's confirm, accepted only
  while holding and ready; without, it starts.
  With band.release_before_policy (no confirm) the band toggle is due once, once the
  policy may start; the legs hold the pre-pose until its success reply, and the policy
  starts on the next hold step that is ready. A failed reply, an "enabled" one or none
  at all keeps them holding for good (the policy never runs under the band).
- RUNNING: the policy drives the legs from zero velocity and its default height, reset
  as its spec's reset_on says. A /cmd_vel still being sent when the policy starts, or when
  the band lets go of the robot, is ignored until it has been zero (under REST_CMD) or
  silent for commands.timeout once, as marl_deploy_node does.
  With band.release, and not band.release_before_policy, the
  band toggle is due once, once /left_grasp_frame_pose has come or band.max_wait after the
  policy started.
- FAULTED: silent for good. Once the legs are commanded (RAMPING, HOLDING, RUNNING): a
  /lowstate gap over faults.max_state_gap, a tick that goes back, a non-finite value, a
  quaternion norm outside 1 +- QUAT_NORM_TOLERANCE, a fall (gravity z above
  FALLEN_GRAVITY_Z), a policy step that fails or gives anything but finite targets, and
  while running a tick lag over faults.max_latency when it is set. In every phase: a
  false heartbeat, or none for heartbeat.timeout after the first (checked by check() and
  on every sample).

Clocks: every now argument is robot time (s), for the state gaps, the commands, the
upper and ee-pose waits, the band's waits and the log throttles: the sim's clock under
use_sim_time, the steady clock on the robots. Every steady argument is the steady clock
(s), for the heartbeat watchdog alone: golem_safety's liveness must be judged even while a
sim's clock stands still. On the robots the node passes the same steady reading as both.
node_t is the node's clock (sim time in the sims, wall time on the robots), against which
the tick's rate is checked and which the policy gets as its time. Steps follow /lowstate's
tick on a grid one policy period apart (TickGrid).

Not thread-safe: the caller holds one lock around every call, so a band reply's policy
reset never runs inside a policy step.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Callable, Protocol

import numpy as np

from golem_lowerbody_rl.band import BandRelease
from golem_lowerbody_rl.imu import gravity_z
from golem_lowerbody_rl.policy import LegTargets, PolicyError, PolicyInput
from golem_lowerbody_rl.profile import RobotProfile
from golem_lowerbody_rl.run_config import RunConfig
from golem_lowerbody_rl.timing import TICK_MS, TICK_SECONDS, tick_delta, TickGrid, TickLag

__all__ = ['LegPolicy', 'LegSupervisor', 'Phase', 'StateSample']

# gravity's z in the IMU frame is -1 upright. Starting needs it below -0.9 (tilted less
# than about 25 deg); above -0.5 (more than 60 deg) is a fall
UPRIGHT_GRAVITY_Z = -0.9
FALLEN_GRAVITY_Z = -0.5
# how far the IMU quaternion's norm may be from 1
QUAT_NORM_TOLERANCE = 0.05
# a repeated message (a reason to wait, a command that is not finite) is logged at most
# this often per kind, and again this often while it lasts (s)
WAIT_LOG_SECONDS = 5.0
# how often a ready, holding node reminds the operator to confirm (s)
CONFIRM_REMINDER_SECONDS = 5.0
# a /cmd_vel whose norm (m/s, m/s, rad/s) is under this counts as zero where an ignored one
# is waited for, as marl_deploy_node's cmd_vel_deadband: a released joystick may keep a small
# offset
REST_CMD = 0.05
# how often the step spacing and tick lag are logged (s)
STATS_SECONDS = 10.0
# /elastic_band/toggle's message when the call left the band on (golem_robocasa's
# MeasurementBridge answers "enabled" or "disabled")
BAND_ON = 'enabled'
CONFIRM_CALL = 'ros2 service call /lowerbody/confirm_engage std_srvs/srv/Trigger'
ARM_POSE_MISSING = 'the arm controller is not up yet (no /left_grasp_frame_pose)'
UPPER_KIND = 'no recent command from the arm controller'
# the steady window is filling: a reason that is not logged
STEADY_FILLING = '/lowstate has not been steady for long enough yet'
LATCH_TAIL = ('Stopped commanding the legs for good; golem_safety keeps relaying their last '
              'command, which does not balance the robot (it estops instead when /lowstate '
              "has a non-finite joint value, a joint past limits.estop or another robot's "
              'mode_machine). Keep the robot supported and restart the bringup: this node, '
              'restarted alone, moves the legs at once')
HEARTBEAT_TAIL = 'Stopped commanding the legs for good. Restart the bringup to clear'


class Phase(Enum):
    """Name the leg node's phases (the module docstring)."""

    WAITING = 'waiting'
    RAMPING = 'ramping'
    HOLDING = 'holding'
    RUNNING = 'running'
    FAULTED = 'faulted'


# the phases in which the legs are commanded
COMMANDED = (Phase.RAMPING, Phase.HOLDING, Phase.RUNNING)


@dataclass(frozen=True)
class StateSample:
    """Hold one /lowstate sample, the IMU already trimmed."""

    tick: int  # the robot's ms counter (uint32, wraps)
    q: np.ndarray  # rad, every body slot, in slot order
    dq: np.ndarray  # rad/s, every body slot
    quat_wxyz: np.ndarray  # the IMU orientation, w first
    gyro: np.ndarray  # rad/s, the IMU's angular velocity in its frame


class LegPolicy(Protocol):
    """Name what LegSupervisor uses of a PolicyRunner."""

    spec: Any  # rate_hz, reset_on and command.height.default
    kp: np.ndarray
    kd: np.ndarray

    def step(self, inp: PolicyInput) -> LegTargets:
        """Return one step's leg targets; raise on any failure."""

    def reset(self, seed_cmd=None) -> None:
        """Reset the policy; seed None re-seeds from the last command."""


class LegSupervisor:
    """
    Run the leg node's phases, checks and commands (the module docstring).

    log(level, message) reports phase changes, why it waits, the timing and faults;
    level is 'info', 'warn' or 'error'.
    """

    def __init__(self, run: RunConfig, profile: RobotProfile, prepose: np.ndarray,
                 runner: LegPolicy, log: Callable[[str, str], None]):
        """
        Supervise runner's policy on profile's legs under run.

        prepose (rad, profile.legs order) is the pose the legs ramp to and hold before
        the policy runs. Raises ValueError for a pre-pose or gains that are not one finite
        value per leg.
        """
        legs = len(profile.legs)
        self._prepose = np.asarray(prepose, dtype=np.float64)
        # SAFETY: the legs are driven to the pre-pose at the policy's gains before the
        # policy runs: a missing or non-finite angle or gain would command a leg to nowhere
        if self._prepose.shape != (legs,) or not np.all(np.isfinite(self._prepose)):
            raise ValueError(f'the pre-pose must be {legs} finite angles, not '
                             f'{self._prepose.tolist()}')
        self._kp = np.array(runner.kp, dtype=np.float64)
        self._kd = np.array(runner.kd, dtype=np.float64)
        for name, gains in (('kp', self._kp), ('kd', self._kd)):
            if gains.shape != (legs,) or not np.all(np.isfinite(gains)):
                raise ValueError(f'the policy {name} must be {legs} finite gains, not '
                                 f'{gains.tolist()}')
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
        # band.release_before_policy: the band comes off before the policy starts
        self._release_first = run.band.release_before_policy
        self._band_asked: float | None = None  # when the release-first call was sent
        self._band_failed: str | None = None  # why the release-first call left the band on

        self._phase = Phase.WAITING
        self._fault: str | None = None
        self._beat_steady: float | None = None  # when the last true beat came
        self._last_tick: int | None = None  # the newest tick taken
        self._last_t: float | None = None  # when it was taken
        self._lag = TickLag()
        self._wait_reason = 'no /lowstate sample yet'
        self._logged: dict[str, float] = {}  # when each kind of repeated message was last logged
        # pre-pose
        self._ramp_start = np.zeros(legs)
        self._ramp_step = 0
        self._settle_count = 0
        self._holding_since: float | None = None
        self._posed_note = ''
        self._reminded: float | None = None
        # readiness: the steady window's first tick and node time, why the policy may not
        # start (None: it may), the last full window's verdict on the tick (None: on the
        # node's clock; STEADY_FILLING: no full window yet) and its rate
        self._window: tuple[int, float] | None = None
        self._ready_reason: str | None = STEADY_FILLING
        self._rate_verdict: str | None = STEADY_FILLING
        self._rate = 0.0
        self._upper_t: float | None = None
        self._ee_seen = False
        self._ee_wait_over = False
        # running
        self._running_since: float | None = None
        self._cmd = np.zeros(3)
        self._cmd_t: float | None = None
        # while /cmd_vel is ignored: the robot time of its last message, or of the start
        self._cmd_ignored: float | None = None
        self._height = self._default_height
        self._band_missing_logged = False
        # timing log: step spacing (ticks) and tick lag (ms) per step
        self._last_step_tick: int | None = None
        self._step_gaps: list[int] = []
        self._lags: list[float] = []
        self._stats_start: float | None = None

    @property
    def phase(self) -> Phase:
        """Return the current phase."""
        return self._phase

    @property
    def fault(self) -> str | None:
        """Return why the node faulted, or None."""
        return self._fault

    @property
    def wait_reason(self) -> str | None:
        """Return why the legs or the policy wait, or None while running or faulted."""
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

    # -- inputs ------------------------------------------------------------------------

    def on_heartbeat(self, value: bool, steady: float) -> None:
        """
        Take golem_safety's /safety/heartbeat, received at steady (s of the steady clock).

        True while it relays, false once latched.
        """
        if self._phase is Phase.FAULTED:
            return
        # SAFETY: a false beat means golem_safety's estop has latched; whatever the phase,
        # the legs are not commanded again until the bringup restarts
        if not value:
            self._latch("golem_safety's /safety/heartbeat is false: its estop has latched",
                        HEARTBEAT_TAIL)
            return
        self._beat_steady = steady

    def on_cmd(self, vx: float, vy: float, yaw: float, now: float) -> None:
        """
        Take a /cmd_vel (m/s, m/s, rad/s) received at now (s of robot time).

        A non-finite one is zero. One still being sent when the robot started to walk is
        zero until it has been zero, or silent for commands.timeout, once.
        """
        cmd = np.array([vx, vy, yaw], dtype=np.float64)
        # SAFETY: the policy never observes a non-finite command: one means stop
        if not np.all(np.isfinite(cmd)):
            self._log_every('warn', f'/cmd_vel is not finite ({cmd.tolist()}): zero velocity',
                            now)
            cmd = np.zeros(3)
        if self._cmd_ignored is not None:
            if (now - self._cmd_ignored > self._run.commands.timeout
                    or np.linalg.norm(cmd) < REST_CMD):
                self._cmd_ignored = None
            else:
                self._cmd_ignored = now
                self._log_every('warn', 'IGNORING /cmd_vel: it was being sent already when the '
                                        'policy engaged. The robot stands until it sends zero, '
                                        f'or nothing for {self._run.commands.timeout:.1f} s, '
                                        'once', now)
                cmd = np.zeros(3)
        self._cmd, self._cmd_t = cmd, now

    def on_height(self, h: float, now: float) -> None:
        """Take a height command (the policy's own units); a non-finite one is ignored."""
        if not math.isfinite(h):
            self._log_every('warn', f'ignoring a height command that is not finite ({h})',
                            now)
            return
        self._height = float(h)

    def on_upper_cmd(self, now: float) -> None:
        """Take a command of the arm controller's, received at now (readiness only)."""
        self._upper_t = now

    def on_arm_pose(self, now: float) -> None:
        """Take a /left_grasp_frame_pose: the arm controller has finished its start-up moves."""
        self._ee_seen = True

    def check(self, now: float, steady: float) -> None:
        """
        Latch when the heartbeat, or /lowstate while the legs are commanded, went quiet.

        now is robot time, steady the steady clock (the module docstring), both s.
        """
        if self._phase is Phase.FAULTED or self._heartbeat_silent(steady):
            return
        if self._phase not in COMMANDED or self._last_t is None:
            return
        age = now - self._last_t
        max_gap = self._run.faults.max_state_gap
        if age > max_gap:
            self._latch(f'/lowstate stale: no sample for {age * 1000:.0f} ms '
                        f'(> {max_gap * 1000:.0f} ms)')

    def _heartbeat_silent(self, steady: float) -> bool:
        """
        Latch and return True when no beat came for heartbeat.timeout after the first.

        SAFETY: steady is the steady clock (s): golem_safety's liveness, judged even while a
        sim's clock stands still.
        """
        timeout = self._run.heartbeat.timeout
        # SAFETY: the watchdog arms on the first true beat, and then holds in every phase
        if self._beat_steady is not None and steady - self._beat_steady > timeout:
            silent_ms = (steady - self._beat_steady) * 1000
            self._latch(f'no /safety/heartbeat for {silent_ms:.0f} ms '
                        f'(> {timeout * 1000:.0f} ms): golem_safety has stopped or cannot '
                        'keep up', HEARTBEAT_TAIL)
            return True
        return False

    def confirm(self, now: float) -> tuple[bool, str]:
        """Take the operator's go-ahead; return (accepted, message)."""
        if self._phase is not Phase.HOLDING:
            return False, (f'refused: the node is {self._phase.value}; the policy starts on '
                           'a confirm only while the legs hold the pre-pose '
                           f'({Phase.HOLDING.value})')
        # SAFETY: the policy takes the legs only once the timing and the arm controller
        # are ready, whoever asks
        if self._ready_reason is not None:
            return False, f'refused: the policy cannot start yet: {self._ready_reason}'
        self._start(now)
        if self._phase is not Phase.RUNNING:
            return False, f'refused: the policy could not start: {self._fault}'
        return True, 'confirmed: the policy starts on the next policy step'

    def band_due(self, now: float, service_ready: bool = True) -> str | None:
        """
        Return the reason to call /elastic_band/toggle now, once; otherwise None.

        service_ready says whether the toggle service is there; while it is not, nothing
        is due and a warning is logged once. The caller sends the call at once and hands
        its reply to on_band_reply.
        """
        if self._release_first:
            return self._band_due_first(now, service_ready)
        # SAFETY: only a running policy releases the band; a faulted node's legs no longer
        # balance
        if self._phase is not Phase.RUNNING:
            return None
        reason = self._band.poll(now, self._running_since, self._ee_seen, service_ready)
        if self._band.service_missing and not self._band_missing_logged:
            self._band_missing_logged = True
            self._log('warn', 'the elastic band is due for release, but /elastic_band/toggle '
                              'is not there yet: waiting for it')
        if reason is not None:
            self._log('info', f'releasing the elastic band: {reason}')
        return reason

    def _band_due_first(self, now: float, service_ready: bool) -> str | None:
        """Run band_due with band.release_before_policy: once the held legs could start."""
        if (self._band.awaiting and self._band_asked is not None
                and now - self._band_asked >= self._run.band.max_wait):
            self._log_every('warn', 'the elastic band has not answered the release '
                                    f'({now - self._band_asked:.0f} s since the call): the legs '
                                    'hold the pre-pose and the policy waits for it', now)
        # SAFETY: the band is asked to let go only by a node whose legs hold the pre-pose and
        # whose policy could start; a faulted node never asks
        may_start = self._phase is Phase.HOLDING and self._ready_reason is None
        if not self._band.poll_first(may_start, service_ready):
            if self._band.service_missing and not self._band_missing_logged:
                self._band_missing_logged = True
                self._log('warn', 'the elastic band is due for release, but '
                                  '/elastic_band/toggle is not there yet: waiting for it')
            return None
        self._band_asked = now
        reason = ('the legs hold the pre-pose and the policy may start; it starts once the band '
                  'has let go (band.release_before_policy)')
        self._log('info', f'releasing the elastic band: {reason}')
        return reason

    def _band_wait(self) -> str:
        """Return why the held legs wait for the band with band.release_before_policy."""
        if self._band_failed is not None:
            return (f'the elastic band was not released ({self._band_failed}): the policy does '
                    'not start under the band')
        if self._band.awaiting:
            return 'waiting for the elastic band to let go'
        return 'the elastic band has not been asked to let go yet'

    def _on_band_reply_first(self, success: bool, message: str) -> None:
        """Take the release-first call's reply: the policy may start only on a release."""
        if not success or message == BAND_ON:
            self._band_failed = (message if not success
                                 else f'/elastic_band/toggle answered "{BAND_ON}"')
            # SAFETY: the policy never runs under the band: with no release the legs hold the
            # pre-pose for good, the fall and heartbeat watchdogs still live
            self._log('error', f'elastic band release failed: {self._band_failed}. The legs '
                               'hold the pre-pose under the band and the policy does not start; '
                               'the node does not call /elastic_band/toggle again')
            return
        released = f'elastic band released (/elastic_band/toggle: {message})'
        if self._phase is not Phase.HOLDING:
            self._log('info', released)
            return
        self._log('info', f'{released}: the policy starts on the next step')

    def on_band_reply(self, success: bool, message: str) -> None:
        """
        Take how the one /elastic_band/toggle call ended; final, whatever it says.

        success false: message says why it failed. A success with "enabled" put the band
        back on. A release resets the policy at once when its spec's reset_on says so.
        """
        if not self._band.result(success and message != BAND_ON):
            return
        if self._release_first:
            self._on_band_reply_first(success, message)
            return
        if not success:
            self._log('error', f'elastic band release failed: {message}. The band stays on; '
                               'the node does not call /elastic_band/toggle again')
            return
        if message == BAND_ON:
            # the band was already off (SPACE in the viewer), and the toggle hung the robot
            # from it again. Another call would take it off again, under a robot someone
            # may have hung up on purpose, so none is sent
            self._log('warn', f'/elastic_band/toggle answered "{BAND_ON}": the elastic band '
                              'was already off and is now ON, and the robot hangs from it '
                              'again. The node does not call the toggle again')
            return
        released = f'elastic band released (/elastic_band/toggle: {message})'
        # the robot stands on its own from here on: walking starts afresh
        if self._phase is Phase.RUNNING:
            self._ignore_sent_cmd(self._last_t)
        if self._phase is not Phase.RUNNING or 'band_release' not in self._reset_on:
            self._log('info', released)
            return
        # the policy's history filled with band-held states: it restarts on the free robot,
        # from zero velocity as at the start
        if self._reset(np.zeros(3)):
            self._log('info', f'{released}: the policy restarts from an empty history')

    def latch(self, reason: str) -> None:
        """Stop commanding the legs for good."""
        if self._phase is not Phase.FAULTED:
            self._latch(reason)

    def on_state(self, sample: StateSample, now: float, node_t: float,
                 steady: float) -> LegTargets | None:
        """
        Take a /lowstate sample received at now (robot time; node clock node_t, steady s).

        Return the leg targets to publish when a step is due on its tick, else None. A
        sample whose tick did not advance is ignored.
        """
        try:
            return self._on_state(sample, now, node_t, steady)
        except Exception as e:  # noqa: BLE001 - never leave the legs to a broken check
            self.latch(f'unexpected error: {e!r}')
            return None

    # -- the state machine -------------------------------------------------------------

    def _on_state(self, sample: StateSample, now: float, node_t: float,
                  steady: float) -> LegTargets | None:
        """Run on_state."""
        tick = int(sample.tick)
        delta = None if self._last_tick is None else tick_delta(self._last_tick, tick)
        if delta == 0:
            return None
        gap = None if self._last_t is None else now - self._last_t
        previous = self._last_tick
        self._last_tick, self._last_t = tick, now
        went_back = delta is not None and delta < 0
        if went_back and self._phase is Phase.WAITING:
            # a sim restarted before the legs were commanded: measure from the new tick
            self._lag = TickLag()
        lag_ms = self._lag.update(tick, now)
        # SAFETY: a sample never moves the legs after the heartbeat went quiet, whether or
        # not check() has run since
        if self._phase is Phase.FAULTED or self._heartbeat_silent(steady):
            return None
        if self._phase is Phase.WAITING:
            return self._wait(sample, tick, now, node_t, gap)

        # SAFETY: the legs are commanded: every problem with /lowstate stops them for good
        max_gap = self._run.faults.max_state_gap
        if went_back:
            return self._stop(f'/lowstate tick went back from {previous} to {tick}')
        if gap is not None and gap > max_gap:
            return self._stop(f'/lowstate stale: {gap * 1000:.0f} ms between samples '
                              f'(> {max_gap * 1000:.0f} ms)')
        problem = self._state_problem(sample)
        if problem is not None:
            return self._stop(problem)
        gz = gravity_z(sample.quat_wxyz)
        if gz > FALLEN_GRAVITY_Z:
            return self._stop(f'fell: gravity z {gz:.2f} in the IMU frame '
                              f'(> {FALLEN_GRAVITY_Z})')
        max_latency = self._run.faults.max_latency
        # the pre-pose and the hold are PD targets, which a late sample does not upset
        if (self._phase is Phase.RUNNING and max_latency is not None
                and lag_ms > max_latency * 1000.0):
            return self._stop(f'/lowstate late: tick lag {lag_ms:.1f} ms '
                              f'(> {max_latency * 1000:.0f} ms)')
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
        """Return why a sample cannot be used (a value not finite, a bad quaternion), or None."""
        for name, size in (('q', self._body), ('dq', self._body), ('quat_wxyz', 4),
                           ('gyro', 3)):
            values = np.asarray(getattr(sample, name), dtype=np.float64)
            if values.shape != (size,):
                return f'/lowstate {name} has shape {values.shape}, not ({size},)'
            bad = np.flatnonzero(~np.isfinite(values))
            if bad.size:
                where: list = bad.tolist()
                if name in ('q', 'dq'):
                    where = [self._profile.body_joints[i] for i in bad]
                label = 'quat' if name == 'quat_wxyz' else name
                return f'/lowstate {label} is not finite (at {where})'
        norm = float(np.linalg.norm(np.asarray(sample.quat_wxyz, dtype=np.float64)))
        if abs(norm - 1.0) > QUAT_NORM_TOLERANCE:
            return f'the /lowstate IMU quaternion is not a unit quaternion (norm {norm:.3f})'
        return None

    def _wait(self, sample: StateSample, tick: int, now: float, node_t: float,
              gap: float | None) -> LegTargets | None:
        """Start the pre-pose on the first usable, upright sample after the first true beat."""
        reason = self._state_problem(sample)
        if reason is None:
            gz = gravity_z(sample.quat_wxyz)
            if gz >= UPRIGHT_GRAVITY_Z:
                reason = (f'the robot is not upright (gravity z {gz:.2f} in the IMU frame, '
                          f'needs < {UPRIGHT_GRAVITY_Z})')
        if reason is None and self._beat_steady is None:
            reason = 'no /safety/heartbeat yet (golem_safety beats once it can relay)'
        if reason is not None:
            self._wait_reason = reason
            self._log_every('info', f'waiting to pre-pose the legs: {reason}', now)
            return None
        self._phase = Phase.RAMPING
        self._grid.due(tick)  # the first step sets the grid
        self._note_step(tick, 0.0)
        self._ramp_start = np.asarray(sample.q, dtype=np.float64)[self._leg_slots].copy()
        self._log('info', 'pre-posing the legs: a cosine ramp from where they are to the '
                          f'pre-pose over {self._ramp_steps / self._run_rate():.1f} s')
        self._track_ready(tick, now, node_t, gap)
        return self._ramp(sample, now)

    def _run_rate(self) -> float:
        """Return the policy's steps per second."""
        return float(self._runner.spec.rate_hz)

    def _targets(self, q: np.ndarray) -> LegTargets:
        """Return leg targets q at the policy's gains."""
        return LegTargets(q=np.asarray(q, dtype=np.float32), kp=self._kp.copy(),
                          kd=self._kd.copy())

    def _ramp(self, sample: StateSample, now: float) -> LegTargets:
        """Return the next pre-pose target; after the ramp, check whether the legs settled."""
        step = self._ramp_step
        self._ramp_step += 1
        n = self._ramp_steps
        if step < n:
            # SAFETY: a cosine blend from the measured pose, never a step at full gains: a
            # step from a hanging leg to the pre-pose at the policy spec's gains can drive a
            # leg past golem_safety's velocity estop (its config's limits.estop) the moment
            # the relay opens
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
            # held all the same: with a confirm the operator decides, in the sim the
            # policy starts from where the legs are
            self._enter_hold(f'NOT SETTLED: max error {err:.3f} rad after {after} steps',
                             'warn', now)
        return self._targets(self._prepose)

    def _enter_hold(self, note: str, level: str, now: float) -> None:
        """Hold the pre-pose until the policy may start."""
        self._phase = Phase.HOLDING
        self._holding_since = now
        self._reminded = now
        self._posed_note = note
        until = (f'until the operator confirms ({CONFIRM_CALL})'
                 if self._run.startup.wait_for_confirm else 'until the policy may start')
        self._log(level, f'legs pre-posed ({note}) — holding {until}')

    def _hold_step(self, sample: StateSample, now: float,
                   node_t: float) -> LegTargets | None:
        """Hold the pre-pose, or start the policy once ready when no confirm is needed."""
        ready = self._ready_reason is None
        # with band.release_before_policy the policy starts only once the band has let go
        if self._release_first and not self._band.released:
            ready = False
        if ready and not self._run.startup.wait_for_confirm:
            self._start(now)
            if self._phase is not Phase.RUNNING:
                return None
            return self._run_step(sample, now, node_t)
        if ready and self._run.startup.wait_for_confirm and (
                self._reminded is None or now - self._reminded >= CONFIRM_REMINDER_SECONDS):
            self._reminded = now
            self._log('info', f'legs pre-posed ({self._posed_note}) — holding; the policy may '
                              f'start: {CONFIRM_CALL}')
        return self._targets(self._prepose)

    def _track_ready(self, tick: int, now: float, node_t: float, gap: float | None) -> None:
        """Set why the policy may not start yet, or None once it may (the module docstring)."""
        max_gap = self._run.faults.max_state_gap
        reason = None
        if gap is not None and gap > max_gap:
            reason = (f'/lowstate is not steady ({gap * 1000:.0f} ms between samples, '
                      f'max {max_gap * 1000:.0f} ms)')
            self._window = None
            self._rate_verdict = STEADY_FILLING
        elif self._window is None:
            self._window = (tick, node_t)
        elif (tick_delta(self._window[0], tick) >= self._steady_ticks
              or node_t - self._window[1] >= self._run.startup.steady_seconds):
            # SAFETY: the window closes after steady_seconds of the node's clock as well as
            # of tick, so a slowed tick is judged within steady_seconds however slow it is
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
            self._log('info', f"the policy may start (/lowstate's tick ran at {self._rate:.3f} "
                              "s per s of the node's clock)")
        self._ready_reason = reason

    def _judge_window(self, window: tuple[int, float], tick: int, node_t: float) -> None:
        """Judge the full steady window from window to tick; start the next one at tick."""
        window_tick, window_t = window
        ticks = tick_delta(window_tick, tick)
        elapsed = node_t - window_t
        low, high = self._run.startup.tick_rate
        # SAFETY: the next window starts here, so the verdict covers about the last
        # steady_seconds, not everything since the hold began; it stands while the next
        # window fills
        self._window = (tick, node_t)
        if elapsed <= 0.0:
            self._rate_verdict = (
                f"the node's clock is not advancing (it stood still over {ticks * TICK_MS:.0f} "
                'ms of /lowstate tick: with use_sim_time, nothing publishes /clock?)')
            return
        # SAFETY: s of tick per s of the node's clock over the window. The policy steps on
        # the tick's grid, so a tick that is not ms of the node's clock (Isaac counts
        # publishes) would run it at the wrong rate: never ready
        self._rate = ticks * TICK_SECONDS / elapsed
        if low <= self._rate <= high:
            self._rate_verdict = None
        else:
            self._rate_verdict = (
                f"/lowstate's tick is off the node's clock ({self._rate:.3f} s of tick per s, "
                f"needs {low:.3f}-{high:.3f}: the tick must count ms of the node's clock)")

    def _upper_reason(self, now: float) -> str | None:
        """Return why the arm controller does not count as commanding, or None."""
        # SAFETY: in split mode an arm with no command is limp; the legs' policy does not
        # take over a robot whose arms are not held
        fresh = self._run.startup.upper_fresh_seconds
        if self._upper_t is None:
            return f'{UPPER_KIND} (none yet)'
        age = now - self._upper_t
        if age > fresh:
            return f'{UPPER_KIND} (the last {age:.2f} s ago, max {fresh:.2f} s)'
        return None

    def _arm_pose_reason(self, now: float) -> str | None:
        """Return why the policy waits for the arm controller under the band, or None."""
        band = self._run.band
        if not band.release or self._ee_seen or self._ee_wait_over:
            return None
        held = None if self._holding_since is None else now - self._holding_since
        if held is not None and held >= band.max_wait:
            self._ee_wait_over = True
            self._log('warn', f'{ARM_POSE_MISSING} {held:.0f} s after the legs were pre-posed: '
                              'the policy no longer waits for it (band.max_wait)')
            return None
        # a policy run long under the band settles into a stance the robot stumbles from
        # at the release
        return ARM_POSE_MISSING

    def _log_every(self, level: str, message: str, now: float) -> None:
        """
        Log message at most every WAIT_LOG_SECONDS per kind.

        The kind is the text before any ' ('. Two kinds that alternate are each logged at
        most that often, and one that lasts is logged again that often.
        """
        kind = message.split(' (')[0]
        last = self._logged.get(kind)
        if last is None or now - last >= WAIT_LOG_SECONDS:
            self._logged[kind] = now
            self._log(level, message)

    def _start(self, now: float) -> None:
        """Start the policy at zero velocity and its default height, reset as its spec says."""
        self._phase = Phase.RUNNING
        self._running_since = now
        # a /cmd_vel or height request from before the start is dropped
        self._ignore_sent_cmd(now)
        self._height = self._default_height
        if 'engage' in self._reset_on and not self._reset(np.zeros(3)):
            return
        self._log('info', 'policy started at zero velocity and the default height '
                          f'{self._height:.2f}')

    def _ignore_sent_cmd(self, now: float) -> None:
        """
        Zero the velocity command; ignore /cmd_vel from now until it was zero or silent once.

        SAFETY: a publisher that keeps sending (a held joystick, a running Nav2 goal) would
        otherwise walk the robot in the moment the operator engages it.
        """
        self._cmd, self._cmd_t, self._cmd_ignored = np.zeros(3), None, now

    def _reset(self, seed_cmd) -> bool:
        """Reset the policy; latch and return False if it fails."""
        try:
            self._runner.reset(seed_cmd)
        except Exception as e:  # noqa: BLE001 - a policy that cannot reset cannot run
            self._latch(f'policy reset failed: {e!r}')
            return False
        return True

    def _command(self, now: float) -> np.ndarray:
        """Return the velocity command: zero once older than commands.timeout."""
        if self._cmd_t is None or now - self._cmd_t > self._run.commands.timeout:
            return np.zeros(3)
        return self._cmd.copy()

    def _run_step(self, sample: StateSample, now: float,
                  node_t: float) -> LegTargets | None:
        """Return one policy step's targets; latch on any failure."""
        inp = PolicyInput(t=node_t, q=sample.q, dq=sample.dq, quat_wxyz=sample.quat_wxyz,
                          gyro=sample.gyro, cmd=self._command(now), height=self._height)
        try:
            out = self._runner.step(inp)
        except PolicyError as e:
            return self._stop(f'policy step failed: {e}')
        except Exception as e:  # noqa: BLE001 - any policy failure stops the legs
            return self._stop(f'policy step failed: {e!r}')
        q = np.asarray(out.q, dtype=np.float64)
        # SAFETY: only finite targets for every leg are published
        if q.shape != (self._legs,) or not np.all(np.isfinite(q)):
            return self._stop(f'policy output is not {self._legs} finite targets: '
                              f'{q.tolist()}')
        return out

    def _note_step(self, tick: int, lag_ms: float) -> None:
        """Record a step's spacing and tick lag for the timing log."""
        if self._last_step_tick is not None:
            self._step_gaps.append(tick_delta(self._last_step_tick, tick))
        self._last_step_tick = tick
        self._lags.append(lag_ms)

    def _log_timing(self, now: float) -> None:
        """Log the step spacing and the tick lag once every STATS_SECONDS."""
        if self._stats_start is None:
            self._stats_start = now
            return
        if now - self._stats_start < STATS_SECONDS or not self._step_gaps:
            return
        gaps = np.array(self._step_gaps, dtype=np.float64) * TICK_MS
        lags = np.array(self._lags, dtype=np.float64)
        max_latency = self._run.faults.max_latency
        limit = 'unchecked' if max_latency is None else f'limit {max_latency * 1000:.0f} ms'
        self._log('info', f'timing over the last {now - self._stats_start:.0f} s: '
                          f'{lags.size} steps, {gaps.min():.0f}-{gaps.max():.0f} ms of '
                          f'/lowstate tick apart (mean {gaps.mean():.1f} ms); tick lag median '
                          f'{np.median(lags):.1f} ms, max {lags.max():.1f} ms ({limit})')
        self._step_gaps, self._lags, self._stats_start = [], [], now

    def _latch(self, reason: str, tail: str = LATCH_TAIL) -> None:
        """Fault for good: log reason once and publish nothing more."""
        self._phase = Phase.FAULTED
        self._fault = reason
        self._log('error', f'fault: {reason}. {tail}')

    def _stop(self, reason: str) -> LegTargets | None:
        """Latch reason and return None: no targets for this sample or any later one."""
        self._latch(reason)
        return None
