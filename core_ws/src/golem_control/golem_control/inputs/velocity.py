"""
Arbitrate operator and Nav2 velocity commands and shape commands for policy observation.

VelocitySources arbitrates /cmd_vel (OPERATOR) over /nav_cmd_vel (NAV) with deadband,
staleness timeout, and post-engage ignore-until-zero gating. CommandProcessor applies
deployment limits, trained range, gain, clip, exponential smoothing with onset reset,
acceleration limiting, and height rate limiting.
"""

from __future__ import annotations

import numpy as np

__all__ = ['CommandProcessor', 'VelocityInput', 'VelocitySources']


class VelocityInput:
    """Zero a velocity command under deadband or when non-finite."""

    def __init__(self, deadband: float):
        """Set deadband on norm of (vx, vy, wz); raise ValueError if negative or NaN."""
        if not deadband >= 0.0:
            raise ValueError(f'cmd_vel_deadband {deadband}: must be 0 or more')
        self.deadband = float(deadband)

    def receive(self, cmd: np.ndarray) -> np.ndarray:
        """Return (vx, vy, wz) zeroed if non-finite or norm < deadband."""
        cmd = np.asarray(cmd, dtype=np.float64)
        if not np.isfinite(cmd).all() or np.linalg.norm(cmd) < self.deadband or not cmd.any():
            return np.zeros(3)
        return cmd.copy()


class VelocitySources:
    """Arbitrate OPERATOR (/cmd_vel) over NAV (/nav_cmd_vel) with staleness and restart gate."""

    OPERATOR = 'operator'
    NAV = 'nav'
    _PRIORITY = (OPERATOR, NAV)

    def __init__(self, timeout: float, deadband: float):
        """Set staleness timeout (s, > 0) and VelocityInput deadband (>= 0)."""
        if not timeout > 0.0:
            raise ValueError(f'cmd_vel_timeout {timeout} s: must be positive')
        self.timeout = float(timeout)
        self._gates = {source: VelocityInput(deadband) for source in self._PRIORITY}
        self._cmd = {source: np.zeros(3) for source in self._PRIORITY}
        self._at: dict[str, float | None] = {source: None for source in self._PRIORITY}
        self._in_effect: str | None = None
        self._ignored: dict[str, float] = {}

    def receive(self, source: str, cmd: np.ndarray, now: float) -> None:
        """Take command (vx, vy, wz) from source (OPERATOR or NAV) at time now (s)."""
        self._end_silent(now)
        self._cmd[source] = self._gates[source].receive(cmd)
        self._at[source] = now
        if source in self._ignored:
            self._ignored[source] = now
            if not self._cmd[source].any():
                del self._ignored[source]

    def _end_silent(self, now: float) -> None:
        """Stop ignoring any source that has been silent longer than timeout."""
        self._ignored = {
            source: at for source, at in self._ignored.items() if now - at <= self.timeout
        }

    def ignoring(self, now: float) -> str | None:
        """Return the live source currently ignored at now (s), or None."""
        self._end_silent(now)
        source = self.source(now)
        return source if source in self._ignored else None

    def source(self, now: float) -> str | None:
        """Return the highest-priority live source at now (s), or None."""
        for source in self._PRIORITY:
            at = self._at[source]
            if at is not None and now - at <= self.timeout:
                return source
        return None

    def update(self, now: float) -> tuple[np.ndarray, str | None]:
        """Return (active command, source-change note or None) at now (s)."""
        source = self.source(now)
        note = None
        if self.ignoring(now) is not None:
            return np.zeros(3), None
        if source != self._in_effect:
            note = source or 'none'
            self._in_effect = source
        return (self._cmd[source].copy() if source is not None else np.zeros(3)), note

    def clear(self) -> None:
        """Forget both inputs' last commands and timestamps."""
        for source in self._PRIORITY:
            self._cmd[source] = np.zeros(3)
            self._at[source] = None
        self._in_effect = None

    def restart(self, now: float) -> None:
        """Clear commands and ignore each source until it sends zero or goes silent once."""
        self.clear()
        self._ignored = {source: now for source in self._PRIORITY}


def _finite_command(raw) -> np.ndarray:
    """Return raw as float64 (vx, vy, yaw); ValueError unless 3 finite numbers."""
    cmd = np.asarray(raw, dtype=np.float64).reshape(-1)
    if cmd.shape != (3,) or not np.all(np.isfinite(cmd)):
        raise ValueError(f'the velocity command must be 3 finite values, not {cmd.tolist()}')
    return cmd


class CommandProcessor:
    """
    Shape raw velocity and height commands into what one policy observes.

    Stages in order: run limits -> trained_range -> gain -> clip -> smooth_alpha (with
    onset_reset) -> run accel limit. Height goes through height.range -> height_rate.
    """

    def __init__(self, spec, limits):
        """Keep CommandSpec and run Commands limits; start at rest."""
        self._spec = spec
        self._low = np.array([limits.vx[0], limits.vy[0], limits.yaw[0]])
        self._high = np.array([limits.vx[1], limits.vy[1], limits.yaw[1]])
        self._accel = None if limits.accel is None else np.array(limits.accel)
        self._height_rate = limits.height_rate
        self._trained = (
            None if spec.trained_range is None
            else np.array(spec.trained_range, dtype=np.float64).T
        )
        self._gain = None if spec.gain is None else np.array(spec.gain, dtype=np.float64)
        self._smoothed = np.zeros(3)
        self._walking = False
        self._onset = False
        self._command = np.zeros(3)
        self._height = spec.height.default

    @property
    def onset(self) -> bool:
        """Return whether the last process call triggered a command onset reset."""
        return self._onset

    @property
    def command(self) -> np.ndarray:
        """Return the last processed velocity command; zero before first call."""
        return self._command.copy()

    @property
    def height(self) -> float:
        """Return the last processed height command; default before first call."""
        return self._height

    def _shape(self, cmd: np.ndarray) -> np.ndarray:
        """Apply run limits, trained_range, gain and clip."""
        cmd = np.clip(cmd, self._low, self._high)
        if self._trained is not None:
            cmd = np.clip(cmd, self._trained[0], self._trained[1])
        if self._gain is not None:
            cmd = cmd * self._gain
        if self._spec.clip is not None:
            cmd = np.clip(cmd, -self._spec.clip, self._spec.clip)
        return cmd

    def _seed(self, shaped: np.ndarray) -> None:
        """Seed smoothing filter and onset detector from shaped command."""
        self._smoothed = shaped.copy()
        onset = self._spec.onset_reset
        self._walking = onset is not None and float(np.linalg.norm(shaped)) >= onset.rise

    def reset(self, seed_cmd) -> None:
        """Re-seed smoothing filter and onset detector from seed_cmd (vx, vy, yaw)."""
        self._seed(self._shape(_finite_command(seed_cmd)))

    def process(self, raw_cmd, dt: float) -> np.ndarray:
        """Return the processed velocity command (float64) for one step of length dt (s)."""
        shaped = self._shape(_finite_command(raw_cmd))
        cmd = shaped
        if self._spec.smooth_alpha is not None:
            self._smoothed = self._smoothed + self._spec.smooth_alpha * (shaped - self._smoothed)
            cmd = self._smoothed.copy()
        self._onset = False
        onset = self._spec.onset_reset
        if onset is not None:
            norm = float(np.linalg.norm(cmd))
            if not self._walking and norm >= onset.rise:
                self._seed(shaped)
                cmd = shaped
                self._onset = True
            elif self._walking and norm < onset.fall:
                self._walking = False
        if self._accel is not None:
            step = self._accel * dt
            cmd = self._command + np.clip(cmd - self._command, -step, step)
        self._command = np.array(cmd, dtype=np.float64)
        return self._command.copy()

    def process_height(self, raw: float, dt: float) -> float:
        """Return the processed height command for one step of length dt (s)."""
        height = float(raw)
        if not np.isfinite(height):
            raise ValueError(f'the height command must be finite, not {raw!r}')
        height_range = self._spec.height.range
        if height_range is not None:
            height = min(max(height, height_range[0]), height_range[1])
        if self._height_rate is not None:
            step = self._height_rate * dt
            height = self._height + min(max(height - self._height, -step), step)
        self._height = height
        return height
