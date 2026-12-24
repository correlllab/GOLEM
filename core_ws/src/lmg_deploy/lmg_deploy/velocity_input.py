"""Gate the velocity commands before one becomes the policy's velocity command.

The legs policy stands only on a command whose norm is under export.yaml's zero_cmd_eps; on anything
larger it runs its gait, in a walking posture several centimetres lower than standing. So a publisher
that stops without sending zero, or one that leaves a small residue, would keep the robot stepping.
VelocityInput zeroes a residue under the deadband (and a non-finite command); VelocitySources zeroes
the command once its input is stale.

VelocitySources takes two inputs, each through its own VelocityInput: the operator's (/cmd_vel) and
Nav2's (its velocity smoother's output, which republishes its last command for the smoother's
velocity_timeout after Nav2 stops sending). A live operator command, zero included, wins; Nav2's
drives only while the operator is quiet. A caller with one input uses the operator's alone.

SAFETY: at a fresh start of walking (restart()) an input that is being sent already, a held joystick or a
Nav2 goal still running, is ignored until it has sent zero or been silent for the timeout once. An ignored
input keeps its place in the order and holds the robot still, so ignoring the operator does not hand over
to Nav2.

This module imports no ROS package; the caller supplies the times.
"""

import numpy as np


class VelocityInput:
    """Turn a velocity command into the command to walk on: zero under the deadband or when not finite."""

    def __init__(self, deadband: float):
        """Set the deadband: the norm of (vx m/s, vy m/s, wz rad/s) under which a command is zero, the units
        zero_cmd_eps mixes too; 0 passes every command. Raises ValueError when negative or not a number."""
        if not deadband >= 0.0:
            raise ValueError(f"cmd_vel_deadband {deadband}: must be 0 or more")
        self.deadband = float(deadband)

    def receive(self, cmd: np.ndarray) -> np.ndarray:
        """Return the command to walk on for a command (vx, vy, wz): zero under the deadband, and for one with a
        non-finite value."""
        cmd = np.asarray(cmd, dtype=np.float64)
        if not np.isfinite(cmd).all() or np.linalg.norm(cmd) < self.deadband or not cmd.any():
            return np.zeros(3)
        return cmd.copy()


class VelocitySources:
    """Pick the command to walk on from the operator's input and Nav2's: the operator's while it is live."""

    OPERATOR = "operator"
    NAV = "nav"
    _PRIORITY = (OPERATOR, NAV)

    def __init__(self, timeout: float, deadband: float):
        """Set the limits.

        timeout: s; an input is live while its last command, zero included, is at most this old. Raises
            ValueError unless it is positive.
        deadband: each input's VelocityInput deadband (which raises ValueError on a bad one).
        """
        if not timeout > 0.0:
            raise ValueError(f"cmd_vel_timeout {timeout} s: must be positive")
        self.timeout = float(timeout)
        self._gates = {source: VelocityInput(deadband) for source in self._PRIORITY}
        self._cmd = {source: np.zeros(3) for source in self._PRIORITY}
        self._at: dict[str, float | None] = {source: None for source in self._PRIORITY}   # s, last receipt
        self._in_effect: str | None = None   # the input update() last reported; None: none was live
        self._ignored: dict[str, float] = {}   # s, input -> its last sign of life: ignored since a restart()

    def receive(self, source: str, cmd: np.ndarray, now: float) -> None:
        """Take a command (vx, vy, wz) from source (OPERATOR or NAV), received at now (s)."""
        self._end_silent(now)
        self._cmd[source] = self._gates[source].receive(cmd)
        self._at[source] = now
        if source in self._ignored:
            self._ignored[source] = now
            if not self._cmd[source].any():
                del self._ignored[source]

    def _end_silent(self, now: float) -> None:
        """Stop ignoring the inputs that have been silent for the timeout at now (s)."""
        self._ignored = {source: at for source, at in self._ignored.items() if now - at <= self.timeout}

    def ignoring(self, now: float) -> str | None:
        """Return the live input whose command is ignored at now (s), so that the robot stands; None for none."""
        self._end_silent(now)
        source = self.source(now)
        return source if source in self._ignored else None

    def source(self, now: float) -> str | None:
        """Return the input in effect at now (s): the first live one in priority order; None when neither is."""
        for source in self._PRIORITY:
            at = self._at[source]
            if at is not None and now - at <= self.timeout:
                return source
        return None

    def update(self, now: float) -> tuple[np.ndarray, str | None]:
        """Return the command to walk on at now (s), zero when neither input is live or the live one is ignored,
        and, once each time the input in effect changes, its name ("none" when neither is live any more); None
        when it has not changed or the live input is ignored."""
        source = self.source(now)
        note = None
        if self.ignoring(now) is not None:
            return np.zeros(3), None
        if source != self._in_effect:
            note = source or "none"
            self._in_effect = source
        return (self._cmd[source].copy() if source is not None else np.zeros(3)), note

    def clear(self) -> None:
        """Forget both inputs' commands, for a caller that zeroes the velocity command itself."""
        for source in self._PRIORITY:
            self._cmd[source] = np.zeros(3)
            self._at[source] = None
        self._in_effect = None

    def restart(self, now: float) -> None:
        """clear(), and ignore each input from now (s) on until it has sent zero or been silent for the timeout once."""
        self.clear()
        self._ignored = {source: now for source in self._PRIORITY}
