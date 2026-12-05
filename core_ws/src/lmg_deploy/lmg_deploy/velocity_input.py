"""Gate the operator's /cmd_vel before it becomes the policy's velocity command.

The legs policy stands only on a command whose norm is under export.yaml's zero_cmd_eps; on anything
larger it runs its gait, in a walking posture several centimetres lower than standing. So a publisher
that stops without sending zero, or one that leaves a small residue, would keep the robot stepping.
VelocityInput zeroes both: a command under the deadband, and the last command once it is stale.

This module imports no ROS package; the caller supplies the times.
"""

import numpy as np


class VelocityInput:
    """Turn each /cmd_vel into the command to walk on, and report when the last one goes stale."""

    def __init__(self, timeout: float, deadband: float):
        """Set the limits.

        timeout: s; a command this old is stale. Raises ValueError unless it is positive.
        deadband: norm of (vx m/s, vy m/s, wz rad/s) under which a command is zero, the units
            zero_cmd_eps mixes too; 0 passes every command. Raises ValueError when negative.
        """
        if not timeout > 0.0:
            raise ValueError(f"cmd_vel_timeout {timeout} s: must be positive")
        if not deadband >= 0.0:
            raise ValueError(f"cmd_vel_deadband {deadband}: must be 0 or more")
        self.timeout = float(timeout)
        self.deadband = float(deadband)
        self._moving_since: float | None = None   # s, when the last non-zero command came; None: none is live

    def receive(self, cmd: np.ndarray, now: float) -> np.ndarray:
        """Return the command to walk on for a /cmd_vel (vx, vy, wz) received at now (s).

        Zero for a command under the deadband, and for one with a non-finite value.
        """
        cmd = np.asarray(cmd, dtype=np.float64)
        if not np.isfinite(cmd).all() or np.linalg.norm(cmd) < self.deadband or not cmd.any():
            self._moving_since = None
            return np.zeros(3)
        self._moving_since = now
        return cmd.copy()

    def went_stale(self, now: float) -> bool:
        """Return True once, when the last non-zero command is older than the timeout at now (s): zero it then."""
        if self._moving_since is None or now - self._moving_since <= self.timeout:
            return False
        self._moving_since = None
        return True

    def clear(self) -> None:
        """Forget the last command, for a caller that zeroes the velocity command itself."""
        self._moving_since = None
