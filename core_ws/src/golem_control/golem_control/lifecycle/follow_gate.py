"""Hold the upper-body command near the measured pose until golem_safety relays it."""

import numpy as np

__all__ = ['FollowGate', 'relays_commands']


class FollowGate:
    """
    Keep each gated joint's command within tolerance (rad) of measured q until open().

    SAFETY: before golem_safety relays commands, open-loop moves would run away from the
    measured pose and cause a jump when engagement opens.
    """

    def __init__(self, joint_ids, tolerance: float):
        """Gate body slots joint_ids at tolerance (rad); 0 opens immediately."""
        tolerance = float(tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError('follow tolerance must be zero (off) or positive')
        self._ids = np.asarray(list(joint_ids), dtype=np.int64)
        self._tolerance = tolerance
        self.following = tolerance == 0.0

    @property
    def joint_ids(self) -> np.ndarray:
        """Return a copy of the gated body slots."""
        return self._ids.copy()

    @property
    def tolerance(self) -> float:
        """Return the tolerance in rad."""
        return self._tolerance

    def open(self) -> None:
        """Let every command through once golem_safety is relaying them."""
        self.following = True

    def limit(self, q_cmd: np.ndarray, q_measured: np.ndarray) -> np.ndarray:
        """Return q_cmd with each gated joint clipped within tolerance of q_measured."""
        q_cmd = np.array(q_cmd, dtype=np.float64)
        if self.following:
            return q_cmd
        measured = np.asarray(q_measured, dtype=np.float64)[self._ids]
        q_cmd[self._ids] = np.clip(
            q_cmd[self._ids], measured - self._tolerance, measured + self._tolerance
        )
        return q_cmd


def relays_commands(sample_q, sample_kp, q_cmd, joint_ids, tolerance: float) -> bool:
    """Return whether a golem_safety output sample carries q_cmd on joint_ids with kp > 0."""
    ids = np.asarray(list(joint_ids), dtype=np.int64)
    if not np.all(np.asarray(sample_kp, dtype=np.float64)[ids] > 0.0):
        return False
    sample_q = np.asarray(sample_q, dtype=np.float64)[ids]
    error = np.abs(sample_q - np.asarray(q_cmd, dtype=np.float64)[ids])
    return bool(np.all(error <= tolerance))
