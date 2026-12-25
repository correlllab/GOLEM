"""Judge whether every joint is in place at the pre-pose, each within its own range (marl_deploy_node)."""

import numpy as np

# rad either side of the pre-pose: a joint within it is in place, whatever range the policy gives
PREPOSE_TOL = 0.15


class PreposeGate:
    """Tell when the joints have stayed in place for a while, and which one is not.

    SAFETY: the policy takes the robot over only from a pose its training started from. Under load the ankles sag 0.2 rad
    and stay there; a joint further off than its range is blocked, or holds what it should not.
    """

    def __init__(self, names: list[str], default: np.ndarray, ranges: dict | None, settle_ticks: int):
        """names: the joints in the order of default (rad, the pre-pose). ranges: joint name -> [low, high], rad from the
        pre-pose, where the policy's training started (config/example.yaml prepose_ranges); each only widens
        PREPOSE_TOL. settle_ticks: control ticks in a row in place that count as settled. ValueError on a joint that is
        not in names or a range that does not hold 0."""
        self._names, self._default = list(names), np.asarray(default, dtype=np.float64)
        self.low = np.full(len(names), -PREPOSE_TOL)
        self.high = np.full(len(names), PREPOSE_TOL)
        for name, (low, high) in (ranges or {}).items():
            if name not in self._names or not low <= 0.0 <= high:
                raise ValueError(f"prepose_ranges: {name}: [{low}, {high}] is no joint of the policy, or not a range "
                                 "around 0")
            joint = self._names.index(name)
            self.low[joint], self.high[joint] = min(low, -PREPOSE_TOL), max(high, PREPOSE_TOL)
        self._settle_ticks = int(settle_ticks)
        self._ticks = 0
        self._error = np.zeros(len(names))

    def update(self, q: np.ndarray) -> bool:
        """Judge the measured joints q (rad) for one tick; return whether they are settled in place."""
        self._error = np.asarray(q, dtype=np.float64) - self._default
        self._ticks = 0 if self._outside().any() else self._ticks + 1
        return self.settled

    @property
    def settled(self) -> bool:
        """Return whether every joint has been in place for settle_ticks ticks."""
        return self._ticks >= self._settle_ticks

    @property
    def largest(self) -> str:
        """Return the joint furthest from the pre-pose at the last tick, and how far."""
        joint = int(np.argmax(np.abs(self._error)))
        return f"{self._names[joint]} {self._error[joint]:+.3f} rad"

    def off(self) -> str:
        """Return the joints out of place at the last tick with their errors and ranges, the worst first; "" for none."""
        beyond = np.maximum(self.low - self._error, self._error - self.high)
        return ", ".join(
            f"{self._names[i]} {self._error[i]:+.3f} rad off the pre-pose (from {self.low[i]:+.2f} to {self.high[i]:+.2f} "
            "is in place)" for i in np.argsort(-beyond) if beyond[i] > 0.0)

    def _outside(self) -> np.ndarray:
        """Return which joints are out of place at the last tick."""
        return (self._error < self.low) | (self._error > self.high)
