"""Judge whether every joint is settled in place at the pre-pose."""

import numpy as np

__all__ = ['PREPOSE_TOL', 'PreposeGate']

# rad either side of the pre-pose: a joint within this is always considered in place
PREPOSE_TOL = 0.15


class PreposeGate:
    """
    Track when every joint has stayed within its pre-pose range for settle_ticks ticks.

    SAFETY: the policy takes over only from a pose within its training start distribution.
    """

    def __init__(
        self,
        names: list[str],
        default: np.ndarray,
        ranges: dict | None,
        settle_ticks: int,
    ):
        """Initialize per-joint pre-pose tolerance bands around default (rad)."""
        self._names = list(names)
        self._default = np.asarray(default, dtype=np.float64)
        self.low = np.full(len(names), -PREPOSE_TOL)
        self.high = np.full(len(names), PREPOSE_TOL)
        for joint_name, (low, high) in (ranges or {}).items():
            if joint_name not in self._names or not low <= 0.0 <= high:
                raise ValueError(
                    f'prepose_ranges: {joint_name}: [{low}, {high}] is no joint of the '
                    'policy, or not a range around 0'
                )
            joint = self._names.index(joint_name)
            self.low[joint] = min(low, -PREPOSE_TOL)
            self.high[joint] = max(high, PREPOSE_TOL)
        self._settle_ticks = int(settle_ticks)
        self._ticks = 0
        self._error = np.zeros(len(names))

    def update(self, q: np.ndarray) -> bool:
        """Judge measured joint angles q (rad) for one tick; return whether settled."""
        self._error = np.asarray(q, dtype=np.float64) - self._default
        self._ticks = 0 if self._outside().any() else self._ticks + 1
        return self.settled

    @property
    def settled(self) -> bool:
        """Return whether every joint has stayed in place for settle_ticks ticks."""
        return self._ticks >= self._settle_ticks

    @property
    def largest(self) -> str:
        """Return the joint furthest from pre-pose on the last tick and its error."""
        joint = int(np.argmax(np.abs(self._error)))
        return f'{self._names[joint]} {self._error[joint]:+.3f} rad'

    def off(self) -> str:
        """Return a summary of out-of-range joints ordered worst first, or ''."""
        beyond = np.maximum(self.low - self._error, self._error - self.high)
        return ', '.join(
            f'{self._names[i]} {self._error[i]:+.3f} rad off the pre-pose '
            f'(from {self.low[i]:+.2f} to {self.high[i]:+.2f} is in place)'
            for i in np.argsort(-beyond)
            if beyond[i] > 0.0
        )

    def _outside(self) -> np.ndarray:
        """Return boolean mask of joints outside their allowed pre-pose range."""
        return (self._error < self.low) | (self._error > self.high)
