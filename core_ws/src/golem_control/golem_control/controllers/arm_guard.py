"""Hold the arms when golem_safety's ArmGuard sees one about to touch the body or the other arm."""

from golem_safety.arm_guard import ArmGuard, Breach
import numpy as np

__all__ = ['ABORT_PREFIX', 'CONFIRM_TICKS', 'GuardedArms']

# Control ticks in a row a breach must last. In recorded walks the arms' swing breached for one to
# three at a time, a real collision for 20 or more
CONFIRM_TICKS = 4
ABORT_PREFIX = 'arm guard: '  # starts the message of every goal the guard ends; callers match it


class GuardedArms:
    """Hold the torso and both arms where they are when the guard sees a breach."""

    def __init__(self, guard: ArmGuard, settle_s: float) -> None:
        """Set the time a hold is given to stop the arms before a new goal may move them (s)."""
        self.guard = guard
        self.settle_s = float(settle_s)
        self._held_at: float | None = None
        self._hold: int | None = None   # the controller's hold that is this guard's
        self._breached_ticks = 0

    def step(self, controller, q: np.ndarray, dq: np.ndarray, now: float) -> Breach | None:
        """
        Check the measured joints (rad, rad/s) ahead of the control step, at robot time now (s).

        After CONFIRM_TICKS breaches in a row the upper body is held at the measured joints and
        the breach is returned.
        SAFETY: the first held pose, which was clear, stays until a new goal: holding the measured
        joints again while the arms coast or sag would let them creep on toward the body. The hold
        after a canceled goal is checked like any other pose, because the arms still coast.
        """
        if controller.joint_hold and controller.holds == self._hold:
            return None
        breach = self.guard.check(q, dq)
        self._breached_ticks = 0 if breach is None else self._breached_ticks + 1
        if self._breached_ticks < CONFIRM_TICKS:
            return None
        self._breached_ticks = 0
        controller.hold_joints(q)
        self._held_at, self._hold = now, controller.holds
        return breach

    def settled(self, now: float) -> bool:
        """Return whether no hold is still stopping the arms at robot time now (s)."""
        return self._held_at is None or not 0.0 <= now - self._held_at < self.settle_s
