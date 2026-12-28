"""Hold the arms when golem_safety's ArmGuard sees one about to touch the body or the other arm."""

from golem_safety.arm_guard import ArmGuard, Breach, spheres_path
import numpy as np

__all__ = ['ABORT_PREFIX', 'CONFIRM_TICKS', 'GuardedArms', 'load_guard']

# Control ticks in a row a breach must last. In recorded walks the arms' swing breached for one to
# three at a time, a real collision for 20 or more
CONFIRM_TICKS = 4
# The guard's room between the spheres (m), reaction time (s) and braking (m/s^2).
# SAFETY: a middle value from one stop on the real H1-2 and the sim's, not a bound
MARGIN_M = -0.005
REACT_S = 0.06
BRAKE_MPS2 = 5.0
# starts each message of a goal the guard ends or refuses; callers match it
ABORT_PREFIX = 'arm guard: '


def load_guard(profile) -> ArmGuard:
    """Return the guard of profile's robot, for its body joints in /lowcmd slot order."""
    return ArmGuard(
        profile.urdf_path,
        list(profile.body_joints),
        MARGIN_M,
        REACT_S,
        BRAKE_MPS2,
        spheres_path(profile.robot),
    )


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
