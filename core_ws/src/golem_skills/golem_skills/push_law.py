"""
Decide where a hand's goal goes so that the hand pushes or turns with a wanted wrench.

The arm controller follows poses, so a push is a goal that lies ahead of the hand. How hard a
hand presses for a given lead differs by controller, pose and time, so nothing here models it:
the goal moves on while the estimated wrench is below the wanted one and back while it is above.
Force and torque are led separately. No ROS here; skills/apply_wrench.py feeds it.

Wrenches are (6,) force [N] and torque [N*m] that the hand exerts on its surroundings, at the
pinch point, in the hand's axes unless stated.
"""

import numpy as np

# N, N*m: the most a goal may ask. In the simulator 20 N of pull tipped the split stack.
# Unmeasured on the real H1-2
MAX_FORCE = 20.0
MAX_TORQUE = 2.0
# N/s, N*m/s: how fast the wanted wrench grows, slow enough to see the robot lean, and shrinks
RAISE = np.array([5.0, 0.5])
LOWER = np.array([20.0, 2.0])
# N, N*m: the most the wanted wrench runs ahead of the felt one; bounds the approach speed too
AHEAD = np.array([2.5, 0.25])
# m/s per N, rad/s per N*m: how fast the goal follows a missing wrench
GAIN = np.array([0.002, 0.1])
# m/s, rad/s: the goal's top speeds; when the hand lets go blindly it moves at this speed
SPEED = np.array([0.05, 0.5])
# m, rad: the farthest the goal lies ahead of the measured hand, and so what the hand can jump
# when something gives way
LEAD = np.array([0.04, 0.3])
# m, rad: the farthest the goal goes behind the measured hand to let go. SAFETY: 0, so that letting
# go of a pull orders no hand outward; the force comes from the lead and goes with it
BEHIND = np.array([0.0, 0.0])
# standard deviations by which the part of the estimate that the asked wrench does not explain
# may differ from none; more is another contact
OTHER_SIGMA = 4.0
# share of the asked wrench: the wrench is reached above the first, taken away below the second
REACHED_SHARE = 0.9
GONE_SHARE = 0.1


def split_wrench(wrench):
    """Return the force's and the torque's (size, unit direction); the direction is 0 for none."""
    parts = []
    for part in (np.asarray(wrench, dtype=float)[:3], np.asarray(wrench, dtype=float)[3:]):
        size = float(np.linalg.norm(part))
        parts.append((size, part / size if size > 1e-6 else np.zeros(3)))
    return parts


def refusal(wrench):
    """Return why `wrench` cannot be asked for, or None."""
    if not np.isfinite(wrench).all():
        return 'the wrench has a value that is not finite'
    (force, _), (torque, _) = split_wrench(wrench)
    if force < 1e-6 and torque < 1e-6:
        return 'the wrench is zero'
    if force > MAX_FORCE + 1e-6 or torque > MAX_TORQUE + 1e-6:
        return (f'{force:.1f} N and {torque:.2f} N*m asked, at most {MAX_FORCE:.0f} N and '
                f'{MAX_TORQUE:.0f} N*m allowed')
    return None


def felt_shares(felt, covariance, asked):
    """
    Return (share of the asked force, share of the asked torque), their errors, and the rest.

    felt, asked: wrenches in the same axes; covariance: (6, 6) of felt's error. The shares are
    the weighted least-squares fit of the asked force and torque to `felt`, 1 when all is
    there, NaN for a part not asked. The rest is what they do not explain, in standard
    deviations.

    SAFETY: right only while nothing else acts on the hand. The rest shows most other contacts,
    not one that acts along the asked wrench.
    """
    felt, asked = np.asarray(felt, dtype=float), np.asarray(asked, dtype=float)
    parts = np.array([[*asked[:3], 0, 0, 0], [0, 0, 0, *asked[3:]]])
    used = np.array([size > 1e-6 for size, _ in split_wrench(asked)])
    parts = parts[used]
    weighted = np.linalg.solve(np.reshape(covariance, (6, 6)), parts.T).T
    spread = np.linalg.inv(weighted @ parts.T)
    fit = spread @ (weighted @ felt)
    left = felt - fit @ parts
    rest = float(np.sqrt(max(0.0, left @ np.linalg.solve(np.reshape(covariance, (6, 6)), left))))
    shares, errors = np.full(2, np.nan), np.full(2, np.nan)
    shares[used], errors[used] = fit, np.sqrt(np.diag(spread))
    return shares, errors, rest


class PushLaw:
    """Hold the wanted wrench and how far the goal has moved for it (m along, rad about)."""

    def __init__(self, asked):
        """Start with nothing wanted. asked: the wrench in any axes; only its sizes count."""
        self.sizes = np.array([size for size, _ in split_wrench(asked)])
        self.used = self.sizes > 1e-6
        self.wanted = np.zeros(2)

    def share(self, shares):
        """Return the smaller of the asked parts' shares."""
        return float(np.min(np.asarray(shares)[self.used]))

    def step(self, dt, shares, ahead):
        """
        Raise the wanted wrench and return how far to move the goal, (m, rad).

        dt: s since the last step. shares: felt_shares' first value. ahead: (m, rad) by which
        the goal lies ahead of the measured hand along the asked force and about the torque.
        """
        felt = np.where(self.used, shares, 0.0) * self.sizes
        self.wanted = np.clip(np.minimum(self.wanted + RAISE * dt, felt + AHEAD), 0.0, self.sizes)
        return self._move(dt, felt, ahead)

    def back(self, dt, shares, ahead):
        """
        Lower the wanted wrench and return how far to move the goal; shares None: at full speed.

        SAFETY: None is for a robot that leans and for a lost estimate, when the hand may be
        pressing: the goal goes back at SPEED. Either way it stops BEHIND the hand.
        """
        if shares is None:
            self.wanted = np.zeros(2)
            move = -SPEED * dt
            return self._no_farther(move, ahead)
        felt = np.where(self.used, shares, 0.0) * self.sizes
        self.wanted = np.maximum(np.minimum(self.wanted, felt) - LOWER * dt, 0.0)
        # never on: a hand that something pushes back would be pushed against it again
        return self._no_farther(self._move(dt, felt, ahead), ahead)

    def _no_farther(self, move, ahead):
        """Return `move` when it goes back, and only until the goal lies BEHIND the hand."""
        return np.where(self.used, np.minimum(np.maximum(move, -BEHIND - ahead), 0.0), 0.0)

    def _move(self, dt, felt, ahead):
        """Return the goal's move for the wrench that is missing, within SPEED and LEAD."""
        move = np.clip(GAIN * (self.wanted - felt), -SPEED, SPEED) * dt
        move = np.clip(move, -LEAD - ahead, LEAD - ahead)
        return np.where(self.used, move, 0.0)
