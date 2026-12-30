"""Check the push law: signs, shares, limits, and a push against a spring."""

import math

import numpy as np
import pytest

from golem_skills.push_law import (AHEAD, GONE_SHARE, LEAD, OTHER_SIGMA, PushLaw, REACHED_SHARE,
                                   SPEED, felt_shares, refusal)

DT = 0.05
SPREAD = np.diag([9.0, 9.0, 9.0, 0.1, 0.1, 0.1])


def test_the_shares_of_a_push_and_a_turn_are_told_apart():
    """Prove that force and torque are fitted separately and leave no rest."""
    asked = np.array([10.0, 0, 0, 0, 0, 2.0])
    shares, errors, rest = felt_shares([5.0, 0, 0, 0, 0, 2.0], SPREAD, asked)
    assert shares == pytest.approx([0.5, 1.0])
    assert errors == pytest.approx([0.3, math.sqrt(0.1) / 2])
    assert rest == pytest.approx(0.0, abs=1e-9)


def test_a_part_that_is_not_asked_has_no_share():
    """Prove that a pure force has no torque share and that the law ignores it."""
    asked = [0, 0, -20.0, 0, 0, 0]
    shares, _, _ = felt_shares([0, 0, -10.0, 0, 0, 0], SPREAD, asked)
    assert shares[0] == pytest.approx(0.5) and np.isnan(shares[1])
    law = PushLaw(asked)
    assert law.share(shares) == pytest.approx(0.5)
    assert np.isfinite(law.step(DT, shares, np.zeros(2))).all()


def test_another_contact_shows_in_the_rest():
    """SAFETY: a sideways load is not counted as part of the push but shows beside it."""
    shares, _, rest = felt_shares([10.0, 15.0, 0, 0, 0, 0], SPREAD, [10.0, 0, 0, 0, 0, 0])
    assert shares[0] == pytest.approx(1.0) and rest == pytest.approx(5.0) and rest > OTHER_SIGMA


@pytest.mark.parametrize('wrench, told', [
    ([0] * 6, 'zero'), ([20.5, 0, 0, 0, 0, 0], 'at most'), ([15, 15, 0, 0, 0, 0], 'at most'),
    ([0, 0, 0, 0, 2.1, 0], 'at most'), ([math.nan, 0, 0, 0, 0, 0], 'finite')])
def test_a_wrench_out_of_bounds_is_refused(wrench, told):
    """SAFETY: nothing above the limits, by size and not by axis, and no NaN is pushed."""
    assert told in refusal(np.array(wrench, dtype=float))


def test_the_largest_wrench_is_allowed():
    """Prove that the limits themselves may be asked."""
    assert refusal(np.array([20.0, 0, 0, 0, 2.0, 0])) is None


class Spring:
    """Stand in for a hand that a goal pulls along and a wall that stops it."""

    def __init__(self, wall, stiffness, lag=0.2):
        """wall: m to the wall; stiffness: N per m of lead; lag: s until the hand gets there."""
        self.wall, self.stiffness, self.lag = wall, stiffness, lag
        self.goal = self.hand = self.force = 0.0

    def step(self, move):
        """Move the goal, let the hand and the force follow."""
        self.goal += move
        self.hand += (min(self.goal, self.wall) - self.hand) * DT / self.lag
        against = max(0.0, self.goal - self.wall) * self.stiffness if (
            self.hand > self.wall - 1e-3) else 0.0
        self.force += (against - self.force) * DT / self.lag

    @property
    def ahead(self):
        """Return the goal's lead, (m, rad)."""
        return np.array([self.goal - self.hand, 0.0])


@pytest.mark.parametrize('stiffness', [500.0, 1000.0, 2000.0])
def test_a_push_rises_slowly_holds_and_lets_go(stiffness):
    """Prove that hands of different stiffness reach 20 N without overshoot and unload."""
    law, spring, forces = PushLaw([20.0, 0, 0, 0, 0, 0]), Spring(0.01, stiffness), []
    for _ in range(int(25 / DT)):
        spring.step(law.step(DT, [spring.force / 20.0, math.nan], spring.ahead)[0])
        forces.append(spring.force)
    forces = np.array(forces)
    assert forces[-1] > REACHED_SHARE * 20 and forces.max() < 21.5
    half = int(0.5 / DT)
    assert (forces[half:] - forces[:-half]).max() / 0.5 < 10.0
    for k in range(int(4 / DT)):
        if spring.force < GONE_SHARE * 20:
            break
        spring.step(law.back(DT, [spring.force / 20.0, math.nan], spring.ahead)[0])
    assert spring.force < GONE_SHARE * 20


def test_letting_go_at_once_is_quick():
    """SAFETY: when the robot leans, 20 N are gone in a fraction of the time a fall took."""
    law, spring = PushLaw([20.0, 0, 0, 0, 0, 0]), Spring(0.01, 1000.0, 0.1)
    for _ in range(int(15 / DT)):
        spring.step(law.step(DT, [spring.force / 20.0, math.nan], spring.ahead)[0])
    assert spring.force > 19.0
    for _ in range(int(0.7 / DT)):
        spring.step(law.back(DT, None, spring.ahead)[0])
    assert spring.force < GONE_SHARE * 20


def test_a_hand_that_meets_nothing_moves_slowly():
    """SAFETY: without contact the goal creeps on and never leads by more than LEAD."""
    law, spring = PushLaw([20.0, 0, 0, 0, 0, 0]), Spring(math.inf, 0.0)
    for _ in range(200):
        move = law.step(DT, [0.0, math.nan], spring.ahead)[0]
        spring.step(move)
        assert 0.0 <= move <= 0.002 * AHEAD[0] * DT + 1e-12
        assert spring.ahead[0] <= LEAD[0] + 1e-9


def test_a_stuck_hand_is_led_no_farther_than_the_lead():
    """SAFETY: a hand that stands without a felt force is not wound up."""
    law, goal = PushLaw([20.0, 0, 0, 0, 0, 0]), 0.0
    for _ in range(2000):
        goal += law.step(DT, [0.0, math.nan], np.array([goal, 0.0]))[0]
    assert goal == pytest.approx(LEAD[0])


def test_letting_go_ends_at_the_measured_hand():
    """SAFETY: the goal goes back at full speed and never behind the hand, so none goes outward."""
    law, goal, moves = PushLaw([20.0, 0, 0, 0, 0, 0]), LEAD[0], []
    for _ in range(200):
        moves.append(law.back(DT, None, np.array([goal, 0.0]))[0])
        goal += moves[-1]
    assert min(moves) == pytest.approx(-SPEED[0] * DT) and max(moves) <= 0.0
    assert goal == pytest.approx(0.0, abs=1e-9)
