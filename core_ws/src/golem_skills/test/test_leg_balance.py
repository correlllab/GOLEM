"""Test the leg_balance accessor the skills read before a move that may lean the robot."""

import threading
import types

from golem_skills.balance_guard import LEG_TREND_MARGIN_RAD
from golem_skills.base import SkillsBase

LIMITS = {'left_ankle_roll_joint': (-0.261799, 0.261799),
          'right_ankle_roll_joint': (-0.261799, 0.261799)}


class FakeNode:
    """Stand in for the node's joint cache around leg_balance."""

    def __init__(self, joints):
        """Hold `joints`: name -> (q, robot time it arrived)."""
        self._leg_limits = LIMITS
        self._joints = joints
        self._joints_lock = threading.Lock()
        for name in ('leg_balance', '_worst_leg_margin'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def robot_now(self):
        """Return robot time [s]."""
        return 100.0


def test_a_steady_stance_is_not_marginal():
    """A stance well inside the limits gives its margin, the joint and not marginal."""
    n = FakeNode({'left_ankle_roll_joint': (0.02, 99.9), 'right_ankle_roll_joint': (-0.05, 99.9)})
    margin, joint, marginal = n.leg_balance()
    assert joint == 'right_ankle_roll_joint' and abs(margin - 0.211799) < 1e-6
    assert not marginal


def test_a_lean_inside_the_trend_margin_is_marginal():
    """A margin inside LEG_TREND_MARGIN_RAD is marginal."""
    q = LIMITS['left_ankle_roll_joint'][1] - LEG_TREND_MARGIN_RAD + 0.01
    n = FakeNode({'left_ankle_roll_joint': (q, 99.9), 'right_ankle_roll_joint': (0.0, 99.9)})
    assert n.leg_balance()[2]


def test_no_fresh_reading_is_marginal():
    """SAFETY: without a fresh leg reading the stance counts as marginal."""
    n = FakeNode({'left_ankle_roll_joint': (0.0, 90.0)})
    assert n.leg_balance() == (None, None, True)
