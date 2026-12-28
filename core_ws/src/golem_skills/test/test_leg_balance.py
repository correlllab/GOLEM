"""Test the leg_balance accessor the skills read before a move that may lean the robot."""

import threading
import types

from golem_skills import base
from golem_skills.balance_guard import (LEG_FLOOR_MARGIN_RAD, LEG_TREND_MARGIN_RAD,
                                        LEG_WARN_MARGIN_RAD, LeanTrend, load_estop_limits,
                                        load_leg_limits)
from golem_skills.base import SkillsBase
from golem_skills.grasp_synthesis.common import pose_at
import rclpy
from test_robot_time import _node

# rad: the end stops, and the estop 0.04 rad inside the left ankle's, 0.02 inside the right's
STOPS = {'left_ankle_roll_joint': (-0.30, 0.30), 'right_ankle_roll_joint': (-0.30, 0.30)}
ESTOP = {'left_ankle_roll_joint': (-0.26, 0.26), 'right_ankle_roll_joint': (-0.28, 0.28)}


class FakeNode:
    """Stand in for the node's joint cache around leg_balance."""

    def __init__(self, joints):
        """Hold `joints`: name -> (q, robot time it arrived)."""
        self._leg_limits, self._estop_limits = STOPS, ESTOP
        self._joints = joints
        self._joints_lock = threading.Lock()
        self._lean_trend = LeanTrend()
        self._balance_trip = self._stance_halt = None
        self.arm_halt_reason = lambda: None
        self._pelvis_halt_reason = lambda: None
        self.get_logger = lambda: types.SimpleNamespace(error=lambda _text: None)
        for name in ('leg_balance', '_worst_leg_margin', 'balance_halt_reason',
                     '_arm_move_halt_reason'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def robot_now(self):
        """Return robot time [s]."""
        return 100.0


def test_a_steady_stance_is_not_marginal():
    """A stance well inside the limits gives its margin, the joint and not marginal."""
    n = FakeNode({'left_ankle_roll_joint': (0.02, 99.9), 'right_ankle_roll_joint': (-0.05, 99.9)})
    margin, joint, marginal = n.leg_balance()
    assert joint == 'right_ankle_roll_joint' and abs(margin - 0.25) < 1e-6
    assert not marginal


def test_a_lean_inside_the_trend_margin_is_marginal():
    """Inside LEG_TREND_MARGIN_RAD of the estop is marginal; the margin is to the end stop."""
    q = ESTOP['left_ankle_roll_joint'][1] - LEG_TREND_MARGIN_RAD + 0.01
    n = FakeNode({'left_ankle_roll_joint': (q, 99.9), 'right_ankle_roll_joint': (0.0, 99.9)})
    margin, joint, marginal = n.leg_balance()
    assert marginal
    assert joint == 'left_ankle_roll_joint' and abs(margin - (0.30 - q)) < 1e-9
    assert margin > LEG_TREND_MARGIN_RAD


def test_no_fresh_reading_is_marginal():
    """SAFETY: without a fresh leg reading the stance counts as marginal."""
    n = FakeNode({'left_ankle_roll_joint': (0.0, 90.0)})
    assert n.leg_balance() == (None, None, True)


def _leaning(from_estop):
    """Return a node whose left ankle roll is `from_estop` rad before its estop."""
    q = ESTOP['left_ankle_roll_joint'][1] - from_estop
    return FakeNode({'left_ankle_roll_joint': (q, 99.9), 'right_ankle_roll_joint': (0.0, 99.9)})


def test_the_arms_stop_by_the_distance_to_the_estop():
    """SAFETY: inside the warn margin of the estop, though not of the end stop, the arms stop."""
    n = _leaning(LEG_WARN_MARGIN_RAD - 0.01)
    assert 'rad from its estop' in n.balance_halt_reason()
    assert n._arm_move_halt_reason() is not None
    assert _leaning(LEG_WARN_MARGIN_RAD + 0.01).balance_halt_reason() is None


def test_the_floor_is_measured_to_the_estop():
    """SAFETY: inside the floor margin of the estop even a move toward the body stops."""
    out, near = pose_at((0.42, -0.22, 0.05)), pose_at((0.40, -0.21, 0.05))
    move = {'targets': {'right': near}, 'do_plan': False, 'starts': {'right': out}}
    assert _leaning(LEG_FLOOR_MARGIN_RAD + 0.01)._arm_move_halt_reason(**move) is None
    assert _leaning(LEG_FLOOR_MARGIN_RAD - 0.01)._arm_move_halt_reason(**move) is not None


def test_the_node_measures_to_the_robots_estop_and_says_when_it_cannot(tmp_path, monkeypatch):
    """SAFETY: a node loads the estop's angles itself; without them it logs the end stops' use."""
    n = _node(tmp_path, False)
    try:
        assert n._estop_limits == load_estop_limits('h12')[0]
        assert n._leg_limits == load_leg_limits('h12') != n._estop_limits
        logged = []
        monkeypatch.setattr(base, 'load_estop_limits', lambda _robot: (STOPS, 'no such file'))
        monkeypatch.setattr(n, 'get_logger', lambda: types.SimpleNamespace(error=logged.append))
        assert n._load_estop_limits() == STOPS
        assert len(logged) == 1 and 'no such file' in logged[0]
    finally:
        n.destroy_node()
        rclpy.shutdown()
