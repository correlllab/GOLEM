"""Test that a posture move without a plan moves nothing."""

import types

from golem_skills.base import SkillsBase
from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.robots import robot_profile

PREP = robot_profile('h12').prep_posture


class _Log:
    """Swallow log lines."""

    def info(self, *_a, **_k):
        """Drop an info line."""

    def warn(self, *_a, **_k):
        """Drop a warning."""

    def error(self, *_a, **_k):
        """Drop an error."""


class FakeSkills:
    """Stand in for SkillsBase's arm moves: each send returns the next scripted result."""

    def __init__(self, script):
        """Hold the scripted results and the hands' start at a low reach over the table."""
        self.script = list(script)
        self.sent = []
        self._last_planning_failed = False
        self.robot = robot_profile('h12')
        self.now = 0.0
        self.hand = {'left': pose_at((0.30, 0.20, -0.12)), 'right': pose_at((0.35, -0.20, -0.15))}
        for name in ('goto_posture', '_posture_move'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def robot_now(self):
        """Return the fake robot time [s]."""
        return self.now

    def arm_halt_reason(self):
        """Return no halt."""
        return None

    def balance_halt_reason(self):
        """Return no balance warning."""
        return None

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def measured_frame_pose(self, frame):
        """Return the hand's start pose."""
        return self.hand['left' if frame.startswith('left') else 'right']

    def _send_grasp_move(self, targets, duration_sec, outer_gh, do_plan, tag, **_kw):
        """Record the move; return the scripted outcome."""
        ok, planning = self.script.pop(0)
        self.sent.append((tag, do_plan, targets))
        self._last_planning_failed = planning
        return ok


def test_a_reached_posture_sends_one_planned_move():
    """A posture the plan reaches is one planned move."""
    s = FakeSkills([(True, False)])
    assert s.goto_posture('prep', PREP)
    assert [(t, p) for t, p, _ in s.sent] == [("posture 'prep'", True)]


def test_a_pinned_short_posture_is_not_retried():
    """A move that ends short without a planning failure is not sent again."""
    s = FakeSkills([(False, False)])
    assert not s.goto_posture('prep', PREP)
    assert len(s.sent) == 1


def test_a_planning_failure_moves_nothing():
    """SAFETY: without a plan the hands stay where they are, and the failure is known."""
    s = FakeSkills([(False, True)])
    assert not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True] and s._last_planning_failed
