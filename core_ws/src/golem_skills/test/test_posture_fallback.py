"""Test a posture move's fallback after a planning failure."""

import types

from golem_skills.base import POSTURE_RETRY_CLIMB_M, SkillsBase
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
        # the scripted planning failures name an obstacle at the posture
        self._last_goal_blocked = False
        self._last_way_unchecked = False
        self.robot = robot_profile('h12')
        self.now = 0.0
        self.hand = {'left': pose_at((0.30, 0.20, -0.12)), 'right': pose_at((0.35, -0.20, -0.15))}
        for name in ('goto_posture', '_posture_move', '_posture_fallback'):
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
        """Record the move; return the scripted outcome (a third item: the way is unchecked)."""
        ok, planning, *unchecked = self.script.pop(0)
        self._last_way_unchecked = unchecked == [True]
        self.sent.append((tag, do_plan, targets))
        self._last_planning_failed = planning
        return ok


def test_a_reached_posture_sends_one_planned_move():
    """A posture the plan reaches is one planned move."""
    s = FakeSkills([(True, False)])
    assert s.goto_posture('prep', PREP)
    assert [(t, p) for t, p, _ in s.sent] == [("posture 'prep'", True)]


def test_a_pinned_short_posture_is_not_retried():
    """A move that ends short without a planning failure gets no fallback."""
    s = FakeSkills([(False, False)])
    assert not s.goto_posture('prep', PREP)
    assert len(s.sent) == 1


def test_a_planning_failure_climbs_and_replans():
    """SAFETY: after a planning failure the hands first climb straight up, then re-plan."""
    s = FakeSkills([(False, True), (True, False), (True, False)])
    assert s.goto_posture('prep', PREP)
    tags = [t for t, _, _ in s.sent]
    assert tags == ["posture 'prep'", "posture 'prep' climb", "posture 'prep' re-plan"]
    _, planned, climb = s.sent[1]
    assert not planned
    for arm, pose in climb.items():
        assert abs(pose.position.z - (s.hand[arm].position.z + POSTURE_RETRY_CLIMB_M)) < 1e-9


def test_two_refused_plans_end_the_move():
    """SAFETY: with no plan after the climb nothing goes to the posture unplanned."""
    s = FakeSkills([(False, True), (True, False), (False, True)])
    assert not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True, False, True]


def test_a_posture_refused_for_an_obstacle_at_it_fails_at_once():
    """SAFETY: a refusal that names an obstacle at the posture is asked anew, never gone round."""
    s = FakeSkills([(False, True), (False, True)])
    s._last_goal_blocked = True
    assert not s.goto_posture('prep', PREP) and not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True, True]


def test_an_unchecked_way_moves_nothing_unplanned():
    """SAFETY: while no planner knows the obstacles there is not even the climb."""
    s = FakeSkills([(False, True, True)])
    assert not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True]


def test_a_failed_climb_ends_the_fallback():
    """A climb that does not get there ends the posture move without more moves."""
    s = FakeSkills([(False, True), (False, False)])
    assert not s.goto_posture('prep', PREP)
    assert len(s.sent) == 2


def test_a_hand_already_at_its_posture_holds():
    """Only the hand away from its posture climbs; the other is left out of the climb."""
    s = FakeSkills([(False, True), (True, False), (True, False)])
    x, y, z, qx, qy, qz, qw = PREP['left']
    s.hand['left'] = pose_at((x, y, z))
    s.hand['left'].orientation.x, s.hand['left'].orientation.y = qx, qy
    s.hand['left'].orientation.z, s.hand['left'].orientation.w = qz, qw
    assert s.goto_posture('prep', PREP)
    assert list(s.sent[1][2]) == ['right']


def test_without_a_climb_a_planning_failure_moves_nothing():
    """A look that has no way leaves the hands where they are and the failure known."""
    s = FakeSkills([(False, True)])
    assert not s.goto_posture('look', PREP, climb=False)
    assert len(s.sent) == 1 and s._last_planning_failed
