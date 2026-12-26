"""Test a posture move's fallback after a planning failure."""

import types

from golem_skills.base import POSTURE_RETRY_CLIMB_M, SkillsBase, raised_route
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
        # the scripted planning failures are lmg_deploy's refusals, and for an obstacle
        self._last_plan_refused = self._last_goal_blocked = False
        self._last_obstacles_unknown = False
        # where the planner finds the posture blocked, and what the skills remember there
        self._last_blocked_at, self.known = None, None
        self.robot = robot_profile('h12')
        self.now = 0.0
        self.hand = {'left': pose_at((0.30, 0.20, -0.12)), 'right': pose_at((0.35, -0.20, -0.15))}
        for name in ('goto_posture', '_posture_move', '_posture_fallback', '_raised_route',
                     '_route_allowed'):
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

    def _known_obstacle(self, _point):
        """Return what the test remembers there."""
        return self.known

    def _send_grasp_move(self, targets, duration_sec, outer_gh, do_plan, tag, **_kw):
        """Record the move; return the scripted outcome (a third item: obstacles unknown)."""
        ok, planning, *unknown = self.script.pop(0)
        self._last_obstacles_unknown = unknown == [True]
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


def test_two_failures_without_an_obstacle_end_the_move():
    """SAFETY: with no plan and no known obstacle at the posture nothing goes there unplanned."""
    s = FakeSkills([(False, True), (True, False), (False, True)])
    assert not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True, False, True]


def test_a_known_obstacle_at_the_second_plan_takes_the_raised_route():
    """A second plan refused for a remembered object takes the route's three unplanned legs."""
    s = FakeSkills([(False, True), (True, False), (False, True),
                    (True, False), (True, False), (True, False)])
    s._last_blocked_at, s.known = (0.3, 0.2, 0.05), 'red block'
    assert s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True, False, True, False, False, False]
    assert s.sent[-1][0] == "posture 'prep' route 3/3"


def test_a_posture_the_arm_planner_refuses_twice_is_never_sent_unplanned():
    """SAFETY: after two refusals by lmg_deploy's planner the posture fails, no raised route."""
    s = FakeSkills([(False, True), (True, False), (False, True)])
    s._last_plan_refused = True
    assert not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True, False, True]


def test_a_posture_refused_for_an_obstacle_at_it_fails_at_once():
    """SAFETY: a refusal that names an obstacle at the posture sends nothing more, nor later."""
    s = FakeSkills([(False, True), (False, True)])
    s._last_plan_refused = s._last_goal_blocked = True
    assert not s.goto_posture('prep', PREP) and not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True, True]


def test_without_known_obstacles_nothing_moves_unplanned():
    """SAFETY: while the planner does not know the obstacles there is no climb and no route."""
    s = FakeSkills([(False, True, True)])
    assert not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True]


def test_obstacles_lost_before_the_second_plan_end_the_fallback():
    """SAFETY: a second plan refused for unknown obstacles takes no raised route."""
    s = FakeSkills([(False, True), (True, False), (False, True, True)])
    assert not s.goto_posture('prep', PREP)
    assert [p for _, p, _ in s.sent] == [True, False, True]


def test_a_failed_climb_ends_the_fallback():
    """A climb that does not get there ends the posture move without more moves."""
    s = FakeSkills([(False, True), (False, False)])
    assert not s.goto_posture('prep', PREP)
    assert len(s.sent) == 2


def test_raised_route_goes_over_the_top():
    """The route climbs above the higher end, crosses, then descends onto the target."""
    start, target = pose_at((0.35, -0.20, -0.15)), pose_at((0.25, -0.28, 0.18))
    up, over, end = raised_route(start, target, 0.05)
    assert (up.position.x, up.position.y) == (0.35, -0.20)
    assert abs(up.position.z - 0.23) < 1e-9 and abs(over.position.z - 0.23) < 1e-9
    assert (over.position.x, over.position.y) == (0.25, -0.28)
    assert end is target


def test_a_hand_already_at_its_posture_holds():
    """Only the hand away from its posture climbs; the other is left out of the climb."""
    s = FakeSkills([(False, True), (True, False), (True, False)])
    x, y, z, qx, qy, qz, qw = PREP['left']
    s.hand['left'] = pose_at((x, y, z))
    s.hand['left'].orientation.x, s.hand['left'].orientation.y = qx, qy
    s.hand['left'].orientation.z, s.hand['left'].orientation.w = qz, qw
    assert s.goto_posture('prep', PREP)
    assert list(s.sent[1][2]) == ['right']


def test_a_route_waypoint_stopped_short_is_passed_over():
    """A route leg that stops short (no halt) does not end the route; the last leg decides."""
    s = FakeSkills([(False, True), (True, False), (False, True),
                    (False, False), (True, False), (True, False)])
    s._last_blocked_at, s.known = (0.3, 0.2, 0.05), 'red block'
    assert s.goto_posture('prep', PREP)
    assert s.sent[-1][0] == "posture 'prep' route 3/3"
