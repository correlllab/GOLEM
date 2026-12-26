"""Test that a step tells a map with nothing near from no map: refused before, ended during."""

import math
from types import SimpleNamespace

from custom_ros_messages.action import SkillStep
from golem_skills.skills.step import MAP_WAIT_SEC, STEP_PARAMS, StepSkill
import numpy as np
import pytest
from test_step import _run, StubNode

R = SkillStep.Result
LIMIT = STEP_PARAMS['step_map_max_age'][0]
NOW = 100.0


def _fault(points=((3.0, 0.0, 0.5),), arrived=NOW, place=(((0.0, 0.0, 0.0), 0.0), None),
           limit=LIMIT):
    """Return _step_map_fault with a map of `points` (None: no map) that came at `arrived`."""
    node = SimpleNamespace(
        _step_map=None if points is None else ('map', np.reshape(points, (-1, 3))),
        _step_map_at=arrived, robot_now=lambda: NOW, _step_base_pose=lambda frame: place)
    return StepSkill._step_map_fault(node, SimpleNamespace(map_max_age=limit))


# --- what a map tells --------------------------------------------------------------


@pytest.mark.parametrize('points', [((3.0, 0.0, 0.5),), ()])
def test_a_fresh_map_tells_what_is_near_even_with_nothing_in_it(points):
    """Open space is free: an empty map that has just come is no fault."""
    assert _fault(points) is None


@pytest.mark.parametrize('case, text', [
    ({'points': None, 'arrived': -math.inf}, 'no map has arrived'),
    ({'arrived': NOW - LIMIT - 0.1}, '2.1 s ago'),
    ({'place': (None, 'no map -> base_footprint TF')}, 'no place in the map'),
    ({'place': (((0.0, 0.0, 0.0), LIMIT + 0.1), None)}, '2.1 s old')])
def test_what_hides_the_surroundings_is_named(case, text):
    """No map, an old one, no transform and an old one are each told, and 0 asks for none."""
    assert text in _fault(**case)
    assert _fault(**case, limit=0.0) is None


def test_an_arrival_is_timed_in_robot_time(monkeypatch):
    """A map counts from when it came, not from its stamp."""
    monkeypatch.setattr('golem_skills.skills.step.point_cloud2.read_points_numpy',
                        lambda *_a, **_k: np.zeros((0, 3)))
    node = SimpleNamespace(robot_now=lambda: NOW)
    StepSkill._step_on_map(node, SimpleNamespace(header=SimpleNamespace(frame_id='map')))
    assert node._step_map_at == NOW and node._step_map[0] == 'map'


# --- the skill ---------------------------------------------------------------------


@pytest.mark.parametrize('goal', [{'dx': -0.3}, {'dy': 0.2}, {'dyaw': 0.4}, {'dx': 2.0}])
def test_no_step_starts_without_a_map(goal):
    """Every direction, and a leg of Nav2's, is refused; nothing moves, the arms neither."""
    node = StubNode()
    node.map_fault = 'no map has arrived'
    node._step_arms_at_prep = lambda: pytest.fail('the arms were asked for')
    result, _ = _run(node, **goal)
    assert result.outcome == R.REFUSED and 'no map has arrived' in result.message
    assert set(node.sent) <= {(0.0, 0.0, 0.0)} and node.pose == [0.0, 0.0, 0.0]


def test_a_map_that_comes_within_the_wait_is_enough():
    """A node that has just started waits a moment for the latched map, then steps."""
    node = StubNode()
    node.map_fault = 'no map has arrived'
    node.hooks.append(lambda n: setattr(n, 'map_fault', None)
                      if n.t > 100.0 + MAP_WAIT_SEC / 2 else None)
    assert _run(node, dx=-0.2)[0].outcome == R.REACHED


def test_a_map_lost_while_the_arms_moved_is_noticed():
    """The map is asked for again after the move to prep."""
    node = StubNode()
    node.robot.prep_posture = None
    node._step_arms_at_prep = lambda: False

    def lose(*_a, **_k):
        node.map_fault = 'the last map arrived 9.0 s ago'
        return True
    node.goto_posture = lose
    result, _ = _run(node, dx=-0.3)
    assert result.outcome == R.REFUSED and '9.0 s ago' in result.message
    assert set(node.sent) <= {(0.0, 0.0, 0.0)}


def test_a_map_lost_on_the_way_ends_on_zero_velocity():
    """The step ends HALTED where it is."""
    node = StubNode()
    node.hooks.append(lambda n: setattr(n, 'map_fault', 'the last map arrived 2.1 s ago')
                      if n.pose[0] < -0.1 else None)
    result, _ = _run(node, dx=-0.45)
    assert result.outcome == R.HALTED and 'cannot see what is near' in result.message
    assert -0.25 < node.pose[0] < -0.1 and node.sent[-1] == (0.0, 0.0, 0.0)


def test_the_guard_steps_back_only_while_the_map_comes():
    """Too near the table it steps back; once the map is gone it stops instead."""
    node = StubNode()
    node.table_x = 1.0
    node.hooks.append(lambda n: setattr(n, 'table_x', min(n.table_x, n.pose[0] + 0.02))
                      if n.pose[1] > 0.05 else None)
    node.hooks.append(lambda n: setattr(n, 'map_fault', 'the last map arrived 2.1 s ago')
                      if n.pose[0] < -0.01 else None)
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.HALTED and node.sent[-1] == (0.0, 0.0, 0.0)
    assert any(vx < 0.0 for vx, _, _ in node.sent) and node.pose[0] > -0.06


def test_a_recovery_walk_that_has_begun_goes_on_without_a_map():
    """SAFETY: from a marginal stance a stop is the greater danger; any other walk ends."""
    node = StubNode()
    cfg = node._step_config()
    node.map_fault = 'no map has arrived'
    node._step_recovery = True
    node._step_guard(None, cfg)
    node._step_recovery = False
    with pytest.raises(Exception, match='cannot see what is near'):
        node._step_guard(None, cfg)
