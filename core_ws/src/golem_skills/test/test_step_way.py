"""Test the way of a step: the sweep of the body outline, and the step skill that asks it."""

import math
from types import SimpleNamespace

from custom_ros_messages.action import SkillStep
from geometry_msgs.msg import TransformStamped
from golem_skills.skills.step import StepSkill
from golem_skills.step_way import arms_outline, cell_in_the_way, Outline, poses_along
import numpy as np
import pytest
from test_step import _after_first_stop, _cells, _coasting_node, _run, StubNode
from tf2_ros import TransformException

R = SkillStep.Result
LEGS = Outline(0.08, 0.15, 0.25, 0.25)
ARMS = arms_outline(0.11, 0.28, 0.55, ((-0.21, 0.32), (-0.21, -0.32)), 0.07)


def _hit(cells, *way, legs=LEGS, arms=ARMS):
    """Return cell_in_the_way of `cells` with the two parts split at 1 m."""
    return cell_in_the_way(np.array(cells, dtype=float), way, legs, arms, 1.0)


def _person(x, y):
    """Return the cells of a person 0.3 m wide standing at (x, y)."""
    return np.concatenate([_cells(x - 0.15, x + 0.15, y - 0.15, y + 0.15, z)
                           for z in np.arange(0.15, 1.6, 0.1)])


# --- the sweep ---------------------------------------------------------------------


def test_a_way_ends_at_each_of_its_points():
    """The poses begin at the start and pass through every point, close together."""
    poses = poses_along([(-0.3, 0.2, 0.0), (-0.3, 0.2, 0.5)])
    assert poses[0] == pytest.approx((0.0, 0.0, 0.0)) and poses[-1] == pytest.approx(
        (-0.3, 0.2, 0.5))
    assert any(p == pytest.approx((-0.3, 0.2, 0.0)) for p in poses)
    steps = np.diff(poses, axis=0)
    assert np.hypot(steps[:, 0], steps[:, 1]).max() <= 0.0201 and steps[:, 2].max() <= 0.0501


@pytest.mark.parametrize('goal, free', [
    ((-0.4, 0.3, 0.0), False), ((-0.4, 0.0, 0.0), True), ((0.0, 0.3, 0.0), True),
    ((-0.4, -0.3, 0.0), True)])
def test_only_the_diagonal_comes_to_what_stands_diagonally_behind(goal, free):
    """A chair behind to the left is beside neither direction alone, but on the way of both."""
    chair = _cells(-0.70, -0.35, 0.35, 0.65, 0.45)
    assert (_hit(chair, goal) is None) == free


def test_what_the_body_only_leaves_behind_blocks_nothing():
    """From 0.10 m before a table a step back or along it is free, one toward it is not."""
    table = _cells(0.10, 0.7, -0.6, 0.6, 0.75)
    assert _hit(table, (-0.3, 0.0, 0.0)) is None
    assert _hit(table, (0.0, 0.2, 0.0)) is None
    assert _hit(table, (0.05, 0.0, 0.0)) is not None


def test_a_side_step_at_the_table_is_free():
    """At the 0.17 m an approach may end at, turned a little, the table holds no side step."""
    c, s = math.cos(0.05), math.sin(0.05)
    table = _cells(0.17, 0.8, -0.8, 0.8, 0.85) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    assert _hit(table, (0.0, 0.3, 0.0)) is None and _hit(table, (0.0, -0.3, 0.0)) is None


def test_a_turn_sweeps_the_corners():
    """A post beside the shoulder is clear standing, but the elbow behind turns into it."""
    post = [(0.10, 0.42, 1.2)]
    assert _hit(post, (0.0, 0.0, 0.05)) is None
    assert _hit(post, (0.0, 0.0, -0.8)) is not None


@pytest.mark.parametrize('elbow, free', [((-0.21, 0.32), True), ((-0.05, 0.50), False),
                                         (None, False)])
def test_the_arms_are_as_wide_as_the_elbow_stands(elbow, free):
    """A wall 0.65 m to the left leaves 0.15 m beside a near elbow, none beside a far one."""
    arms = arms_outline(0.11, 0.28, 0.55, (elbow, (-0.21, -0.32)), 0.07)
    wall = _cells(-0.4, 0.4, 0.65, 0.7, 1.2)
    assert (_hit(wall, (0.0, 0.15, 0.0), arms=arms) is None) == free


def test_the_first_cell_on_the_way_is_named():
    """Of two things in the way the one the body comes to first is returned."""
    hit = _hit([(-0.6, 0.0, 0.5), (-0.4, 0.1, 1.3)], (-0.5, 0.0, 0.0))
    assert hit.cell == pytest.approx((-0.4, 0.1, 1.3))
    # and the way is free up to there: the elbow reaches 0.28 m behind
    assert hit.free == pytest.approx((-0.12, 0.0, 0.0), abs=0.021)


# --- the skill ---------------------------------------------------------------------


@pytest.mark.parametrize('goal', [{'dx': -0.38, 'dy': 0.28}, {'dx': -0.48, 'dy': 0.12}])
def test_a_diagonal_step_into_a_person_is_refused(goal):
    """Nothing moves, and the message says where the person is and what may be free."""
    node = StubNode()
    node.cells = _person(-0.55, 0.45)
    result, _ = _run(node, **goal)
    assert result.outcome == R.REFUSED and 'behind' in result.message
    assert 'to the left' in result.message and 'one direction after the other' in result.message
    assert set(node.sent) <= {(0.0, 0.0, 0.0)}


@pytest.mark.parametrize('goal, wall', [
    ({'dy': 0.30}, _cells(-0.4, 0.4, 0.60, 0.7, 1.2)),
    ({'dx': -0.40}, _cells(-0.70, -0.55, -0.4, 0.4, 1.2))])
def test_a_straight_step_ends_where_its_way_is_free(goal, wall):
    """Beside and behind too a step past what stands there is cut, not refused."""
    node = StubNode()
    node.cells = wall
    result, _ = _run(node, **goal)
    assert result.outcome == R.REACHED and 'the way of' in result.message
    moved = math.hypot(*node.pose[:2])
    assert 0.05 < moved < 0.25 and node.sent[-1] == (0.0, 0.0, 0.0)


@pytest.mark.parametrize('dyaw, edge', [(0.8, 0.31), (-0.8, 0.25)])
def test_a_turn_before_the_walk_is_checked_with_its_drift(dyaw, edge):
    """SAFETY: with the coasts known a step turns first, in place, and its stop drifts ahead."""
    node = StubNode()
    # the edge stays clear of a turn on the spot, not of one that drifts on
    node.cells = _cells(edge, 0.9, -0.6, 0.6, 0.85)
    assert _run(node, dx=-0.3, dyaw=dyaw)[0].outcome == R.REACHED
    node = StubNode()
    node.cells = _cells(edge, 0.9, -0.6, 0.6, 0.85)
    node.params.update(step_profile='lmg', step_lmg_coast_turn_left=[0.11, -0.08, 0.07],
                       step_lmg_coast_turn_right=[0.10, -0.08, -0.23])
    result, _ = _run(node, dx=-0.3, dyaw=dyaw)
    assert result.outcome == R.REFUSED and 'ahead' in result.message
    assert set(node.sent) <= {(0.0, 0.0, 0.0)}


@pytest.mark.parametrize('twist', [0.25, -0.25])
def test_an_approach_that_lands_twisted_at_a_mapped_table_is_walked_again(twist):
    """No turn is made at the table, so the drift of one must not end the approach there."""
    node = _coasting_node(True)
    node.table_x = 0.9
    node.cells = _cells(0.9, 1.5, -0.6, 0.6, 0.85)
    node.params.update({'step_lin_tol': 0.08, 'step_ang_tol': 0.15, 'step_lmg_creep_tol': 0.03})
    node.hooks.append(_after_first_stop(0.07, 0.0, twist))
    seen = []
    node.hooks.append(lambda n: seen.append(n.pose[0]))
    result, _ = _run(node, dx=0.7)
    assert result.outcome == R.REACHED, result.message
    top = next(i for i, x in enumerate(seen) if x > 0.6)
    assert min(seen[top:]) < 0.5 and abs(node.pose[2]) <= 0.15


def test_an_aimed_walk_is_held_to_the_way():
    """_step_clear refuses a landing whose way leads into somebody the corridors do not see."""
    node = StubNode()
    cfg = node._step_config()
    goal = (-0.38, 0.28, 0.0)
    assert node._step_clear(cfg, 0.0)(goal)
    node.cells = _person(-0.55, 0.45)
    assert not node._step_clear(cfg, 0.0)(goal)


def test_nothing_mapped_stops_a_recovery_walk_that_has_begun():
    """SAFETY: a stop in a marginal stance is the greater danger; only the table ahead counts."""
    node = StubNode()
    node.cells = np.zeros((0, 3))
    cfg = node._step_config()
    node._step_target = (-0.3, 0.0, 0.0)
    node.cells = _person(-0.45, 0.0)
    node._step_recovery = True
    node._step_guard(None, cfg)
    node._step_recovery = False
    with pytest.raises(Exception, match='in the way'):
        node._step_guard(None, cfg)


def test_cells_and_elbows_are_read_where_they_are_now():
    """The map's cells come into the base's frame, and an elbow without a transform is None."""
    def transform(x, y, yaw=0.0):
        t = TransformStamped().transform
        t.translation.x, t.translation.y = x, y
        t.rotation.z, t.rotation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        return SimpleNamespace(transform=t)

    def lookup(_to, frame, _time):
        if frame == 'right_elbow_link':
            raise TransformException('unknown')
        return {'map': transform(0.0, -1.0, math.pi / 2.0),
                'left_elbow_link': transform(-0.2, 0.33)}[frame]
    node = SimpleNamespace(tf_buffer=SimpleNamespace(lookup_transform=lookup),
                           _step_map=('map', np.array([[1.0, 0.0, 0.8]])))
    here, there = StepSkill._step_map_cells(node)
    assert here[0] == pytest.approx((0.0, 0.0, 0.8)) and there[0] == pytest.approx((1.0, 0.0, 0.8))
    assert StepSkill._step_elbows(node) == [(-0.2, 0.33), None]


def test_a_refusal_logs_every_cell_in_the_way(monkeypatch):
    """The message names the first cell; the log all, so a second thing behind it is seen too."""
    node, said = StubNode(), []
    monkeypatch.setattr(node, 'get_logger', lambda: SimpleNamespace(
        info=said.append, warn=said.append, warning=said.append, error=said.append))
    hand, edge, clear = (0.24, 0.27, 1.15), (0.12, 0.20, 0.85), (0.90, 0.90, 1.15)
    node.cells = [hand, edge, clear]
    result, _ = _run(node, dyaw=-0.8)
    assert result.outcome == R.REFUSED and 'no room on the way' in result.message
    line = next(text for text in said if 'mapped cells in the way' in text)
    assert line.startswith('step: 2 mapped cells')
    assert '0.24 0.27 1.15' in line and '0.12 0.20 0.85' in line and '0.90 0.90' not in line


def test_without_step_way_check_the_step_walks_as_before():
    """The parameter turns the check off."""
    node = StubNode()
    node.params['step_way_check'] = False
    node.cells = _person(-0.55, 0.45)
    assert _run(node, dx=-0.38, dy=0.28)[0].outcome == R.REACHED


def test_a_free_diagonal_step_is_walked():
    """The same step with the person on the other side is reached."""
    node = StubNode()
    node.cells = _person(-0.55, -0.6)
    assert _run(node, dx=-0.3, dy=0.25)[0].outcome == R.REACHED


def test_somebody_who_comes_into_the_way_ends_the_step():
    """The rest of the way is watched while the base walks."""
    node = StubNode()
    node.cells = np.zeros((0, 3))
    node.hooks.append(lambda n: setattr(n, 'cells', _person(-0.70, 0.0))
                      if n.pose[0] < -0.05 else None)
    result, _ = _run(node, dx=-0.45)
    assert result.outcome == R.BLOCKED and 'in the way' in result.message
    assert node.pose[0] > -0.25 and node.sent[-1] == (0.0, 0.0, 0.0)


@pytest.mark.parametrize('behind', [False, True])
def test_the_guard_walks_no_step_back_into_somebody(behind):
    """Too near the table it steps back, but only where nobody stands behind."""
    node = StubNode()
    node.table_x = 1.0
    node.cells = _person(-0.35, 0.0) if behind else np.zeros((0, 3))
    node.hooks.append(lambda n: setattr(n, 'table_x', min(n.table_x, n.pose[0] + 0.05))
                      if n.pose[1] > 0.05 else None)
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.BLOCKED
    assert ('no step back' in result.message) == behind
    assert any(vx < 0.0 for vx, _, _ in node.sent) != behind


def test_a_step_away_from_the_table_is_free_wherever_the_body_starts():
    """A cell inside the outline at the start, as a table's edge at 0.10 m, holds nothing back."""
    node = StubNode()
    node.cells = _cells(0.10, 0.7, -0.6, 0.6, 0.85)
    assert _run(node, dx=-0.3)[0].outcome == R.REACHED
    assert math.hypot(*node.pose[:2]) > 0.25
