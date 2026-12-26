"""Test the way of a step: the pure sweep of the body's outline, and the step skill that asks it."""

import math

from custom_ros_messages.action import SkillStep
from golem_skills.step_way import arms_outline, cell_in_the_way, Outline, poses_along
import numpy as np
import pytest
from test_step import _cells, _run, StubNode

R = SkillStep.Result
LEGS = Outline(0.11, 0.15, 0.25, 0.25)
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
    """From 0.10 m before a table a step back is free, one along it or toward it is not."""
    table = _cells(0.10, 0.7, -0.6, 0.6, 0.75)
    assert _hit(table, (-0.3, 0.0, 0.0)) is None
    assert _hit(table, (0.0, 0.2, 0.0)) is not None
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
    x, y, z = _hit([(-0.6, 0.0, 0.5), (-0.4, 0.1, 1.3)], (-0.5, 0.0, 0.0))
    assert (x, y, z) == pytest.approx((-0.4, 0.1, 1.3))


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
