"""Test the way of a step: the sweep of the body outline, and the step skill that asks it."""

import math
from types import SimpleNamespace

from custom_ros_messages.action import SkillStep
from geometry_msgs.msg import TransformStamped
from golem_skills.robots import G1, H12
from golem_skills.skills.step import drift_ways, nearest_edge_ahead, StepSkill
from golem_skills.step_way import (
    arm_balls, arms_outline, cell_in_the_way, hand_radius, HELD_UNKNOWN_M, Outline, poses_along)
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


# --- the hands ---------------------------------------------------------------------


def _reaching(z, radius=H12.hand_size, side=-1.0):
    """Return the balls of an arm (side 1.0: the left) whose hand is held out at height z."""
    return arm_balls([(0.0, 0.2 * side, 1.4), (0.05, 0.3 * side, 1.15), (0.27, 0.25 * side, z),
                      (0.45, 0.25 * side, z)], H12.arm_size, radius)


def test_an_arm_is_covered_from_the_shoulder_to_the_hand():
    """No ball is farther from the next than its radius, and the last is the hand's."""
    balls = _reaching(1.2, 0.2)
    assert np.linalg.norm(np.diff(balls[:, :3], axis=0), axis=1).max() <= H12.arm_size + 1e-9
    assert balls[0] == pytest.approx((0.0, -0.2, 1.4, H12.arm_size, 0.0))
    assert balls[-1] == pytest.approx((0.45, -0.25, 1.2, 0.2, 0.0))


@pytest.mark.parametrize('z, radius, free', [
    (1.16, H12.hand_size, True), (0.95, H12.hand_size, False), (1.16, 0.25, False)])
def test_a_hand_counts_at_its_height(z, radius, free):
    """SAFETY: over a counter 0.95 m up a hand may walk, at its height or holding much not."""
    counter = _cells(0.75, 1.2, -0.6, 0.6, 0.95)
    hit = cell_in_the_way(counter, [(0.3, 0.0, 0.0)], LEGS, ARMS, 1.0,
                          balls=_reaching(z, radius))
    assert (hit is None) == free


def test_a_raised_hand_counts_above_the_head():
    """SAFETY: a wall cupboard 1.75 m up stops a hand held there, not the body below it."""
    cupboard = _cells(0.75, 1.1, -0.6, 0.6, 1.75)
    ways = [cell_in_the_way(cupboard, [(0.6, 0.0, 0.0)], LEGS, ARMS, 1.0,
                            balls=_reaching(z), top_z=1.6) for z in (1.75, 1.2)]
    assert ways[0] is not None and ways[1] is None


def _trial(edge, reach=None, blocks=0.95, z=1.07):
    """
    Return the cells of the Blocks table, its blocks up to `blocks`, and the arm over it.

    The table is `edge` m ahead. The right hand is where the sim's was as a step back was refused:
    0.45 m ahead, `z` up. `reach`: m what it holds reaches, None for an empty hand.
    """
    table = _cells(edge + 0.05, edge + 0.8, -0.55, 0.6, 0.85)
    on_it = _cells(edge + 0.05, edge + 0.2, -0.25, 0.3, blocks)
    if reach is not None:
        on_it = on_it[on_it[:, 0] < 0.38]  # behind what is held, not under it
    arm = arm_balls([(0.0, -0.2, 1.4), (0.05, -0.3, 1.15), (0.27, -0.22, z), (0.45, -0.22, z)],
                    H12.arm_size, hand_radius(H12.hand_size, reach is None, reach),
                    reach is not None)
    return np.concatenate([table, on_it]), arm


def _back(cells, arm):
    """Return the hit on a step straight back over 0.35 m."""
    return cell_in_the_way(cells, [(-0.35, 0.0, 0.0)], LEGS, ARMS, 1.0, balls=arm,
                           ball_clearance=0.05, leaves=True)


@pytest.mark.parametrize('edge', [0.16, 0.19, 0.29])
def test_a_robot_steps_back_with_an_empty_hand_over_the_table(edge):
    """The table and the blocks on it are lower than the hand, so the way back is free."""
    cells, arm = _trial(edge)
    assert _back(cells, arm) is None
    # SAFETY: what stands as high as the hand between it and the body counts all the same
    assert _back(np.concatenate([cells, [(0.20, -0.22, 1.05)]]), arm) is not None


@pytest.mark.parametrize('edge', [0.16, 0.19, 0.29])
def test_a_held_object_goes_back_over_the_table_but_not_through_what_stands_on_it(edge):
    """SAFETY: 0.2 m of object may hang into a 0.1 m block behind it; a raised hand clears it."""
    cells, arm = _trial(edge, 0.20)
    table = cells[cells[:, 2] < 0.9]
    assert _back(table, arm) is None
    assert _back(cells, arm) is not None
    assert _back(*_trial(edge, 0.20, z=1.25)) is None


def test_a_hand_over_a_table_moves_over_it_but_not_into_what_stands_on_it():
    """SAFETY: the surface under the hand is cleared, a box beside the hand's way is not."""
    table = _cells(0.35, 1.2, -0.8, 0.8, 0.85)
    arm = _trial(0.3, 0.22)[1]
    ask = dict(legs=LEGS, arms=ARMS, split_z=1.0, balls=arm)
    way = [(0.05, 0.10, 0.0)]
    assert cell_in_the_way(table, way, **ask) is None
    box = np.concatenate([table, [(0.55, 0.05, 1.05)]])
    assert cell_in_the_way(box, way, **ask) is not None


def test_the_skill_steps_back_from_the_table():
    """It walks back with an empty hand over the blocks, and says to raise a full one."""
    for reach, outcome in ((None, R.REACHED), (0.20, R.REFUSED)):
        node = StubNode()
        node.cells, node.arms = _trial(0.29, reach)
        result = _run(node, dx=-0.35)[0]
        assert result.outcome == outcome, result.message
    assert 'raise a hand' in result.message


def test_what_a_hand_already_touches_does_not_hold_it_back():
    """A hand among the cells of a counter may leave it."""
    counter = _cells(0.45, 1.2, -0.6, 0.6, 0.95)
    assert cell_in_the_way(counter, [(-0.3, 0.0, 0.0)], LEGS, ARMS, 1.0,
                           balls=_reaching(0.95)) is None


def test_a_hand_is_as_large_as_what_it_may_hold():
    """SAFETY: nobody's measure counts as large, a small object no less than the hand."""
    assert hand_radius(0.11, True, None) == H12.hand_size
    assert hand_radius(0.11, False, None) == H12.hand_size + HELD_UNKNOWN_M
    assert hand_radius(0.11, False, 0.02) == H12.hand_size
    assert hand_radius(0.11, False, 0.30) > 0.30


# --- the skill ---------------------------------------------------------------------


def _counter_ahead(x):
    """Return the cells of a wall cupboard at the hands' height, x m ahead."""
    return _cells(x, x + 0.4, -0.6, 0.6, 1.15)


@pytest.mark.parametrize('dyaw', [0.8, -0.8])
def test_a_large_turn_with_the_arms_out_needs_room_to_drift(dyaw):
    """SAFETY: near furniture it is refused and says to step away; farther off it is done."""
    def turn(x):
        node = StubNode()
        node.arms = np.concatenate([_reaching(1.15, side=side) for side in (1.0, -1.0)])
        node.cells = _counter_ahead(x)
        return _run(node, dyaw=dyaw)[0], node
    # clear of the turn on the spot (the hand reaches 0.63 m), not of one that drifts
    result, node = turn(0.75)
    assert result.outcome == R.REFUSED and 'step away' in result.message
    assert set(node.sent) <= {(0.0, 0.0, 0.0)}
    assert turn(1.2)[0].outcome != R.REFUSED


@pytest.mark.parametrize('dyaw', [0.9, -0.9])
def test_a_large_turn_at_a_table_needs_the_hips_room(dyaw):
    """SAFETY: at 0.50 m, where the sim's turn brought a hip to the table, it is refused."""
    def turn(x, room=0.32):
        node = StubNode()
        node.params['step_turn_room'] = room
        node.cells = _cells(x, x + 0.6, -0.8, 0.8, 0.85)
        return _run(node, dyaw=dyaw)[0].outcome
    assert turn(0.50) == R.REFUSED
    assert turn(0.50, room=0.0) != R.REFUSED and turn(0.75) != R.REFUSED


@pytest.mark.parametrize('side', [1.0, -1.0])
def test_a_large_turn_needs_room_beside_and_behind(side):
    """SAFETY: which way a policy drifts is not known, so a wall counts on every side."""
    for wall in (_cells(-0.4, 0.4, 0.65, 0.7, 1.2) * [1.0, side, 1.0],
                 _cells(-0.55, -0.5, -0.4, 0.4, 0.5)):
        for room in (0.0, 0.32):
            node = StubNode()
            node.params['step_turn_room'], node.cells = room, wall
            assert (_run(node, dyaw=0.8 * side)[0].outcome == R.REFUSED) == (room > 0.0)


@pytest.mark.parametrize('dyaw', [0.3, -0.3])
def test_a_small_turn_of_the_stance_at_a_table_is_done(dyaw):
    """0.3 rad with the table 0.25 m ahead, as a stance is corrected, is not held to the room."""
    node = StubNode()
    node.cells = _cells(0.25, 0.85, -0.8, 0.8, 0.85)
    assert _run(node, dyaw=dyaw)[0].outcome != R.REFUSED


@pytest.mark.parametrize('dy', [0.2, -0.2])
def test_a_side_step_needs_room_ahead(dy):
    """SAFETY: 0.13 m before a table, where the sim's drifted into it, a side step is refused."""
    def side(x):
        node = StubNode()
        node.cells = _cells(x, x + 0.6, -0.8, 0.8, 0.85)
        return _run(node, dy=dy)[0]
    near = side(0.13)
    assert near.outcome == R.REFUSED and 'step away' in near.message
    assert side(0.26).outcome != R.REFUSED


def test_the_drift_goes_to_every_side_of_a_large_turn():
    """Its ways end step_turn_room round the start; a small turn and a walk have none."""
    cfg = StubNode()._step_config()
    ends = np.array([way[-1] for way in drift_ways(0.0, 0.0, 0.9, cfg)])
    assert np.hypot(ends[:, 0], ends[:, 1]) == pytest.approx(cfg.turn_room)
    assert ends[:, :2].min() == pytest.approx(-cfg.turn_room)
    assert ends[:, :2].max() == pytest.approx(cfg.turn_room) and set(ends[:, 2]) == {0.9}
    assert drift_ways(0.0, 0.0, 0.3, cfg) == [] and drift_ways(-0.4, 0.1, 0.0, cfg) == []


def test_a_small_turn_needs_no_room_for_a_creep():
    """A yaw within step_lmg_turn_first is no turn in place."""
    node = StubNode()
    node.arms, node.cells = _reaching(1.15), _counter_ahead(0.75)
    small = 0.8 * node.params['step_lmg_turn_first']
    assert _run(node, dyaw=small)[0].outcome != R.REFUSED


def test_no_step_starts_while_an_arm_is_nowhere():
    """SAFETY: without the transforms of an arm it is not known what it would come to."""
    node = StubNode()
    node.arms = None
    result, _ = _run(node, dx=-0.2)
    assert result.outcome == R.REFUSED and 'place of an arm' in result.message
    assert set(node.sent) <= {(0.0, 0.0, 0.0)}


def test_an_arm_lost_on_the_way_counts_where_it_was():
    """SAFETY: the guard goes on with the last known arms."""
    node = StubNode()
    node._step_balls, node.arms = _reaching(1.15), None
    node.cells = _counter_ahead(0.75)
    way = StepSkill._step_way(node, node._step_config(), 0.0)
    assert way((0.3, 0.0, 0.0)) is not None and way((-0.3, 0.0, 0.0)) is None


def _arm_node(profile=H12, empty=True, reach=None, held=None, lost=()):
    """
    Return what _step_arms reads: arms straight ahead, what the memory and the grippers say.

    SAFETY: not the measured floor: the arms are kept over base_footprint, as the camera sees.
    """
    places = {'shoulder_pitch_link': (0.0, 0.2, 1.4), 'elbow_link': (0.1, 0.3, 1.1),
              'wrist_pitch_link': (0.3, 0.25, 1.1), 'grasp_frame': (0.5, 0.25, 1.1)}

    def lookup(_to, frame, _time):
        if frame in lost:
            raise TransformException('unknown')
        arm, name = frame.split('_', 1)
        t = TransformStamped()
        x, y, z = places[name]
        t.transform.translation.x, t.transform.translation.z = x, z
        t.transform.translation.y = y if arm == 'left' else -y
        return t
    node = SimpleNamespace(
        tf_buffer=SimpleNamespace(lookup_transform=lookup), _step_balls=None,
        robot=profile,
        object_memory=SimpleNamespace(held_by=lambda arm: held if arm == 'right' else None,
                                      held_reach=lambda arm: reach if arm == 'right' else None),
        _hand_empty=lambda arm: empty or arm == 'left')
    node._hand_extent = lambda arm: StepSkill._hand_extent(node, arm)
    node._hand_full = lambda arm: StepSkill._hand_full(node, arm)
    return node


@pytest.mark.parametrize('kw, radius', [
    ({}, H12.hand_size), ({'empty': False}, H12.hand_size + HELD_UNKNOWN_M),
    ({'held': 'pan', 'empty': True}, H12.hand_size + HELD_UNKNOWN_M),
    ({'held': 'pan', 'empty': False, 'reach': 0.3}, 0.33)])
def test_the_arms_are_read_with_what_they_hold(kw, radius):
    """Both arms are there; the right hand is as large as the memory or its gripper says."""
    node = _arm_node(**kw)
    balls = StepSkill._step_arms(node)
    hands = balls[np.isclose(balls[:, 0], 0.5)]
    assert hands[hands[:, 1] > 0.0][0] == pytest.approx((0.5, 0.25, 1.1, H12.hand_size, 0.0))
    assert hands[hands[:, 1] < 0.0][0] == pytest.approx(
        (0.5, -0.25, 1.1, radius, radius if kw else 0.0))
    assert node._step_balls is balls


def test_nav2s_outline_is_told_what_each_hand_holds():
    """A sphere in each hand's own frame, as wide as the step counts the hand."""
    node, sent = _arm_node(held='pan', empty=False, reach=0.3), {}
    node._hand_extent_pubs = {arm: SimpleNamespace(publish=lambda msg, arm=arm: sent.update(
        {arm: msg})) for arm in ('left', 'right')}
    StepSkill._publish_hand_extents(node)
    assert sent['right'].header.frame_id == 'right_grasp_frame'
    assert sent['right'].scale.x == pytest.approx(0.66)
    assert sent['left'].scale.x == pytest.approx(2 * H12.hand_size)


def test_a_g1s_arms_count_with_its_own_sizes():
    """Its frames have the same names; a Dex3 hand that nobody can call empty counts as full."""
    balls = StepSkill._step_arms(_arm_node(G1, empty=False))
    assert balls[0, 3] == G1.arm_size and balls[-1, 3] == G1.hand_size + HELD_UNKNOWN_M
    assert balls[-1, 4] == balls[-1, 3]


def test_an_unknown_link_leaves_the_last_arms():
    """One missing transform makes the arms unknown and keeps what was known."""
    node = _arm_node(lost=('left_wrist_pitch_link',))
    node._step_balls = before = _reaching(1.2)
    assert StepSkill._step_arms(node) is None and node._step_balls is before


def test_the_camera_does_not_take_a_held_object_for_an_edge():
    """Points within the hand's ball are left out, a table past it is not."""
    held = np.array([[0.45, -0.25, 0.95]]) + np.random.default_rng(0).uniform(-.1, .1, (400, 3))
    xs, ys = np.meshgrid(np.arange(0.8, 1.2, 0.01), np.arange(-0.4, 0.4, 0.01))
    top = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.75)], axis=1)
    cfg = StubNode()._step_config()
    edge = nearest_edge_ahead(np.concatenate([held, top]), _reaching(1.0, 0.2), 0.0, cfg)
    assert edge == pytest.approx(0.8, abs=0.03)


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
    node.params['step_turn_room'] = 0.0
    # the edge stays clear of a turn on the spot, not of one that drifts on
    node.cells = _cells(edge, 0.9, -0.6, 0.6, 0.85)
    assert _run(node, dx=-0.3, dyaw=dyaw)[0].outcome == R.REACHED
    node = StubNode()
    node.cells = _cells(edge, 0.9, -0.6, 0.6, 0.85)
    node.params.update(step_turn_room=0.0, step_profile='lmg',
                       step_lmg_coast_turn_left=[0.11, -0.08, 0.07],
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
                           _step_map=('map', np.array([[1.0, 0.0, 0.8]])),
                           _step_over_floor=lambda points: points)
    here, there = StepSkill._step_map_cells(node)
    assert here[0] == pytest.approx((0.0, 0.0, 0.8)) and there[0] == pytest.approx((1.0, 0.0, 0.8))
    assert StepSkill._step_elbows(node) == [(-0.2, 0.33), None]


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
