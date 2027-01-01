"""
Test how a grasp picks its top_down approach: the margin ranking, the model's margin, the executor.

The ReachModel tests build golem_upper_ik's H1-2 model (~15 s) once; the rest need no model
and no ROS graph.
"""

from types import SimpleNamespace

import re

import numpy as np
import pytest

from golem_skills.grasp_synthesis import METHODS
from golem_skills.grasp_synthesis.common import SynthesisInput
from golem_skills.perception_utils import approach_pose, matrix_to_pose, pose_to_matrix
from golem_skills.reach_model import HAND_HIT_POINTS, ReachModel, ReachResult, hand_hits
from golem_skills.skills.grasp import (APPROACH_BACK_M, CONTACT_OFFSET, LIFT_HEIGHT, GraspSkill,
                                       approach_waypoints, ranked_approach_waypoints)
from golem_skills.skills.grasp_reach import MARGIN_ENOUGH_RAD, closest_miss, pick_by_margin
from golem_skills.grasp_synthesis.top_down import top_down_pose


def ok(margin, joint='right_wrist_pitch_joint'):
    """Return a passing ReachResult with `margin` rad at `joint`."""
    return ReachResult(None, margin, joint)


def miss(lin):
    """Return an IK failure `lin` m short."""
    return ReachResult(f'the IK stops {lin * 1000:.0f} mm short', residual=(lin, 0.0))


SCENE = ReachResult('the hand would be in the scene at the pre-grasp (40 points)')


def run(results):
    """Return pick_by_margin over `results` and the indices it assessed."""
    asked = []

    def assess(i):
        """Return the canned result of candidate i."""
        asked.append(i)
        return results[i]
    order, got = pick_by_margin(assess, len(results))
    return order, got, asked


def test_the_first_with_enough_margin_ends_the_walk():
    """Checks stop at the first candidate clear by MARGIN_ENOUGH_RAD; it comes first."""
    order, _, asked = run([miss(0.05), ok(0.04), ok(MARGIN_ENOUGH_RAD + 0.01), ok(0.5)])
    assert asked == [0, 1, 2]
    assert order == [2, 1]


def test_without_enough_margin_every_candidate_is_checked_and_the_most_wins():
    """With no candidate clear enough, all are checked and ranked by margin."""
    order, _, asked = run([ok(0.02), SCENE, ok(0.08), miss(0.03), ok(0.05)])
    assert asked == [0, 1, 2, 3, 4]
    assert order == [2, 4, 0]


def test_unreachable_and_scene_hitting_candidates_are_skipped():
    """No passing candidate gives an empty order; the closest IK miss is named."""
    order, got, _ = run([SCENE, miss(0.04), miss(0.012), SCENE])
    assert order == []
    assert closest_miss(got) == 2
    assert closest_miss({0: SCENE}) is None


def test_a_check_that_cannot_run_stops_the_ranking():
    """An unavailable check returns None, so the executor goes on unchecked."""
    order, _, asked = run([ok(0.01), None, ok(0.5)])
    assert order is None and asked == [0, 1]


def test_the_ranked_waypoints_end_with_the_lift_and_judge_contact_and_top():
    """The ranked check is the approach then the lift; the margin is read at contact and top."""
    cur = top_down_pose((0.25, -0.20, -0.05))
    g = top_down_pose((0.30, -0.20, -0.20), 60.0, 30.0)
    contact = approach_pose(g, -CONTACT_OFFSET)
    wps, at = ranked_approach_waypoints(cur, approach_pose(g, -0.10), contact)
    n = len(approach_waypoints(cur, approach_pose(g, -0.10), contact))
    assert at == (n - 1, len(wps) - 1)
    top = pose_to_matrix(wps[-1][0])
    np.testing.assert_allclose(top[:3, 3], pose_to_matrix(contact)[:3, 3] + [0, 0, LIFT_HEIGHT])
    assert wps[-1][2] is not None and not wps[-1][3]


def test_a_yawed_hand_whose_finger_meets_a_neighbour_is_in_the_scene():
    """A cube where the turned jaws' open finger sits is a scene hit; at yaw 0 it is clear."""
    rng = np.random.default_rng(0)
    cube = (rng.random((3000, 3)) - 0.5) * 0.05
    target = np.array([0.30, -0.20, -0.21])
    straight = pose_to_matrix(top_down_pose(target, 50.0, 0.0))
    turned = pose_to_matrix(top_down_pose(target, 50.0, -45.0))
    # m, the open finger's middle in the grasp frame (reach_model.HAND_BOXES_M['magpie'])
    finger = turned[:3, :3] @ [0.081, 0.0, 0.09] + turned[:3, 3]
    neighbour = cube + finger
    assert hand_hits(neighbour, straight, 'magpie') < HAND_HIT_POINTS
    assert hand_hits(neighbour, turned, 'magpie') >= HAND_HIT_POINTS


@pytest.fixture(scope='module')
def reach():
    """Return the H1-2's ReachModel and body q with the arms at 'prep'."""
    model = ReachModel('h12')
    q = np.zeros(model.model.num_motor)
    q[model.model.reduced_mask] = model.profile.named_configs['prep']
    return model, q


def test_the_margin_is_the_arm_joint_nearest_its_limit(reach):
    """At 'prep' with a wrist pitch set 0.03 rad inside its limit, that joint is the margin."""
    model, q = reach
    mr = model.model.model_body_reduced
    j = list(mr.names).index('right_wrist_pitch_joint')
    i = mr.joints[j].idx_q
    q = q.copy()
    body = np.flatnonzero(model.model.reduced_mask)
    q[body[i]] = mr.upperPositionLimit[i] - 0.03
    model.start(q)
    m, joint = model.joint_margin('right')
    assert joint == 'right_wrist_pitch_joint'
    assert m == pytest.approx(0.03, abs=1e-6)
    # the left arm's margin ignores the right arm's joints
    assert model.joint_margin('left')[1].startswith('left_')


def test_assess_reports_the_margin_and_check_keeps_its_answer(reach):
    """The assessment gives a margin after a reached waypoint; check still answers as before."""
    model, q = reach
    frame = 'left_graspgenx_frame'
    model.start(q)
    here = model.frame_pose(frame)
    r = model.assess(q, frame, [(here, 'pre-grasp', (0.025, 0.1), False)], None, (0,))
    assert r.why is None and r.joint.startswith('left_') and r.margin > 0.0
    far = here.copy()
    far[0, 3] += 1.0
    r = model.assess(q, frame, [(far, 'pre-grasp', (0.025, 0.1), False)], None, (0,))
    assert r.why is not None and r.margin is None and r.residual[0] > 0.025
    assert model.check(q, frame, [(far, 'pre-grasp', (0.025, 0.1), False)], None) == r.why


class _Log:
    """Collect log lines."""

    def __init__(self):
        """Start with no lines."""
        self.lines = []

    def info(self, msg):
        """Collect an info line."""
        self.lines.append(msg)

    warn = error = info


class _Node:
    """Stand in for the skills node: canned reach results per (pitch, yaw), a logger."""

    _rank_by_margin = GraspSkill._rank_by_margin
    _search_step = GraspSkill._search_step

    def walkable_steps(self, steps):
        """Walk every step."""
        return steps

    def __init__(self, results):
        """Answer reach_assess from `results`, {(pitch, yaw): ReachResult}, default a miss."""
        self.results = results
        self.robot = SimpleNamespace(grasp_frames={'right': 'right_graspgenx_frame'},
                                     reach_lean=())
        self.log = _Log()
        self.asked = []

    def get_logger(self):
        """Return the collecting logger."""
        return self.log

    def get_parameter(self, name):
        """Return the contact offset, or the preferred pitch (self.prefer, 0 = none)."""
        return SimpleNamespace(value=getattr(self, 'prefer', 0.0)
                               if name == 'grasp_prefer_pitch_deg' else CONTACT_OFFSET)

    def _frame_pose_in_pelvis(self, frame):
        """Return the hand at a staging-like pose."""
        return top_down_pose((0.25, -0.20, -0.05))

    def reach_assess(self, frame, waypoints, obstacles, margin_at):
        """Return the canned result for the waypoints' final approach."""
        from golem_skills.grasp_synthesis.top_down import pitch_yaw
        p, a = pitch_yaw(waypoints[margin_at[0]][0])
        key = (round(p), round(a))
        self.asked.append(key)
        return self.results.get(key, miss(0.05 + 0.001 * len(self.asked)))


def _cands(centroid=(0.38, -0.20, -0.21)):
    """Return top_down's candidates for a 4 cm cube's top face at `centroid`, right arm."""
    g = np.linspace(-0.02, 0.02, 21)
    top = np.array([(x, y, 0.02) for x in g for y in g])
    cloud = top + np.asarray(centroid) - [0.0, 0.0, 0.02]
    inp = SynthesisInput(obj='red block', arm='right', cloud=cloud, scene=None,
                         min_pitch_deg=0.0, plan_grasp=None, log=_Log(), gripper_name=None)
    cands, err = METHODS['top_down'].synthesize(inp)
    assert err is None
    return cands


def test_an_approach_square_to_the_object_wins_over_a_turned_one_with_more_margin():
    """Yaw 0 squares the jaws with the cube: it is taken at 0.04 rad over yaw +15 at 0.2."""
    node = _Node({(60, 0): ok(0.04), (60, 15): ReachResult(None, 0.2, 'right_wrist_yaw_joint')})
    cands, note, err = node._rank_by_margin('red block', 'right', _cands(), None)
    assert err is None
    assert node.asked == [(60, 0), (70, 0), (50, 0), (80, 0)]
    assert cands.labels == ['top_down-60deg-yaw+0']
    assert 'pitched 60 deg, yaw +0 deg' in note
    assert any('0 deg off the object\'s sides' in line for line in node.log.lines)


def test_the_fixed_yaws_stand_in_least_misaligned_first_above_the_margin_floor():
    """With no square approach reachable, the least turned yaw clear of the floor leads."""
    node = _Node({(60, 15): ok(0.03), (60, -15): ok(0.06), (60, 45): ok(0.4)})
    cands, note, err = node._rank_by_margin('red block', 'right', _cands(), None)
    assert err is None
    assert node.asked[:4] == [(60, 0), (70, 0), (50, 0), (80, 0)]
    assert node.asked[4:] == [(60, 15), (60, -15)]
    assert cands.labels == ['top_down-60deg-yaw-15', 'top_down-60deg-yaw+15']
    assert 'yaw -15 deg' in note


def test_the_default_approach_adds_no_note():
    """An object the default 80 deg, yaw 0 approach reaches with margin gets no note."""
    node = _Node({(80, 0): ok(0.3)})
    cands, note, err = node._rank_by_margin('red block', 'right', _cands((0.25, -0.2, -0.21)),
                                            None)
    assert err is None and note == '' and node.asked[0] == (80, 0)


def test_no_reachable_approach_aborts_naming_the_closest():
    """With every approach missed, the error starts 'no reachable grasp' and names the closest."""
    node = _Node({(50, -45): ReachResult('the IK stops 3 mm short', residual=(0.003, 0.0)),
                  (70, 30): SCENE})
    cands, note, err = node._rank_by_margin('red block', 'right', _cands(), None,
                                            toward=(0.38, -0.20, -0.21))
    assert err.startswith('no reachable grasp for')
    assert 'checked 28 approaches' in err and '1 of them hitting the scene' in err
    assert 'top_down-50deg-yaw-45: the IK stops 3 mm short' in err
    # the fake check misses the same way at every base step: no step phrase, the reason
    assert 'step dx=' not in err and 'no step makes it reachable' in err


def test_the_lean_moves_a_far_middle_target_out_and_toward_the_reaching_arm_s_other_side():
    """With the right arm's lean, a block at (0.49, 0) is seen at about (0.52, 0.12)."""
    from golem_skills.skills.grasp import lean_transform
    L = lean_transform((0.04, 0.065, 6.5), 'right')
    p = np.linalg.inv(L) @ [0.49, 0.0, -0.09, 1.0]
    assert p[0] == pytest.approx(0.52, abs=0.01) and p[1] == pytest.approx(0.12, abs=0.01)
    M = lean_transform((0.04, 0.065, 6.5), 'left')
    q = np.linalg.inv(M) @ [0.49, 0.0, -0.09, 1.0]
    assert q[1] == pytest.approx(-p[1]) and q[0] == pytest.approx(p[0])
    np.testing.assert_allclose(lean_transform((), 'right'), np.eye(4))


def test_only_the_waypoints_from_the_pre_grasp_on_are_leaned():
    """The transit keeps its poses; the pre-grasp, axis and lift move."""
    from golem_skills.skills.grasp import lean_transform, leaned
    cur = top_down_pose((0.25, -0.20, -0.05))
    g = top_down_pose((0.45, -0.10, -0.09), 60.0, 0.0)
    wps, _ = ranked_approach_waypoints(cur, approach_pose(g, -0.10), approach_pose(g, -0.025))
    out = leaned(wps, lean_transform((0.04, 0.065, 6.5), 'right'))
    k = [w[1] for w in wps].index('pre-grasp')
    for (a, *_), (b, *_) in zip(wps[:k], out[:k]):
        np.testing.assert_allclose(pose_to_matrix(a), pose_to_matrix(b))
    for (a, *_), (b, *_) in zip(wps[k:], out[k:]):
        assert pose_to_matrix(b)[1, 3] - pose_to_matrix(a)[1, 3] > 0.05


def test_the_walk_goes_on_until_a_second_candidate_passes():
    """With want=2, a first candidate clear by MARGIN_ENOUGH_RAD does not end the walk alone."""
    results = [ok(0.3), miss(0.02), ok(0.05), ok(0.4)]
    asked = []

    def assess(i):
        """Return the canned result of candidate i."""
        asked.append(i)
        return results[i]
    order, _ = pick_by_margin(assess, len(results), want=2)
    assert asked == [0, 1, 2] and order == [0, 2]


@pytest.mark.parametrize('pitch', [80.0, 60.0, 50.0])
def test_the_closing_pads_are_kept_above_the_support(pitch):
    """A cube's grasp backs off so the closed pads end 5 mm above its support, not in it."""
    from golem_skills.grasp_synthesis.common import GRIPPER_BASE_TO_CONTACT_M
    from golem_skills.skills.grasp import (MAGPIE_CAMERA_AHEAD_M, PAD_SUPPORT_CLEARANCE_M,
                                           support_clear_shift)
    from golem_skills.skills.grasp_servo import close_reach
    bottom, centre = -0.12, np.array([0.40, -0.20, -0.095])
    g = top_down_pose(centre, pitch, 0.0)
    s = support_clear_shift(g, bottom, CONTACT_OFFSET, 0.05)
    assert s > 0.01
    T = pose_to_matrix(approach_pose(g, -s))
    tip = T[:3, 3] + (MAGPIE_CAMERA_AHEAD_M + close_reach(0.05) - CONTACT_OFFSET) * T[:3, 2]
    assert tip[2] == pytest.approx(bottom + PAD_SUPPORT_CLEARANCE_M, abs=1e-6)
    high = top_down_pose(centre + [0, 0, 0.2], pitch, 0.0)
    assert support_clear_shift(high, bottom, CONTACT_OFFSET, 0.05) == 0.0
    assert GRIPPER_BASE_TO_CONTACT_M > 0


def test_a_cloud_seen_before_the_pelvis_moved_follows_it():
    """A point 0.30 m ahead, the pelvis then 4 cm back and turned 6 deg: seen where it is now."""
    from golem_skills.skills.grasp import moved_points
    import math as m
    seen = np.eye(4)
    now = np.eye(4)
    a = m.radians(-6.0)
    now[:2, :2] = [[m.cos(a), -m.sin(a)], [m.sin(a), m.cos(a)]]
    now[0, 3] = -0.04
    D = np.linalg.inv(now) @ seen
    p = moved_points(np.array([[0.30, 0.0, -0.1]]), D)[0]
    assert np.hypot(*p[:2]) == pytest.approx(0.34, abs=1e-6)
    assert p[1] > 0.03 and p[2] == pytest.approx(-0.1)
    assert moved_points(None, D) is None


def test_the_step_phrase_points_from_the_pelvis_to_the_target():
    """The phrase the harness parses: signed metres, two decimals, toward the target."""
    import re
    from golem_skills.skills.grasp import step_phrase
    assert step_phrase((0.50, 0.0, -0.1), 0.03) == 'step dx=+0.03 dy=+0.00'
    m = re.search(r'step dx=([-+0-9.]+) dy=([-+0-9.]+)', step_phrase((0.3, -0.4), 0.05))
    assert (float(m.group(1)), float(m.group(2))) == (0.03, -0.04)


class _AxisNode:
    """Stand in for the executor's axis move: the arm stops at step `stop`, `short` m short."""

    _move_in_along_axis = GraspSkill._move_in_along_axis
    _depth_short = GraspSkill._depth_short

    def __init__(self, stop, short):
        """Keep where the arm stops and how far short of the contact it ends."""
        self.stop, self.short, self.k = stop, short, 0
        self.robot = SimpleNamespace(grasp_frames={'right': 'right_graspgenx_frame'})
        self.log = _Log()
        self._axis_shortfall = None

    def get_logger(self):
        """Return the collecting logger."""
        return self.log

    def get_parameter(self, name):
        """Return the contact offset parameter."""
        return SimpleNamespace(value=CONTACT_OFFSET)

    def _publish_target_tf(self, *_):
        """Publish nothing."""

    def move_frame_to(self, *a, **k):
        """Reach every step before `stop`."""
        self.k += 1
        return self.k < self.stop

    def arm_halt_reason(self):
        """Report no halt."""
        return None

    def _frame_pose_in_pelvis(self, frame):
        """Return the hand `short` m back from the contact along the axis."""
        return approach_pose(self.contact, -self.short)


def _axis(stop, short):
    """Run the strict axis move on a 60 deg grasp; return (contact, why, node)."""
    g = top_down_pose((0.45, -0.2, -0.09), 60.0, 0.0)
    targets = SimpleNamespace(grasps_p=[g], approaches_p=[approach_pose(g, -0.10)],
                              have_world=False, grasps_w=[None], approaches_w=[None])
    node = _AxisNode(stop, short)
    node.contact = approach_pose(g, -CONTACT_OFFSET)
    gh = SimpleNamespace(is_cancel_requested=False)
    contact, why = node._move_in_along_axis(gh, 'right', targets, 0, strict_depth=True)
    return contact, why, node


def test_a_stop_far_short_of_the_contact_misses_the_candidate():
    """Stopped 4 cm short, the grasp does not close there; the shortfall is kept."""
    contact, why, node = _axis(2, 0.04)
    assert contact is None and '4.0cm short of the contact' in why
    assert node._axis_shortfall == pytest.approx(0.04)


def test_a_stop_within_the_depth_tolerance_closes():
    """Stopped 1 cm short of the contact, the grasp closes there."""
    contact, why, _ = _axis(3, 0.01)
    assert contact is not None and why is None


@pytest.mark.parametrize('reached, tripped, closes', [
    (True, False, True),
    # a correction that only ends short still closes where the hand is
    (False, False, True),
    (False, True, False)])
def test_no_grasp_closes_where_the_guard_pulled_the_hand_to(reached, tripped, closes):
    """SAFETY: the balance guard stops the last correction: the candidate is missed."""
    g = top_down_pose((0.45, -0.2, -0.09), 60.0, 0.0)
    targets = SimpleNamespace(grasps_p=[g], approaches_p=[approach_pose(g, -0.10)],
                              have_world=True, grasps_w=[g],
                              approaches_w=[approach_pose(g, -0.10)])
    node = _AxisNode(99, 0.0)
    node.contact = approach_pose(g, -CONTACT_OFFSET)
    node._live_pelvis_pose = lambda pose: pose
    node.servo_frame_to_world = lambda *a, **k: reached
    node._last_move_tripped = tripped
    contact, why = node._move_in_along_axis(SimpleNamespace(is_cancel_requested=False), 'right',
                                            targets, 0, strict_depth=True)
    assert (contact is not None) is closes
    assert why is None if closes else 'balance guard' in why


def test_a_refusal_by_the_scene_alone_asks_for_the_other_arm_not_a_step():
    """Every approach hitting a neighbour: the abort says so and gives no step."""
    node = _Node({})
    node.reach_assess = lambda *a: SCENE
    cands, note, err = node._rank_by_margin('red block', 'right', _cands(), None,
                                            toward=(0.38, -0.20, -0.21))
    assert err.startswith('no reachable grasp for') and 'step dx=' not in err
    assert 'no base step changes that: try the other arm' in err


class _ReachNode:
    """Stand in for the skills node in _reach_candidate: record every move to a pre-grasp."""

    _reach_candidate = GraspSkill._reach_candidate
    _approach_pregrasp = GraspSkill._approach_pregrasp

    def __init__(self, height=0.30, unstaged=False, refused=0):
        """Start the hand at `height` [m]; the planner refuses its first `refused` requests."""
        self.hand = top_down_pose((0.25, -0.20, height))
        self._unstaged, self.refused, self.log = unstaged, refused, _Log()
        self.stuck, self.shift, self.resettable, self.misses = False, None, False, 0
        self._last_planning_failed, self._last_plan_message = False, ''
        self.robot = SimpleNamespace(grasp_frames={'right': 'f'}, hand='magpie')
        self.ways, self.resets = [], 0

    def _frame_pose_in_pelvis(self, frame):
        """Return the hand's pose."""
        return self.hand

    def _straight_line_move(self, frame, pose, *args, **kwargs):
        """Record a straight, unplanned way and take the hand there, unless it is stuck."""
        self._last_planning_failed = False
        self.ways.append(('straight', pose_to_matrix(pose)[:3, 3]))
        if self.stuck:
            return False
        self.hand = pose
        return True

    def move_frame_to(self, frame, pose, do_plan=True, **kwargs):
        """Record a planned way; refuse it or take the hand there."""
        assert do_plan
        self.ways.append(('planned', pose_to_matrix(pose)[:3, 3]))
        self.refused -= 1
        self._last_planning_failed = self.refused >= 0
        if self._last_planning_failed:
            self._last_plan_message = 'goal brings a link near an obstacle'
            return False
        self.hand = pose
        return True

    def _move_in_along_axis(self, gh, arm, targets, i, strict_depth):
        """Return the contact, or a miss for the first `misses` candidates that got here."""
        self.misses -= 1
        return (None, 'missed') if self.misses >= 0 else (f'contact {i}', None)

    def _live_pelvis_pose(self, pose_w):
        """Return the pose as the pelvis, moved by `shift` [m], sees it."""
        seen = pose_to_matrix(pose_w)
        seen[:3, 3] -= self.shift
        return matrix_to_pose(seen)

    def _stage_or_stay(self, *args, **kwargs):
        """Count the reset; arrive and clear the flag as the skill does if `resettable`."""
        self.resets += 1
        if not self.resettable:
            return 'not reset'
        self._unstaged, self.hand = False, top_down_pose((0.25, -0.20, 0.30))
        return None

    def _pelvis_walked(self):
        """Report a standing robot."""
        return None

    def arm_halt_reason(self):
        """Report no halt."""
        return None

    def _publish_grasp_markers(self, *args):
        """Drop the markers."""

    def _publish_target_tf(self, *args):
        """Drop the frames."""

    def get_logger(self):
        """Return the collecting logger."""
        return self.log


PREGRASPS = [top_down_pose((0.45, y, 0.0)) for y in (-0.20, -0.10)]


def _reach(node, pregrasps=PREGRASPS, strict_depth=False, attempts=1):
    """Run _reach_candidate for `pregrasps`, moving the arm for at most `attempts`."""
    world = pregrasps if node.shift is not None else [None] * len(pregrasps)
    cands = SimpleNamespace(gripper_width=0.1, attempts=attempts, grasps=pregrasps,
                            labels=['a', 'b', 'c'], tiers=[0] * 3, scores=[1.0] * 3,
                            total=len(pregrasps))
    targets = SimpleNamespace(frame='pelvis', grasps_p=pregrasps, approaches_p=pregrasps,
                              approaches_w=world, have_world=False)
    return node._reach_candidate(
        SimpleNamespace(remaining=lambda: 60.0, say=lambda text: None),
        SimpleNamespace(is_cancel_requested=False), SimpleNamespace(visual_servo=False),
        'cube', 'right', cands, targets, ('staging right', {}), strict_depth=strict_depth)


@pytest.mark.parametrize('height, unstaged, planned', [
    (0.06, False, False), (-0.02, False, False), (-0.10, False, True), (0.30, True, True)])
def test_from_below_or_after_a_missed_staging_the_way_is_planned(height, unstaged, planned):
    """SAFETY: the hand goes straight only from above, or the last stretch on the axis."""
    node = _ReachNode(height, unstaged)
    assert _reach(node) == ('contact 0', None)
    end = pose_to_matrix(PREGRASPS[0])
    assert [kind for kind, _ in node.ways] == (['planned'] if planned else []) + ['straight']
    np.testing.assert_allclose(node.ways[-1][1], end[:3, 3])
    if planned:
        np.testing.assert_allclose(node.ways[0][1], end[:3, 3] - APPROACH_BACK_M * end[:3, 2])


def test_a_way_the_planner_refuses_leads_to_the_next_grasp_without_a_reset():
    """The hand has not moved, so the next grasp is tried from where it is."""
    node = _ReachNode(unstaged=True, refused=1)
    assert _reach(node) == ('contact 1', None)
    assert node.resets == 0
    assert [kind for kind, _ in node.ways] == ['planned', 'planned', 'straight']


def test_after_one_refusal_a_lower_grasp_is_not_gone_to_straight():
    """SAFETY: staging was reached and the second pre-grasp is below the hand: still planned."""
    node = _ReachNode(height=0.0, refused=1)
    assert _reach(node, [top_down_pose((0.45, -0.20, 0.10)), PREGRASPS[1]])[0] == 'contact 1'
    assert [kind for kind, _ in node.ways] == ['planned', 'planned', 'straight']


def test_a_reached_reset_does_not_forget_a_refusal():
    """SAFETY: one refused, one missed and reset from: the third way is planned too."""
    node = _ReachNode(unstaged=True, refused=1)
    node.resettable, node.misses = True, 1
    third = top_down_pose((0.45, -0.15, 0.0))
    assert _reach(node, [*PREGRASPS, third], attempts=2) == ('contact 2', None)
    assert node.resets == 1
    assert [kind for kind, _ in node.ways] == ['planned'] + ['planned', 'straight'] * 2


def test_a_straight_way_that_fails_at_once_is_still_followed_by_the_reset():
    """SAFETY: a hand blocked where it stands is taken back by the planner, or the grasp ends."""
    node = _ReachNode()
    node.stuck = True
    assert _reach(node) == (None, 'not reset')
    assert node.resets == 1 and [kind for kind, _ in node.ways] == ['straight']


def test_the_planned_way_ends_where_the_pelvis_now_sees_the_grasp():
    """With a world anchor and the pelvis 3 cm ahead, the planned goal is 3 cm nearer."""
    node = _ReachNode(unstaged=True)
    node.shift = np.array([0.03, 0.0, 0.0])
    assert _reach(node)[0] == 'contact 0'
    end = pose_to_matrix(PREGRASPS[0])
    np.testing.assert_allclose(
        node.ways[0][1], end[:3, 3] - APPROACH_BACK_M * end[:3, 2] - node.shift, atol=1e-9)


@pytest.mark.parametrize('strict_depth', [False, True])
def test_with_every_planned_way_refused_the_arm_never_moves(strict_depth):
    """SAFETY: no straight way stands in for one the planner refused."""
    node = _ReachNode(unstaged=True, refused=9)
    contact, why = _reach(node, strict_depth=strict_depth)
    assert contact is None and why.startswith("no planned way to a grasp of 'cube'")
    assert 'goal brings a link near an obstacle' in why and 'step' not in why
    assert [kind for kind, _ in node.ways] == ['planned', 'planned'] and node.resets == 0


class _LeaveNode:
    """Stand in for the node's hand and memory after a goal ends at the object."""

    _leave_contact = GraspSkill._leave_contact

    def __init__(self):
        """Hold 'red block' in the right hand."""
        from golem_skills.target_memory import ObjectMemory
        self.object_memory = ObjectMemory()
        self.object_memory.remember('red block', (0.3, -0.2, -0.1), 'camera_init', 0.0, 'head')
        self.object_memory.hold('red block', 'right', 1.0)
        self._last_grasp_outcome = object()
        self.calls = []
        self.robot = SimpleNamespace(hand='magpie')
        self.released = True

    def arm_halt_reason(self):
        """Report no halt."""
        return None

    def gripper_aperture(self, arm):
        """Read the held block's width, mm."""
        return 49.7

    def robot_now(self):
        """Return a fixed robot time, s."""
        return 1.0

    def gripper_released(self, arm, since, held_mm):
        """Record the wait; return the scripted answer."""
        self.calls.append(('wait', since, held_mm))
        return self.released, (106.0 if self.released else 49.7)

    def get_logger(self):
        """Record warnings."""
        return SimpleNamespace(warn=lambda m: self.calls.append(('warn', m)))

    def open_gripper(self, arm, percent):
        """Record the open."""
        self.calls.append(('open', arm))
        return True


def test_a_goal_that_ends_at_the_object_opens_the_hand_and_leaves_it_there():
    """After a timeout at the close the hand opens and the hold is dropped; nothing moves."""
    node = _LeaveNode()
    node._leave_contact('right', 'red block')
    assert node.calls == [('open', 'right'), ('wait', 1.0, 49.7)]
    assert node._last_grasp_outcome is None and node.object_memory.held_by('right') is None


def test_a_hand_that_does_not_read_open_after_the_goal_is_warned_of():
    """The gripper still on the object after the open: the operator is told."""
    node = _LeaveNode()
    node.released = False
    node._leave_contact('right', 'red block')
    assert [c[0] for c in node.calls] == ['open', 'wait', 'warn']
    assert 'did not read open (49.7 mm)' in node.calls[-1][1]


def test_a_refusal_names_the_base_step_that_makes_an_approach_reachable():
    """A check that passes once the pelvis steps toward the block: the phrase names a step."""
    node = _Node({})

    def assess(frame, waypoints, obstacles, margin_at):
        """Pass when the contact lies within 0.34 m of the pelvis horizontally."""
        p = pose_to_matrix(waypoints[margin_at[0]][0])[:3, 3]
        if np.hypot(p[0], p[1]) <= 0.34:
            return ok(0.2)
        return miss(0.03)
    node.reach_assess = assess
    cands, note, err = node._rank_by_margin('red block', 'right', _cands((0.44, -0.05, -0.21)),
                                            None, toward=(0.44, -0.05, -0.21))
    assert err.startswith('no reachable grasp for')
    m = re.search(r'after step dx=([-+0-9.]+) dy=([-+0-9.]+) an approach is reachable', err)
    assert m is not None and float(m.group(1)) > 0.0


class _StageNode:
    """Stand in for the posture move, the halt and the logger of _stage_or_stay."""

    _stage_or_stay = GraspSkill._stage_or_stay

    def __init__(self, reached, halt=None, second=None):
        """Fix the posture moves' results (`second`: the retry after prep) and the halt."""
        self.reached, self.halt, self.log = reached, halt, _Log()
        self.second = reached if second is None else second
        self.robot = SimpleNamespace(prep_posture={})
        self._last_plan_message = ''
        self.moves = []

    def goto_posture(self, name, posture, outer_gh=None):
        """Return the fixed result, prep always reached; record the move."""
        self.moves.append(name)
        if name == 'prep':
            return True
        return self.reached if self.moves.count(name) == 1 else self.second

    def arm_halt_reason(self):
        """Return the fixed halt reason."""
        return self.halt

    def get_logger(self):
        """Return the collecting logger."""
        return self.log


def test_a_staging_posture_not_reached_leaves_the_grasp_going_on_from_where_the_hand_is():
    """A failed posture move goes on (logged); a halt or a cancel stops the grasp."""
    gh = SimpleNamespace(is_cancel_requested=False)
    node = _StageNode(False)
    assert node._stage_or_stay('staging right', {}, gh) is None
    assert any('taken from where the hand is' in line for line in node.log.lines)
    assert node._unstaged
    node = _StageNode(True)
    assert node._stage_or_stay('staging right', {}, gh) is None and not node._unstaged
    assert 'halted' in _StageNode(False, 'heartbeat lost')._stage_or_stay('staging right', {}, gh)
    node = _StageNode(False)
    node._last_plan_message = 'start is within 0.02 m of an obstacle'
    why = node._stage_or_stay('staging right', {}, gh,
                              must_arrive='the hand stays beside it')
    assert why == ("'staging right' not reached (start is within 0.02 m of an obstacle); "
                   'the hand stays beside it')
    gh.is_cancel_requested = True
    assert 'canceled' in _StageNode(False)._stage_or_stay('staging right', {}, gh)


def test_without_a_preference_the_most_margin_goes_first():
    """60 deg at 0.14 rad and 70 deg at 0.21: the margin ranking puts 70 first."""
    node = _Node({(60, 0): ok(0.14), (70, 0): ok(0.21)})
    cands, note, err = node._rank_by_margin('red block', 'right', _cands(), None)
    assert cands.labels[0] == 'top_down-70deg-yaw+0'


def test_a_preferred_pitch_with_enough_margin_goes_first():
    """Preferring 60: 60 deg at 0.14 rad goes before 70 deg at 0.21; the log says why."""
    node = _Node({(60, 0): ok(0.14), (70, 0): ok(0.21)})
    node.prefer = 60.0
    cands, note, err = node._rank_by_margin('red block', 'right', _cands(), None)
    assert cands.labels[0] == 'top_down-60deg-yaw+0'
    assert any('preferred pitch 60: margin 0.14; best other 70 at 0.21' in line
               for line in node.log.lines)


def test_a_preferred_pitch_without_enough_margin_does_not_go_first():
    """Preferring 60 with only 0.04 rad there: 70 deg at 0.21 goes first; 60 still passes."""
    node = _Node({(60, 0): ok(0.04), (70, 0): ok(0.21)})
    node.prefer = 60.0
    cands, note, err = node._rank_by_margin('red block', 'right', _cands(), None)
    assert cands.labels[0] == 'top_down-70deg-yaw+0'
    assert 'top_down-60deg-yaw+0' in cands.labels


def test_the_result_states_the_executed_candidate_s_pitch():
    """The note comes from the executed candidate, not from the ranking's first."""
    node = _Node({(60, 0): ok(0.14), (70, 0): ok(0.21)})
    cands, note, err = node._rank_by_margin('red block', 'right', _cands(), None)
    method = SimpleNamespace(rank_by_margin=True)
    k = cands.labels.index('top_down-60deg-yaw+0')
    text = GraspSkill._executed_text(node, method, cands, k)
    assert 'executed approach pitched 60 deg, yaw +0 deg, 0.14 rad' in text


def test_a_staging_posture_not_reached_is_tried_once_more_from_prep():
    """The first move fails, prep is reached, the second staging move is reached."""
    gh = SimpleNamespace(is_cancel_requested=False)
    node = _StageNode(False, second=True)
    assert node._stage_or_stay('staging right', {}, gh) is None
    assert node.moves == ['staging right', 'prep', 'staging right']
    assert not any('taken from where the hand is' in line for line in node.log.lines)


class _WalkNode:
    """Stand in for the pelvis's world pose: seen at the origin, now displaced."""

    _pelvis_walked = GraspSkill._pelvis_walked

    def __init__(self, dx, yaw_deg):
        """Place the pelvis `dx` m forward and turned `yaw_deg` from where it saw the object."""
        import math
        self._seen_from = np.eye(4)
        T = np.eye(4)
        a = math.radians(yaw_deg)
        T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
        T[0, 3] = dx
        self.now = T

    def _pelvis_in_world(self):
        """Return the pelvis now."""
        return self.now


def test_a_pelvis_that_walked_off_stops_the_grasp_and_a_lean_does_not():
    """32 cm forward stops it; a reach's lean (4 cm, 8 deg) does not."""
    assert 'the robot walked' in _WalkNode(0.32, 8.8)._pelvis_walked()
    assert _WalkNode(0.04, 8.0)._pelvis_walked() is None
    assert 'turned 20 deg' in _WalkNode(0.0, 20.0)._pelvis_walked()
