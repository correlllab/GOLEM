"""
Test the place skill's decisions: which release poses it tries, and which hand releases.

No ROS graph is needed; importing the skill needs the workspace's messages.
"""

import re
from types import SimpleNamespace

from geometry_msgs.msg import Point, Pose, Quaternion
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from golem_skills.base import RELEASE_OPEN_WAIT_SEC, SKILL_ACTIONS, SkillsBase
from golem_skills.grasp_synthesis.top_down import top_down_pose
from golem_skills.perception_utils import matrix_to_pose, pose_quat, pose_to_matrix, pose_xyz
from golem_skills.skills.grasp import (EMPTY_GRIP_MAX_MM, LINEAR_APPROACH_SEG_M,
                                       OPEN_GRIP_MIN_MM, SERVO_ANG_TOL, SERVO_MAX_ITER)
from golem_skills.target_memory import ObjectMemory
from golem_skills.skills.place import (_top_face_point, GRASP, PINCH, PLACE_HEIGHT,
                                       PLACE_HEIGHT_STEP, PLACE_HEIGHT_TRIES,
                                       PlaceSkill, PRE_RELEASE_CLEARANCE_M, RELEASE_LIN_TOL,
                                       RETREAT_MIN_CLIMB_M, RETREAT_MARGINAL_STEP_M,
                                       RETREAT_UNKNOWN_CLIMB_M,
                                       SET_DOWN_FALLBACK_M,
                                       SET_DOWN_GAP_M, SET_DOWN_YAWS_DEG, carry_waypoints,
                                       holding_arm, reach_hint,
                                       release_candidates, release_pose, top_face_centre)

TOP = (0.50, -0.20, -0.10)
HAND_QUAT = (0.1359, 0.2319, 0.0340, 0.9626)
# a top-down grasp: the approach (+Z) straight down
GRASP_QUAT = (0.0, 1.0, 0.0, 0.0)
# mm: a Magpie aperture that holds something, between empty and open
HELD_MM = 0.5 * (EMPTY_GRIP_MAX_MM + OPEN_GRIP_MIN_MM)


def test_the_node_serves_skill_place():
    """/skill/place is in the table of actions SkillsNode serves, on SkillPlace."""
    action, name = SKILL_ACTIONS['place']
    assert name == '/skill/place' and action.__name__ == 'SkillPlace'
    goal = action.Goal()
    assert (goal.place_target, goal.arm, goal.height, goal.use_pointing) == ('', '', 0.0, False)


def test_release_poses_rise_in_steps_top_down_then_the_hand_orientation():
    """Without a grasp, each height is tried top-down, then with the hand's orientation kept."""
    cands = release_candidates(TOP, PLACE_HEIGHT, HAND_QUAT)
    assert [kind for kind, _, _ in cands] == [GRASP, PINCH] * PLACE_HEIGHT_TRIES
    for k in range(PLACE_HEIGHT_TRIES):
        above = PLACE_HEIGHT + k * PLACE_HEIGHT_STEP
        contact = np.array(TOP) + [0.0, 0.0, above]
        _, down, label = cands[2 * k]
        expected = top_down_pose(contact)
        np.testing.assert_allclose(pose_xyz(down), pose_xyz(expected), atol=1e-12)
        np.testing.assert_allclose(pose_quat(down), pose_quat(expected), atol=1e-12)
        assert f'{above * 100:.0f}cm above' in label
        _, kept, _ = cands[2 * k + 1]
        # the pinch frame is the finger contact point
        np.testing.assert_allclose(pose_xyz(kept), contact, atol=1e-12)
        np.testing.assert_allclose(pose_quat(kept), HAND_QUAT, atol=1e-3)


def test_after_a_grasp_the_orientation_of_the_grasp_comes_first():
    """With the hand's last grasp, each height starts with the GraspGenX frame as grasped."""
    contact_in_grasp = (0.0, 0.0, 0.1146)
    cands = release_candidates(TOP, PLACE_HEIGHT, HAND_QUAT, GRASP_QUAT, contact_in_grasp)
    assert [kind for kind, _, _ in cands] == [GRASP, GRASP, PINCH] * PLACE_HEIGHT_TRIES
    kind, pose, label = cands[0]
    assert label.startswith('as grasped')
    np.testing.assert_allclose(pose_quat(pose), GRASP_QUAT, atol=1e-9)
    # the finger contact point, not the GraspGenX origin, is PLACE_HEIGHT above the top
    contact = pose_to_matrix(pose) @ np.array([*contact_in_grasp, 1.0])
    np.testing.assert_allclose(contact[:3], np.array(TOP) + [0.0, 0.0, PLACE_HEIGHT], atol=1e-9)


def test_a_release_pose_puts_the_hands_point_on_the_target():
    """release_pose places a point fixed in the hand at the target, with the given orientation."""
    point = np.array([0.0, 0.02, -0.15])
    pose = release_pose((0.4, 0.1, 0.2), GRASP_QUAT, point)
    np.testing.assert_allclose((pose_to_matrix(pose) @ np.append(point, 1.0))[:3],
                               [0.4, 0.1, 0.2], atol=1e-9)
    np.testing.assert_allclose(pose_quat(pose), GRASP_QUAT, atol=1e-9)


def test_without_the_hands_orientation_only_top_down_poses_are_tried():
    """With no hand TF and no grasp the candidates are the top-down poses alone."""
    cands = release_candidates(TOP, 0.2, None)
    assert [kind for kind, _, _ in cands] == [GRASP] * PLACE_HEIGHT_TRIES


def test_the_goals_arm_releases_whatever_the_hands_hold():
    """An arm named in the goal is used even when the other hand holds something."""
    arm, why = holding_arm('left', {'left': 0.0, 'right': HELD_MM}, 'right', 'right')
    assert arm == 'left' and 'goal' in why


def test_the_one_hand_holding_something_releases():
    """Auto picks the hand whose gripper is neither empty nor open, over memory and distance."""
    arm, why = holding_arm(None, {'left': 106.0, 'right': HELD_MM}, 'left', 'left')
    assert arm == 'right' and 'holds' in why


@pytest.mark.parametrize('apertures', [
    {'left': HELD_MM, 'right': HELD_MM},    # both hold: the grippers do not decide
    {'left': 0.0, 'right': 106.0},          # neither holds
    {},                                     # unknown (a Dex3-1, or no state yet)
    {'left': None, 'right': None},
])
def test_when_the_grippers_do_not_decide_the_last_grasps_hand_releases(apertures):
    """Without exactly one holding hand, auto falls back to the last grasp, then distance."""
    assert holding_arm(None, apertures, 'left', 'right')[0] == 'left'
    arm, why = holding_arm(None, apertures, None, 'right')
    assert arm == 'right' and 'closest' in why


class _NoopLogger:
    def info(self, *_a):
        pass

    def warn(self, *_a):
        pass

    def error(self, *_a):
        pass


@pytest.mark.parametrize('remembered, why', [
    (dict(source='pointed'), None),
    (dict(source='left_hand'), 'it is an object'),
    (dict(source='pointed', stamp=-200.0), 'was seen 200 s ago'),
    (None, 'not in memory')])
def test_use_pointing_places_on_the_free_spot_a_caller_pointed_at(remembered, why):
    """The spot is read from the memory; an object, an old spot or none ends the place."""
    from types import SimpleNamespace
    from builtin_interfaces.msg import Time as TimeMsg
    from custom_ros_messages.action import SkillPlace
    from golem_skills.base import SkillsBase
    from golem_skills.skills.place import PlaceSkill

    class _FakeNode(SkillsBase, PlaceSkill):
        pass

    node = object.__new__(_FakeNode)
    node.get_logger = lambda: _NoopLogger()
    node.robot_now = lambda: 0.0
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: TimeMsg()))
    node.robot = SimpleNamespace(
        hand='magpie', pinch_frames={'left': 'left_grasp_frame', 'right': 'right_grasp_frame'})
    node.postures = SimpleNamespace(prep={})
    node.world_frame = 'odom'
    node._arm_halt_reason = None
    node._last_grasp_outcome = SimpleNamespace(arm='left', height=0.05, lift_error=None,
                                               width_mm=50.0)
    node.arm_halt_reason = lambda: None
    node._reach_model_start = lambda: None
    node.goto_posture = lambda *_a, **_kw: True
    node.publish_tf = lambda *_a, **_kw: None
    node._transform_pose = lambda *_a, **_kw: None
    node._pelvis_in_world = lambda when=None, wait_sec=0.5: np.eye(4)
    node.gripper_aperture = lambda arm: HELD_MM if arm == 'left' else 106.0
    node._grip_check = lambda arm, since, width_mm: (None, 'gripper at 49.7 mm')
    node._closest_arm = lambda _pt: 'left'
    node.open_gripper = lambda arm: True
    node.object_memory = ObjectMemory()
    spot = (0.42, 0.15, -0.10)
    if remembered is not None:
        node.object_memory.remember('Free corner', spot, 'odom', remembered.get('stamp', 0.0),
                                    remembered['source'], (0.0, 0.0, 0.0), top=spot)
    node.pelvis_in_world = lambda: (0.0, 0.0, 0.0)
    node.memory_point_in_pelvis = lambda entry: np.asarray(entry.point)
    # the set-down flow around the carry: no head-view move, no tower under the spot, and a
    # release, retreat and memory that succeed without a look
    node.clear_head_view = lambda *_a, **_kw: True
    node._tower_aim = lambda place, top_p, top_w: (top_p, top_w)
    node._log_level_height = lambda *_a, **_kw: None
    node._log_balance = lambda *_a, **_kw: None
    node._placed_bottom = lambda *_a, **_kw: None
    node._frame_pose_in_pelvis = lambda *_a, **_kw: None
    node._remember_release = lambda *_a, **_kw: None
    node._retreat = lambda *_a, **_kw: None
    tried_points = []

    def _fake_carry(run, gh, arm, place, aim_p, aim_w, height, mine):
        tried_points.append(tuple(aim_p.tolist()))
        return 'left_grasp_frame', 'top-down, 9cm above', None

    node._carry_to_release = _fake_carry

    goal = SkillPlace.Goal()
    goal.place_target = 'free corner'
    goal.use_pointing = True
    ended = {}
    gh = SimpleNamespace(
        request=goal,
        is_cancel_requested=False,
        publish_feedback=lambda _fb: None,
        succeed=lambda: ended.setdefault('state', 'succeeded'),
        abort=lambda: ended.setdefault('state', 'aborted'),
        canceled=lambda: ended.setdefault('state', 'canceled'),
    )
    result = node._place(gh)
    if why is not None:
        assert ended['state'] == 'aborted' and not tried_points
        assert why in result.message and 'point at it' in result.message
        return
    assert result.success
    assert ended['state'] == 'succeeded'
    assert tried_points == [spot] and node._watched_from is None
    assert 'who pointed at it' in result.message
    assert node._last_grasp_outcome is None


def test_place_refuses_an_object_that_was_not_lifted():
    """A grasp whose lift failed ends the place before any arm move: 'prep' would drag it."""
    from types import SimpleNamespace
    from custom_ros_messages.action import SkillPlace

    ended, moved = [], []
    node = SimpleNamespace(
        _validated_arm=lambda goal: None, _timeout_sec=lambda goal: 60.0,
        robot_now=lambda: 0.0, get_logger=_NoopLogger,
        _last_grasp_outcome=SimpleNamespace(arm='left', lift_error='lift failed at 2cm of 6cm'),
        _reach_model_start=lambda: moved.append('reach model'),
        clear_head_view=lambda *_: moved.append('prep'))
    gh = SimpleNamespace(
        request=SkillPlace.Goal(place_target='red block'), is_cancel_requested=False,
        publish_feedback=lambda _fb: None, abort=lambda: ended.append('aborted'))
    result = PlaceSkill._place(node, gh)
    assert ended == ['aborted'] and not moved and not result.success
    assert 'lift failed at 2cm' in result.message


class _ArmNode:
    """Stand in for the skills node's arm moves: record each move and answer from a script."""

    def __init__(self, servo=(), lines=(), carry=(), halt=None):
        """`servo`, `lines`, `carry`: what each such move returns, in order (else True)."""
        self.servo, self.lines, self.carry = list(servo), list(lines), list(carry)
        self.lines_w, self.steps = [], []
        self.halt = halt
        self.moves = []

    def servo_frame_to_world(self, frame, world_pose, fallback_pose, **kwargs):
        """Record the call; return the next scripted answer."""
        self.moves.append(('servo', fallback_pose.position.z, kwargs['do_plan'],
                           kwargs['max_iter'], kwargs['lin_tol']))
        return self.servo.pop(0) if self.servo else True

    def _straight_line_move(self, frame, target, run, gh, *args, target_w=None, **kwargs):
        """Record the line's end height; return the next scripted answer."""
        self.moves.append(('line', target.position.z, gh.is_cancel_requested))
        self.lines_w.append(target_w)
        self.steps.append(args[0] if args else None)
        return self.lines.pop(0) if self.lines else True

    def _carry(self, frame, pre, run, gh, pre_w=None, order=None):
        """Record the straight carry to `pre`; return the next answer."""
        self.moves.append(('carry', pre.position.z))
        return self.carry.pop(0) if self.carry else True

    def arm_halt_reason(self):
        """Return the scripted halt."""
        return self.halt

    def _back_up(self, *args):
        """Back up as the skill does."""
        return PlaceSkill._back_up(self, *args)

    def get_logger(self):
        """Return a logger that drops what it is told."""
        return SimpleNamespace(info=lambda text: None, warn=lambda text: None)


PRE_Z, RELEASE_Z = 0.18, 0.10
# the H1-2's right prep posture (robots.H12_PREP)
PREP_POSE = (0.2498, -0.2810, 0.1802, -0.1638, 0.0037, 0.0282, 0.9861)


def _reach(node, world=True):
    """Run _reach_release on `node` with a long budget; return what it returns."""
    run = SimpleNamespace(remaining=lambda: 600.0)
    gh = SimpleNamespace(is_cancel_requested=False)
    pre = Pose(position=Point(z=PRE_Z), orientation=Quaternion(w=1.0))
    pose = Pose(position=Point(z=RELEASE_Z), orientation=Quaternion(w=1.0))
    return PlaceSkill._reach_release(node, run, gh, 'right_graspgenx_frame',
                                     (pre, pre if world else None),
                                     (pose, pose if world else None), 'test')


def test_a_straight_carry_above_then_a_straight_descent_then_drift_fixes():
    """Carry straight to the pre-release pose, descend straight, servo on to RELEASE_LIN_TOL."""
    node = _ArmNode()
    assert _reach(node)
    carry, descent, fix = node.moves
    assert carry == ('carry', PRE_Z)
    assert descent[:2] == ('line', RELEASE_Z)
    assert fix == ('servo', RELEASE_Z, False, SERVO_MAX_ITER, RELEASE_LIN_TOL)


def test_a_carry_that_stops_short_ends_the_place_without_planning_or_descending():
    """A straight carry that stops short returns None (the place ends holding): no more moves."""
    node = _ArmNode(carry=[False])
    assert _reach(node) is None
    assert [m[0] for m in node.moves] == ['carry']


def test_a_failed_descent_backs_up_to_the_pre_release_pose():
    """A descent that stops short climbs back to the pre-release pose, uncancelable."""
    node = _ArmNode(lines=[False])
    assert not _reach(node)
    assert node.moves[-1] == ('line', PRE_Z, False)


def test_a_halted_arm_does_not_back_up():
    """With the arms halted after a failed descent, nothing more is sent."""
    node = _ArmNode(lines=[False], halt='heartbeat lost')
    assert not _reach(node)
    assert [m[0] for m in node.moves] == ['carry', 'line']


def test_without_a_world_anchor_there_are_no_drift_fixes():
    """No world pose: the carry and the descent, nothing to servo on."""
    node = _ArmNode()
    assert _reach(node, world=False)
    assert [m[0] for m in node.moves] == ['carry', 'line']


def test_the_reach_check_follows_the_transit_and_descent():
    """carry_waypoints goes straight to the pre-release pose, then descends to the release."""
    cur = Pose(position=Point(x=0.2, y=-0.3, z=0.0), orientation=Quaternion(w=1.0))
    pre = Pose(position=Point(x=0.45, y=-0.15, z=PRE_Z), orientation=Quaternion(w=1.0))
    rel = Pose(position=Point(x=0.45, y=-0.15, z=RELEASE_Z), orientation=Quaternion(w=1.0))
    wps = carry_waypoints(cur, pre, rel)
    labels = [label for _, label, _, _ in wps]
    assert labels[0].startswith('transit') and 'pre-release pose' in labels
    assert labels[-1] == 'release pose' and wps[-1][2] == (RELEASE_LIN_TOL, SERVO_ANG_TOL)
    # every transit step must be reached, so a wrist pinned on the way fails the check
    assert all(tol is not None for _, label, tol, _ in wps if label.startswith('transit'))
    top = max(p.position.z for p, _, _, _ in wps)
    assert top == pytest.approx(PRE_Z)
    i = labels.index('pre-release pose')
    assert all(p.position.z <= PRE_Z + 1e-9 for p, _, _, _ in wps[i:])
    assert pose_xyz(wps[i][0]) == pytest.approx(pose_xyz(pre))


def test_set_down_puts_the_objects_bottom_a_gap_above_the_top_face():
    """Height 0 with the object's bottom: only the set-down poses, its bottom SET_DOWN_GAP_M up."""
    bottom = np.array([0.0, 0.01, 0.16])
    cands = release_candidates(TOP, 0.0, HAND_QUAT, GRASP_QUAT, (0.0, 0.0, 0.1146), bottom)
    n = len(SET_DOWN_YAWS_DEG)
    # no 10 cm drop after them: it cannot stack a 5 cm cube
    assert [kind for kind, _, _ in cands] == [GRASP] * n
    assert SET_DOWN_YAWS_DEG[0] == 0.0
    np.testing.assert_allclose(pose_quat(cands[0][1]), GRASP_QUAT, atol=1e-9)
    for (_, pose, label), yaw in zip(cands[:n], SET_DOWN_YAWS_DEG):
        assert label.startswith('set down')
        placed = (pose_to_matrix(pose) @ np.append(bottom, 1.0))[:3]
        np.testing.assert_allclose(placed, np.array(TOP) + [0.0, 0.0, SET_DOWN_GAP_M], atol=1e-9)
        # turned `yaw` about the vertical only: the axes keep their height components
        R0, R = pose_to_matrix(cands[0][1])[:3, :3], pose_to_matrix(pose)[:3, :3]
        np.testing.assert_allclose(R[2], R0[2], atol=1e-9)
        x0, x = R0[:2, 0], R[:2, 0]
        assert np.degrees(np.arctan2(x0[0] * x[1] - x0[1] * x[0], x0 @ x)) == \
            pytest.approx(yaw, abs=1e-6)


def test_set_down_without_the_bottom_releases_at_the_fallback_height_once():
    """Height 0 without the object's bottom: one round at SET_DOWN_FALLBACK_M, as grasped first."""
    cands = release_candidates(TOP, 0.0, HAND_QUAT, GRASP_QUAT, (0.0, 0.0, 0.1146), None)
    assert [label.split(',')[0] for _, _, label in cands] == [
        'as grasped', 'top-down', 'hand orientation kept']
    assert all(f'{SET_DOWN_FALLBACK_M * 100:.0f}cm above' in label for _, _, label in cands)


@pytest.mark.parametrize('top, arm, words', [
    ((0.80, -0.2, 0.0), 'right', 'too far ahead'),
    ((0.10, -0.2, 0.0), 'right', 'too close'),
    ((0.40, 0.30, 0.0), 'right', 'across the body'),
    ((0.40, -0.30, 0.0), 'left', 'across the body'),
    ((0.40, -0.20, 0.0), 'right', 'not known'),
])
def test_the_reach_hint_says_where_the_target_is_and_which_way(top, arm, words):
    """The hint gives the target's pelvis position and the likely direction out of reach."""
    hint = reach_hint(top, arm)
    assert f'({top[0]:.2f}, {top[1]:.2f}, {top[2]:.2f})' in hint and words in hint


class _RetreatNode(_ArmNode):
    """Stand in for the retreat: a Magpie whose state reads `width`, a hand pose, a posture."""

    def __init__(self, width=106.0, posture=True, hand='magpie', upside_down=False,
                 marginal=False, **kwargs):
        """
        Script the gripper, the posture move and the world frame.

        `width`: the gripper's aperture after the open (mm) or None; `posture`:
        prep reached; `upside_down`: the world frame is the pelvis turned 180
        deg about x (FAST-LIO's camera_init on the H1-2), else the pelvis.
        """
        super().__init__(**kwargs)
        self.upside_down = upside_down
        self.robot = SimpleNamespace(
            hand=hand, prep_posture={a: PREP_POSE for a in ('left', 'right')},
            pinch_frames={'left': 'left_grasp_frame', 'right': 'right_grasp_frame'})
        self.world_frame = 'camera_init'
        self.width, self.posture, self.marginal = width, posture, marginal
        self.t = 0.0

    def leg_balance(self):
        """Return the scripted stance: 0.10 rad (marginal) or 0.23 rad."""
        return (0.10 if self.marginal else 0.23), 'left_ankle_roll_joint', self.marginal

    def _log_balance(self, when):
        """Read the stance as the skill does."""
        return PlaceSkill._log_balance(self, when)

    def _log_release_trace(self, arm, opened_at, climb_at):
        """Log the trace as the skill does."""
        return PlaceSkill._log_release_trace(self, arm, opened_at, climb_at)

    def gripper_trace(self, arm, t0, t1):
        """Return the scripted states between `t0` and `t1`."""
        return [(t, mm) for t, mm in getattr(self, 'states', []) if t0 <= t <= t1]

    def gripper_released(self, arm, since, held_mm):
        """Wait for the open as the skill does."""
        return SkillsBase.gripper_released(self, arm, since, held_mm)

    def gripper_aperture_since(self, arm, since, wait_sec):
        """Return the next scripted aperture (a list is read in turn), advancing robot time."""
        self.t += 0.1
        if isinstance(self.width, list):
            return self.width.pop(0) if len(self.width) > 1 else self.width[0]
        return self.width

    def robot_now(self):
        """Return the scripted robot time, s."""
        return self.t

    def _frame_pose_in_pelvis(self, frame):
        """Return the hand at the release, out over a tower."""
        return Pose(position=Point(x=0.40, y=-0.20, z=RELEASE_Z), orientation=Quaternion(w=1.0))

    def _transform_pose(self, pose, source, target):
        """Map between the pelvis and the world frame (a half turn about x is its own inverse)."""
        if not self.upside_down or source == target:
            return pose
        return Pose(position=Point(x=pose.position.x, y=-pose.position.y,
                                   z=-pose.position.z), orientation=pose.orientation)

    def _above(self, *args):
        """Raise as the skill does."""
        return PlaceSkill._above(self, *args)

    def goto_posture(self, name, posture, outer_gh=None):
        """Record the posture move; return the scripted answer."""
        self.moves.append(('posture', name))
        return self.posture


def _retreat(node, opened_at=1.0):
    """Run _retreat on `node`; return its reason."""
    return PlaceSkill._retreat(node, SimpleNamespace(remaining=lambda: 600.0),
                               SimpleNamespace(is_cancel_requested=False), 'right',
                               'right_graspgenx_frame', opened_at)


def test_the_retreat_climbs_straight_up_then_goes_to_prep():
    """An open gripper: a climb (RETREAT_UNKNOWN_CLIMB_M unsized), to prep, the posture."""
    node = _RetreatNode()
    assert _retreat(node) is None
    climb, to_prep, prep = node.moves
    assert climb[0] == 'line'
    assert climb[1] == pytest.approx(RELEASE_Z + RETREAT_UNKNOWN_CLIMB_M)
    assert to_prep[:2] == ('line', PREP_POSE[2])
    assert node.steps[1] == LINEAR_APPROACH_SEG_M
    assert prep == ('posture', 'prep')


@pytest.mark.parametrize('width', [None, 50.0])
def test_a_gripper_that_does_not_read_open_is_not_climbed(width):
    """A Magpie still around the object stays put: the climb would lift the object off."""
    node = _RetreatNode(width=width)
    assert 'did not read open' in _retreat(node)
    assert node.moves == []


def test_a_dex3_climbs_without_an_aperture():
    """A Dex3-1 has no aperture to wait for."""
    node = _RetreatNode(width=None, hand='dex3')
    assert _retreat(node) is None


def test_a_failed_climb_or_prep_is_reported():
    """The climb stopping short skips prep; a failed prep is named."""
    node = _RetreatNode(lines=[False])
    assert 'stopped short' in _retreat(node)
    assert [m[0] for m in node.moves] == ['line']
    assert 'prep' in _retreat(_RetreatNode(posture=False))


def test_a_halted_arm_does_not_retreat():
    """With the arms halted nothing moves."""
    node = _RetreatNode(halt='heartbeat lost')
    assert 'halted' in _retreat(node)
    assert node.moves == []


def _cube_seen_from_the_camera(centre, edge=0.05, step=0.002, seen_front=0.6):
    """Return a cube's top face and the top `seen_front` of its camera-facing (-x) side."""
    h = edge / 2
    span = np.arange(-h, h + 1e-9, step)
    gx, gy = np.meshgrid(span, span)
    top = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, h)], axis=1)
    gy, gz = np.meshgrid(span, np.arange(h - seen_front * edge, h, step))
    front = np.stack([np.full(gy.size, -h), gy.ravel(), gz.ravel()], axis=1)
    return np.concatenate([top, front]) + centre


def test_the_top_face_centre_is_not_pulled_toward_the_camera():
    """The band's mean leans toward the camera by millimetres; the extent midpoint does not."""
    centre = np.array([0.45, -0.15, -0.075])
    cloud = _cube_seen_from_the_camera(centre)
    biased = _top_face_point(cloud)
    assert centre[0] - biased[0] > 0.003
    fixed = top_face_centre(cloud)
    np.testing.assert_allclose(fixed[:2], centre[:2], atol=0.001)
    assert fixed[2] == biased[2]


def test_the_climbs_world_target_is_up_in_an_upside_down_world():
    """With the world frame's +Z down, the climb's world target is still above the hand."""
    node = _RetreatNode(upside_down=True)
    assert _retreat(node) is None
    target_w = node.lines_w[0]
    assert target_w.position.z == pytest.approx(-(RELEASE_Z + RETREAT_UNKNOWN_CLIMB_M))
    back = node._transform_pose(target_w, 'camera_init', 'pelvis')
    assert back.position.z == pytest.approx(RELEASE_Z + RETREAT_UNKNOWN_CLIMB_M)


def test_the_pre_release_pose_is_above_in_an_upside_down_world():
    """_above raises along the pelvis's +Z, then anchors, whatever way the world's +Z points."""
    node = _RetreatNode(upside_down=True)
    pose = Pose(position=Point(x=0.4, y=-0.2, z=RELEASE_Z), orientation=Quaternion(w=1.0))
    pre_p, pre_w = node._above(pose, PRE_RELEASE_CLEARANCE_M, True)
    assert pre_p.position.z == pytest.approx(RELEASE_Z + PRE_RELEASE_CLEARANCE_M)
    assert pre_w.position.z == pytest.approx(-(RELEASE_Z + PRE_RELEASE_CLEARANCE_M))
    assert node._above(pose, PRE_RELEASE_CLEARANCE_M, False)[1] is None


def test_the_verification_runs_between_the_climb_and_prep():
    """The retreat climbs, calls the look, then goes to prep, whatever the look found."""
    node = _RetreatNode()
    assert PlaceSkill._retreat(node, SimpleNamespace(remaining=lambda: 600.0),
                               SimpleNamespace(is_cancel_requested=False), 'right',
                               'right_graspgenx_frame', 1.0,
                               after_climb=lambda m: node.moves.append(('look', m))) is None
    assert node.moves[1] == ('look', None)
    assert [m[0] for m in node.moves] == ['line', 'look', 'line', 'posture']


def test_a_marginal_stance_skips_the_look_and_goes_to_prep_in_short_steps():
    """Marginal after the climb: the look is told so, and the hand goes to prep in short goals."""
    node = _RetreatNode(marginal=True)
    assert PlaceSkill._retreat(node, SimpleNamespace(remaining=lambda: 600.0),
                               SimpleNamespace(is_cancel_requested=False), 'right',
                               'right_graspgenx_frame', 1.0,
                               after_climb=lambda m: node.moves.append(('look', m))) is None
    assert 'left_ankle_roll_joint' in node.moves[1][1]
    assert node.moves[2][:2] == ('line', PREP_POSE[2])
    assert node.steps[1] == RETREAT_MARGINAL_STEP_M


def test_a_climb_that_stops_short_does_not_look():
    """No climb, no look: the hand may be low over the tower."""
    node = _RetreatNode(lines=[False])
    PlaceSkill._retreat(node, SimpleNamespace(remaining=lambda: 600.0),
                        SimpleNamespace(is_cancel_requested=False), 'right',
                        'right_graspgenx_frame', 1.0,
                        after_climb=lambda m: node.moves.append(('look', m)))
    assert [m[0] for m in node.moves] == ['line']


def test_the_carry_goes_straight_to_the_pre_release_pose():
    """_carry: one straight way, from below as from above; False when it stops short."""
    pre = Pose(position=Point(x=0.4, y=-0.2, z=PRE_Z), orientation=Quaternion(w=1.0))
    run = SimpleNamespace(remaining=lambda: 600.0)
    gh = SimpleNamespace(is_cancel_requested=False)
    for reached in (True, False):
        node = _RetreatNode(lines=[reached])
        assert PlaceSkill._carry(node, 'right_graspgenx_frame', pre, run, gh, pre) == reached
        assert [(m[0], round(m[1], 3)) for m in node.moves] == [('line', PRE_Z)]


class _UnreachableNode:
    """Stand in for a place whose every release pose the reach model refuses short."""

    def __init__(self, residuals):
        """`residuals`: the IK shortfalls (m) the reach model reports, one per candidate."""
        from golem_skills.robots import robot_profile
        self.robot = robot_profile('h12')
        self.world_frame = 'camera_init'
        self.residuals = list(residuals)

    def walkable_steps(self, steps):
        """Walk every step."""
        return steps

    def get_parameter(self, name):
        """Return the node's parameter defaults (the pair correction off)."""
        return SimpleNamespace(value={'place_pair_correction': False}[name])

    def _frame_pose_in_pelvis(self, frame):
        """Return the hand at prep."""
        return Pose(position=Point(x=0.25, y=-0.28, z=0.18), orientation=Quaternion(w=1.0))

    def latest_joint_state(self):
        """Return no joint state."""
        return None

    def _log_carry_start(self, *args):
        """Log the carry's start as the skill does."""
        return PlaceSkill._log_carry_start(self, *args)

    def _pinch_frame_offset(self, arm):
        """Return the pinch point 0.147 m along the GraspGenX +Z."""
        T = np.eye(4)
        T[2, 3] = 0.147
        return T

    def _transform_pose(self, pose, source, target):
        """Treat the world frame as the pelvis frame."""
        return pose

    def reach_assess(self, frame, waypoints, obstacles, margin_at):
        """Refuse each candidate with the next scripted shortfall."""
        from golem_skills.reach_model import ReachResult
        r = self.residuals.pop(0) if self.residuals else 0.2
        return ReachResult(why=f'the IK stops {r * 1000:.0f} mm short', residual=(r, 0.0))

    def arm_halt_reason(self):
        """Return no halt."""
        return None

    def _above(self, *args):
        """Raise as the skill does."""
        return PlaceSkill._above(self, *args)

    def get_logger(self):
        """Return a logger that drops what it is told."""
        return SimpleNamespace(info=lambda text: None, warn=lambda text: None)


def test_an_unreachable_place_keeps_the_object_and_gives_the_step_that_helps():
    """No pose reachable here: the hand keeps the object and the message names the step found."""
    from golem_skills.reach_model import ReachResult
    node = _UnreachableNode([])

    def near_only(frame, waypoints, obstacles, margin_at):
        """Pass a release less than 0.42 m ahead, else refuse it 30 mm short."""
        if waypoints[-1][0].position.x < 0.42:
            return ReachResult(margin=0.2, joint='right_elbow_joint')
        return ReachResult(why='the IK stops 30 mm short of the release pose',
                           residual=(0.03, 0.0))
    node.reach_assess = near_only
    run = SimpleNamespace(remaining=lambda: 600.0)
    gh = SimpleNamespace(is_cancel_requested=False)
    frame, label, err = PlaceSkill._carry_to_release(
        node, run, gh, 'right', 'blue block', np.array([0.45, -0.20, -0.07]), None, 0.10, None)
    assert frame is None and 'still holds the object' in err
    # the shortest step that brings a release under 0.42 m: forward, or right then forward
    assert re.search(r'; step dx=\+0\.\d\d dy=[+-]0\.\d\d$', err)
    assert 'dx=+0.00' not in err and 'dx=-' not in err
    # only a step the legs can walk is offered
    node.walkable_steps = lambda steps: tuple(s for s in steps if s == (0.24, 0.0))
    _, _, err = PlaceSkill._carry_to_release(
        node, run, gh, 'right', 'blue block', np.array([0.45, -0.20, -0.07]), None, 0.10, None)
    assert err.endswith('; step dx=+0.24 dy=+0.00')


def test_the_carry_can_turn_the_hand_before_or_after_crossing():
    """carry_via: no via pose for a slerped turn; else the turn at the end or first."""
    from golem_skills.skills.place import carry_via, CARRY_ORDERS
    start = Pose(position=Point(x=0.25, y=-0.28, z=0.18), orientation=Quaternion(w=1.0))
    pre = Pose(position=Point(x=0.40, y=-0.20, z=0.20),
               orientation=Quaternion(x=0.0, y=0.7071068, z=0.0, w=0.7071068))
    assert CARRY_ORDERS[0] == 'turn while moving'
    assert carry_via(start, pre, CARRY_ORDERS[0]) is None
    end = carry_via(start, pre, 'turn at the end')
    assert pose_xyz(end) == pytest.approx(pose_xyz(pre))
    assert pose_quat(end) == pytest.approx(pose_quat(start))
    first = carry_via(start, pre, 'turn first')
    assert pose_xyz(first) == pytest.approx(pose_xyz(start))
    assert pose_quat(first) == pytest.approx(pose_quat(pre))
    wps = carry_waypoints(start, pre, pre, 'turn at the end')
    # the crossing reaches the pre-release position still in the start's orientation
    assert any(pose_xyz(p) == pytest.approx(pose_xyz(pre))
               and pose_quat(p) == pytest.approx(pose_quat(start)) for p, _, _, _ in wps)


def test_the_carry_moves_by_way_of_the_via_pose():
    """_carry with a turn at the end: across to the via pose, then the turn."""
    node = _RetreatNode()
    pre = Pose(position=Point(x=0.4, y=-0.2, z=PRE_Z), orientation=Quaternion(w=1.0))
    run = SimpleNamespace(remaining=lambda: 600.0)
    gh = SimpleNamespace(is_cancel_requested=False)
    assert PlaceSkill._carry(node, 'right_graspgenx_frame', pre, run, gh, pre, 'turn at the end')
    assert [m[0] for m in node.moves] == ['line', 'line']


class _AtLimitNode(_UnreachableNode):
    """Stand in for the reach model reaching every candidate only at a joint limit."""

    def publish_tf(self, transform):
        """Drop the marker."""

    def get_clock(self):
        """Return a clock whose now() has a message."""
        from builtin_interfaces.msg import Time
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))

    def reach_assess(self, frame, waypoints, obstacles, margin_at):
        """Pass each check with the right wrist pitch at its limit."""
        from golem_skills.reach_model import ReachResult
        return ReachResult(margin=0.0, joint='right_wrist_pitch_joint')


def test_releases_reached_only_at_a_joint_limit_are_tried_last_and_backed_out_of():
    """Every candidate at 0 rad: each is carried; a carry pinned short backs out, then the next."""
    node = _AtLimitNode([])
    node._limit_where = lambda *a: 'on the way there'
    node.balance_halt_reason = lambda: None
    tried = []

    def pinned(run, gh, frame, pre, release, label, order, **kwargs):
        """Stop every carry short, as a wrist pinned at its limit does."""
        tried.append(label)
        return None
    node._reach_release = pinned
    node._retrace = lambda frame, run, gh: tried.append('back') or True
    run = SimpleNamespace(remaining=lambda: 600.0)
    gh = SimpleNamespace(is_cancel_requested=False)
    frame, label, err = PlaceSkill._carry_to_release(
        node, run, gh, 'right', 'yellow block', np.array([0.50, 0.02, -0.02]), None, 0.10, None)
    assert frame is None and 'still holds the object' in err
    assert len(tried) >= 4 and tried[1] == 'back'
    assert 'no step toward it is known' in err


def test_a_release_at_a_joint_limit_says_so_in_the_result():
    """Reached only at a limit and released: the label names the kind of candidate."""
    node = _AtLimitNode([])
    node._limit_where = lambda *a: 'at the release only'
    node.balance_halt_reason = lambda: None
    node._reach_release = lambda *a, **kw: True
    frame, label, err = PlaceSkill._carry_to_release(
        node, SimpleNamespace(remaining=lambda: 600.0), SimpleNamespace(is_cancel_requested=False),
        'right', 'yellow block', np.array([0.50, 0.02, -0.02]), None, 0.10, None)
    assert err is None and label.endswith(', at a joint limit')


def test_last_resorts_go_limit_at_the_release_first_then_by_margin():
    """last_resort_order: the release-only ones first, each group by margin."""
    from golem_skills.skills.place import last_resort_order
    where = {0: 'on the way there', 1: 'at the release only', 2: 'at the release only',
             3: 'on the way there'}
    margins = {0: 0.004, 1: 0.001, 2: 0.003, 3: 0.0}
    assert last_resort_order([0, 1, 2, 3], where, margins) == [2, 1, 0, 3]


def test_a_pinned_carry_backs_out_along_its_trail_last_point_first():
    """_retrace: straight moves through the trail reversed, ending at the carry's start."""
    node = _RetreatNode()
    a, b, c = (Pose(position=Point(x=0.25, y=-0.28, z=z), orientation=Quaternion(w=1.0))
               for z in (0.10, 0.20, 0.30))
    node._carry_trail = [a, b, c]
    assert PlaceSkill._retrace(node, 'right_graspgenx_frame',
                               SimpleNamespace(remaining=lambda: 600.0),
                               SimpleNamespace(is_cancel_requested=False))
    assert [m[1] for m in node.moves] == [0.30, 0.20, 0.10]


def test_a_shortfall_on_the_transit_gives_no_step_toward_the_target():
    """Short only on the carry's way there: a step toward the target is not offered."""
    from golem_skills.reach_model import ReachResult
    node = _UnreachableNode([])
    node.reach_assess = lambda *a: ReachResult(
        why='the IK stops 26 mm / 1 deg short of the transit 3/8', residual=(0.026, 0.02))
    run = SimpleNamespace(remaining=lambda: 600.0)
    gh = SimpleNamespace(is_cancel_requested=False)
    frame, label, err = PlaceSkill._carry_to_release(
        node, run, gh, 'left', 'orange block', np.array([0.41, 0.03, -0.07]), None, 0.10, None)
    assert frame is None and 'no step toward it is known' in err and 'step about' not in err


def test_the_retreat_waits_for_the_gripper_to_read_open_before_it_moves():
    """A state still on the object first, then open: the climb starts only after the open one."""
    node = _RetreatNode(width=[49.4, 49.6, 106.0])
    assert _retreat(node) is None
    assert node.width == [106.0] and node.moves[0][0] == 'line'


def test_a_gripper_that_never_reads_open_keeps_the_hand_still():
    """Still at the object's width when the wait ends: nothing moves."""
    node = _RetreatNode(width=[49.4])
    assert 'did not read open' in _retreat(node)
    assert node.moves == []


class _StateStreamNode(_RetreatNode):
    """Stand in for the Magpie's state topic: 10 Hz states, each read at its arrival."""

    def __init__(self, aperture, stale=None, **kwargs):
        """
        Publish `aperture(t)` (mm at robot time t, s) every 0.1 s from t 0.05.

        `stale`: the aperture of one state sampled before the open command (t 1.0)
        that arrives late, at t 1.01, just after the command.
        """
        super().__init__(**kwargs)
        self.t = 1.0
        self.states = [(0.05 + 0.1 * k, aperture(0.05 + 0.1 * k)) for k in range(100)]
        if stale is not None:
            self.states.append((1.01, stale))
            self.states.sort()

    def gripper_aperture_since(self, arm, since, wait_sec):
        """Return the first state arriving after `since` within `wait_sec`, as SkillsBase does."""
        for t, mm in self.states:
            if t > since:
                if t > self.t + wait_sec:
                    break
                self.t = max(self.t, t)
                return mm
        self.t += wait_sec
        return None

    def get_logger(self):
        """Keep what is logged at INFO in `infos`."""
        self.infos = getattr(self, 'infos', [])
        return SimpleNamespace(info=self.infos.append, warn=lambda text: None)

    def _straight_line_move(self, frame, target_p, *args, **kwargs):
        """Record when the hand first moves (robot time), then move as the stand-in does."""
        self.moved_at = getattr(self, 'moved_at', self.t)
        return super()._straight_line_move(frame, target_p, *args, **kwargs)


def _release(node, held_mm=49.7):
    """Run _retreat on `node` after an open commanded at robot time 1.0; return its reason."""
    return PlaceSkill._retreat(node, SimpleNamespace(remaining=lambda: 600.0),
                               SimpleNamespace(is_cancel_requested=False), 'right',
                               'right_graspgenx_frame', 1.0, held_mm=held_mm)


def test_a_state_that_still_reads_the_object_after_the_open_returns_keeps_the_hand_still():
    """The open call succeeded, but every later state reads the block's width: no move."""
    node = _StateStreamNode(lambda t: 49.7)
    err = _release(node)
    assert 'did not read open (49.7 mm)' in err and 'release pose' in err
    assert node.moves == []


def test_a_state_stamped_before_the_open_is_not_a_reading():
    """An open state sampled before the command, then the object's width: no move."""
    node = _StateStreamNode(lambda t: 49.7, stale=106.0)
    assert 'did not read open' in _release(node)
    assert node.moves == []


def test_one_open_reading_is_not_enough():
    """A single open state followed by a closing one is not a release."""
    node = _StateStreamNode(lambda t: 106.0 if 1.2 < t < 1.3 else 49.7)
    assert 'did not read open' in _release(node)
    assert node.moves == []


def test_an_aperture_that_opens_after_0_6_s_climbs_only_once_it_reads_open():
    """The fingers open 0.6 s after the command: the hand waits, then climbs."""
    node = _StateStreamNode(lambda t: 106.0 if t >= 1.6 else 49.7)
    assert _release(node) is None
    assert node.moves[0][0] == 'line'
    assert node.moved_at >= 1.7


def test_an_aperture_past_90_mm_but_not_past_the_object_by_the_margin_is_not_open():
    """A 95 mm object needs 115 mm; 100 mm is still on it."""
    node = _StateStreamNode(lambda t: 100.0)
    assert 'did not read open' in _release(node, held_mm=95.0)
    assert node.moves == []


def test_the_release_logs_the_gripper_states_through_the_climbs_first_second():
    """Every state from the open to 1 s into the climb is logged, with its time and aperture."""
    node = _StateStreamNode(lambda t: 106.0 if t >= 1.3 else 49.7)
    assert _release(node) is None
    line = [m for m in node.infos if 'states from the open' in m][0]
    assert '+0.05s 49.7mm' in line and '+0.35s 106.0mm' in line
    assert '+1.35s' in line and '+1.55s' not in line   # the climb started at +0.45 s


def test_a_gripper_that_never_opens_keeps_the_hand_at_the_release_pose():
    """No state reads open within RELEASE_OPEN_WAIT_SEC: no move, the reason given."""
    node = _StateStreamNode(lambda t: 49.7)
    node.states = []
    err = _release(node)
    assert 'did not read open (no state)' in err
    assert node.moves == [] and node.t >= 1.0 + RELEASE_OPEN_WAIT_SEC


@pytest.mark.parametrize('pitch_deg, climb', [(90.0, 0.093), (60.0, 0.090), (0.0, 0.080)])
def test_the_climb_lifts_the_open_pads_clear_of_the_object_top(pitch_deg, climb):
    """retreat_climb: height less hang, plus the pads' drop along the approach, plus clearance."""
    from golem_skills.skills.place import OPEN_TIP_BEYOND_PINCH_M, RETREAT_TIP_CLEARANCE_M
    from golem_skills.skills.place import retreat_climb
    approach_z = -np.sin(np.radians(pitch_deg))
    got = retreat_climb(0.05, 0.03, approach_z)
    assert got == pytest.approx(max(RETREAT_MIN_CLIMB_M, 0.05 - 0.03 + OPEN_TIP_BEYOND_PINCH_M
                                    * np.sin(np.radians(pitch_deg)) + RETREAT_TIP_CLEARANCE_M))
    assert got == pytest.approx(climb, abs=0.001)
    assert retreat_climb(None, 0.03, -1.0) == RETREAT_UNKNOWN_CLIMB_M
    assert retreat_climb(0.05, 0.10, -1.0) == RETREAT_MIN_CLIMB_M


def test_the_climb_is_the_retreat_s_first_move_and_is_vertical():
    """SAFETY: the sized climb goes straight up first; the look and prep come after it."""
    node = _RetreatNode()
    assert PlaceSkill._retreat(node, SimpleNamespace(remaining=lambda: 600.0),
                               SimpleNamespace(is_cancel_requested=False), 'right',
                               'right_graspgenx_frame', 1.0,
                               after_climb=lambda m: node.moves.append(('look', m)),
                               climb=0.07) is None
    assert node.moves[0][:2] == ('line', pytest.approx(RELEASE_Z + 0.07))
    assert [m[0] for m in node.moves] == ['line', 'look', 'line', 'posture']


def test_a_place_on_a_sliding_base_stops_without_opening_or_moving_the_hand():
    """SAFETY: the base slides during the carry: the arms halt, the hand stays shut and still."""
    from builtin_interfaces.msg import Time as TimeMsg
    from custom_ros_messages.action import SkillPlace
    from golem_skills.pelvis_watch import PelvisWatch

    class _SlidingNode(_ArmNode, PelvisWatch):
        """Run _place with the target seen by the head and a carry the base slides under."""

        _place, _reach_release = PlaceSkill._place, PlaceSkill._reach_release

        def __getattr__(self, name):
            """Do nothing for the parts of the place this test is not about."""
            if name.startswith('__') or name in ('leg_balance',):
                raise AttributeError(name)
            return lambda *_a, **_kw: None

        def arm_halt_reason(self):
            """Return the slide, as the node's halt check does."""
            return self.slide_reason()

        def _pelvis_in_world(self, when=None, wait_sec=0.5):
            """Return the base, 12 cm to its left once the hand has moved."""
            T = np.eye(4)
            T[1, 3] = 0.12 if self.moves else 0.0
            return T

        def _carry_to_release(self, run, gh, arm, place, top_p, top_w, height, outcome):
            """Carry as the skill does, then say how it ended."""
            pre = Pose(position=Point(z=PRE_Z), orientation=Quaternion(w=1.0))
            self.reached = self._reach_release(run, gh, 'right_graspgenx_frame', (pre, pre),
                                               (pre, pre), 'test')
            return None, None, f'arm halted during the place: {self.arm_halt_reason()}'

    # the descent stops short, as a goal canceled by the halt does
    node = _SlidingNode(lines=[False])
    opened, ended = [], []
    node.robot = SimpleNamespace(hand='magpie')
    node.world_frame = 'camera_init'
    node.robot_now = lambda: 0.0
    node._timeout_sec = lambda goal: 60.0
    node.get_logger = _NoopLogger
    node._last_grasp_outcome = None
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=TimeMsg))
    node.clear_head_view = lambda *_: True
    node.gripper_aperture = lambda arm: HELD_MM if arm == 'right' else 106.0
    node.open_gripper = lambda arm: opened.append(arm)
    node._tower_aim = lambda place, top_p, top_w: (top_p, top_w)
    cloud = np.random.default_rng(0).uniform(-0.02, 0.02, (200, 3)) + (0.45, -0.2, -0.1)
    node.find_target = lambda *_a, **_kw: (SimpleNamespace(
        camera='head', arm=None, obj_cloud=cloud, seen_from=np.eye(4),
        entry=SimpleNamespace(by_name=False)), None)
    gh = SimpleNamespace(
        request=SkillPlace.Goal(place_target='red block'), is_cancel_requested=False,
        publish_feedback=lambda _fb: None, abort=lambda: ended.append('aborted'))
    result = node._place(gh)
    assert ended == ['aborted'] and not opened and node.reached is False
    # the carry and the descent, and no move back up after the slide
    assert [m[0] for m in node.moves] == ['carry', 'line']
    assert 'moved 12 cm' in result.message and 'take a new stance' in result.message


def _level_world(upside_down):
    """Return the 4x4 of the level 'odom' frame in the world; FAST-LIO's hangs upside down."""
    return np.diag([1.0, -1.0, -1.0, 1.0]) if upside_down else np.eye(4)


def _pelvis_at(yaw_deg, lean_deg=0.0, upside_down=False, xy=(0.0, 0.0)):
    """Return the pelvis's 4x4 world pose: heading `yaw_deg`, leaning forward `lean_deg`."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('ZY', [yaw_deg, lean_deg], degrees=True).as_matrix()
    T[:2, 3] = xy
    return _level_world(upside_down) @ T


class _TurnedNode(_AtLimitNode):
    """Stand in for a robot that turned since its grasp; every release is reachable."""

    def __init__(self, now, upside_down=False, level=True):
        """`now`: the pelvis's 4x4 world pose at the place; `level`: whether TF has 'odom'."""
        super().__init__([])
        self.now, self.upside_down, self.level = now, upside_down, level
        self.released = []

    def _pelvis_in_world(self, when=None, wait_sec=0.5):
        """Return the pelvis's pose."""
        return self.now

    def _in_world(self, frame):
        """Return the 4x4 pose of `frame` in the world, or None."""
        if frame == 'odom':
            return _level_world(self.upside_down) if self.level else None
        return self.now if frame == 'pelvis' else np.eye(4)

    def _transform_pose(self, pose, source, target):
        """Transform between the world, 'odom' and pelvis frames."""
        a, b = self._in_world(source), self._in_world(target)
        if a is None or b is None:
            return None
        return matrix_to_pose(np.linalg.inv(b) @ a @ pose_to_matrix(pose))

    def reach_assess(self, frame, waypoints, obstacles, margin_at):
        """Reach every pose with margin."""
        from golem_skills.reach_model import ReachResult
        return ReachResult(margin=0.5, joint='right_elbow_joint')

    def _reach_release(self, run, gh, frame, pre, release, label, order, **kwargs):
        """Record the release pose (pelvis frame) and refuse it."""
        self.released.append(release[0])
        return False


# a grasp 60 deg down, straight ahead of the robot, level in the world
GRASP_AHEAD = np.eye(4)
GRASP_AHEAD[:3, :3] = Rotation.from_euler('y', 150.0, degrees=True).as_matrix()
GRASP_AHEAD[:3, 3] = (0.45, -0.20, 0.0)


def _first_release(node, upside_down, pelvis_w, frame='camera_init'):
    """Set down what was grasped at heading 20 deg; return the first release's 3x3 in the level."""
    bottom = np.linalg.inv(GRASP_AHEAD[:3, :3]) @ [0.0, 0.0, -0.045]
    grasp = (GRASP_AHEAD if frame == 'pelvis' else
             _pelvis_at(20.0, 0.0, upside_down) @ GRASP_AHEAD)
    outcome = SimpleNamespace(arm='right', pose=matrix_to_pose(grasp), frame=frame,
                              pelvis_w=pelvis_w, bottom_in_hand=bottom, height=0.05)
    top_w = node._transform_pose(Pose(position=Point(x=TOP[0], y=TOP[1], z=TOP[2]),
                                      orientation=Quaternion(w=1.0)), 'pelvis', 'camera_init')
    PlaceSkill._carry_to_release(
        node, SimpleNamespace(remaining=lambda: 600.0), SimpleNamespace(is_cancel_requested=False),
        'right', 'blue block', np.array(TOP), top_w, 0.0, outcome)
    first = pose_to_matrix(node.released[0])
    np.testing.assert_allclose((first @ np.append(bottom, 1.0))[:3],
                               np.array(TOP) + [0.0, 0.0, SET_DOWN_GAP_M], atol=1e-9)
    return (_level_world(upside_down) @ node.now @ first)[:3, :3]


@pytest.mark.parametrize('upside_down', [False, True])
@pytest.mark.parametrize('lean', [0.0, 5.0])
@pytest.mark.parametrize('turned', [0.0, 30.0, 90.0, 180.0, -135.0])
def test_the_set_down_keeps_the_hands_direction_relative_to_the_robot(turned, lean, upside_down):
    """
    The first set-down pose points the hand as at the grasp, seen from the robot, after any turn.

    The object, level at the grasp, is level at the release too, while the robot leans at both.
    """
    node = _TurnedNode(_pelvis_at(20.0 + turned, lean, upside_down, (0.4, -0.3)), upside_down)
    first = _first_release(node, upside_down, _pelvis_at(20.0, 5.0, upside_down))
    want = _pelvis_at(20.0 + turned)[:3, :3] @ GRASP_AHEAD[:3, :3]
    assert np.degrees(Rotation.from_matrix(first @ want.T).magnitude()) < 1.0
    np.testing.assert_allclose(first[2], GRASP_AHEAD[2, :3], atol=1e-9)


@pytest.mark.parametrize('missing', ['the vertical', 'the pelvis at the grasp'])
def test_a_set_down_that_cannot_be_turned_stays_level(missing):
    """Without 'odom' or the pelvis's pose at the grasp the object keeps its tilt and heading."""
    node = _TurnedNode(_pelvis_at(110.0, 5.0, True), True, level=missing != 'the vertical')
    first = _first_release(
        node, True, None if missing != 'the vertical' else _pelvis_at(20.0, 5.0, True))
    want = _pelvis_at(20.0)[:3, :3] @ GRASP_AHEAD[:3, :3]
    np.testing.assert_allclose(first, want, atol=1e-9)


def test_a_grasp_kept_in_the_pelvis_frame_is_not_turned_twice():
    """Without the world TF at the grasp its pose turned with the robot already."""
    node = _TurnedNode(_pelvis_at(110.0))
    first = _first_release(node, False, _pelvis_at(20.0), frame='pelvis')
    np.testing.assert_allclose(first, _pelvis_at(110.0)[:3, :3] @ GRASP_AHEAD[:3, :3], atol=1e-9)
