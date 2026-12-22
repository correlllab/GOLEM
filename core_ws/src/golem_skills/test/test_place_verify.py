"""
Test /skill/place's verification look: where the hand looks from, the verdict and its messages.

The look runs on stand-in nodes; no ROS graph is needed. Importing the skill needs the
workspace's messages.
"""

from types import SimpleNamespace

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Pose, Quaternion
import numpy as np
import pytest

from golem_skills.look_aim import project
from golem_skills.target_memory import ObjectMemory
from golem_skills.perception_utils import pose_quat, pose_xyz, quat_to_rot
from golem_skills.skills.place import (PlaceSkill, RETREAT_MIN_CLIMB_M, VERIFY_AIM, VERIFY_DEPTH_M,
                                       VERIFY_MAX_HAND_SHIFT_M, VERIFY_MAX_LOOKS,
                                       VERIFY_MIN_RISE_M,
                                       VERIFY_RISE_TOL_FRACTION, place_result, place_verdict,
                                       verify_pose, verify_tries)

# a camera 3 cm behind and 2 cm above the pinch point, looking along the pinch +X
# (the hand's approach), its image x along the pinch +Y: a stand-in for the Magpie's
T_PINCH_CAM = np.array([[0.0, 0.0, 1.0, -0.03],
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.02],
                        [0.0, 0.0, 0.0, 1.0]])
K = [231.0, 0.0, 128.0, 0.0, 231.0, 128.0, 0.0, 0.0, 1.0]
SIZE = (256, 256)
# the pinch frame pointing straight down (+X down), as a top-down release leaves it
DOWN = Quaternion(x=0.0, y=0.7071068, z=0.0, w=0.7071068)
TARGET_TOP = np.array([0.40, -0.20, -0.11])
CUBE = 0.05


def _hand(z=0.05):
    """Return the hand over the target, pointing down, at pelvis height `z`."""
    return Pose(position=Point(x=0.40, y=-0.20, z=z), orientation=DOWN)


def test_the_verification_pose_puts_the_expected_top_at_the_aim_pixel():
    """verify_pose keeps the orientation and puts the top at VERIFY_AIM, VERIFY_DEPTH_M deep."""
    top = TARGET_TOP + [0.0, 0.0, CUBE]
    goal = verify_pose(_hand(), top, T_PINCH_CAM, K, SIZE)
    np.testing.assert_allclose(pose_quat(goal), pose_quat(_hand()), atol=1e-9)
    u, v, d = project(top, pose_xyz(goal), quat_to_rot(*pose_quat(goal)), T_PINCH_CAM, K)
    assert (u / SIZE[0], v / SIZE[1]) == pytest.approx(VERIFY_AIM, abs=1e-6)
    assert d == pytest.approx(VERIFY_DEPTH_M, abs=1e-9)
    # the hand stands above the placed top
    assert pose_xyz(goal)[2] > top[2] + 0.15


def test_a_block_set_on_the_target_is_on_it():
    """One cube height up and 14 mm across: on the target, with the offset in the text."""
    on, text = place_verdict(TARGET_TOP + [0.014, 0.0, CUBE], TARGET_TOP, CUBE)
    assert on and 'centre 14 mm' in text and 'dx +14' in text and 'top +50 mm' in text


def test_a_block_beside_the_tower_is_not_on_it():
    """At table height, its top below the target's: not on it, and the text says so."""
    on, text = place_verdict(TARGET_TOP + [0.07, 0.0, -0.05], TARGET_TOP, CUBE)
    assert on is False and 'table height' in text


def test_the_looks_horizontal_offset_is_reported_not_judged():
    """At the right height a 46 mm offset (the look's error, not the block's) stays on it."""
    on, text = place_verdict(TARGET_TOP + [-0.045, 0.01, CUBE], TARGET_TOP, CUBE)
    assert on is True and 'centre 46 mm' in text and 'as the look measures it' in text


def test_a_block_too_high_is_not_verified():
    """A top more than half a height above expected is camera/pelvis offset: not verified."""
    rise = CUBE * (1 + VERIFY_RISE_TOL_FRACTION) + 0.005
    on, text = place_verdict(TARGET_TOP + [0.0, 0.0, rise], TARGET_TOP, CUBE)
    assert on is None and 'not verified' in text and 'higher' in text


def test_without_a_height_the_top_must_rise_above_the_target():
    """Without the object's height, a top VERIFY_MIN_RISE_M up counts; level with it does not."""
    assert place_verdict(TARGET_TOP + [0.0, 0.0, VERIFY_MIN_RISE_M + 0.01], TARGET_TOP, None)[0]
    assert place_verdict(TARGET_TOP + [0.0, 0.0, 0.0], TARGET_TOP, None)[0] is False


def test_the_result_messages():
    """On: success with the offset; off: failure naming it; not seen: success, not verified."""
    ok, msg = place_result('released', 'purple block', 'blue block', (True, 'centre 9 mm'))
    assert ok and "verified on 'blue block': centre 9 mm" in msg
    ok, msg = place_result('released', 'purple block', 'blue block', (False, 'table height'))
    assert not ok and "'purple block' is not on 'blue block': table height" in msg
    ok, msg = place_result('released', 'purple block', 'blue block', (None, 'not verified: x'))
    assert ok and 'placed, not verified: x' in msg
    ok, msg = place_result('released', 'purple block', 'blue block', None)
    assert ok and 'not verified' in msg


class _VerifyNode:
    """Stand in for the skills node during the verification looks."""

    def __init__(self, sight=None, line_ok=True, cameras=True, halt=None, later=None,
                 refuse=False, legs=None, climbed=None):
        """
        Script the looks: `sight` the first look's cloud (or None), `later` every later one's.

        `line_ok`: the straight move reaches; `refuse`: the reach model refuses
        every planned look; `halt`: the arms' halt reason; `legs`: the least leg
        margins leg_balance returns, one per call (None: no fresh reading);
        `climbed`: the hand after the climb (default CLIMBED).
        """
        self.robot = SimpleNamespace(
            look_postures={'right': (0.2, -0.2, 0.1) + tuple(pose_quat(_hand()))}
            if cameras else {},
            prep_posture={'left': 'left prep', 'right': 'right prep'},
            pinch_frames={'right': 'right_grasp_frame'}, look_aim_ladder=())
        self.world_frame = 'camera_init'
        self.sights = [sight]
        self.later, self.line_ok, self.halt, self.refuse = later, line_ok, halt, refuse
        self.calls, self.remembered = [], []
        self.object_memory = ObjectMemory()
        self.legs = list(legs or [])
        self.climbed = climbed

    def robot_now(self):
        """Return robot time zero."""
        return 0.0

    def pelvis_in_world(self):
        """Return the pelvis at the world's origin."""
        return (0.0, 0.0, 0.0)

    def _remember_placed(self, *args):
        """Remember as the skill does."""
        return PlaceSkill._remember_placed(self, *args)

    def _verify_move(self, *args):
        """Move as the skill does."""
        return PlaceSkill._verify_move(self, *args)

    def _transform_pose(self, pose, source, target):
        """Treat the world frame as the pelvis frame."""
        return pose

    def _camera_model(self, arm):
        """Return the stand-in camera."""
        return (T_PINCH_CAM, K, SIZE), None

    def _frame_pose_in_pelvis(self, frame):
        """Return the hand after the climb, out to the side of the target as after a reach."""
        return self.climbed or CLIMBED

    def _straight_line_move(self, frame, target, run, gh, *args, **kwargs):
        """Record the straight move to look; return the scripted answer."""
        self.calls.append(('straight', pose_xyz(target)))
        return self.line_ok

    def reach_check(self, frame, waypoints, obstacles):
        """Return the scripted refusal."""
        return 'refused' if self.refuse else None

    def goto_posture(self, name, posture, outer_gh=None):
        """Record the planned move to look; reach it."""
        self.calls.append(('posture', posture))
        return True

    def arm_halt_reason(self):
        """Return the scripted halt."""
        return self.halt

    def leg_balance(self):
        """Return the next scripted least leg margin; record the reading."""
        self.calls.append(('legs',))
        margin = self.legs.pop(0) if self.legs else None
        return margin, 'right_ankle_roll_joint', margin is None or margin < 0.16

    def balance_halt_reason(self):
        """Return no lean."""
        return None

    def get_clock(self):
        """Return a clock whose sleep returns at once and whose now is zero."""
        return SimpleNamespace(sleep_for=lambda d: None,
                               now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=0)))

    def _wait_frame(self, arm, after):
        """Return a stand-in frame."""
        return 'frame'

    def _sight(self, obj, arm, frame, after, gh, ref=None):
        """Record the look; return the scripted sighting."""
        self.calls.append(('sight', obj, tuple(np.round(ref, 3))))
        cloud = self.sights.pop(0) if self.sights else self.later
        if cloud is None:
            return None, 'no box'
        return SimpleNamespace(obj_cloud=cloud, scene=None, seen_from=None), None

    def remember_seen(self, obj, cloud, source, scene=None, seen_from=None):
        """Record the memory entry written."""
        self.remembered.append((obj, source))

    def get_logger(self):
        """Return a logger that drops what it is told."""
        return SimpleNamespace(info=lambda text: None, warn=lambda text: None)


# the hand after the release's climb, farther from the body than the target (as an
# arm reaching to a tower stands), so the looks over the target are inward of it
CLIMBED = Pose(position=Point(x=0.42, y=-0.26, z=0.05 + RETREAT_MIN_CLIMB_M), orientation=DOWN)


def _cube_top(centre_top):
    """Return a top-face cloud of a cube whose top-face centre is `centre_top`."""
    g = np.arange(-0.02, 0.0201, 0.004)
    gx, gy = np.meshgrid(g, g)
    return np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1) + centre_top


def _verify(node, name='purple block', height=CUBE, bottom=None, guard=False):
    """Run _verify_place for the right hand on the target; return its (on, text)."""
    return PlaceSkill._verify_place(
        node, SimpleNamespace(remaining=lambda: 600.0),
        SimpleNamespace(is_cancel_requested=False), 'right', name, 'blue block',
        TARGET_TOP, None, height, bottom, guard=guard)


ON_TOP = TARGET_TOP + [0.0, 0.0, CUBE]


def test_the_first_look_is_straight_up_from_the_release():
    """The hand moves straight (unplanned) to verify_pose in its own orientation, then looks."""
    node = _VerifyNode(sight=_cube_top(ON_TOP + [0.01, 0.0, 0.0]))
    on, text = _verify(node)
    assert on and 'top +50 mm' in text
    assert [c[0] for c in node.calls] == ['straight', 'sight']
    goal = verify_pose(CLIMBED, ON_TOP, T_PINCH_CAM, K, SIZE)
    np.testing.assert_allclose(node.calls[0][1], pose_xyz(goal), atol=1e-9)
    assert node.calls[1][2] == tuple(np.round(ON_TOP, 3))
    assert node.remembered == [('purple block', 'right_hand')]


def test_a_later_look_sees_what_the_first_missed():
    """Nothing from straight above, then the look posture's pose sees it: verified, unplanned."""
    node = _VerifyNode(sight=None, later=_cube_top(ON_TOP))
    on, _ = _verify(node)
    assert on is True
    assert [c[0] for c in node.calls] == ['straight', 'sight', 'straight', 'sight']


def test_a_seen_block_beside_the_tower_is_not_on_it_and_is_remembered_where_it_is():
    """Seen at table height: not on the target; the memory still takes where it lies."""
    node = _VerifyNode(sight=_cube_top(TARGET_TOP + [0.08, 0.0, -0.05]))
    on, text = _verify(node)
    assert on is False and 'table height' in text
    assert node.remembered == [('purple block', 'right_hand')]


def test_an_unseen_block_is_not_verified_and_the_memory_is_left_alone():
    """No look sees it: not verified, at most VERIFY_MAX_LOOKS looks, no memory written."""
    node = _VerifyNode(sight=None)
    on, text = _verify(node)
    assert on is None and 'not verified' in text and 'no box' in text
    assert sum(c[0] == 'sight' for c in node.calls) <= VERIFY_MAX_LOOKS
    assert node.remembered == []


def test_a_refused_planned_look_is_skipped_without_moving():
    """The reach model refusing the later looks: no planned move, not verified."""
    node = _VerifyNode(sight=None, refuse=True)
    on, text = _verify(node)
    assert on is None and 'refuses' in text
    assert [c[0] for c in node.calls] == ['straight', 'sight']


def test_no_name_no_camera_or_a_halt_means_no_look():
    """Without the object's name, a hand camera, or with the arms halted, nothing looks."""
    for node, name in ((_VerifyNode(), None), (_VerifyNode(cameras=False), 'purple block'),
                       (_VerifyNode(line_ok=False, halt='heartbeat lost'), 'purple block')):
        on, text = _verify(node, name=name)
        assert on is None and 'not verified' in text
        assert not any(c[0] == 'sight' for c in node.calls)


def test_a_straight_move_that_stops_short_still_looks():
    """The camera looks from wherever the straight move stopped, unless the arms halted."""
    node = _VerifyNode(sight=_cube_top(ON_TOP), line_ok=False)
    assert _verify(node)[0] is True


def test_a_move_that_stops_short_ends_the_looks():
    """After a look from where a move stopped (maybe the balance guard), no further move."""
    node = _VerifyNode(sight=None, later=_cube_top(ON_TOP), line_ok=False)
    on, text = _verify(node)
    assert on is None and 'not verified' in text
    assert [c[0] for c in node.calls] == ['straight', 'sight']


def test_far_looks_are_dropped_and_the_rest_go_nearest_the_body_first():
    """verify_tries: straight first; within the shift bound by distance from the body."""
    cur = _hand(0.15)
    straight = _hand(0.30)
    planned = Pose(position=Point(x=0.35, y=-0.20, z=0.25), orientation=DOWN)
    q = tuple(pose_quat(_hand()))
    far = (0.19, -0.40, 0.13) + q          # 0.40 m to the side: the one that tipped the robot
    near = (0.30, -0.15, 0.20) + q
    tries = verify_tries(cur, straight, planned, [far, near])
    assert [k for k, _ in tries] == ['straight', 'aimed', 'look posture']
    assert pose_xyz(tries[1][1]) == pytest.approx((0.30, -0.15, 0.20))
    assert all(np.linalg.norm(pose_xyz(p) - pose_xyz(cur)) <= VERIFY_MAX_HAND_SHIFT_M
               for k, p in tries[1:])
    assert len(verify_tries(cur, straight, planned, [near] * 5)) == VERIFY_MAX_LOOKS


def test_a_block_verified_on_the_target_is_remembered_where_the_release_put_it():
    """On the target: the memory's top is the release's bottom point raised to the seen top."""
    node = _VerifyNode(sight=_cube_top(TARGET_TOP + [0.03, 0.0, CUBE]))
    bottom = (tuple(TARGET_TOP + [0.004, 0.002, 0.0]), 'pelvis')
    on, _ = _verify(node, bottom=bottom)
    assert on is True and node.remembered == []
    e = node.object_memory.recall('purple block')
    assert e.source == 'right_hand'
    np.testing.assert_allclose(e.top, TARGET_TOP + [0.004, 0.002, CUBE], atol=1e-9)
    np.testing.assert_allclose(e.bottom, bottom[0], atol=1e-9)


def test_a_block_seen_off_the_target_is_remembered_where_the_look_saw_it():
    """Off the target the release's point is not trusted: the look's cloud is remembered."""
    node = _VerifyNode(sight=_cube_top(TARGET_TOP + [0.08, 0.0, -0.05]))
    on, _ = _verify(node, bottom=(tuple(TARGET_TOP), 'pelvis'))
    assert on is False and node.remembered == [('purple block', 'right_hand')]


class _ReleaseNode:
    """Stand in for the release's memory write: a hand pose and the memory."""

    def __init__(self):
        """Hold the right hand's purple block in an empty memory."""
        self.robot = SimpleNamespace(pinch_frames={'right': 'right_grasp_frame'})
        self.world_frame = 'camera_init'
        self.object_memory = ObjectMemory()
        self.object_memory.hold('purple block', 'right', 0.0)

    def _transform_pose(self, pose, source, target):
        """Treat the world frame as the pelvis frame."""
        return pose

    def memory_point_in_pelvis(self, entry):
        """Return the entry's point as is."""
        return np.asarray(entry.point, dtype=float)

    def measured_frame_pose(self, frame):
        """Return the pinch point at the release."""
        return Pose(position=Point(x=0.4, y=-0.2, z=0.0), orientation=Quaternion(w=1.0))

    def robot_now(self):
        """Return robot time 5 s."""
        return 5.0

    def pelvis_in_world(self):
        """Return the pelvis at the world's origin."""
        return (0.0, 0.0, 0.0)


def test_a_release_with_its_bottom_and_height_is_a_fresh_place_target():
    """The bottom from the hand and the height give the entry a top that fresh() accepts."""
    node = _ReleaseNode()
    bottom = ((0.41, -0.19, -0.07), 'camera_init')
    assert PlaceSkill._remember_release(node, 'right', bottom, CUBE) == 'purple block'
    e, why = node.object_memory.fresh('purple block', 10.0, (0.0, 0.0, 0.0))
    assert why is None and e.source == 'placed'
    np.testing.assert_allclose(e.top, (0.41, -0.19, -0.02), atol=1e-9)


def test_an_object_let_go_above_its_target_is_remembered_on_it():
    """A bottom 3 cm over the target's top drops onto it; one under it or far over stays."""
    node = _ReleaseNode()
    node.world_frame = 'camera_init'
    node._transform_pose = lambda pose, src, dst: pose
    node._world_point_in_pelvis = lambda w: np.array([w.position.x, w.position.y, w.position.z])
    top = Pose(position=Point(x=0.40, y=-0.20, z=-0.10))

    def landed(z):
        """Return the remembered bottom's z for an object let go with its bottom at `z`."""
        point, frame = PlaceSkill._landed_bottom(node, ((0.41, -0.19, z), 'camera_init'), top)
        assert point[:2] == (0.41, -0.19) and frame == 'camera_init'
        return point[2]
    assert landed(-0.07) == pytest.approx(-0.10)
    assert landed(-0.105) == pytest.approx(-0.105) and landed(0.0) == pytest.approx(0.0)
    assert PlaceSkill._landed_bottom(node, None, top) is None


def test_a_release_without_its_bottom_is_only_a_hint():
    """Without the bottom the entry is the pinch point, which fresh() refuses."""
    node = _ReleaseNode()
    assert PlaceSkill._remember_release(node, 'right', None, CUBE) == 'purple block'
    e = node.object_memory.recall('purple block')
    assert e.point == (0.4, -0.2, 0.0) and e.top is None
    assert node.object_memory.fresh('purple block', 10.0, (0.0, 0.0, 0.0))[0] is None


def test_the_estimates_error_on_a_standing_block_is_within_half_a_height():
    """-16 and +13 mm off one height (Blocks sim, on target): on; level with the target: off."""
    for err in (-0.016, 0.013, -0.024):
        assert place_verdict(TARGET_TOP + [0.0, 0.0, CUBE + err], TARGET_TOP, CUBE)[0] is True
    on, text = place_verdict(TARGET_TOP + [0.06, 0.0, 0.0], TARGET_TOP, CUBE)
    assert on is False and 'table height' in text


def test_a_look_farther_out_than_the_hand_is_not_made():
    """verify_tries drops any look, the straight one too, that moves the hand outward."""
    cur = _hand(0.15)
    q = tuple(pose_quat(_hand()))
    outward = Pose(position=Point(x=0.40, y=-0.26, z=0.20), orientation=DOWN)
    inward = (0.36, -0.18, 0.20) + q
    tries = verify_tries(cur, outward, outward, [inward])
    assert [k for k, _ in tries] == ['aimed']
    assert verify_tries(cur, outward, outward, []) == []


def test_a_look_that_turns_the_hand_much_is_not_made():
    """verify_tries keeps only looks within VERIFY_MAX_TURN_RAD of the hand's orientation."""
    from golem_skills.skills.place import VERIFY_MAX_TURN_RAD
    cur = _hand(0.15)
    straight = _hand(0.30)
    a = VERIFY_MAX_TURN_RAD + 0.3
    turned = Pose(position=Point(x=0.38, y=-0.19, z=0.25),
                  orientation=Quaternion(x=0.0, y=float(np.sin((np.pi / 2 - a) / 2)), z=0.0,
                                         w=float(np.cos((np.pi / 2 - a) / 2))))
    q_small = Quaternion(x=0.0, y=float(np.sin((np.pi / 2 - 0.2) / 2)), z=0.0,
                         w=float(np.cos((np.pi / 2 - 0.2) / 2)))
    slight = Pose(position=Point(x=0.37, y=-0.19, z=0.25), orientation=q_small)
    aimed = [tuple(pose_xyz(slight)) + tuple(pose_quat(slight))]
    tries = verify_tries(cur, straight, turned, aimed)
    assert [k for k, _ in tries] == ['straight', 'aimed']


def test_heights_are_logged_in_the_level_frame_when_it_exists():
    """_log_level_height logs a pelvis point's height in odom; nothing without the TF."""
    lines = []

    class _Node:
        """Stand in: odom is the pelvis raised 1 m, or missing."""

        def __init__(self, have):
            """`have`: whether the odom TF exists."""
            self.have = have

        def _transform_pose(self, pose, source, target):
            """Raise the pose 1 m into odom, or fail."""
            if not self.have:
                return None
            return Pose(position=Point(x=pose.position.x, y=pose.position.y,
                                       z=pose.position.z + 1.0))

        def get_logger(self):
            """Record what is logged."""
            return SimpleNamespace(info=lines.append)

    PlaceSkill._log_level_height(_Node(True), 'target top (head camera)', (0.4, 0.2, -0.07))
    PlaceSkill._log_level_height(_Node(False), 'target top (head camera)', (0.4, 0.2, -0.07))
    assert lines == ['place: target top (head camera) at odom z 0.9300 m']


@pytest.mark.parametrize('balance, marginal, words', [
    ((0.30, 'left_ankle_roll_joint', False), False, 'left_ankle_roll_joint 0.300 rad'),
    ((0.12, 'left_ankle_roll_joint', True), True, '(marginal)'),
    ((None, None, True), True, 'no fresh leg reading'),
])
def test_the_legs_margin_is_logged_and_says_whether_to_look(balance, marginal, words):
    """_log_balance logs leg_balance's margin and returns whether the stance is marginal."""
    lines = []
    node = SimpleNamespace(leg_balance=lambda: balance,
                           get_logger=lambda: SimpleNamespace(info=lines.append))
    got, _ = PlaceSkill._log_balance(node, 'after the retreat in')
    assert got is marginal and words in lines[0] and 'after the retreat in' in lines[0]


def test_look_offsets_give_the_shift_the_outward_move_and_the_turn():
    """look_offsets: the distance, the change of distance from the body's axis, the turn."""
    from golem_skills.skills.place import look_offsets
    cur = Pose(position=Point(x=0.30, y=-0.40, z=0.0), orientation=Quaternion(w=1.0))
    out = Pose(position=Point(x=0.36, y=-0.48, z=0.0),
               orientation=Quaternion(z=float(np.sin(0.2)), w=float(np.cos(0.2))))
    shift, outward, turn = look_offsets(cur, out)
    assert shift == pytest.approx(0.10)
    assert outward == pytest.approx(0.10)
    assert turn == pytest.approx(0.4)


def test_the_straight_look_may_lie_farther_from_the_hand_than_the_others():
    """A straight look 18 cm above the hand, unturned and inward, is kept; another there is not."""
    cur = Pose(position=Point(x=0.45, y=-0.15, z=0.05), orientation=Quaternion(w=1.0))
    up = Pose(position=Point(x=0.44, y=-0.15, z=0.23), orientation=Quaternion(w=1.0))
    tries = verify_tries(cur, up, up, [])
    assert [k for k, _ in tries] == ['straight']
    far = Pose(position=Point(x=0.44, y=-0.15, z=0.30), orientation=Quaternion(w=1.0))
    assert verify_tries(cur, far, up, []) == []


def test_a_sighting_far_off_and_too_high_is_not_judged():
    """Seen 11 cm off and 4 cm high (the look's error): not verified and not remembered."""
    node = _VerifyNode(sight=_cube_top(ON_TOP + [-0.068, -0.091, 0.039]))
    on, text = _verify(node)
    assert on is None and 'not verified' in text and 'from where it was released' in text
    assert node.remembered == []


def test_no_verification_look_goes_below_the_climbed_hand():
    """SAFETY: a look lower than the hand after the climb is never tried."""
    cur = Pose(position=Point(x=0.45, y=-0.15, z=0.10), orientation=Quaternion(w=1.0))
    low = Pose(position=Point(x=0.44, y=-0.15, z=0.08), orientation=Quaternion(w=1.0))
    assert verify_tries(cur, low, low, []) == []


def test_the_verdict_compares_against_the_top_the_release_aimed_at():
    """A world anchor that slid 10 cm over the climb is not the reference: the release's top is."""
    from golem_skills.grasp_synthesis.common import pose_at
    node = _VerifyNode(sight=_cube_top(ON_TOP))
    node._transform_pose = lambda pose, source, target: pose
    slid = pose_at(TARGET_TOP + [-0.098, -0.086, -0.03])
    on, text = PlaceSkill._verify_place(
        node, SimpleNamespace(remaining=lambda: 600.0),
        SimpleNamespace(is_cancel_requested=False), 'right', 'purple block', 'blue block',
        TARGET_TOP, slid, CUBE, None, release_top=TARGET_TOP)
    assert on is True, text
    on, text = PlaceSkill._verify_place(
        node, SimpleNamespace(remaining=lambda: 600.0),
        SimpleNamespace(is_cancel_requested=False), 'right', 'purple block', 'blue block',
        TARGET_TOP, slid, CUBE, None)
    assert on is not True


def test_with_the_guard_a_look_wider_than_the_hand_is_not_made():
    """verify_tries with max_lateral drops a look nearer the body's axis but wider (|y|)."""
    from golem_skills.skills.place import VERIFY_MAX_LATERAL_M
    # the fall's straight look: the hand pulled 17 cm in, 6 cm wider (rs2 off/left_only-7)
    cur = Pose(position=Point(x=0.354, y=0.341, z=0.113), orientation=DOWN)
    wide = Pose(position=Point(x=0.169, y=0.401, z=0.140), orientation=DOWN)
    assert float(np.hypot(0.169, 0.401)) < float(np.hypot(0.354, 0.341))
    assert [k for k, _ in verify_tries(cur, wide, wide, [], straight_shift=0.22)] == ['straight']
    assert verify_tries(cur, wide, wide, [], straight_shift=0.22,
                        max_lateral=VERIFY_MAX_LATERAL_M) == []
    level = Pose(position=Point(x=0.25, y=0.341 + VERIFY_MAX_LATERAL_M, z=0.14), orientation=DOWN)
    assert [k for k, _ in verify_tries(cur, level, wide, [], straight_shift=0.22,
                                       max_lateral=VERIFY_MAX_LATERAL_M)] == ['straight']


# the hand after the climb wider than every look over the target, so the guard's lateral
# bound passes them all
WIDE_CLIMBED = Pose(position=Point(x=0.42, y=-0.30, z=0.05 + RETREAT_MIN_CLIMB_M),
                    orientation=DOWN)


def test_with_the_guard_the_looks_stop_once_the_legs_margin_falls():
    """Guarded: the legs are read before each later look; under the gate, no further move."""
    from golem_skills.skills.place import VERIFY_MIN_LEG_MARGIN_RAD
    node = _VerifyNode(sight=None, later=_cube_top(ON_TOP),
                       legs=[VERIFY_MIN_LEG_MARGIN_RAD - 0.01],
                       climbed=WIDE_CLIMBED)
    on, text = _verify(node, guard=True)
    assert on is None and 'looks stopped' in text and 'right_ankle_roll_joint' in text
    assert [c[0] for c in node.calls] == ['straight', 'sight', 'legs']


def test_with_the_guard_and_steady_legs_the_later_look_is_made():
    """Guarded, the legs at the gate or more: the later look runs and verifies."""
    from golem_skills.skills.place import VERIFY_MIN_LEG_MARGIN_RAD
    node = _VerifyNode(sight=None, later=_cube_top(ON_TOP), legs=[VERIFY_MIN_LEG_MARGIN_RAD],
                       climbed=WIDE_CLIMBED)
    on, _ = _verify(node, guard=True)
    assert on is True
    assert [c[0] for c in node.calls] == ['straight', 'sight', 'legs', 'straight', 'sight']


def test_with_the_guard_no_fresh_leg_reading_stops_the_looks():
    """Guarded, without a fresh leg reading the later look is not made."""
    node = _VerifyNode(sight=None, later=_cube_top(ON_TOP), legs=[None], climbed=WIDE_CLIMBED)
    on, text = _verify(node, guard=True)
    assert on is None and 'no fresh leg reading' in text


def test_without_the_guard_the_legs_are_not_read_between_looks():
    """Unguarded (the default) the looks run as before: no leg reading between them."""
    node = _VerifyNode(sight=None, later=_cube_top(ON_TOP), legs=[0.0])
    on, _ = _verify(node)
    assert on is True and ('legs',) not in node.calls
