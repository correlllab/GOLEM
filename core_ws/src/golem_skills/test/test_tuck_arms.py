"""Test /skill/tuck_arms: where the hands go, what is refused, and what it says after measuring."""

import math
from pathlib import Path
import threading
from types import SimpleNamespace

from ament_index_python.packages import get_package_share_directory
from custom_ros_messages.action import SkillTuckArms
from geometry_msgs.msg import Point, Pose, Quaternion
from golem_control.controllers.whole_body import load_whole_body_config, WholeBodyController
from golem_control.ik.goal_search import search_goal
from golem_skills.base import SKILL_ACTIONS
from golem_skills.perception_utils import line_waypoints, pose_quat, pose_xyz
from golem_skills.robots import ARMS, ROBOTS
from golem_skills.skills.tuck_arms import (
    ELBOW_OUT_M, keeping_tilt, tucked, TuckArmsSkill, way_fault)
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

H12 = ROBOTS['h12']
TUCK, SIZE, CHEST = H12.tuck_posture, H12.hand_size, H12.tuck_chest_x
PREP = H12.prep_posture
EMPTY = {'left': None, 'right': None}
NOTHING = np.empty((0, 3))
# rad: torso, left arm, right arm
MEASURED_OUT = (0.099,
                -0.1, 0.664, -0.999, -0.432, -0.288, -0.154, 0.611,
                0.405, -0.157, 0.122, -0.51, 0.065, -0.044, 0.194)


def _controller():
    """Return the H1-2's whole-body controller on the shipped export, its actors at rest."""
    share = Path(get_package_share_directory('golem_control'))
    level = {'roll_deg': 0.0, 'pitch_deg': 0.0, 'yaw_deg': 0.0, 'rotate_gyro': False}

    def rest(joints):
        """Return an actor that asks for nothing."""
        def act(_obs):
            return np.zeros(joints)
        act.reset = lambda: None
        return act
    return WholeBodyController(
        load_whole_body_config(str(share / 'policies' / 'lmg_h12'), robot='h12'),
        imu_calibration=level, legs_runtime=rest(12), arms_runtime=rest(15))


def _pose(at):
    """Return (x, y, z, qx, qy, qz, qw) as a Pose."""
    x, y, z, *q = map(float, at)
    return Pose(position=Point(x=x, y=y, z=z),
                orientation=Quaternion(**dict(zip('xyzw', q))))


def _apart(goals):
    """Return the m between both hands' places."""
    return math.dist(goals['left'][:3], goals['right'][:3])


def test_the_skill_is_served():
    """/skill/tuck_arms is in the table of actions SkillsNode serves."""
    assert SKILL_ACTIONS['tuck_arms'] == (SkillTuckArms, '/skill/tuck_arms')


def test_empty_hands_go_to_the_posture():
    """With nothing in the hands the goal is the robot's own posture."""
    goals, why = tucked(TUCK, PREP, EMPTY, SIZE, CHEST)
    assert why is None and all(goals[arm] == pytest.approx(TUCK[arm]) for arm in ARMS)


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('reach', [0.13, 0.17])
def test_a_held_block_keeps_clear_of_the_other_hand(arm, reach):
    """SAFETY: the empty hand makes room, and the held object stays off the chest."""
    goals, why = tucked(TUCK, PREP, {**EMPTY, arm: reach}, SIZE, CHEST)
    assert why is None and _apart(goals) >= reach + SIZE + 0.03 - 1e-3
    assert goals[arm][:3] == pytest.approx(TUCK[arm][:3]), 'the full hand stays the near one'
    assert goals[arm][0] - reach >= CHEST


def test_no_room_before_the_chest_is_said():
    """Something long, or something in both hands, does not fit: nothing is squeezed in."""
    goals, why = tucked(TUCK, PREP, {'left': 0.26, 'right': None}, SIZE, CHEST)
    assert goals is None and 'left hand holds something that reaches 0.26 m' in why
    goals, why = tucked(TUCK, PREP, {'left': 0.22, 'right': 0.22}, SIZE, CHEST)
    assert goals is None and 'left' in why and 'right' in why


def test_a_held_object_keeps_its_tilt():
    """The hand turns about the vertical only: a cup does not spill."""
    now = tuple(Rotation.from_euler('ZYX', (0.9, 0.5, -0.3)).as_quat())
    turned = keeping_tilt(now, TUCK['left'][3:])
    up = (Rotation.from_quat(q).inv().apply((0.0, 0.0, 1.0)) for q in (now, turned))
    assert np.allclose(*up)
    ahead, wanted = (Rotation.from_quat(q).apply((1.0, 0.0, 0.0))[:2]
                     for q in (turned, TUCK['left'][3:]))
    assert np.cross(ahead, wanted) == pytest.approx(0.0, abs=1e-6) and ahead @ wanted > 0.0


def _way(arm, points):
    """Return a path of `arm` through points (x, y, z), the other hand far off."""
    rest = {other: (0.3, 0.8 if other == 'left' else -0.8, 0.2) for other in ARMS}
    return [{**rest, arm: point} for point in points]


def test_the_way_is_judged_with_what_the_hand_holds():
    """SAFETY: the planner knows the hand alone; a block in it must not hit a cabinet's side."""
    way = _way('left', [(0.5, 0.3, 0.2), (0.4, 0.2, 0.2), (0.34, 0.14, 0.18)])
    cabinet = np.array([[0.4, 0.05, 0.2]])
    full = {'left': 0.13, 'right': None}
    assert way_fault(way, way[0], full, SIZE, CHEST, NOTHING) is None
    assert 'something mapped' in way_fault(way, way[0], full, SIZE, CHEST, cabinet)
    assert way_fault(way, way[0], EMPTY, SIZE, CHEST, cabinet) is None, "the planner's to judge"
    near = [{**at, 'right': (0.34, 0.0, 0.18)} for at in way]
    assert 'the right hand' in way_fault(near, near[0], full, SIZE, CHEST, NOTHING)


def test_a_counter_under_the_held_object_may_be_left_and_not_pressed():
    """SAFETY: over a counter at the start, the hand may go up and away and not down."""
    counter = np.array([[x, 0.3, 0.05] for x in np.arange(0.4, 0.8, 0.1)])
    full = {'left': 0.17, 'right': None}
    start = (0.5, 0.3, 0.16)
    away = _way('left', [start, (0.42, 0.24, 0.2), (0.34, 0.14, 0.24)])
    down = _way('left', [start, (0.5, 0.3, 0.12)])
    assert way_fault(away, away[0], full, SIZE, CHEST, counter) is None
    assert 'something mapped' in way_fault(down, down[0], full, SIZE, CHEST, counter)


class _Run:
    """Stand in for a goal handle that nobody cancels."""

    is_cancel_requested = False

    def __init__(self):
        """Take the default goal."""
        self.request, self.ended = SkillTuckArms.Goal(), None

    def publish_feedback(self, _feedback):
        """Take feedback."""

    def abort(self):
        """Note the abort."""
        self.ended = 'aborted'

    def succeed(self):
        """Note the success."""
        self.ended = 'succeeded'


class _Node(TuckArmsSkill):
    """Stand in for the skills node: hands at 'prep' that go where goto_posture sends them."""

    def __init__(self, robot=H12, full=None, no_way=(), elbow_out=0.0, halt=None, brings_in=0.0):
        """`full`: arm -> m reach of what it holds; `no_way`: names of refused tries."""
        self.widths = [(1.1, 0.33)]   # (s after a move, half the outline's width m)
        self.brings_in = brings_in   # m each way by tuck_unwind brings the elbow in
        self.robot, self.full, self.no_way = robot, dict(full or {}), list(no_way)
        self.elbow_out, self.halt, self.sent, self.now = elbow_out, halt, [], 0.0
        self.hands, self.unwound = dict(PREP), []
        self._last_planning_failed, self._last_plan_message = False, ''
        self._tuck_wake, self.context = threading.Event(), SimpleNamespace(ok=lambda: True)
        self._outline = np.array([[0.3, 0.44], [0.3, -0.44]]), 0.0
        self._outline_shrank, self.later = -math.inf, []   # [(robot time s, half width m)]

    def robot_now(self):
        """Return a clock that goes on with every look; the outline comes with it."""
        self.now += 0.01
        self._outline = self._outline[0], self.now
        while self.later and self.later[0][0] <= self.now:
            _, half = self.later.pop(0)
            self._on_outline(SimpleNamespace(points=[SimpleNamespace(x=0.3, y=half),
                                                     SimpleNamespace(x=0.3, y=-half)]))
        return self.now

    def get_logger(self):
        """Return a logger that says nothing."""
        return SimpleNamespace(**{name: lambda *_a, **_k: None
                                  for name in ('info', 'warn', 'error')})

    def _timeout_sec(self, _goal):
        """Return the goal's time limit."""
        return 60.0

    def _sleep_robot(self, seconds, _stop):
        """Let time pass."""
        self.now += seconds

    def arm_halt_reason(self):
        """Return the test's halt."""
        return self.halt

    def balance_halt_reason(self):
        """Return None: the stance is fine."""

    def _hand_full(self, arm):
        """Return whether the test put something in the hand."""
        return arm in self.full

    def _hand_extent(self, arm):
        """Return what it reaches."""
        return self.full[arm]

    def hand_poses(self):
        """Return the hands' poses."""
        return dict(self.hands)

    def measured_frame_pose(self, frame):
        """Return the pinch frame's pose."""
        x, y, z, qx, qy, qz, qw = self.hands[frame.split('_')[0]]
        return SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=z),
                               orientation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw))

    def _step_elbows(self):
        """Return the elbows' places, the left one the test's m out."""
        return [(-0.1, H12.tuck_elbow_y + self.elbow_out), (-0.1, -H12.tuck_elbow_y)]

    def _map_cells_from_the_pelvis(self):
        """Return an empty room."""
        return NOTHING

    def goto_posture(self, name, goals, outer_gh=None, timeout_sec=None, way_check=None,
                     joints=None):
        """Send the hands there, unless the test has no way."""
        if name == 'tuck_unwind':
            self._last_planning_failed = name in self.no_way
            self._last_plan_message = 'no free way for the elbows' if name in self.no_way else ''
            self.unwound.append(goals)
            self.hands.update({} if name in self.no_way else goals)
            self.elbow_out -= self.brings_in
            return name not in self.no_way
        assert name == 'tucked'
        self.joints = joints
        moving = [arm for arm in ARMS if arm in goals and goals[arm] != self.hands[arm]]
        self._last_planning_failed = ' '.join(moving) in self.no_way
        if self._last_planning_failed:
            self._last_plan_message = 'obstacles: no free way'
            return False
        self.sent.append(goals)
        self.hands.update(goals)
        self.later = [(self.now + after, half) for after, half in self.widths]
        return True


def _tuck(node):
    """Run the skill; return (how the goal ended, its result)."""
    goal = _Run()
    result = node._exec_tuck_arms(goal)
    assert result.success == (goal.ended == 'succeeded')
    return goal.ended, result


def test_success_tells_the_width_before_and_after():
    """Both widths are those of the outline Nav2 drives with."""
    ended, result = _tuck(_Node())
    assert ended == 'succeeded'
    assert result.width_before == pytest.approx(0.88) and result.width_after == pytest.approx(0.66)
    assert '0.66 m wide now, 0.88 m before' in result.message


@pytest.mark.parametrize('widths, wide', [
    ([(0.1, 0.53), (2.4, 0.38)], 0.76),   # it grows on the way, and a loaded arm settles slowly
    ([(1.1, 0.40), (1.9, 0.33)], 0.66),   # it shrinks in two steps
    ([], 0.88)])
def test_the_width_told_is_the_one_the_arms_end_with(widths, wide):
    """The outline follows the arms late: what it was while they moved is not told."""
    node = _Node()
    node.widths = widths
    result = _tuck(node)[1]
    assert result.width_after == pytest.approx(wide) and f'{wide:.2f} m wide now' in result.message


def test_empty_arms_are_planned_to_the_joints_and_full_ones_to_poses():
    """The path ends with the elbows in; a held object's tilt needs a pose of its own."""
    node = _Node()
    _tuck(node)
    assert len(node.joints) == 14 and node.joints['left_elbow_joint'] == pytest.approx(-0.48)
    node = _Node(full={'left': 0.13})
    _tuck(node)
    assert node.joints is None
    node = _Node(full={'right': 0.26})
    _tuck(node)
    assert len(node.joints) == 7 and all(name.startswith('left_') for name in node.joints)


def test_an_elbow_that_stays_out_is_no_success():
    """SAFETY: the hands alone do not tell; the message says which arm and by how much."""
    ended, result = _tuck(_Node(elbow_out=0.12))
    assert ended == 'aborted' and 'the left elbow stands 12 cm out' in result.message
    assert _tuck(_Node(elbow_out=0.03))[0] == 'succeeded'


def test_an_elbow_that_is_out_is_brought_in_by_the_unwinding_posture():
    """The hands go there and back until the elbow is in, at most twice, and only if one is out."""
    for out, times in ((0.03, 0), (0.12, 1), (0.19, 2)):
        node = _Node(elbow_out=out, brings_in=0.08)
        assert _tuck(node)[0] == 'succeeded' and len(node.unwound) == times
        assert node.hands == pytest.approx(TUCK)
    node = _Node(elbow_out=0.30, brings_in=0.08)
    assert _tuck(node)[0] == 'aborted' and len(node.unwound) == 2


def test_without_a_way_to_unwind_the_reason_is_told():
    """The hands stay at the posture, and the elbow that is out is no success."""
    node = _Node(elbow_out=0.12, no_way=['tuck_unwind'])
    ended, result = _tuck(node)
    assert ended == 'aborted' and node.hands == pytest.approx(TUCK)
    assert 'elbow stands 12 cm out (no free way for the elbows)' in result.message


def test_an_arm_that_is_not_drawn_in_stays_while_the_other_unwinds():
    """SAFETY: what the full hand holds has no room before the chest, so it does not move."""
    node = _Node(full={'right': 0.26}, elbow_out=0.12, brings_in=0.1)
    assert 'only the left arm is drawn in' in _tuck(node)[1].message
    assert node.unwound == [{'left': H12.tuck_unwind['left'], 'right': PREP['right']}]


def test_what_a_hand_holds_keeps_its_tilt_and_its_room_while_the_elbows_unwind():
    """SAFETY: the way for the elbows holds an object as the posture does."""
    node = _Node(full={'left': 0.17}, elbow_out=0.12, brings_in=0.1)
    node.hands['left'] = (0.4, 0.2, 0.2, *Rotation.from_euler('ZYX', (0.4, 0.9, 0.0)).as_quat())
    _tuck(node)
    by, = node.unwound
    assert by['left'][0] - 0.17 >= CHEST and _apart(by) >= 0.17 + SIZE + 0.03 - 1e-3
    assert Rotation.from_quat(by['left'][3:]).as_euler('ZYX')[1] == pytest.approx(0.9)


def test_the_unwinding_posture_brings_the_elbows_in_by_the_controllers_own_search():
    """
    With only hand poses sent, elbows that ended far out end inside what the skill accepts.

    `out`: the arms' joints (rad) measured in the simulator after hand poses to the tuck posture:
    from a counter the left elbow stood 18 cm out, the right one 6 cm.
    """
    controller = _controller()
    out = np.array(MEASURED_OUT)
    solver, arms = controller.search.solver, controller.upper_slots
    body = controller.default.copy()
    body[arms] = out
    limit = H12.tuck_elbow_y + ELBOW_OUT_M

    def elbows():
        """Return how far each elbow stands to its side (m)."""
        return [abs(controller.poses.get_frame_pose_body(f'{arm}_elbow_link', body)[0][1])
                for arm in ARMS]

    def hand(arm):
        """Return the hand's pose (x, y, z, qx, qy, qz, qw)."""
        pos, (w, *xyz) = controller.grasp_poses(body)[ARMS.index(arm)]
        return (*pos, *xyz, w)
    assert max(elbows()) > limit + 0.1
    for posture in (H12.tuck_unwind, TUCK):
        lines = [line_waypoints(_pose(hand(arm)), _pose(posture[arm]), 0.02, 0.07)
                 for arm in ARMS]
        for k in range(max(map(len, lines)) + 3):
            wrists = []
            for i, line in enumerate(lines):
                at = line[min(k, len(line) - 1)]
                x, y, z, w = pose_quat(at)
                wrists.append(controller.grasp_to_wrist_pose(
                    i, np.array(pose_xyz(at)), np.array([w, x, y, z])))
            found = search_goal(solver, np.stack(wrists), body, near=True)
            body[arms] = found.q
    assert max(elbows()) < limit - 0.01
    assert all(math.dist(hand(arm)[:3], TUCK[arm][:3]) < 0.005 for arm in ARMS)


def test_without_a_way_nothing_moves():
    """SAFETY: no unplanned try; the planner's reason is passed on."""
    node = _Node(no_way=['left right'])
    ended, result = _tuck(node)
    assert ended == 'aborted' and not node.sent
    assert 'the arms did not move' in result.message and 'no free way' in result.message


def test_what_does_not_fit_leaves_the_empty_arm_to_be_drawn_in():
    """The full arm is held where it is, and the message says that only one is in."""
    node = _Node(full={'right': 0.26})
    ended, result = _tuck(node)
    assert ended == 'aborted' and 'only the left arm is drawn in' in result.message
    assert node.sent == [{'left': TUCK['left'], 'right': PREP['right']}]
    node = _Node(full={'left': 0.13}, no_way=['left right'])
    assert 'only the right arm' in _tuck(node)[1].message


@pytest.mark.parametrize('node, told', [
    (_Node(robot=ROBOTS['g1']), 'the g1 has no tucked posture'),
    (_Node(halt='golem_safety estop latched'), 'estop latched')])
def test_refusals_before_anything_moves(node, told):
    """A robot without a posture, and a halt."""
    ended, result = _tuck(node)
    assert ended == 'aborted' and told in result.message and not node.sent
