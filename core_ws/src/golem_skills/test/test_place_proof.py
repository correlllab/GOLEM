"""
Test that place opens the hand only with the object in it and the arms not halted.

PlaceSkill._place runs on a stand-in node from the found target to the release and the retreat;
no ROS graph is needed. Importing the skill needs the workspace's messages.
"""

from types import SimpleNamespace

from builtin_interfaces.msg import Time
from custom_ros_messages.action import SkillPlace
from geometry_msgs.msg import Point, Pose, Quaternion
from golem_skills.base import SkillsBase
from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.pelvis_watch import PelvisWatch
from golem_skills.reach_model import ReachResult
from golem_skills.robots import robot_profile
from golem_skills.skills.grasp import GRIP_MIN_WIDTH_FRACTION, GraspSkill
from golem_skills.skills.place import PlaceSkill
from golem_skills.target_memory import ObjectMemory
import numpy as np
import pytest
from test_balance_retract import ServoSkills

# mm: the block between the fingers, the fingers shut, open, and shut on the air as some
# simulated closes read it
HELD, SHUT, OPEN, ON_AIR = 49.7, 0.1, 106.0, 8.0
DESCENT, CORRECTION = 'descent', 'correction'


class _Node(PelvisWatch):
    """Stand in for the skills node: its right hand carries a red block to the blue one."""

    _place = PlaceSkill._place
    _carry_to_release = PlaceSkill._carry_to_release
    _reach_release = PlaceSkill._reach_release
    _back_up = PlaceSkill._back_up
    _retreat = PlaceSkill._retreat
    _above = PlaceSkill._above
    _remember_release = PlaceSkill._remember_release
    _placed_bottom = PlaceSkill._placed_bottom
    _grip_lost = PlaceSkill._grip_lost
    _grip_check = GraspSkill._grip_check
    gripper_aperture = SkillsBase.gripper_aperture

    def __init__(self, lost_at=None, reads=SHUT, halt_at=None, slides_at=None):
        """
        Lose the block, halt the arms or slide the base when a given arm move runs.

        `lost_at`, `halt_at`, `slides_at`: 'carry', DESCENT or CORRECTION, or None for never;
        `reads`: mm the fingers read from the loss on, None for no state any more.
        """
        self.robot = robot_profile('h12')
        self.world_frame = 'camera_init'
        self.lost_at, self.reads, self.halt_at, self.slides_at = (
            lost_at, reads, halt_at, slides_at)
        self.halt, self.slid_m, self.moves, self.opened = None, 0.0, [], []
        self._gripper_state_mm = {'left': OPEN, 'right': HELD}
        self._gripper_actual_mm = {}
        self.object_memory = ObjectMemory()
        self.object_memory.remember('red block', (0.4, 0.3, -0.1), 'camera_init', 0.0,
                                    'right_hand', (0.0, 0.0, 0.0), top=(0.4, 0.3, -0.08))
        self.object_memory.hold('red block', 'right', 0.0)
        self._last_grasp_outcome = SimpleNamespace(
            arm='right', pose=pose_at((0.4, 0.3, 0.0)), frame='camera_init', lift_error=None,
            bottom_in_hand=np.array([0.0, 0.0, 0.15]), height=0.05, width_mm=50.0,
            pelvis_w=np.eye(4))

    def __getattr__(self, name):
        """Do nothing for the parts of the place these tests are not about."""
        if name.startswith('__') or name in ('leg_balance', 'visual_servoing_on',
                                             'reoriented_releases_on', '_slid'):
            raise AttributeError(name)
        return lambda *_a, **_kw: None

    def _moved(self, what):
        """Record the arm move `what` and let the scripted faults of it happen."""
        self.moves.append(what)
        if what == self.lost_at:
            self._gripper_state_mm['right'] = self.reads
        if what == self.halt_at:
            self.halt = 'safety heartbeat silent for 0.6 s'
        if what == self.slides_at:
            self.slid_m = 0.12

    def _carry(self, *_a, **_kw):
        """Carry to the pre-release pose."""
        self._moved('carry')
        return True

    def _straight_line_move(self, frame, target, run, gh, *args, **kwargs):
        """Reach the end of every straight move."""
        self._moved(next(n for n in (DESCENT, 'back up', 'climb', 'prep') if n in args[5]))
        return True

    def servo_frame_to_world(self, *_a, **_kw):
        """Call the last correction an arrival, whatever stopped it."""
        self._moved(CORRECTION)
        return True

    def reach_assess(self, *_a):
        """Reach every pose with margin."""
        return ReachResult(margin=0.5, joint='right_elbow_joint')

    def arm_halt_reason(self):
        """Return the scripted halt or the slide, as the node does."""
        return self.halt or self.slide_reason()

    def _pelvis_in_world(self, when=None, wait_sec=0.5):
        """Return the base, `slid_m` to its left."""
        T = np.eye(4)
        T[1, 3] = self.slid_m
        return T

    def pelvis_in_world(self):
        """Return the base's place for the memory."""
        return (0.0, 0.0, 0.0)

    def _transform_pose(self, pose, source, target):
        """Treat the world frame as the pelvis frame."""
        return pose

    def memory_point_in_pelvis(self, entry):
        """Return the entry's point as is."""
        return np.asarray(entry.point, dtype=float)

    def _pinch_frame_offset(self, arm):
        """Return the pinch point 0.147 m along the GraspGenX +Z."""
        return np.block([[np.eye(3), np.array([[0.0], [0.0], [0.147]])],
                         [np.zeros((1, 3)), np.ones((1, 1))]])

    def _frame_pose_in_pelvis(self, frame):
        """Return the hand over the target."""
        return Pose(position=Point(x=0.45, y=-0.2, z=0.1), orientation=Quaternion(w=1.0))

    measured_frame_pose = _frame_pose_in_pelvis

    def gripper_aperture_since(self, arm, since, wait_sec):
        """Return the fingers' state now."""
        return self._gripper_state_mm[arm]

    def gripper_released(self, arm, since, held_mm):
        """Read the fingers open."""
        return True, OPEN

    def open_gripper(self, arm, amount=1.0):
        """Record the opening."""
        self.opened.append(arm)
        return True

    def goto_posture(self, *_a, **_kw):
        """Reach prep."""
        return True

    def _log_balance(self, when):
        """Read a steady stance."""
        return False, ''

    def clear_head_view(self, *_a):
        """Report the view clear."""
        return True

    def find_target(self, *_a, **_kw):
        """Return the blue block as the head sees it."""
        cloud = np.random.default_rng(0).uniform(-0.02, 0.02, (200, 3)) + (0.45, -0.2, -0.1)
        return SimpleNamespace(camera='head', arm=None, obj_cloud=cloud, seen_from=np.eye(4),
                               entry=SimpleNamespace(by_name=False)), None

    def pelvis_point_in_world(self, point, seen_from):
        """Anchor the target."""
        return pose_at(point)

    def _tower_aim(self, place, top_p, top_w):
        """Aim at the target's centre."""
        return top_p, top_w

    def _verify_place(self, *_a, **_kw):
        """See nothing after the release."""
        return None, 'not verified: not seen'

    def _timeout_sec(self, goal):
        """Give the goal a long budget."""
        return 600.0

    def _validated_arm(self, goal):
        """Return the goal's arm, None for auto."""
        return goal.arm or None

    def robot_now(self):
        """Return robot time zero."""
        return 0.0

    def get_parameter(self, name):
        """Return every option off."""
        return SimpleNamespace(value=False)

    def get_clock(self):
        """Return a clock whose now() has a message."""
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))

    def get_logger(self):
        """Return a logger that drops what it is told."""
        return SimpleNamespace(**{k: lambda *_a, **_kw: None for k in ('info', 'warn', 'error')})


def _place(node, canceled=lambda: False):
    """
    Run a place of the right hand's block on the blue one; return (its result, its end).

    `canceled`: whether the caller has canceled the goal by now.
    """
    ended = []

    class _Goal:
        """Stand in for the goal handle."""

        request = SkillPlace.Goal(place_target='blue block', arm='right')
        is_cancel_requested = property(lambda self: canceled())

        def publish_feedback(self, feedback):
            """Drop the feedback."""

        def succeed(self):
            """Record the end."""
            ended.append('succeeded')

        def abort(self):
            """Record the end."""
            ended.append('aborted')

        def canceled(self):
            """Record the end."""
            ended.append('canceled')

    return node._place(_Goal()), ended


def test_a_held_block_is_set_down_and_remembered_on_the_target():
    """With the block between the fingers all the way the hand opens once, over the target."""
    node = _Node()
    result, ended = _place(node)
    assert result.success and ended == ['succeeded'], result.message
    assert node.moves[:3] == ['carry', DESCENT, CORRECTION] and node.opened == ['right']
    entry = node.object_memory.recall('red block')
    assert entry.source == 'placed' and entry.held_by is None


@pytest.mark.parametrize('fault, reason', [
    (dict(halt_at=CORRECTION), 'heartbeat silent'),
    (dict(halt_at=CORRECTION, lost_at=CORRECTION), 'heartbeat silent'),
    (dict(slides_at=CORRECTION), 'base slid')])
def test_a_halt_during_the_last_correction_keeps_the_hand_shut(fault, reason):
    """SAFETY: a lost heartbeat or a sliding base in the last correction: no opening, no move."""
    node = _Node(**fault)
    result, ended = _place(node)
    assert node.opened == [] and node.moves[-1] == CORRECTION
    assert not result.success and ended == ['aborted'] and reason in result.message
    assert node.object_memory.recall('red block').source != 'placed'


@pytest.mark.parametrize('reads', [SHUT, ON_AIR, OPEN])
@pytest.mark.parametrize('lost_at, moves', [
    ('carry', ['carry']),
    (DESCENT, ['carry', DESCENT, CORRECTION, 'climb', 'prep']),
    (CORRECTION, ['carry', DESCENT, CORRECTION, 'climb', 'prep'])])
def test_a_block_lost_on_the_way_fails_the_place(lost_at, moves, reads):
    """Lost before the descent the hand does not go down; lost later it climbs away, unopened."""
    node = _Node(lost_at=lost_at, reads=reads)
    result, ended = _place(node)
    assert not result.success and ended == ['aborted']
    assert node.moves == moves and node.opened == []
    assert "no longer holds 'red block'" in result.message
    assert 'still holds the object' not in result.message
    # the memory no longer has it in the hand, and does not have it on the target
    entry = node.object_memory.recall('red block')
    assert entry.held_by is None and entry.source != 'placed' and entry.doubted
    assert entry.point == (0.4, 0.3, -0.1)
    assert node._last_grasp_outcome is None


@pytest.mark.parametrize('lost_at, servoed', [('carry', False), (None, True)])
def test_the_visual_servo_lowers_only_a_hand_that_holds_the_block(lost_at, servoed):
    """The servo takes the hand part of the way down, so the grip is read before it."""
    node = _Node(lost_at=lost_at)
    node.visual_servoing_on = lambda: True
    node._place_servo = lambda run, gh, arm, place, frame, release, top_w: (
        node._moved('servo'), release)[1]
    assert _place(node)[0].success is servoed
    assert ('servo' in node.moves) is servoed


def test_a_cancel_while_the_grip_is_read_keeps_the_hand_shut():
    """The reading before the opening may wait for a state; a cancel in that time still counts."""
    node, reads = _Node(), []
    check = node._grip_check
    node._grip_check = lambda *args: (reads.append(1), check(*args))[1]
    _, ended = _place(node, canceled=lambda: len(reads) == 2)
    assert node.opened == [] and ended == ['canceled']


@pytest.mark.parametrize('lost_at', ['carry', DESCENT])
def test_a_silent_gripper_is_no_proof_either_way(lost_at):
    """Without a gripper state the hand stays shut, and the memory keeps the block in it."""
    node = _Node(lost_at=lost_at, reads=None)
    result, _ = _place(node)
    assert not result.success and node.opened == []
    assert 'no reading' in result.message
    assert node.object_memory.held_by('right') == 'red block'
    assert node._last_grasp_outcome is not None


def test_the_width_at_the_grasp_tells_a_shut_hand_from_a_thin_object():
    """The fingers shut on the air may read past the empty limit, but under half the width."""
    assert ON_AIR < GRIP_MIN_WIDTH_FRACTION * 50.0
    node = _Node(lost_at='carry', reads=ON_AIR)
    node._last_grasp_outcome.width_mm = 10.0
    assert _place(node)[0].success


class _HaltedServo(ServoSkills):
    """Stand in for the skills around servo_frame_to_world with the arms halted after a goal."""

    halt_after = None

    def arm_halt_reason(self):
        """Return a halt from goal `halt_after` on."""
        return 'heartbeat silent' if len(self.sent) >= self.halt_after else None


@pytest.mark.parametrize('halt_after, arrived', [(1, False), (2, False), (99, True)])
def test_a_servo_the_halt_stops_is_no_arrival(halt_after, arrived):
    """SAFETY: arms halted after the move or its drift fix: not taken for a hand at the target."""
    s = _HaltedServo((0.36, -0.20, 0.05), margin=0.5)
    s.halt_after = halt_after
    target = pose_at((0.40, -0.20, 0.05))
    assert s.servo_frame_to_world(s.robot.pinch_frames['right'], target, target, do_plan=False,
                                  max_iter=3, lin_tol=0.005, ang_tol=0.05) is arrived
