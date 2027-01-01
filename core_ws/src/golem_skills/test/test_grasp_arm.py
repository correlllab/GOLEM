"""
Test which arm a grasp takes when its goal names none, and what clears the other hand.

GraspSkill._grasp runs on a stand-in node from the found object to the staging move, where
the stand-in ends it; no ROS graph is needed. Importing the skill needs the workspace's
messages.
"""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from golem_skills.robots import robot_profile
from golem_skills.skills import grasp
from golem_skills.skills.grasp import ARM_MIDDLE_BAND_M, GraspSkill

# (object's pelvis y [m], the arm across the body whose camera saw it, the near arm):
# grasps of the Blocks sim's stacking runs that named no arm and began with the far one
FAR_ARM_POSITIONS = [
    (0.286, 'right', 'left'), (0.308, 'right', 'left'), (0.254, 'right', 'left'),
    (0.251, 'right', 'left'), (0.293, 'right', 'left'), (-0.294, 'left', 'right'),
    (-0.237, 'left', 'right')]


class _Run:
    """Stand in for MotionRun: every phase starts, and the end is the message."""

    def __init__(self, *args):
        """Take MotionRun's arguments and use none."""
        self.result = 'canceled'

    def phase(self, name, progress):
        """End the grasp where the approach would begin."""
        return name != 'approach_grasp'

    def remaining(self):
        """Return time left, s."""
        return 60.0

    def abort(self, message):
        """Return the reason as the result."""
        return message


class _Node:
    """Stand in for the skills node: an object found at `y` by the camera of `saw`."""

    _grasp = GraspSkill._grasp
    _stage_or_stay = GraspSkill._stage_or_stay
    _free_near_arm = getattr(GraspSkill, '_free_near_arm', None)

    def __init__(self, y, saw, held=(), staged=True, arrives=True, closest='right'):
        """`held`: arms that hold something; `closest`: the arm whose gripper is nearest."""
        self.robot = robot_profile('h12')
        self.object_memory = SimpleNamespace(held_by=lambda a: 'cube' if a in held else None,
                                             let_go=lambda name: None)
        cloud = np.tile((0.45, y, -0.1), (40, 1))
        self.found = SimpleNamespace(
            obj_cloud=cloud, scene=cloud, camera=f'{saw}_hand' if saw else 'head', arm=saw,
            seen_from=np.eye(4))
        self.method = SimpleNamespace(name='m', staged=staged, reach_check=False,
                                      rank_by_margin=False)
        self.arrives, self.closest = arrives, closest
        self.opened, self.moves = [], []
        self._last_plan_message = ''

    def _validated_arm(self, goal):
        """Return the goal's arm, None for auto."""
        return goal.arm or None

    def _resolve_grasp_method(self, goal):
        """Return the stand-in's method."""
        return self.method, None

    def _robot_refusal(self, method, goal):
        """Refuse nothing."""
        return None

    def visual_servoing_on(self):
        """Report the servo off."""
        return False

    def clear_head_view(self, obj, gh):
        """Report the view clear."""
        return True

    def find_target(self, *args, **kwargs):
        """Return the scripted sighting."""
        return self.found, None

    def _anchor_point(self, point_p, seen_from=None):
        """Anchor nothing."""
        return None, None

    def _closest_arm(self, centroid_p):
        """Return the scripted nearest gripper's arm."""
        return self.closest

    def _note_run_arm(self, arm):
        """Drop the telemetry."""

    def open_gripper(self, arm, percent):
        """Record the hand that opens."""
        self.opened.append(arm)
        return True

    def goto_posture(self, name, posture, outer_gh=None):
        """Record the posture move and say whether it arrived."""
        self.moves.append(name)
        return self.arrives

    def arm_halt_reason(self):
        """Report no halt."""
        return None

    def get_logger(self):
        """Return a logger that drops what it is told."""
        return SimpleNamespace(info=lambda text: None, warn=lambda text: None)


@pytest.fixture(autouse=True)
def _stub_run(monkeypatch):
    """Replace the goal's bookkeeping, which needs a ROS node."""
    monkeypatch.setattr(grasp, 'MotionRun', _Run)


def _grasp(node, arm=''):
    """Run the grasp of a red cube with the goal's `arm`; return its result."""
    goal = SimpleNamespace(arm=arm, target_object='red cube', visual_servo=False)
    return node._grasp(SimpleNamespace(request=goal, is_cancel_requested=False))


@pytest.mark.parametrize('y, saw, near', FAR_ARM_POSITIONS)
def test_the_near_arm_grasps_what_the_far_hand_saw(y, saw, near):
    """The object's side decides, although the hand that looked is now the closest one."""
    node = _Node(y, saw, closest=saw)
    _grasp(node)
    assert node.opened == [near] and node.moves == [f'staging {near}']


@pytest.mark.parametrize('saw', ['left', 'right'])
@pytest.mark.parametrize('side', [-1.0, 1.0])
def test_near_the_middle_the_arm_that_saw_it_keeps_it(saw, side):
    """Within the band neither side takes the object from the arm whose camera saw it."""
    node = _Node(side * (ARM_MIDDLE_BAND_M - 0.001), saw)
    _grasp(node)
    assert node.opened == [saw]


def test_near_the_middle_an_object_the_head_saw_goes_to_the_closest_gripper():
    """No hand saw it, so the nearest gripper decides."""
    node = _Node(0.02, None, closest='right')
    _grasp(node)
    assert node.opened == ['right']


@pytest.mark.parametrize('y', [0.134, 0.286])
def test_an_arm_the_goal_names_is_kept(y):
    """The caller's arm grasps across the body too (0.134: one such stacking grasp)."""
    node = _Node(y, 'right')
    _grasp(node, arm='right')
    assert node.opened == ['right']


@pytest.mark.parametrize('saw', [None, 'right'])
def test_a_hand_that_holds_something_is_never_chosen(saw):
    """The near hand holds: the free one grasps, and the holding one does not open."""
    node = _Node(0.28, saw, held=('left',), closest='left')
    _grasp(node)
    assert node.opened == ['right']


def test_two_holding_hands_end_the_grasp_before_a_hand_opens():
    """Neither hand opens or moves, and the result says why."""
    node = _Node(0.28, None, held=('left', 'right'), closest='left')
    assert 'both hold something' in _grasp(node)
    assert node.opened == [] and node.moves == []


@pytest.mark.parametrize('staged, move', [(True, 'staging left'), (False, 'prep')])
def test_the_hand_that_looked_is_cleared_before_the_other_arm_grasps(staged, move):
    """Every method moves it away first; a move that does not arrive ends the grasp."""
    node = _Node(0.28, 'right', staged=staged)
    _grasp(node)
    assert node.moves == [move]
    stuck = _Node(0.28, 'right', staged=staged, arrives=False)
    assert 'may still be over the object' in _grasp(stuck)


def test_a_grasp_with_the_arm_that_looked_goes_on_from_where_it_stopped():
    """No other hand is in the way, so an unreached staging posture stops nothing."""
    node = _Node(0.28, 'left', arrives=False)
    assert _grasp(node) == 'canceled'


@pytest.mark.parametrize('x, refused', [(0.60, False), (1.10, True)])
def test_an_object_out_of_the_arms_length_ends_the_grasp_before_a_hand_opens(x, refused):
    """The result names the distance and one step; an object in reach goes on."""
    node = _Node(0.28, None, closest='left')
    node.found.obj_cloud = np.tile((x, 0.28, -0.1), (40, 1))
    said = _grasp(node)
    assert (node.opened == []) == refused
    assert ('out of reach' in said) == refused and said.count('step dx=') == int(refused)
    assert node.moves == ([] if refused else ['staging left'])


def test_the_step_of_a_far_object_brings_it_within_the_arms_reach():
    """After the step the same object is no longer too far, for either arm, low or high."""
    reach = robot_profile('h12').grasp_reach
    for arm, y, z in (('left', 0.3, -0.1), ('right', -0.3, -0.1), ('left', -0.1, -0.1),
                      ('left', 0.3, -0.45), ('right', 0.0, 1.25)):
        said = grasp.too_far((1.4, y, z), arm, reach)
        dx, dy = (float(v) for v in re.search(r'dx=(\S+) dy=([-+0-9.]+)', said).groups())
        assert grasp.too_far((1.4 - dx, y - dy, z), arm, reach) is None


def test_a_robot_without_a_measured_reach_is_not_checked():
    """The G1's profile names none, so nothing is refused there."""
    assert grasp.too_far((3.0, 0.0, 0.0), 'left', robot_profile('g1').grasp_reach) is None


@pytest.mark.parametrize('z, word', [(-1.0, 'too low'), (1.6, 'too high')])
def test_no_step_is_named_where_the_height_alone_is_out_of_reach(z, word):
    """An object on the floor or over the arm's reach stays out of it from everywhere."""
    said = grasp.too_far((0.6, 0.2, z), 'left', robot_profile('h12').grasp_reach)
    assert word in said and 'step dx=' not in said


def test_the_outcome_keeps_the_pelvis_the_grasp_was_planned_from(monkeypatch):
    """A place turns the grasp's heading with the robot, so the outcome carries this pose."""
    monkeypatch.setattr(_Run, 'phase', lambda self, name, progress: name != 'lift')
    planned_from = np.diag([-1.0, -1.0, 1.0, 1.0])
    cands = SimpleNamespace(scores=[0.9], labels=['top'], closing_widths=[0.05])
    node = _Node(0.28, None, closest='left')
    kept = []
    for name, answer in {
            '_follow_pelvis': (node.found.obj_cloud, None, None, node.found.obj_cloud[0],
                               planned_from),
            'get_grasp_candidates': (cands, None),
            '_snapshot_targets': SimpleNamespace(centroid_w=None),
            '_reach_candidate': (grasp._Contact(0, 'pose_p', 'pose_w'), None),
            '_pelvis_walked': None, 'robot_now': 0.0, 'close_gripper': True,
            'get_clock': SimpleNamespace(sleep_for=lambda duration: None),
            '_grip_check': (None, ''), '_bottom_in_hand': None, '_held_reach': None}.items():
        setattr(node, name, lambda *a, _answer=answer, **k: _answer)
    node.world_frame = 'camera_init'
    node.object_memory.hold = lambda *a: kept.append(node._last_grasp_outcome)
    node._leave_contact = lambda arm, obj: None
    assert _grasp(node) == 'canceled'
    assert kept[0].frame == 'camera_init' and kept[0].pelvis_w is planned_from
