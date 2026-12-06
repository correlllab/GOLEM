"""
Test the place skill's decisions: which release poses it tries, and which hand releases.

No ROS graph is needed; importing the skill needs the workspace's messages.
"""

from types import SimpleNamespace

from geometry_msgs.msg import Pose, Quaternion
import numpy as np
import pytest

from golem_skills.base import SKILL_ACTIONS
from golem_skills.grasp_synthesis.top_down import top_down_pose
from golem_skills.perception_utils import pose_quat, pose_to_matrix, pose_xyz
from golem_skills.skills.grasp import EMPTY_GRIP_MAX_MM, OPEN_GRIP_MIN_MM, SERVO_MAX_ITER
from golem_skills.skills.pick_place import PLACE_HEIGHT
from golem_skills.skills.place import (GRASP, PINCH, PLACE_HEIGHT_STEP, PLACE_HEIGHT_TRIES,
                                       PlaceSkill, RELEASE_LIN_TOL, holding_arm,
                                       release_candidates, release_pose)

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
    assert (goal.place_target, goal.arm, goal.height) == ('', '', 0.0)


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


class _ArmNode:
    """Stand in for the skills node's arm moves: record each servo and answer from a script."""

    def __init__(self, answers=(), halt=None):
        """`answers`: what each servo_frame_to_world call returns, in order (default True)."""
        self.answers = list(answers)
        self.halt = halt
        self.servos = []

    def servo_frame_to_world(self, frame, world_pose, fallback_pose, **kwargs):
        """Record the call's plan flag, iterations and tolerance; return the next answer."""
        self.servos.append((world_pose is not None, kwargs['do_plan'], kwargs['max_iter'],
                            kwargs['lin_tol']))
        return self.answers.pop(0) if self.answers else True

    def arm_halt_reason(self):
        """Return the scripted halt."""
        return self.halt


def _reach(node, world=True):
    """Run _reach_release on `node` with a long budget; return what it returns."""
    run = SimpleNamespace(remaining=lambda: 600.0)
    pose = Pose(orientation=Quaternion(w=1.0))
    return PlaceSkill._reach_release(node, run, None, 'right_graspgenx_frame', pose,
                                     pose if world else None, 'test')


def test_the_release_pose_is_carried_to_planned_then_servoed_on_unplanned():
    """A planned single carry, then unplanned drift fixes to RELEASE_LIN_TOL."""
    node = _ArmNode()
    assert _reach(node)
    (_, plan0, iter0, _), (_, plan1, iter1, tol1) = node.servos
    assert plan0 and iter0 == 1
    assert not plan1 and iter1 == SERVO_MAX_ITER and tol1 == RELEASE_LIN_TOL


def test_a_carry_that_stops_short_gives_the_pose_up_without_drift_fixes():
    """A failed carry returns False and sends nothing more."""
    node = _ArmNode(answers=[False])
    assert not _reach(node)
    assert len(node.servos) == 1


def test_without_a_world_anchor_the_carry_is_the_only_move():
    """No world pose: one direct planned move, nothing to servo on."""
    node = _ArmNode()
    assert _reach(node, world=False)
    assert len(node.servos) == 1
