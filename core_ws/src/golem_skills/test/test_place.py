"""
Test the place skill's decisions: which release poses it tries, and which hand releases.

No ROS graph is needed; importing the skill needs the workspace's messages.
"""

import numpy as np
import pytest

from golem_skills.base import SKILL_ACTIONS
from golem_skills.grasp_synthesis.top_down import top_down_pose
from golem_skills.perception_utils import pose_quat, pose_xyz
from golem_skills.skills.grasp import EMPTY_GRIP_MAX_MM, OPEN_GRIP_MIN_MM
from golem_skills.skills.pick_place import PLACE_HEIGHT
from golem_skills.skills.place import (GRASP, PINCH, PLACE_HEIGHT_STEP, PLACE_HEIGHT_TRIES,
                                       holding_arm, release_candidates)

TOP = (0.50, -0.20, -0.10)
HAND_QUAT = (0.1359, 0.2319, 0.0340, 0.9626)
# mm: a Magpie aperture that holds something, between empty and open
HELD_MM = 0.5 * (EMPTY_GRIP_MAX_MM + OPEN_GRIP_MIN_MM)


def test_the_node_serves_skill_place():
    """/skill/place is in the table of actions SkillsNode serves, on SkillPlace."""
    action, name = SKILL_ACTIONS['place']
    assert name == '/skill/place' and action.__name__ == 'SkillPlace'
    goal = action.Goal()
    assert (goal.place_target, goal.arm, goal.height) == ('', '', 0.0)


def test_release_poses_rise_in_steps_with_the_hand_orientation_first():
    """Each height is tried with the hand's orientation kept, then top-down, lowest first."""
    cands = release_candidates(TOP, PLACE_HEIGHT, HAND_QUAT)
    assert [kind for kind, _, _ in cands] == [PINCH, GRASP] * PLACE_HEIGHT_TRIES
    for k in range(PLACE_HEIGHT_TRIES):
        above = PLACE_HEIGHT + k * PLACE_HEIGHT_STEP
        contact = np.array(TOP) + [0.0, 0.0, above]
        kind, kept, label = cands[2 * k]
        # the pinch frame is the finger contact point
        np.testing.assert_allclose(pose_xyz(kept), contact, atol=1e-12)
        np.testing.assert_allclose(pose_quat(kept), HAND_QUAT, atol=1e-3)
        assert f'{above * 100:.0f}cm above' in label
        _, down, _ = cands[2 * k + 1]
        expected = top_down_pose(contact)
        np.testing.assert_allclose(pose_xyz(down), pose_xyz(expected), atol=1e-12)
        np.testing.assert_allclose(pose_quat(down), pose_quat(expected), atol=1e-12)


def test_without_the_hands_orientation_only_top_down_poses_are_tried():
    """With no hand TF the candidates are the top-down poses alone."""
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
