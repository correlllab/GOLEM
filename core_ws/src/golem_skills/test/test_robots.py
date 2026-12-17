"""Test the per-robot profiles the manipulation skills read (robots.py)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from golem_skills.robots import (ARM_CONTROLLERS, ARMS, CONVENTION_CONTACT_M,
                                 DEFAULT_ARM_CONTROLLER, DEFAULT_ROBOT, H12_LMG_PREP, ROBOTS,
                                 SLAM_FRAME, STANCE_FRAME, arm_of, postures, robot_profile)


def test_default_robot_is_the_h12():
    """A node started without `robot` drives the H1-2, as before the parameter existed."""
    assert DEFAULT_ROBOT == 'h12'
    p = robot_profile(DEFAULT_ROBOT)
    assert p.grasp_frames == {'left': 'left_graspgenx_frame',
                              'right': 'right_graspgenx_frame'}
    assert p.pinch_frames == {'left': 'left_grasp_frame', 'right': 'right_grasp_frame'}
    assert p.graspgen_gripper == 'magpie'
    # the grasping arm leaves prep for its staging posture, the other arm stays
    assert p.staging_postures['left']['right'] == p.prep_posture['right']
    assert p.staging_postures['right']['left'] == p.prep_posture['left']
    assert p.staging_postures['left']['left'] != p.prep_posture['left']


def test_robot_names_are_case_and_space_insensitive():
    """' H12 ' selects the h12 profile."""
    assert robot_profile(' H12 ') is ROBOTS['h12']


def test_unknown_robot_is_refused():
    """An unknown name raises ValueError naming the robots there are."""
    with pytest.raises(ValueError, match='unknown robot'):
        robot_profile('h1')


@pytest.mark.parametrize('name', sorted(ROBOTS))
def test_every_profile_covers_both_arms(name):
    """Every per-arm table has exactly the arms a goal may name."""
    p = ROBOTS[name]
    for table in (p.grasp_frames, p.pinch_frames, p.prep_posture, p.staging_postures,
                  *p.staging_postures.values()):
        assert tuple(sorted(table)) == tuple(sorted(ARMS))


@pytest.mark.parametrize('name', sorted(ROBOTS))
def test_every_posture_is_a_pelvis_position_and_a_unit_quaternion(name):
    """Every posture pose is (x, y, z) in reach of the pelvis and a unit (qx, qy, qz, qw)."""
    p = ROBOTS[name]
    for posture in (p.prep_posture, *p.staging_postures.values()):
        for pose in posture.values():
            assert len(pose) == 7
            assert np.linalg.norm(pose[:3]) < 1.0
            assert np.linalg.norm(pose[3:]) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize('name', sorted(ROBOTS))
def test_the_pinch_frames_are_golem_upper_iks_grasp_frames(name):
    """Each arm's pinch frame is the grasp frame golem_upper_ik's /grasp_frame_target drives."""
    from golem_upper_ik.profile import load_profile
    upper = load_profile(name)
    p = ROBOTS[name]
    assert [p.pinch_frames[arm] for arm in ARMS] == [f.name for f in upper.grasp_frames]


def test_arm_of_names_the_arm_of_a_grasp_or_pinch_frame():
    """arm_of maps each grasp and pinch frame to its arm, and any other frame to None."""
    h12 = robot_profile('h12')
    assert arm_of(h12, 'left_graspgenx_frame') == 'left'
    assert arm_of(h12, 'right_grasp_frame') == 'right'
    assert arm_of(h12, 'pelvis') is None


def _refusal(profile, skill_name, needs_graspgen=False, visual_servo=False):
    """Return GraspSkill._robot_refusal for `profile` on `skill_name` and visual_servo."""
    from golem_skills.skills.grasp import GraspSkill
    node = SimpleNamespace(robot=profile)
    goal = SimpleNamespace(visual_servo=visual_servo)
    return GraspSkill._robot_refusal(
        node, skill_name, goal, needs_graspgen=needs_graspgen)


def test_the_h12_refuses_nothing():
    """The H1-2 runs GraspGenX and the visual servo."""
    h12 = robot_profile('h12')
    assert _refusal(h12, 'graspgenx_grasp', needs_graspgen=True,
                    visual_servo=True) is None


def test_a_robot_without_graspgen_or_hand_cameras_is_refused_before_moving():
    """No GraspGenX gripper model refuses graspgenx_grasp; no hand cameras refuse visual_servo."""
    bare = replace(robot_profile('h12'), name='bare', graspgen_gripper=None,
                   hand_cameras=False)
    assert 'GraspGenX' in _refusal(bare, 'graspgenx_grasp', needs_graspgen=True)
    assert 'antipodal_grasp' in _refusal(bare, 'graspgenx_grasp', needs_graspgen=True)
    assert _refusal(bare, 'antipodal_grasp') is None
    assert 'hand cameras' in _refusal(bare, 'top_down_grasp', visual_servo=True)


def test_the_convention_contact_distance_is_grasp_synthesis_own():
    """robots.py's copy of the grasp convention's contact distance equals common.py's."""
    from golem_skills.grasp_synthesis.common import GRIPPER_BASE_TO_CONTACT_M
    assert CONVENTION_CONTACT_M == GRIPPER_BASE_TO_CONTACT_M


def _old_dex3_frames(arm):
    """
    Return the Dex3-1 frames golem_skills defined on the palm before golem_upper_ik had them.

    (grasp frame, pinch frame), each a 4x4 pose in <arm>_hand_palm_link: the pinch point
    0.08 m along the palm's +X and 0.04 m in front of its face, the approach (+Z) the face's
    normal, the closing axis (+X) the palm's +X, the grasp frame CONVENTION_CONTACT_M behind
    the pinch point.
    """
    side = -1.0 if arm == 'left' else 1.0
    z = np.array([0.0, side, 0.0])
    x = np.array([1.0, 0.0, 0.0])
    R = np.column_stack([x, np.cross(z, x), z])
    contact = np.array([0.08, side * 0.04, 0.0])
    grasp, pinch = np.eye(4), np.eye(4)
    grasp[:3, :3] = pinch[:3, :3] = R
    grasp[:3, 3] = contact - CONVENTION_CONTACT_M * z
    pinch[:3, 3] = contact
    return grasp, pinch


@pytest.mark.parametrize('arm', ARMS)
def test_g1_frames_from_golem_upper_ik_are_the_dex3_frames_the_skills_had(arm):
    """golem_upper_ik's G1 grasp frame and the convention frame on it keep the old poses."""
    from golem_upper_ik.profile import load_profile
    g1 = robot_profile('g1')
    upper = dict(zip(ARMS, load_profile('g1').grasp_frames))[arm]
    assert upper.parent == f'{arm}_hand_palm_link'
    old_grasp, old_pinch = _old_dex3_frames(arm)
    np.testing.assert_allclose(upper.offset, old_pinch, atol=1e-12)
    tool = g1.tool_frames[g1.grasp_frames[arm]]
    assert tool.parent == g1.pinch_frames[arm] == upper.name
    np.testing.assert_allclose(upper.offset @ tool.matrix(), old_grasp, atol=1e-12)


def test_g1_profile():
    """The G1 grasps with the Dex3-1, from its prep posture, with neither GraspGenX nor a servo."""
    g1 = robot_profile('g1')
    assert (g1.hand, g1.graspgen_gripper, g1.hand_cameras) == ('dex3', None, False)
    assert all(posture == g1.prep_posture for posture in g1.staging_postures.values())
    assert 'graspgenx_grasp' in _refusal(g1, 'graspgenx_grasp', needs_graspgen=True)
    assert _refusal(g1, 'heuristic_grasp') is None


@pytest.mark.parametrize('name', sorted(ROBOTS))
def test_golem_upper_ik_keeps_each_profiles_own_postures(name):
    """By default (golem_upper_ik) the skills use the profile's postures, to 10 mm, 0.05 rad."""
    assert DEFAULT_ARM_CONTROLLER == 'golem_upper_ik'
    p = ROBOTS[name]
    got = postures(p, DEFAULT_ARM_CONTROLLER)
    assert got.prep is p.prep_posture and got.staging is p.staging_postures
    assert (got.lin_tol, got.ang_tol) == (0.01, 0.05)
    # pelvis-frame postures, targets anchored in FAST-LIO's odometry frame
    assert (got.frame, got.world_frame) == ('pelvis', SLAM_FRAME) == ('pelvis', 'camera_init')


def test_lmg_deploy_moves_the_h12_to_its_own_prep_for_every_method():
    """Under lmg_deploy the H1-2's prep and every staging posture are H12_LMG_PREP."""
    got = postures(robot_profile('h12'), ' LMG_Deploy ')
    assert got.prep is H12_LMG_PREP
    assert all(posture is H12_LMG_PREP for posture in got.staging.values())
    assert tuple(sorted(got.staging)) == tuple(sorted(ARMS))
    assert (got.lin_tol, got.ang_tol) == (0.03, 0.15)
    # in lmg_deploy's stance frame, postures and anchored targets alike
    assert (got.frame, got.world_frame) == (STANCE_FRAME, STANCE_FRAME) == ('stance', 'stance')


def test_lmg_prep_is_a_mirrored_pelvis_pose_with_unit_quaternions():
    """H12_LMG_PREP's arms mirror each other across the x-z plane, with unit quaternions."""
    left, right = np.array(H12_LMG_PREP['left']), np.array(H12_LMG_PREP['right'])
    for pose in (left, right):
        assert np.linalg.norm(pose[3:]) == pytest.approx(1.0, abs=1e-3)
    mirror = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    np.testing.assert_allclose(left * mirror, right, atol=1e-12)


@pytest.mark.parametrize('robot, controller', [('g1', 'lmg_deploy'), ('h12', 'frame_task'),
                                               ('h12', '')])
def test_an_unknown_controller_or_robot_is_refused(robot, controller):
    """A controller golem_skills does not know, or the G1 under lmg_deploy, raises ValueError."""
    assert 'lmg_deploy' in ARM_CONTROLLERS
    with pytest.raises(ValueError):
        postures(robot_profile(robot), controller)
