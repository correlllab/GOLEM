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
    assert (goal.place_target, goal.arm, goal.height, goal.use_pointing) == ('', '', 0.0, False)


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


class _NoopLogger:
    def info(self, *_a):
        pass

    def warn(self, *_a):
        pass

    def error(self, *_a):
        pass


def test_pixel_to_point_returns_median_and_rejects_bad_patches():
    """pixel_to_point samples a clamped patch around (x, y) and rejects out-of-bounds/sparse."""
    from types import SimpleNamespace
    from golem_skills.base import SkillsBase

    node = object.__new__(SkillsBase)
    node.get_logger = lambda: _NoopLogger()
    node.latest_caminfo = lambda: SimpleNamespace(width=100, height=80)
    captured = {}

    def _fake_depth_to_cloud(mask, target_frame):
        captured['mask'] = mask
        captured['frame'] = target_frame
        return np.array([
            [0.50, 0.10, -0.10],
            [0.51, 0.10, -0.10],
            [0.50, 0.11, -0.09],
            [0.49, 0.09, -0.11],
            [0.50, 0.10, -0.10],
        ], dtype=np.float32)

    node._depth_to_cloud = _fake_depth_to_cloud
    pt = node.pixel_to_point(50.2, 40.4, target_frame='pelvis', radius_px=2)
    assert captured['frame'] == 'pelvis'
    assert captured['mask'].shape == (80, 100)
    assert int(captured['mask'].sum()) == 25  # 5x5 patch
    np.testing.assert_allclose(pt, [0.50, 0.10, -0.10], atol=1e-6)

    # Edge clamping: (0, 0) with radius 2 -> 3x3 patch
    assert node.pixel_to_point(0.0, 0.0, radius_px=2) is not None
    assert int(captured['mask'].sum()) == 9

    # Out of image bounds -> None
    assert node.pixel_to_point(-1.0, 10.0) is None
    assert node.pixel_to_point(100.0, 10.0) is None

    # Too few valid depth samples -> None
    node._depth_to_cloud = lambda _m, _f: np.array([[0.5, 0.0, -0.1]], dtype=np.float32)
    assert node.pixel_to_point(50.0, 40.0) is None


def test_detect_place_points_filters_missing_depth_and_handles_empty():
    """detect_place_points keeps valid back-projected points in order and reports errors."""
    from types import SimpleNamespace
    from golem_skills.base import SkillsBase

    node = object.__new__(SkillsBase)
    node.get_logger = lambda: _NoopLogger()
    run = SimpleNamespace(remaining=lambda: 60.0)
    gh = SimpleNamespace(is_cancel_requested=False)

    node.point_gemini = lambda *_a, **_kw: ([(10.0, 20.0), (30.0, 40.0)], ['bad', 'good'])
    node.pixel_to_point = lambda x, y, target_frame='pelvis': (
        None if x < 20.0 else np.array([0.45, -0.15, -0.08])
    )
    pts, labels, err = node.detect_place_points('empty table spot', run, gh)
    assert err is None
    assert len(pts) == 1
    assert labels == ['good']
    np.testing.assert_allclose(pts[0], [0.45, -0.15, -0.08])

    node.point_gemini = lambda *_a, **_kw: ([], [])
    pts, labels, err = node.detect_place_points('empty table spot', run, gh)
    assert pts is None and 'no point found' in err

    node.point_gemini = lambda *_a, **_kw: (None, None)
    pts, labels, err = node.detect_place_points('empty table spot', run, gh)
    assert pts is None and 'gemini_point failed' in err


def test_place_with_use_pointing_falls_back_to_second_pointed_spot():
    """With use_pointing=True, PlaceSkill tries each pointed spot until one reaches."""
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
    node.robot = SimpleNamespace(hand='magpie')
    node.postures = SimpleNamespace(prep={})
    node.world_frame = 'odom'
    node._arm_halt_reason = None
    node._last_grasp_outcome = SimpleNamespace(arm='left')
    node.arm_halt_reason = lambda: None
    node._reach_model_start = lambda: None
    node.goto_posture = lambda *_a, **_kw: True
    node.publish_tf = lambda *_a, **_kw: None
    node._transform_pose = lambda *_a, **_kw: None
    node.gripper_aperture = lambda arm: HELD_MM if arm == 'left' else 106.0
    node._closest_arm = lambda _pt: 'left'
    node.open_gripper = lambda arm: True
    node.detect_place_points = lambda prompt, run, gh: (
        [np.array([0.80, 0.0, -0.10]), np.array([0.42, 0.15, -0.10])],
        ['far spot', 'near spot'],
        None,
    )
    tried_points = []

    def _fake_carry(run, gh, arm, place, top_p, top_w, height):
        tried_points.append(tuple(top_p.tolist()))
        if top_p[0] > 0.60:
            return None, 'out of reach'
        return 'top-down, 9cm above', None

    node._carry_to_release = _fake_carry

    goal = SkillPlace.Goal()
    goal.place_target = 'empty spot on the table'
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
    assert result.success
    assert ended['state'] == 'succeeded'
    assert len(tried_points) == 2
    assert 'near spot' in result.message
    assert node._last_grasp_outcome is None
