"""
Test every grasp_synthesis method on synthetic clouds.

No ROS graph is needed (geometry_msgs only).
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from geometry_msgs.msg import PoseStamped

from golem_skills.grasp_synthesis import (DEFAULT_METHOD, METHODS,
                                          SynthesisInput, method_name)
from golem_skills.grasp_synthesis.common import (GRIPPER_BASE_TO_CONTACT_M,
                                                 approach_from_az_pitch,
                                                 level_pose)
from golem_skills.grasp_synthesis.ranking import CROSS_BODY_TIER
from golem_skills.perception_utils import pose_to_matrix


class _Log:
    """Stand in for an rclpy logger and drop every line."""

    def info(self, *_):
        """Drop the log line."""
        pass

    warn = error = info


def _box_cloud(center, size, n=2000, seed=0):
    """Return `n` random points filling an axis-aligned box (pelvis frame)."""
    rng = np.random.default_rng(seed)
    return (np.asarray(center) +
            (rng.random((n, 3)) - 0.5) * np.asarray(size)).astype(np.float32)


def _fake_planner(poses, scores=None, width=0.05):
    """Return a plan_grasp stand-in that answers with `poses` and records its calls."""
    calls = []

    def plan_grasp(cloud, gripper_name, frame, scene_cloud=None, arm=''):
        """Return a graspgen-like response holding `poses`, scored best-first."""
        calls.append(dict(frame=frame, arm=arm, gripper_name=gripper_name))
        grasps = []
        for p in poses:
            g = PoseStamped()
            g.header.frame_id = frame
            g.pose = p
            grasps.append(g)
        return SimpleNamespace(
            grasps=grasps,
            scores=scores if scores is not None else
            list(np.linspace(0.9, 0.1, len(poses))),
            gripper_width=width)
    plan_grasp.calls = calls
    return plan_grasp


def _input(cloud, arm='right', min_pitch=0.0, planner=None):
    """Build a SynthesisInput for the object 'thing'."""
    return SynthesisInput(obj='thing', arm=arm, cloud=cloud, scene=None,
                          min_pitch_deg=min_pitch,
                          plan_grasp=planner or _fake_planner([]), log=_Log(),
                          gripper_name='magpie')


def _contact(pose):
    """Return the finger contact point of a gripper-base `pose`."""
    T = pose_to_matrix(pose)
    return T[:3, 3] + GRIPPER_BASE_TO_CONTACT_M * T[:3, 2]


def _assert_valid(cands):
    """Assert `cands` is non-empty, consistent, in the pelvis frame and properly rotated."""
    assert cands.grasps
    n = len(cands.grasps)
    assert len(cands.scores) == len(cands.labels) == len(cands.tiers) == n
    assert cands.total >= n
    for g in cands.grasps:
        assert g.header.frame_id == 'pelvis'
        R = pose_to_matrix(g.pose)[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)


# m, the synthetic object's centre (pelvis frame)
OBJ = np.array([0.45, -0.20, 0.05])


def _planner_pool():
    """
    Return the planner's grasps: level-wrist approaches, one mis-rolled, one cross-body.

    Index 1 is the level grasp at azimuth 10 deg rolled 90 deg and the last one
    approaches from azimuth -120 deg (cross-body for the right arm).
    """
    poses = [level_pose(OBJ, approach_from_az_pitch(az, p))
             for az, p in ((0, 30), (30, 30), (60, 10), (0, 10))]
    rolled = level_pose(OBJ, approach_from_az_pitch(10, 15))
    T = pose_to_matrix(rolled)
    T[:3, :2] = T[:3, :2] @ np.array([[0.0, -1.0], [1.0, 0.0]])  # roll 90 deg
    from golem_skills.perception_utils import matrix_to_pose
    poses.insert(1, matrix_to_pose(T))
    poses.append(level_pose(OBJ, approach_from_az_pitch(-120, 20)))
    return poses


def test_registry():
    """The registry holds the six methods, the default among them, and only top_down is staged."""
    assert DEFAULT_METHOD in METHODS
    assert set(METHODS) == {'heuristic', 'top_down', 'centroid', 'antipodal',
                            'graspgenx', 'graspgenx_filtered'}
    assert [m for m in METHODS.values() if m.staged] == [METHODS['top_down']]


def test_goal_top_down_overrides_the_parameter():
    """goal.top_down selects top_down over the parameter, which is stripped."""
    assert method_name(True, 'antipodal') == 'top_down'
    assert method_name(False, ' antipodal ') == 'antipodal'


@pytest.mark.parametrize('name', sorted(METHODS))
def test_every_method_produces_valid_candidates(name):
    """Every method returns valid candidates for a box-shaped object."""
    cloud = _box_cloud(OBJ, (0.04, 0.10, 0.06))
    cands, err = METHODS[name].synthesize(
        _input(cloud, planner=_fake_planner(_planner_pool())))
    assert err is None
    _assert_valid(cands)


def test_top_down_contact_on_the_centre():
    """Every top_down candidate puts the contact point on grasp_centre, closing horizontally."""
    from golem_skills.grasp_synthesis.top_down import (TOP_DOWN_PITCHES_DEG,
                                                       TOP_DOWN_YAWS_DEG, grasp_centre)
    cloud = _box_cloud(OBJ, (0.03, 0.03, 0.03))
    cands, _ = METHODS['top_down'].synthesize(_input(cloud))
    # the fixed yaws, plus the cube's own axis when the noisy cloud puts it off them
    assert len(cands.grasps) in (len(TOP_DOWN_PITCHES_DEG) * len(TOP_DOWN_YAWS_DEG),
                                 len(TOP_DOWN_PITCHES_DEG) * (len(TOP_DOWN_YAWS_DEG) + 1))
    seen = set()
    for g in cands.grasps:
        R = pose_to_matrix(g.pose)[:3, :3]
        np.testing.assert_allclose(_contact(g.pose), grasp_centre(cloud)[0], atol=1e-6)
        assert abs(R[2, 0]) < 1e-9
        pitch = math.degrees(math.asin(-R[2, 2]))
        yaw = math.degrees(math.atan2(R[1, 2], R[0, 2]))
        # the closing axis is the approach's heading turned 90 deg toward +Y
        np.testing.assert_allclose(R[:, 0], [-math.sin(math.radians(yaw)),
                                             math.cos(math.radians(yaw)), 0.0], atol=1e-9)
        seen.add((round(pitch), round(yaw)))
    assert seen >= {(p, a) for p in TOP_DOWN_PITCHES_DEG for a in TOP_DOWN_YAWS_DEG}
    assert cands.attempts == 2


def test_top_down_starts_at_the_rule_pitch_and_steps_away_from_it():
    """The rule's pitch is checked first, yaw 0 first, then the nearest pitches."""
    from golem_skills.grasp_synthesis.top_down import approach_order, top_down_rule
    near, mid, far = (0.25, 0.0, -0.21), (0.38, 0.0, -0.21), (0.45, 0.0, -0.21)
    assert [top_down_rule(c) for c in (near, mid, far)] == [80.0, 60.0, 50.0]
    # a level higher moves every threshold 2.5 cm out
    assert top_down_rule((0.30, 0.0, -0.21)) == 70.0
    assert top_down_rule((0.30, 0.0, -0.16)) == 80.0
    order = approach_order(mid)
    assert order[:3] == [(60.0, 0.0), (60.0, 15.0), (60.0, -15.0)]
    assert [p for p, _ in order[::7]] == [60.0, 70.0, 50.0, 80.0]
    assert {p for p, _ in approach_order(mid, 65.0)} == {80.0, 70.0}


def test_top_down_pose_at_yaw_zero_is_the_default_grasp():
    """top_down_pose with no pitch or yaw is 80 deg down, closing along pelvis +Y."""
    from golem_skills.grasp_synthesis.top_down import pitch_yaw, top_down_pose
    pose = top_down_pose(OBJ)
    np.testing.assert_allclose(pose_to_matrix(pose)[:3, 0], [0.0, 1.0, 0.0], atol=1e-9)
    assert pitch_yaw(pose) == pytest.approx((80.0, 0.0))
    assert pitch_yaw(top_down_pose(OBJ, 50.0, -30.0)) == pytest.approx((50.0, -30.0))


def test_heuristic_level_wrist_and_tier_order():
    """Heuristic grasps have a level wrist, contact on the centroid, in tier order."""
    cloud = _box_cloud(OBJ, (0.05, 0.05, 0.05))
    cands, _ = METHODS['heuristic'].synthesize(_input(cloud))
    assert cands.tiers == sorted(cands.tiers)
    assert CROSS_BODY_TIER not in cands.tiers
    for g in cands.grasps:
        R = pose_to_matrix(g.pose)[:3, :3]
        assert abs(R[2, 0]) < 1e-6      # closing axis horizontal
        assert R[2, 1] >= 0.0           # +Y up
        np.testing.assert_allclose(_contact(g.pose), cloud.mean(axis=0),
                                   atol=1e-6)


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_heuristic_mirrors_per_arm(arm):
    """The heuristic method never approaches from across the body, for either arm."""
    cloud = _box_cloud(OBJ, (0.05, 0.05, 0.05))
    cands, _ = METHODS['heuristic'].synthesize(_input(cloud, arm=arm))
    sign = 1.0 if arm == 'right' else -1.0
    for g in cands.grasps:
        ay = pose_to_matrix(g.pose)[1, 2]
        assert sign * ay >= -1e-6       # never approaches from across the body


def test_centroid_closes_across_pelvis_y():
    """The centroid method closes across pelvis Y first and ends with the 45 deg X fallback."""
    cloud = _box_cloud(OBJ, (0.10, 0.02, 0.04))
    cands, _ = METHODS['centroid'].synthesize(_input(cloud))
    first = pose_to_matrix(cands.grasps[0].pose)[:3, :3]
    assert abs(first[1, 0]) > 0.9       # closing axis ~ pelvis Y
    assert cands.labels[-1] == 'centroid-x-45deg'


@pytest.mark.parametrize('long_axis', ['x', 'y'])
def test_antipodal_closes_across_minor_axis(long_axis):
    """The antipodal method closes across the minor axis and plans the minor extent."""
    size = (0.12, 0.03, 0.04) if long_axis == 'x' else (0.03, 0.12, 0.04)
    cloud = _box_cloud(OBJ, size)
    cands, _ = METHODS['antipodal'].synthesize(_input(cloud))
    closing = pose_to_matrix(cands.grasps[0].pose)[:3, 0]
    minor = np.array([0.0, 1.0, 0.0]) if long_axis == 'x' else np.array([1.0, 0.0, 0.0])
    horiz = closing[:2] / np.linalg.norm(closing[:2])
    assert abs(float(horiz @ minor[:2])) > 0.95
    assert cands.gripper_width == pytest.approx(0.03, abs=0.005)
    assert cands.labels[0].startswith('antipodal-minor')


def test_graspgenx_raw_executes_server_order_untouched():
    """The graspgenx method keeps the server's grasps unchanged and in order, moving for five."""
    pool = _planner_pool()
    planner = _fake_planner(pool)
    cands, _ = METHODS['graspgenx'].synthesize(_input(
        _box_cloud(OBJ, (0.04, 0.04, 0.04)), planner=planner))
    assert len(cands.grasps) == len(pool)   # under MAX_GRASP_CHECKS
    assert cands.attempts == 5              # MAX_GRASP_ATTEMPTS
    for g, p in zip(cands.grasps, pool):
        np.testing.assert_allclose(pose_to_matrix(g.pose), pose_to_matrix(p),
                                   atol=1e-9)
    assert cands.scores == sorted(cands.scores, reverse=True)
    assert planner.calls[0] == dict(frame='pelvis', arm='right', gripper_name='magpie')


def test_graspgenx_filtered_rerolls_and_drops_cross_body():
    """graspgenx_filtered drops the cross-body grasp and re-levels the mis-rolled one."""
    pool = _planner_pool()
    cands, _ = METHODS['graspgenx_filtered'].synthesize(_input(
        _box_cloud(OBJ, (0.04, 0.04, 0.04)), planner=_fake_planner(pool)))
    assert CROSS_BODY_TIER not in cands.tiers
    assert cands.tiers == sorted(cands.tiers)
    assert 'ggx-5' not in cands.labels       # the cross-body grasp
    assert 'ggx-1' in cands.labels           # the mis-rolled grasp, re-rolled
    for g in cands.grasps:
        R = pose_to_matrix(g.pose)[:3, :3]
        assert abs(R[2, 0]) < 1e-6
        assert R[2, 1] >= 0.0
    assert cands.attempts == 5


def test_graspgenx_filtered_keeps_steep_grasps_with_their_roll():
    """A grasp too steep to level stays in graspgenx_filtered, rolled as GraspGenX planned it."""
    steep = level_pose(OBJ, approach_from_az_pitch(0, 80))
    T = pose_to_matrix(steep)
    T[:3, :2] = T[:3, :2] @ np.array([[0.0, -1.0], [1.0, 0.0]])  # roll 90 deg
    from golem_skills.perception_utils import matrix_to_pose
    pool = _planner_pool() + [matrix_to_pose(T)]
    cands, _ = METHODS['graspgenx_filtered'].synthesize(_input(
        _box_cloud(OBJ, (0.04, 0.04, 0.04)), planner=_fake_planner(pool)))
    label = f'ggx-{len(pool) - 1}'
    assert label in cands.labels
    np.testing.assert_allclose(
        pose_to_matrix(cands.grasps[cands.labels.index(label)].pose), T, atol=1e-9)


def test_only_top_down_is_ranked_by_margin():
    """The executor ranks top_down's candidates by joint-limit margin, and no other's."""
    assert [m.name for m in METHODS.values() if m.rank_by_margin] == ['top_down']


def test_only_graspgenx_methods_are_reach_checked():
    """The executor's reach check runs for the two GraspGenX methods and no other."""
    assert {m.name for m in METHODS.values() if m.reach_check} == {
        'graspgenx', 'graspgenx_filtered'}


@pytest.mark.parametrize('name', sorted(METHODS))
def test_min_pitch_gate(name):
    """Every method honours the minimum downward pitch or reports why it cannot."""
    cloud = _box_cloud(OBJ, (0.04, 0.04, 0.04))
    cands, err = METHODS[name].synthesize(
        _input(cloud, min_pitch=25.0, planner=_fake_planner(_planner_pool())))
    if err is not None:
        assert 'pitched' in err
        return
    for g in cands.grasps:
        assert -pose_to_matrix(g.pose)[2, 2] >= math.sin(math.radians(25.0)) - 1e-9


def test_planner_failure_is_a_reason_not_an_exception():
    """A planner returning nothing gives a reason, not an exception."""
    def no_plan(*_, **__):
        """Return no plan."""
        return None
    for name in ('graspgenx', 'graspgenx_filtered'):
        cands, err = METHODS[name].synthesize(
            _input(_box_cloud(OBJ, (0.04, 0.04, 0.04)), planner=no_plan))
        assert cands is None and 'no grasp planned' in err


@pytest.mark.parametrize('name', ['graspgenx', 'graspgenx_filtered'])
def test_graspgenx_without_a_gripper_model_plans_nothing(name):
    """With no GraspGenX gripper for the robot, the service is not called and the method fails."""
    planner = _fake_planner(_planner_pool())
    inp = _input(_box_cloud(OBJ, (0.04, 0.04, 0.04)), planner=planner)
    inp.gripper_name = None
    cands, err = METHODS[name].synthesize(inp)
    assert cands is None and 'no model' in err
    assert planner.calls == []


def test_only_the_graspgenx_methods_need_graspgen():
    """The heuristic methods run on any robot; the two GraspGenX ones need its model."""
    assert {n for n, m in METHODS.items() if m.graspgen} == {'graspgenx', 'graspgenx_filtered'}
