"""Test the elbows-out posture model, OMPL guard, and ArmPlanner elbows-out bias."""
import numpy as np
import pytest

from golem_ompl.arm_planner import ArmPlanner, planner_config_of
from golem_ompl.elbow_bias import ElbowOutModel
from golem_upper_ik.config import load_controller_config
from golem_upper_ik.core.robot_model import FixedState, RobotModel
from golem_upper_ik.profile import load_profile

ROBOTS = ('h12', 'g1')
CONFIGS = {'h12': 'safety_split', 'g1': 'sim_split'}
START = {'h12': 'prep', 'g1': 'home'}


@pytest.fixture(scope='module')
def models():
    """Build each robot's RobotModel and ArmPlanner once for the module."""
    built = {}
    for robot in ROBOTS:
        profile = load_profile(robot)
        config = load_controller_config(robot, CONFIGS[robot])
        planner = ArmPlanner(profile, config)
        built[robot] = (profile, config, planner)
    return built


@pytest.mark.parametrize('robot', ROBOTS)
def test_elbow_out_model_detects_both_arms_and_signs(models, robot):
    """Both H1-2 and G1 expose outward shoulder roll and outward elbow Y on both arms."""
    profile, _, planner = models[robot]
    elbow = ElbowOutModel(planner.plan_model)
    assert elbow.available
    assert set(elbow.arms) == {'left', 'right'}

    # t_pose holds both elbows well outward of the shoulders
    q_t = np.asarray(profile.named_configs['t_pose'], dtype=float)
    body_t = np.zeros(len(profile.body_joints))
    body_t[planner.plan_model.reduced_mask] = q_t
    for arm in ('left', 'right'):
        assert elbow.outward_roll(q_t, arm) > 1.0
        assert elbow.outward_y(body_t, arm) > 0.15
        assert not elbow.is_collapsed(q_t, body_t, (arm,), 0.0, 0.0)

    # Collapsing left shoulder roll negative and right positive triggers collapse detection
    q_in = np.zeros_like(q_t)
    q_in[elbow.arms['left']['roll_idx']] = -0.3
    q_in[elbow.arms['right']['roll_idx']] = 0.3
    body_in = np.zeros(len(profile.body_joints))
    body_in[planner.plan_model.reduced_mask] = q_in
    for arm in ('left', 'right'):
        assert elbow.outward_roll(q_in, arm) < 0.0
        assert elbow.is_collapsed(q_in, body_in, (arm,), 0.0, 0.0)
        assert (elbow.posture_cost(q_in, body_in, (arm,), 0.45, 0.0, 0.0)
                > elbow.posture_cost(q_t, body_t, (arm,), 0.45, 0.0, 0.0))


@pytest.mark.parametrize('robot', ROBOTS)
def test_ompl_plan_keeps_elbows_out_throughout_path(models, robot):
    """OMPL planning keeps active shoulder roll and elbow outward on every waypoint."""
    profile, _, planner = models[robot]
    elbow = planner.planner.elbow_model
    measured_q = np.zeros(len(profile.body_joints))
    start = np.asarray(profile.named_configs[START[robot]], dtype=float)
    measured_q[planner.ik_model.reduced_mask] = start

    # Reach forward and slightly inward toward midline; elbows must not collapse inward.
    target = planner.ik_model.get_frame_transformation_body(
        planner.grasp_frames['right'], measured_q).copy()
    target[:3, 3] += np.array([0.08, 0.05, 0.0])

    cfg = planner_config_of(planner.config)
    timing = (cfg.dt, cfg.moving_speed, 5.0, cfg.timeout)
    plan = planner.plan_pose_goal(measured_q, start, {'right': target}, timing)
    assert plan.outcome == 'planned', plan.message
    for q_wp in plan.path:
        body_wp = measured_q.copy()
        body_wp[planner.ik_model.reduced_mask] = q_wp
        assert elbow.outward_roll(q_wp, 'right') >= -1e-3
        assert elbow.outward_y(body_wp, 'right') >= -1e-3


def test_elbow_bias_prefers_elbows_out_over_collapsed_ik_start():
    """Starting from a slightly collapsed right arm, IK + OMPL recovers to elbows-out."""
    profile = load_profile('h12')
    config = load_controller_config('h12', 'safety_split')
    planner = ArmPlanner(profile, config)
    elbow = planner.planner.elbow_model

    # Build a reachable target from prep + forward shift
    q_prep = np.asarray(profile.named_configs['prep'], dtype=float)
    body_prep = np.zeros(len(profile.body_joints))
    body_prep[planner.ik_model.reduced_mask] = q_prep
    target = planner.ik_model.get_frame_transformation_body(
        planner.grasp_frames['right'], body_prep).copy()
    target[:3, 3] += np.array([0.06, 0.02, 0.0])

    # Start with right shoulder roll slightly collapsed inward (+0.10 rad on right)
    start = q_prep.copy()
    start[elbow.arms['right']['roll_idx']] = 0.10
    measured_q = np.zeros(len(profile.body_joints))
    measured_q[planner.ik_model.reduced_mask] = start

    cfg = planner_config_of(planner.config)
    timing = (cfg.dt, cfg.moving_speed, 5.0, cfg.timeout)
    plan = planner.plan_pose_goal(measured_q, start, {'right': target}, timing)
    assert plan.outcome == 'planned', plan.message
    q_end = plan.path[-1]
    body_end = measured_q.copy()
    body_end[planner.ik_model.reduced_mask] = q_end
    assert elbow.outward_roll(q_end, 'right') > 0.0
    assert elbow.outward_y(body_end, 'right') > 0.0


def test_apply_roll_bounds_narrows_only_active_arms():
    """apply_roll_bounds enforces lower bound on left roll and upper bound on right roll."""
    profile = load_profile('h12')
    model = RobotModel(profile)
    model.state_subscriber = FixedState(model.zero_q_body)
    elbow = ElbowOutModel(model)

    lo = np.full(model.model_body_reduced.nq, -2.0)
    hi = np.full(model.model_body_reduced.nq, 2.0)
    lo2, hi2 = elbow.apply_roll_bounds(lo, hi, {'left': (0.1, 0.0), 'right': (0.2, 0.0)})
    assert lo2[elbow.arms['left']['roll_idx']] == pytest.approx(0.1)
    assert hi2[elbow.arms['right']['roll_idx']] == pytest.approx(-0.2)
