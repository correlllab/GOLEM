"""Check ArmPlanner and parse_request on both robots' real models, without ROS.

A pose goal and a joint goal give exactly the path golem_upper_ik's controller planned in
process: the IK on a model re-locked at the measured pose, the planner on one frozen at 0, the
planner config of the controller config at the controller's acceleration limit. The seed rule
takes the first converged seed the planner reaches; the moving arms alone move; a new position
range narrows both models and rebuilds the planner; a robot without a self-collision model is
refused; and malformed requests are refused before any planning. A target out of reach plans
to the closest IK attempt the planner reaches, least error first, keeping off obstacles that
the target's clearance would have excused, and fails when the planner reaches none.
"""
from dataclasses import replace

import numpy as np
import pinocchio as pin
import pytest

from golem_ompl import arm_planner
from golem_ompl.arm_planner import ArmPlanner, PlanRefused, planner_config_of
from golem_ompl.stream_path import farthest_apart
from golem_control.lifecycle.ik_config import load_ik_config
from golem_control.model.profile import load_profile

ROBOTS = ('h12', 'g1')
# each robot's controller config in its sim bringup
CONFIGS = {'h12': 'safety_split', 'g1': 'sim_split'}
# where the arms start: a working pose with room to move forward
START = {'h12': 'prep', 'g1': 'home'}
# rad/s^2: golem_upper_ik's ACCEL_LIMIT, the acceleration bound its controller plans at
ACCEL_LIMIT = 5.0


@pytest.fixture(scope='module')
def planners():
    """Return planner(robot): the module's ArmPlanner of robot, built on first use."""
    built = {}

    def planner(robot):
        """Return robot's ArmPlanner on its sim config, the clip range restored."""
        if robot not in built:
            built[robot] = ArmPlanner(load_profile(robot),
                                      load_ik_config(robot, CONFIGS[robot]))
        arm_planner = built[robot]
        arm_planner.set_limits(arm_planner.config['limits']['q_clip_limits'])
        return arm_planner
    return planner


def body_q(planner, arms):
    """Return a body q: 0, the arm joints at the named config arms (or values)."""
    q = np.zeros(len(planner.profile.body_joints))
    values = planner.profile.named_configs[arms] if isinstance(arms, str) else arms
    q[planner.arm_mask] = values
    return q


def timing(planner):
    """Return the request timing golem_upper_ik's controller sends: its config's."""
    config = planner_config_of(planner.config)
    return (config.dt, config.moving_speed, ACCEL_LIMIT, config.timeout)


def frame_targets(planner, q, arms=('left', 'right'), shift=(0.0, 0.0, 0.0)):
    """Return {arm: 4x4}: each arm's grasp frame at body q, shifted (m, pelvis frame)."""
    targets = {}
    for arm in arms:
        target = planner.ik_model.get_frame_transformation_body(planner.grasp_frames[arm], q)
        target = target.copy()
        target[:3, 3] += shift
        targets[arm] = target
    return targets


def in_process_pose_plan(planner, measured_q, start, targets):
    """Return (path, seed) as golem_upper_ik's controller planned a pose goal in process.

    Its IK on a model of its own re-locked at the measured pose, from the command seed; its
    planner subprocess's ReducedJointPlanner on a model frozen at 0 holding the measured q,
    with the controller config's planner settings at ACCEL_LIMIT.
    """
    from golem_control.ik.solver import IKSolver
    from golem_ompl.reduced_joint_planner import PlannerConfig, ReducedJointPlanner
    from golem_control.model.robot_model import FixedState, RobotModel
    profile, config = planner.profile, planner.config
    controller = config['controller']
    clip = config['limits']['q_clip_limits']
    dt = 1.0 / float(config['frequency']['ctrl_hz'])
    model = RobotModel(profile, imu_frame=controller['imu_frame'])
    model.set_position_limits(clip)
    model.state_subscriber = FixedState(measured_q)
    model.update_kinematics()
    model.rebuild_reduced_model()
    solver = IKSolver(model, profile.named_configs, dt=dt, d_min=controller['d_min'])
    q_seed = np.array(measured_q, dtype=float)
    q_seed[model.reduced_mask] = start
    solver.update_configurations(q_seed)
    for arm, target in targets.items():
        frame = planner.grasp_frames[arm]
        solver.add_frame_task(f'{frame}_task', frame, target=pin.SE3(target))
    plan_cfg = replace(planner_config_of(config), dt=dt, max_acceleration=ACCEL_LIMIT)
    plan_model = RobotModel(profile, q_limits=clip)
    plan_model.state_subscriber = FixedState(measured_q)
    plan_model.update_kinematics()
    reference = ReducedJointPlanner(plan_model, config=plan_cfg)
    mask = planner._active_mask(targets, include_torso=False)[planner._arm_slice]
    found = {}

    def accept(result):
        """Plan to a converged seed's solution."""
        found['plan'] = reference.plan(start, result.q[model.reduced_mask], active_mask=mask)
        found['seed'] = result.seed_name
        return found['plan'].success
    solver.solve_ik_reduced(timeout=controller['timeout'], accept=accept)
    return found['plan'].path, found['seed']


@pytest.mark.parametrize('robot', ROBOTS)
@pytest.mark.parametrize('arms', [('left',), ('left', 'right')])
def test_a_pose_goal_plans_the_controllers_path(planners, robot, arms):
    """A pose goal 5 cm forward gives exactly the path the controller planned in process."""
    planner = planners(robot)
    measured_q = body_q(planner, START[robot])
    # the command sits a little above the measured pose, as gravity leaves an arm
    start = measured_q[planner.arm_mask] + 0.01
    targets = frame_targets(planner, body_q(planner, start), arms, shift=(0.05, 0.0, 0.0))
    plan = planner.plan_pose_goal(measured_q, start, targets, timing(planner))
    assert plan.outcome == 'planned' and plan.message == 'direct path', plan.message
    path, seed = in_process_pose_plan(planner, measured_q, start, targets)
    assert plan.seed == seed == 'current'
    np.testing.assert_array_equal(plan.path, path)
    np.testing.assert_array_equal(plan.path[0], start)
    # the arm without a target stays at its start
    for arm in set(('left', 'right')) - set(arms):
        columns = [planner.arm_joints.index(name) for name in planner.arm_joint_names[arm]]
        np.testing.assert_array_equal(plan.path[:, columns],
                                      np.tile(start[columns], (len(plan.path), 1)))


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_joint_goal_plans_the_in_process_planners_path(planners, robot):
    """A joint goal's path is exactly ReducedJointPlanner.plan's on the unified upper model."""
    planner = planners(robot)
    measured_q = body_q(planner, START[robot])
    start = measured_q[planner.arm_mask]
    goal = start.copy()
    left = [planner.arm_joints.index(name) for name in planner.arm_joint_names['left']]
    goal[left[3]] += 0.2  # the left elbow
    plan = planner.plan_joint_goal(measured_q, start, goal, timing(planner), arms=['left'])
    assert plan.outcome == 'planned', plan.message
    reference = planner.planner.plan(
        planner._to_upper(measured_q, start),
        planner._to_upper(measured_q, goal),
        active_mask=planner._active_mask(['left'], include_torso=False),
    )
    np.testing.assert_array_equal(plan.path, reference.path[:, planner._arm_slice])
    np.testing.assert_array_equal(plan.path[-1], goal)
    # the timing the request gives: max_acceleration and frame speed hold
    assert planner.planner.config.max_acceleration == ACCEL_LIMIT


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_request_times_the_path(planners, robot):
    """A slower frame speed gives more waypoints; a longer dt fewer."""
    planner = planners(robot)
    measured_q = body_q(planner, START[robot])
    start = measured_q[planner.arm_mask]
    goal = start.copy()
    goal[planner.arm_joints.index(planner.arm_joint_names['right'][3])] += 0.3
    dt, _, accel, budget = timing(planner)

    def count(dt_, speed_):
        """Return the waypoints of the joint goal at dt_ and speed_."""
        plan = planner.plan_joint_goal(measured_q, start, goal,
                                       (dt_, speed_, accel, budget), arms=['right'])
        assert plan.outcome == 'planned', plan.message
        return len(plan.path)
    # slow enough that every count is above the config's min_interpolation_steps
    base = count(dt, 0.05)
    assert base > planner.planner.config.min_interpolation_steps
    assert count(dt, 0.025) > base
    assert count(2.0 * dt, 0.05) < base


@pytest.mark.parametrize('robot', ROBOTS)
@pytest.mark.parametrize('refused', [0, 1, 2, None])
def test_a_pose_goal_takes_the_first_seed_the_planner_reaches(planners, robot, refused,
                                                              monkeypatch):
    """A pose goal's IK goes on to the next converged seed when the planner reaches none.

    Measured at arms_front_45 and targeting its grasp frames, the measured pose ('current')
    and the arms_front_45 seed converge with no time to iterate. The planner refuses the
    first `refused` converged seeds' solutions: the goal plans to the next, ends without a
    path (the planner's reason) once both are refused, and, with a target no seed reaches
    (None), plans once, to the closest attempt.
    """
    from golem_ompl.reduced_joint_planner import PlanResult
    planner = planners(robot)
    q = body_q(planner, 'arms_front_45')
    shift = (1.0, 0.0, 0.0) if refused is None else (0.0, 0.0, 0.0)  # 1 m: out of reach
    targets = frame_targets(planner, q, shift=shift)
    plans = []

    def plan(start, goal, active_mask=None):
        """Refuse the first `refused` goals; plan a one-waypoint path to the others."""
        plans.append(np.array(goal))
        if len(plans) <= (refused or 0):
            return PlanResult(success=False, path=np.empty((0, len(goal))),
                              reason=f'refused goal {len(plans)}')
        return PlanResult(success=True, path=np.array([goal]), reason='direct path')
    monkeypatch.setattr(planner.planner, 'plan', plan)
    logged = []
    result = planner.plan_pose_goal(q, q[planner.arm_mask], targets,
                                    timing(planner), ik_timeout=0.0, log=logged.append)
    if refused is None:
        assert result.outcome == 'planned_approximate', result.message
        assert len(plans) == 1
        best = planner.ik_solver.attempts_by_error()[0]
        np.testing.assert_array_equal(plans[0][planner._arm_slice], best.q[planner.arm_mask])
    elif refused == 2:
        assert (result.outcome, result.message) == ('no_path', 'refused goal 2')
        assert len(plans) == 2
    else:
        assert result.outcome == 'planned'
        assert len(plans) == refused + 1
        np.testing.assert_array_equal(result.path, [plans[-1][planner._arm_slice]])
        assert result.seed == ('current' if refused == 0 else 'arms_front_45')
    assert len(logged) == min(refused or 0, 2)
    assert all('trying the next seed' in line for line in logged)
    if refused:
        assert "seed 'current'" in logged[0]


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_new_range_narrows_both_models_and_the_planner(planners, robot):
    """set_limits narrows the IK's and the planner's models; the same range rebuilds nothing.

    A range RobotModel refuses is refused, and both models keep the last range.
    """
    planner = planners(robot)
    clip = np.asarray(planner.config['limits']['q_clip_limits'], dtype=float)
    before = planner.planner
    planner.set_limits(clip.copy())
    assert planner.planner is before
    narrowed = clip.copy()
    narrowed[:, 0] += 0.1
    narrowed[:, 1] -= 0.1
    planner.set_limits(narrowed)
    assert planner.planner is not before
    ik_mask = planner.ik_model.reduced_mask
    assert np.all(planner.ik_model.model_body_reduced.lowerPositionLimit
                  >= narrowed[ik_mask, 0] - 1e-12)
    assert np.all(planner.ik_model.model_body_reduced.upperPositionLimit
                  <= narrowed[ik_mask, 1] + 1e-12)
    assert np.all(planner.plan_model.model_body_reduced.lowerPositionLimit
                  >= narrowed[planner.upper_index, 0] - 1e-12)
    assert np.all(planner.plan_model.model_body_reduced.upperPositionLimit
                  <= narrowed[planner.upper_index, 1] + 1e-12)
    assert planner.ik_solver.configuration_reduced.model is planner.ik_model.model_body_reduced
    assert planner.planner.robot_model is planner.plan_model
    empty = narrowed.copy()
    empty[0] = [0.5, 0.4]
    with pytest.raises(PlanRefused, match='no range'):
        planner.set_limits(empty)
    np.testing.assert_array_equal(planner.limits, narrowed)
    np.testing.assert_array_equal(
        planner.plan_model.model_body_reduced.lowerPositionLimit[planner._arm_slice],
        planner.ik_model.model_body_reduced.lowerPositionLimit[-len(planner.arm_joints):],
    )


def test_a_robot_without_a_self_collision_model_is_refused():
    """A profile without a self-collision model cannot plan."""
    profile = replace(load_profile('g1'), collision=None)
    with pytest.raises(PlanRefused, match='Planning is unavailable: the .* has no '
                                          'self-collision model'):
        ArmPlanner(profile, load_ik_config('g1', CONFIGS['g1']))


@pytest.mark.parametrize('robot', ROBOTS)
def test_an_invalid_goal_ends_without_a_path(planners, robot):
    """A joint goal in self-collision or past the range ends without a path, saying why."""
    planner = planners(robot)
    measured_q = body_q(planner, START[robot])
    start = measured_q[planner.arm_mask]
    goal = start.copy()
    goal[planner.arm_joints.index(planner.arm_joint_names['left'][3])] = 10.0
    plan = planner.plan_joint_goal(measured_q, start, goal, timing(planner), arms=['left'])
    assert plan.outcome == 'no_path' and len(plan.path) == 0
    assert plan.message.startswith('goal is outside reduced joint limits'), plan.message


def with_arms(planner, measured_q, arm_q):
    """Return body q: measured_q with the IK joints at arm_q."""
    q = np.array(measured_q, dtype=float)
    q[planner.arm_mask] = arm_q
    return q


# targets out of reach whose closest attempt ends within the obstacle check's 0.12 m target
# clearance: each robot's start pose, the grasp frames shifted forward (m)
OUT_OF_REACH = {'h12': (0.6, 0.0, 0.0), 'g1': (0.2, 0.0, 0.0)}


@pytest.mark.parametrize('robot', ROBOTS)
@pytest.mark.parametrize('arms', [('left',), ('left', 'right')])
def test_a_target_out_of_reach_plans_to_the_closest_pose(planners, robot, arms):
    """No seed converges: the path goes to the least-error attempt, its errors reported.

    The path is the planner's own to that attempt, starts at the start, and the arm without a
    target stays put; the reported errors are the grasp frames' at the path's end.
    """
    planner = planners(robot)
    measured_q = body_q(planner, START[robot])
    start = measured_q[planner.arm_mask]
    targets = frame_targets(planner, measured_q, arms, shift=OUT_OF_REACH[robot])
    plan = planner.plan_pose_goal(measured_q, start, targets, timing(planner), ik_timeout=0.5)
    assert plan.outcome == 'planned_approximate', plan.message
    assert 'the target is out of reach' in plan.message
    assert not any(attempt.success for attempt in planner.ik_solver.last_attempts)
    best = planner.ik_solver.attempts_by_error()[0]
    assert plan.seed == best.seed_name
    end = best.q[planner.arm_mask]
    np.testing.assert_array_equal(plan.path[0], start)
    np.testing.assert_allclose(plan.path[-1], end, atol=1e-9)
    assert set(plan.errors) == set(arms)
    assert plan.errors == planner.frame_errors(measured_q, plan.path[-1], targets)
    for distance, angle in plan.errors.values():
        assert 0.01 < distance < 0.12 and angle >= 0.0
    for arm in set(('left', 'right')) - set(arms):
        columns = [planner.arm_joints.index(name) for name in planner.arm_joint_names[arm]]
        np.testing.assert_array_equal(plan.path[:, columns],
                                      np.tile(start[columns], (len(plan.path), 1)))


@pytest.mark.parametrize('robot', ROBOTS)
def test_closest_attempts_the_planner_refuses_end_without_a_plan(planners, robot, monkeypatch):
    """Refused closest attempts, tried least error first, end the goal without an IK solution.

    The planner refuses every attempt (a goal in self-collision); the message says why for each.
    """
    from golem_ompl.reduced_joint_planner import PlanResult
    planner = planners(robot)
    measured_q = body_q(planner, START[robot])
    start = measured_q[planner.arm_mask]
    targets = frame_targets(planner, measured_q, ('left',), shift=OUT_OF_REACH[robot])
    plans = []

    def plan(start_, goal, active_mask=None):
        """Refuse every goal as in self-collision."""
        plans.append(np.array(goal))
        return PlanResult(success=False, path=np.empty((0, len(goal))),
                          reason='goal is in self-collision')
    monkeypatch.setattr(planner.planner, 'plan', plan)
    logged = []
    result = planner.plan_pose_goal(measured_q, start, targets, timing(planner),
                                    ik_timeout=0.2, log=logged.append)
    assert result.outcome == 'no_ik_solution' and len(result.path) == 0
    assert result.message.startswith('IK failed to resolve current targets; no closest '
                                     'attempt could be planned to')
    attempts = planner.ik_solver.attempts_by_error()
    assert len(plans) == len(attempts) == len(logged) > 1
    for goal, attempt in zip(plans, attempts):
        np.testing.assert_array_equal(goal[planner._arm_slice], attempt.q[planner.arm_mask])
        assert f"'{attempt.seed_name}': closest pose is in self-collision" in result.message
    scores = [attempt.linear_error / 1e-3 + attempt.angular_error / 1e-2 for attempt in attempts]
    assert scores == sorted(scores)


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_closest_pose_keeps_off_obstacles_the_targets_clearance_excuses(planners, robot):
    """SAFETY: an obstacle at the closest pose's hand, within the target's clearance, refuses it.

    With the plan's own checker (the target's clearance) the hand could end on it; the closest
    attempts are checked without that clearance, so the plan ends elsewhere or not at all, and
    never with an arm sphere at the obstacle.
    """
    from golem_ompl.voxel_obstacles import ObstacleSettings
    planner = planners(robot)
    measured_q = body_q(planner, START[robot])
    start = measured_q[planner.arm_mask]
    targets = frame_targets(planner, measured_q, ('left',), shift=OUT_OF_REACH[robot])
    free = planner.plan_pose_goal(measured_q, start, targets, timing(planner), ik_timeout=0.5)
    assert free.outcome == 'planned_approximate', free.message
    hand = planner.grasp_positions(measured_q, free.path[-1])[0]
    target = targets['left'][:3, 3]
    settings = ObstacleSettings()
    assert np.linalg.norm(hand - target) < settings.endpoint_clearance
    sources = [('cloud', hand[None, :], 0.0)]
    goal_points = [target]

    def checker(points):
        """Return the checker of the cloud clearing the start's grasp frames and points."""
        return planner.obstacle_checker(sources, measured_q, start, points, settings)
    excused = checker(goal_points)
    assert excused.failure(with_arms(planner, measured_q, free.path[-1]), 'goal') == ''
    strict = checker([])
    assert 'obstacle' in strict.failure(with_arms(planner, measured_q, free.path[-1]), 'goal')
    plan = planner.plan_pose_goal(measured_q, start, targets, timing(planner), ik_timeout=0.5,
                                  obstacles=excused, approximate_obstacles=lambda: strict)
    if plan.outcome == 'planned_approximate':
        assert not np.allclose(plan.path[-1], free.path[-1])
        for waypoint in plan.path:
            assert strict.failure(with_arms(planner, measured_q, waypoint), 'waypoint') == ''
    else:
        assert plan.outcome == 'no_ik_solution', plan.message
        # golem_skills' goal_blocked must not read it as an obstacle at the requested goal
        assert 'closest pose brings' in plan.message and 'goal brings' not in plan.message
    with pytest.raises(ValueError, match='approximate_obstacles'):
        planner.plan_pose_goal(measured_q, start, targets, timing(planner), ik_timeout=0.2,
                               obstacles=excused)


# rad, the H1-2's torso, left arm and right arm: where the joint solution of a goal inside the
# robot's head put them (the real collision of bag 1221_paperv3_200hz_engage_2)
IN_THE_HEAD = [-0.71, -1.07, -0.05, 0.40, 0.05, 0.88, 0.39, 0.61,
               -0.32, -3.19, -0.75, -0.56, 2.58, -0.28, -0.25]


def test_a_goal_inside_the_head_has_no_path(planners):
    """The torso-and-arms plan refuses the goal that hit the real robot's head."""
    planner = planners('h12')
    q = body_q(planner, 'home')
    low, high = planner.limits[planner.upper_index].T
    plan = planner.plan_joint_goal(q, q[planner.upper_index], np.clip(IN_THE_HEAD, low, high),
                                   timing(planner))
    assert plan.outcome == 'no_path' and 'goal' in plan.message, plan.message
    assert plan.path.shape == (0, len(planner.upper_joints))


def test_turning_the_torso_is_checked_against_the_arms(planners):
    """Self-collision follows the torso: every waypoint is clear on a model turned with it."""
    from golem_control.model.robot_model import RobotModel
    planner = planners('h12')
    q = body_q(planner, 'prep')
    goal = q[planner.upper_index].copy()
    goal[0] = 0.8
    goal[1] += 0.3
    plan = planner.plan_joint_goal(q, q[planner.upper_index], goal, timing(planner))
    assert plan.outcome == 'planned', plan.message
    np.testing.assert_allclose(plan.path[-1], goal, atol=1e-6)
    np.testing.assert_allclose(plan.path[:, 8:], np.tile(goal[8:], (len(plan.path), 1)))
    model = RobotModel(planner.profile)
    for waypoint in plan.path[::10]:
        model.rebuild_reduced_model(planner.body_q(q, waypoint))
        assert model.check_collision_free_reduced(waypoint[1:])


def test_a_new_range_reaches_the_torso_planner(planners):
    """set_limits narrows the unified upper-body planner: a torso goal outside it is refused."""
    planner = planners('h12')
    q = body_q(planner, 'prep')
    goal = q[planner.upper_index].copy()
    goal[0] = 0.8
    limits = planner.limits.copy()
    limits[planner.upper_index[0]] = (-0.5, 0.5)
    planner.set_limits(limits)
    plan = planner.plan_joint_goal(q, q[planner.upper_index], goal, timing(planner))
    assert plan.outcome == 'no_path' and 'torso_joint' in plan.message, plan.message


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_pose_goal_with_torso_plans_over_upper_joints(planners, robot):
    """A pose goal whose start includes the torso/waist plans over torso + targeted arm."""
    planner = planners(robot)
    measured_q = body_q(planner, START[robot])
    start_upper = measured_q[planner.upper_index].copy()
    # Target reached by turning the torso slightly plus moving the left arm forward.
    target_q = measured_q.copy()
    target_q[planner.torso_index[0]] = 0.25
    targets = frame_targets(planner, target_q, ('left',), shift=(0.05, 0.0, 0.0))
    plan = planner.plan_pose_goal(measured_q, start_upper, targets, timing(planner))
    assert plan.outcome == 'planned', plan.message
    assert plan.path.shape[1] == len(planner.upper_joints)
    np.testing.assert_array_equal(plan.path[0], start_upper)
    # Untargeted right arm stays pinned at its start.
    right_cols = [planner.upper_joints.index(n) for n in planner.arm_joint_names['right']]
    np.testing.assert_array_equal(plan.path[:, right_cols],
                                  np.tile(start_upper[right_cols], (len(plan.path), 1)))
    # End pose hits the requested left grasp frame within IK tolerance.
    dist, ang = planner.frame_errors(measured_q, plan.path[-1], targets)['left']
    assert dist < 2e-3 and ang < 2e-2


@pytest.mark.parametrize('robot', ROBOTS)
@pytest.mark.parametrize('arms', [('left',), ('left', 'right')])
def test_a_streamed_goal_returns_the_way_the_arms_take(planners, robot, arms):
    """The path starts at the start, ends at the target and keeps the controller's limits.

    Its hands keep to the planned path's, and following its own hand poses again gives it
    back: that is what makes it safe to send the poses of the path returned.
    """
    planner = planners(robot)
    q = body_q(planner, START[robot])
    start = q[planner.arm_mask]
    targets = frame_targets(planner, q, arms, shift=(0.05, 0.0, 0.05))
    planned = planner.plan_pose_goal(q, start, targets, timing(planner))
    streamed = planner.plan_pose_goal(q, start, targets, timing(planner), stream=True)
    assert streamed.outcome == 'planned' and 'followed in' in streamed.message
    np.testing.assert_allclose(streamed.path[0], start, atol=1e-9)
    for distance, angle in planner.frame_errors(q, streamed.path[-1], targets).values():
        assert distance < 0.003 and angle < 0.015
    steps = np.diff(streamed.path, axis=0)
    controller, dt = planner.config['controller'], timing(planner)[0]
    assert np.max(np.abs(steps)) <= controller['dq_lim'] * dt * (1.0 + 1e-6)

    def hands(path):
        """Return the grasp frames' positions along path, (N, 2, 3) m."""
        return np.array([planner.grasp_positions(q, row) for row in path])

    way, plan = hands(streamed.path), hands(planned.path)
    apart = np.linalg.norm(way[:, None] - plan[None], axis=3).max(axis=2).min(axis=1)
    assert apart.max() < 0.02
    again, reason = planner._predictor.follow(
        np.array([planner.body_q(q, row) for row in streamed.path]), arms)
    assert reason == ''
    gap = np.abs(again[:, None, planner.arm_mask] - streamed.path[None]).max(axis=2).min(axis=1)
    assert gap.max() < 0.05


def test_a_streamed_goal_whose_way_is_refused_is_planned_again(planners, monkeypatch):
    """A way that fails a check is never returned; OMPL looks for others, then other seeds."""
    planner = planners('h12')
    q = body_q(planner, START['h12'])
    start = q[planner.arm_mask]
    targets = frame_targets(planner, q, ('left',), shift=(0.05, 0.0, 0.05))

    def streamed():
        """Plan the goal; return (the ArmPlan, whether each plan could be a direct path)."""
        asked = []
        plan = planner.planner.plan
        with monkeypatch.context() as patch:
            patch.setattr(planner.planner, 'plan', lambda *args, direct=True, **kwargs: (
                asked.append(direct), plan(*args, direct=direct, **kwargs))[1])
            return planner.plan_pose_goal(q, start, targets, timing(planner), stream=True), asked

    assert streamed()[1] == [True]
    follow, ways = planner._predictor.follow, []

    def outside_first(body_path, arms):
        """Leave the joint limits on the first way."""
        path, reason = follow(body_path, arms)
        if not ways:
            path = path.copy()
            path[1, planner.arm_mask] = 9.0
        ways.append(path)
        return path, reason
    monkeypatch.setattr(planner._predictor, 'follow', outside_first)
    result, asked = streamed()
    assert result.outcome == 'planned' and asked == [True, False]
    np.testing.assert_array_equal(result.path, ways[1][:, planner.arm_mask])
    monkeypatch.setattr(planner._predictor, 'follow', lambda path, arms: (path, 'a hand is stuck'))
    result, asked = streamed()
    assert result.outcome == 'no_path' and len(result.path) == 0 and all(asked)
    assert result.message == 'the arms following the path: a hand is stuck'


def test_no_way_is_looked_for_after_the_time_limit(planners, monkeypatch):
    """Past STREAM_PLAN_S one way is tried, then the goal is refused with that way's failure."""
    planner = planners('h12')
    q = body_q(planner, START['h12'])
    targets = frame_targets(planner, q, ('left',), shift=(0.05, 0.0, 0.05))
    follow, ways = planner._predictor.follow, []

    def outside(body_path, arms):
        """Leave the joint limits on every way."""
        path, reason = follow(body_path, arms)
        path = path.copy()
        path[1, planner.arm_mask] = 9.0
        ways.append(path)
        return path, reason
    monkeypatch.setattr(planner._predictor, 'follow', outside)
    monkeypatch.setattr(arm_planner, 'STREAM_PLAN_S', 0.0)
    result = planner.plan_pose_goal(q, q[planner.arm_mask], targets, timing(planner), stream=True)
    assert result.outcome == 'no_path' and len(result.path) == 0 and len(ways) == 1
    assert result.message.startswith('no way the arms can follow found within 0 s; the last: ')
    assert 'joint limits' in result.message


def test_a_way_the_arms_do_not_repeat_is_streamed_itself_or_refused(planners, monkeypatch):
    """The way returned is one the arms take again when it is streamed; else there is none."""
    planner = planners('h12')
    q = body_q(planner, START['h12'])
    targets = frame_targets(planner, q, ('left',), shift=(0.05, 0.0, 0.05))
    elbow = planner.upper_index[planner.upper_joints.index('left_elbow_joint')]
    follow, calls = planner._predictor.follow, []

    def drifting(rounds):
        """Return a follow() whose elbow goes elsewhere in each of the first rounds calls."""
        def drift(body_path, arms):
            path, reason = follow(body_path, arms)
            calls.append(path.copy())
            if len(calls) <= rounds:
                calls[-1][1:, elbow] += 0.15 * (-1) ** len(calls)
            return calls[-1], reason
        return drift

    def streamed():
        """Plan the goal for a stream."""
        return planner.plan_pose_goal(q, q[planner.arm_mask], targets, timing(planner),
                                      stream=True)
    monkeypatch.setattr(planner._predictor, 'follow', drifting(1))
    result = streamed()
    assert result.outcome == 'planned' and len(calls) >= 3
    np.testing.assert_array_equal(result.path, calls[-2][:, planner.arm_mask])
    way, again = (np.array([planner.spheres.centers(row) for row in rows[::3]])
                  for rows in calls[-2:])
    gaps = np.linalg.norm(way[:, None] - again[None], axis=3).max(axis=2).min(axis=1)
    assert gaps.max() < 0.03
    monkeypatch.setattr(planner._predictor, 'follow', follow)
    monkeypatch.setattr(arm_planner, 'farthest_apart', lambda points, along: 0.021)
    monkeypatch.setattr(arm_planner, 'STREAM_TRIES', 1)
    result = streamed()
    assert result.outcome == 'no_path' and 'do not repeat their way, 0.021 m' in result.message


def test_poses_are_held_against_the_nearest_place_on_the_way():
    """Another pace along the same way counts as no distance, a point beside it as its own."""
    x = np.linspace(0.0, 1.0, 11)
    along = np.stack([np.stack([x, 0 * x, 0 * x], axis=1)] * 2, axis=1)
    slower = np.stack([np.stack([y := np.linspace(0.0, 1.0, 41), 0 * y, 0 * y], axis=1)] * 2,
                      axis=1)
    assert farthest_apart(slower, along) < 1e-9
    beside = slower.copy()
    beside[:, 1, 2] = 0.03
    assert abs(farthest_apart(beside, along) - 0.03) < 1e-9


def test_a_streamed_way_is_checked_against_the_obstacles(planners):
    """An obstacle the plan clears but the arms would touch while following it is kept off."""
    planner = planners('h12')
    q = body_q(planner, START['h12'])
    start = q[planner.arm_mask]
    targets = frame_targets(planner, body_q(planner, 'home'), ('left',))
    planned = planner.plan_pose_goal(q, start, targets, timing(planner))
    free = planner.plan_pose_goal(q, start, targets, timing(planner), stream=True)
    touching = free.path[len(free.path) // 2]
    assert np.abs(planned.path - touching).max(axis=1).min() > 1e-3

    class Obstacle:
        """Stand where the arms are half way along the free way."""

        def failure(self, body, name):
            """Return a reason at that pose."""
            near = np.abs(body[planner.arm_mask] - touching).max() < 1e-6
            return f'{name} touches' if near else ''
    clear = planner.plan_pose_goal(q, start, targets, timing(planner), obstacles=Obstacle())
    np.testing.assert_array_equal(clear.path, planned.path)
    result = planner.plan_pose_goal(q, start, targets, timing(planner), obstacles=Obstacle(),
                                    approximate_obstacles=Obstacle, stream=True)
    assert result.outcome == 'planned' and 'followed in' in result.message
    assert not any(Obstacle().failure(planner.body_q(q, row), 'way') for row in result.path)


def test_a_stream_the_controller_cannot_follow_is_refused(planners):
    """The torso does not stream, nor does a path at another period than the controller's."""
    planner = planners('h12')
    q = body_q(planner, START['h12'])
    targets = frame_targets(planner, q, ('left',))
    dt, *rest = timing(planner)
    with pytest.raises(PlanRefused, match='torso'):
        planner.plan_pose_goal(q, q[planner.upper_index], targets, (dt, *rest), stream=True)
    with pytest.raises(PlanRefused, match='needs dt'):
        planner.plan_pose_goal(q, q[planner.arm_mask], targets, (2 * dt, *rest), stream=True)
