"""Check the obstacle check: the voxel grid, the arm spheres and plans among obstacles.

The grid answers box queries exactly at voxel resolution; the arm spheres are the ones the IK
joints move; the robot's own points and those at an arm's start are dropped; a plan
whose direct path runs through an obstacle goes around it or fails naming it, and every
waypoint of a returned path is clear of it.
"""
import numpy as np
import pytest

from golem_ompl.arm_planner import ArmPlanner, planner_config_of
from golem_ompl.voxel_obstacles import ArmSpheres, ObstacleChecker, ObstacleSettings, VoxelGrid
from golem_control.lifecycle.ik_config import load_ik_config
from golem_control.model.profile import load_profile

ROBOTS = ('h12', 'g1')
CONFIGS = {'h12': 'safety_split', 'g1': 'sim_split'}
SETTINGS = ObstacleSettings()


@pytest.fixture(scope='module')
def planners():
    """Return planner(robot): the module's ArmPlanner of robot, built on first use."""
    built = {}

    def planner(robot):
        """Return robot's ArmPlanner on its sim config."""
        if robot not in built:
            built[robot] = ArmPlanner(load_profile(robot),
                                      load_ik_config(robot, CONFIGS[robot]))
        return built[robot]
    return planner


def body_q(planner, name):
    """Return a body q: 0, the arm joints at the named config name."""
    q = np.zeros(len(planner.profile.body_joints))
    q[planner.arm_mask] = planner.profile.named_configs[name]
    return q


def cube(center, half=0.04, step=0.01):
    """Return a solid cube of points ((N, 3) m) around center."""
    axis = np.arange(-half, half + 1e-9, step)
    grid = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    return grid + np.asarray(center, dtype=float)


def test_the_grid_answers_box_queries():
    """A box overlapping an occupied voxel is occupied; one clear of it, or outside, is free."""
    grid = VoxelGrid([[0.50, 0.0, 0.0]], 0.04, SETTINGS.region)
    assert grid.count == 1
    hit = grid.occupied_in_boxes([[0.50, 0.0, 0.0], [0.40, 0.0, 0.0], [0.58, 0.0, 0.0],
                                  [5.0, 0.0, 0.0]], [0.01, 0.09, 0.03, 1.0])
    assert hit.tolist() == [True, True, False, False]


def test_only_points_within_reach_count():
    """A point in a sphere's cube but beyond its reach is no collision; one within it is."""
    grid = VoxelGrid([[0.50, 0.0, 0.0]], 0.04, SETTINGS.region)
    corner = 0.10 / np.sqrt(3) * 1.5  # in the 0.10 m cube, 0.15 m from the point
    assert grid.within([[0.50 + corner, corner, corner], [0.55, 0.0, 0.0]],
                       [0.10, 0.10]).tolist() == [False, True]


def test_the_nearest_point_decides_as_every_point_would():
    """SAFETY: over a cloud, each sphere's answer is the one of its distances to all points."""
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.5, 0.5, (2000, 3))
    grid = VoxelGrid(points, 0.04, (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0))
    centers = rng.uniform(-0.8, 0.8, (500, 3))
    reaches = rng.uniform(0.01, 0.15, 500)
    distances = np.linalg.norm(points[None] - centers[:, None], axis=2)
    expected = (distances <= reaches[:, None]).any(axis=1)
    assert 0 < expected.sum() < len(expected)
    np.testing.assert_array_equal(grid.within(centers, reaches), expected)


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_measured_pose_is_never_in_collision(planners, robot):
    """Points packed around the arms at the measured pose do not block that pose."""
    planner = planners(robot)
    q = body_q(planner, 'home')
    spheres = ArmSpheres(planner.profile)
    shell = np.vstack([cube(c, half=0.15, step=0.02) for c in spheres.centers(q)])
    checker = ObstacleChecker(spheres, [('cloud', shell, 0.05)], q, np.empty((0, 3)), SETTINGS)
    assert checker.failure(q, 'start') == ''


def test_points_outside_the_region_are_dropped():
    """A point outside the voxelised region occupies nothing."""
    assert VoxelGrid([[9.0, 0.0, 0.0]], 0.04, SETTINGS.region).count == 0


@pytest.mark.parametrize('robot', ROBOTS)
def test_only_the_arm_spheres_move_with_the_arms(planners, robot):
    """Moving the IK joints moves arm spheres only, and most of them."""
    planner = planners(robot)
    spheres = ArmSpheres(planner.profile)
    assert spheres.arm.any() and not spheres.arm.all()
    moved = np.linalg.norm(spheres.centers(body_q(planner, 't_pose'))
                           - spheres.centers(body_q(planner, 'home')), axis=1) > 1e-6
    assert not np.any(moved & ~spheres.arm)
    # a sphere on a joint's own axis stays put
    assert moved.sum() >= 0.8 * spheres.arm.sum()


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_robot_and_its_grasp_frames_are_not_obstacles(planners, robot):
    """Points on the robot's own spheres and at its grasp frames are dropped."""
    planner = planners(robot)
    q = body_q(planner, 'home')
    spheres = ArmSpheres(planner.profile)
    grasp = planner.grasp_positions(q, q[planner.arm_mask])
    points = np.vstack([spheres.centers(q), grasp])
    checker = ObstacleChecker(spheres, [('cloud', points, 0.0)], q, grasp, SETTINGS)
    assert checker.summary == ['cloud: 0 voxels']
    assert checker.failure(q, 'start') == ''


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_plan_keeps_off_an_obstacle_on_its_direct_path(planners, robot):
    """An obstacle on the direct path is planned around, or the plan names it."""
    planner = planners(robot)
    measured = body_q(planner, 'home')
    start = measured[planner.arm_mask]
    goal = body_q(planner, 't_pose')[planner.arm_mask].copy()
    goal[:7] = start[:7]  # the right arm alone moves
    config = planner_config_of(planner.config)
    timing = (config.dt, config.moving_speed, 5.0, 2.0)

    clear = planner.plan_joint_goal(measured, start, goal, timing, arms=['right'])
    assert clear.outcome == 'planned'
    # an obstacle where the right arm's spheres are halfway along the free path
    spheres = ArmSpheres(planner.profile)
    halfway = measured.copy()
    halfway[planner.arm_mask] = clear.path[len(clear.path) // 2]
    right = [i for i, link in enumerate(spheres.links)
             if spheres.arm[i] and link.startswith('right_')]
    center = spheres.centers(halfway)[right].mean(axis=0)
    obstacles = planner.obstacle_checker(
        [('cloud', cube(center), 0.0)], measured, start, SETTINGS)
    assert obstacles.failure(halfway, 'halfway')

    plan = planner.plan_joint_goal(measured, start, goal, timing, arms=['right'],
                                   obstacles=obstacles)
    if plan.outcome == 'planned':
        assert plan.message != 'direct path'
        for row in plan.path:
            q = measured.copy()
            q[planner.arm_mask] = row
            assert obstacles.failure(q, 'waypoint') == ''
    else:
        assert 'obstacle (cloud)' in plan.message
    planner.planner.obstacles = None


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_goal_inside_an_obstacle_fails(planners, robot):
    """A goal whose elbow sits in an obstacle is refused before any planning."""
    planner = planners(robot)
    measured = body_q(planner, 'home')
    start = measured[planner.arm_mask]
    goal_q = body_q(planner, 't_pose')
    goal_q[planner.arm_mask][:7] = start[:7]
    goal = goal_q[planner.arm_mask]
    goal[:7] = start[:7]
    goal_q[planner.arm_mask] = goal
    spheres = ArmSpheres(planner.profile)
    elbow = [i for i, link in enumerate(spheres.links)
             if spheres.arm[i] and link.startswith('right_') and 'elbow' in link][0]
    obstacles = planner.obstacle_checker(
        [('cloud', cube(spheres.centers(goal_q)[elbow]), 0.0)], measured, start, SETTINGS)
    config = planner_config_of(planner.config)
    plan = planner.plan_joint_goal(measured, start, goal,
                                   (config.dt, config.moving_speed, 5.0, 1.0),
                                   arms=['right'], obstacles=obstacles)
    planner.planner.obstacles = None
    assert plan.outcome == 'no_path'
    assert plan.message.startswith('goal brings right_') and 'obstacle (cloud)' in plan.message


def test_settings_are_checked():
    """A non-positive voxel or an inverted region is refused."""
    with pytest.raises(ValueError):
        ObstacleSettings(voxel_size=0.0).check()
    with pytest.raises(ValueError):
        ObstacleSettings(padding=0.06, self_padding=0.05).check()
    with pytest.raises(ValueError):
        ObstacleSettings(region=(1.0, 0.0, -1.0, 1.0, -1.0, 1.0)).check()


@pytest.mark.parametrize('clearance, inflation, kept', [
    (0.30, 0.0, 0), (0.20, 0.0, 1), (0.21, 0.05, 0), (0.19, 0.05, 1)])
def test_start_clearance_drops_what_is_near_the_start_and_only_that(planners, clearance,
                                                                    inflation, kept):
    """A point 0.25 m ahead of the hand's start is dropped within start_clearance + inflation."""
    planner = planners('h12')
    q = body_q(planner, 'prep')
    hand = planner.grasp_positions(q, q[planner.arm_mask])[0]
    checker = ObstacleChecker(planner.spheres, [('/cloud', [hand + [0.25, 0.0, 0.0]], inflation)],
                              q, [hand], ObstacleSettings(start_clearance=clearance))
    assert [grid.count for _, grid, _ in checker.grids] == [kept]
