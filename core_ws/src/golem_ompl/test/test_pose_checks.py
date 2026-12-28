"""Check the planner's cheap pose checks against the plain ones on both robots' real models.

PlanModel's frame poses are RobotModel's bit for bit; one query for many poses blocks exactly
the poses that failure() refuses one by one; and a path gets the reason that asking pose after
pose, waypoints first, would give.
"""
import numpy as np
import pytest

from golem_ompl.arm_planner import ArmPlanner
from golem_ompl.voxel_obstacles import ObstacleSettings
from golem_control.lifecycle.ik_config import load_ik_config
from golem_control.model.profile import load_profile
from golem_control.model.robot_model import RobotModel

ROBOTS = ('h12', 'g1')
CONFIGS = {'h12': 'safety_split', 'g1': 'sim_split'}


@pytest.fixture(scope='module', params=ROBOTS)
def planner(request):
    """Return a robot's ArmPlanner on its sim config, measured at home."""
    robot = request.param
    arm_planner = ArmPlanner(load_profile(robot), load_ik_config(robot, CONFIGS[robot]))
    measured = np.zeros(len(arm_planner.profile.body_joints))
    measured[arm_planner.arm_mask] = arm_planner.profile.named_configs['home']
    arm_planner._set_measured(measured)
    return arm_planner


def random_poses(planner, count, spread, seed):
    """Return count upper-joint poses: home plus normal noise of spread rad, within the limits."""
    home = planner.plan_model.state['q'][planner.upper_index]
    noise = np.random.default_rng(seed).normal(0.0, spread, (count, len(home)))
    return np.clip(home + noise, planner.planner.model_lower, planner.planner.model_upper)


def cloud_around(planner, seed):
    """Return an ObstacleChecker of two clouds scattered where the arms move."""
    measured = planner.plan_model.state['q']
    spread = [planner.spheres.centers(planner.body_q(measured, q))[planner.spheres.arm]
              for q in random_poses(planner, 40, 0.6, seed)]
    points = np.vstack(spread)
    points = points[np.random.default_rng(seed).choice(len(points), 60, replace=False)]
    return planner.obstacle_checker([('near', points[:30], 0.0), ('coarse', points[30:], 0.05)],
                                    measured, measured[planner.upper_index],
                                    np.empty((0, 3)), ObstacleSettings())


def plain_path_failure(planner, path):
    """Return the path's reason from one check per pose on RobotModel's own frame positions."""
    model, checks = planner.plan_model, planner.planner
    plain = RobotModel(planner.upper_profile, q_limits=planner.limits)
    plain.state_subscriber = model.state_subscriber
    checks.robot_model = plain
    try:
        for idx, q in enumerate(path):
            reason = checks._validity_failure(q, f'path waypoint {idx}')
            if reason:
                return reason
        steps = checks.config.constraint_check_steps
        for idx in range(len(path) - 1):
            for sub_idx in range(1, steps):
                alpha = sub_idx / steps
                q = (1.0 - alpha) * path[idx] + alpha * path[idx + 1]
                reason = (checks._obstacle_failure(q, f'path segment {idx}')
                          or checks._workspace_constraint_failure(q, f'path segment {idx}'))
                if reason:
                    return reason
        return ''
    finally:
        checks.robot_model = model


def test_frame_poses_are_the_robot_models(planner):
    """PlanModel gives RobotModel's positions and rotations exactly, and keeps earlier answers."""
    model = planner.plan_model
    measured = model.state['q']
    asked = [(frame, planner.body_q(measured, q)) for q in random_poses(planner, 100, 0.6, 0)
             for frame in planner.planner.frame_names]
    positions = [model.get_frame_position(*a) for a in asked]
    rotations = [model.get_frame_rotation(*a) for a in asked]
    for a, position, rotation in zip(asked, positions, rotations):
        np.testing.assert_array_equal(position, RobotModel.get_frame_position(model, *a))
        np.testing.assert_array_equal(rotation, RobotModel.get_frame_rotation(model, *a))


def test_one_query_blocks_the_poses_failure_refuses(planner):
    """blocked() over many poses is failure() of each."""
    checker = cloud_around(planner, 1)
    measured = planner.plan_model.state['q']
    poses = [planner.body_q(measured, q) for q in random_poses(planner, 300, 0.4, 2)]
    expected = [checker.failure(q, 'pose') != '' for q in poses]
    assert 0 < sum(expected) < len(expected)
    assert checker.blocked(poses).tolist() == expected


def test_a_path_gets_the_plain_checks_reason(planner):
    """Paths clear and failing, at waypoints and between them, get the plain checks' reason."""
    checks = planner.planner
    home = planner.plan_model.state['q'][planner.upper_index]
    reasons = []
    for seed in range(60):
        checks.obstacles = cloud_around(planner, seed) if seed % 3 else None
        goals = random_poses(planner, 200, 0.05 + 0.01 * seed, seed)
        checks.corridor_min_z = {}
        # every other path ends at a clear goal, so that some fail only on the way
        goal = next((q for q in goals if not checks._validity_failure(q, 'goal')),
                    goals[0]) if seed % 2 else goals[0]
        checks._set_workspace_corridor(home, goal)
        count = 2 + seed % 5
        path = home + np.linspace(0.0, 1.0, count)[:, None] * (goal - home)
        reasons.append(checks._path_validity_failure(path))
        assert reasons[-1] == plain_path_failure(planner, path)
    checks.obstacles = None
    checks.corridor_min_z = {}
    for part in ('path waypoint', 'path segment', 'obstacle (near)', 'obstacle (coarse)'):
        assert any(part in reason for reason in reasons), part
    assert '' in reasons
