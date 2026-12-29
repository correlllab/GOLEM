"""Test the H1-2's arms at 'home' for a walk on the robot's model: kinematics, no ROS nodes."""

import glob
import os

from ament_index_python.packages import get_package_share_directory
from golem_control.ik.solver import IKSolver
from golem_control.lifecycle.ik_config import load_ik_config
from golem_control.model.profile import load_profile
from golem_control.model.robot_model import FixedState, RobotModel
from golem_skills.perception_utils import line_waypoints, matrix_to_pose, pose_to_matrix
from golem_skills.robots import ARMS, robot_profile
from golem_skills.skills.navigate import HOME_JOINT_TOL
from golem_slam.dynamic_footprint import convex_hull, parse_polygon
from golem_slam.robot_geometry import link_collision_points
import numpy as np
import pinocchio as pin
import pytest
import yaml

# an arm link's name: the hands' links have others
ARM_LINKS = ('shoulder', 'elbow', 'wrist')
# rad: the least each torso and arm joint may keep to its estop angle at walk_unwind
ESTOP_ROOM = 0.1


@pytest.fixture(scope='module')
def arms():
    """Return the H1-2's model in the split controller's clip, its IK solver, the arm joints."""
    profile = load_profile('h12')
    model = RobotModel(profile)
    model.state_subscriber = FixedState(np.zeros(len(profile.body_joints)))
    model.set_position_limits(load_ik_config('h12', 'safety_split')['limits']['q_clip_limits'])
    solver = IKSolver(model, profile.named_configs, dt=1 / 30, d_min=0.02)
    return model, solver, profile.slots(profile.enabled_joints)


def _follow(solver, q, targets):
    """Send both hands to `targets` in the skills' short goals; return where the body q ends."""
    frames = robot_profile('h12').pinch_frames
    solver.update_configurations(q)
    now = {arm: matrix_to_pose(solver.robot_model.get_frame_transformation_body(frames[arm], q))
           for arm in ARMS}
    lines = {arm: line_waypoints(now[arm], targets[arm], 0.10, 0.35) for arm in ARMS}
    for k in range(max(map(len, lines.values()))):
        for arm, line in lines.items():
            T = pose_to_matrix(line[min(k, len(line) - 1)])
            solver.add_frame_task(arm, frames[arm], target=pin.SE3(T[:3, :3], T[:3, 3]))
        for _ in range(150):
            step = solver.ik_step_reduced()
            solver.integrate(step * min(1.0, 0.83 / max(np.abs(step).max(), 1e-9)))
            if np.abs(step).max() < 1e-3:
                break
    return solver.q


def _poses(posture):
    """Return a posture of robots.py as {arm: Pose}."""
    out = {}
    for arm, pose in posture.items():
        T = np.eye(4)
        T[:3, :3] = pin.Quaternion(pose[6], *pose[3:6]).normalized().toRotationMatrix()
        T[:3, 3] = pose[:3]
        out[arm] = matrix_to_pose(T)
    return out


def _estop_room(q):
    """Return the least room (rad) of a torso or arm joint to where golem_safety latches."""
    share = get_package_share_directory('golem_safety')
    with open(os.path.join(share, 'robots', 'h12.yaml')) as f:
        robot = yaml.safe_load(f)
    # the default config of the split and the whole-body launches
    with open(os.path.join(share, 'config', 'h12', 'relax_safety_split.yaml')) as f:
        offset = yaml.safe_load(f)['limits']['estop']['position_offset']
    first, last = robot['upper_slots']
    upper = [joint for joint in robot['joints'] if first <= joint['slot'] <= last]
    index = load_profile('h12').slots([joint['name'] for joint in upper])
    low, high = np.array([(joint['position'][0] + offset[joint['slot']],
                           joint['position'][1] - offset[joint['slot']]) for joint in upper]).T
    return np.minimum(q[index] - low, high - q[index]).min()


def test_the_unwinding_posture_brings_the_elbows_home(arms):
    """
    From a staging posture the hands reach home with an elbow out, and by the posture right.

    SAFETY: at the posture no joint is near the angle where golem_safety's estop latches.
    """
    _, solver, joints = arms
    robot = robot_profile('h12')
    home, unwind = _poses(robot.walk_posture), _poses(robot.walk_unwind)
    named = load_profile('h12').named_configs
    for side in ARMS:
        q = np.zeros(len(solver.q))
        q[joints] = named[f'staging_{side}']
        out = _follow(solver, q, home)
        assert np.abs(out[joints] - named['home']).max() > 0.5
        there = _follow(solver, out, unwind)
        assert _estop_room(there) > ESTOP_ROOM
        back = _follow(solver, there, home)
        # a third of the tolerance is left for the real arms' sag and tracking error
        assert np.abs(back[joints] - named['home']).max() < HOME_JOINT_TOL * 2 / 3


def test_an_arm_within_the_tolerance_stays_in_nav2s_outline(arms):
    """SAFETY: no arm that counts as home stands over 5 mm outside either costmap's outline."""
    model, _, joints = arms
    with open(os.path.join(get_package_share_directory('golem_slam'), 'config', 'h12',
                           'nav2.yaml')) as f:
        costmaps = yaml.safe_load(f)
    outlines = {costmaps[c][c]['ros__parameters']['footprint']
                for c in ('global_costmap', 'local_costmap')}
    assert len(outlines) == 1
    corners = convex_hull(parse_polygon(outlines.pop()))
    edges = np.roll(corners, -1, axis=0) - corners
    normals = np.column_stack((edges[:, 1], -edges[:, 0])) / np.linalg.norm(
        edges, axis=1)[:, None]
    urdf, = glob.glob(os.path.join(get_package_share_directory('golem_ros2_models'), '**',
                                   'h1_2_magpie_ros.urdf'), recursive=True)
    with open(urdf) as f:
        links = {name: points for name, points in link_collision_points(f.read()).items()
                 if name.startswith('left_') and any(part in name for part in ARM_LINKS)}
    assert {'left_elbow_link', 'left_wrist_roll_link'} <= set(links)

    def outside(q):
        """Return how far (m) the left arm stands outside the outline at body q."""
        worst = -np.inf
        for name, points in links.items():
            T = np.asarray(model.get_frame_transformation_body(name, q))
            xy = (points @ T[:3, :3].T + T[:3, 3])[:, :2]
            worst = max(worst, (xy @ normals.T - np.sum(normals * corners, axis=1)).max())
        return worst

    def hand(q):
        """Return the left hand's 4x4 pose at body q."""
        return np.asarray(model.get_frame_transformation_body('left_grasp_frame', q))

    at_home = np.zeros(len(model.body_joints))
    at_home[joints] = load_profile('h12').named_configs['home']
    rng, left = np.random.default_rng(0), joints[:7]
    home, tried = hand(at_home), []
    assert outside(at_home) < -0.03
    while len(tried) < 300:
        q = at_home.copy()
        q[left] += rng.uniform(-HOME_JOINT_TOL, HOME_JOINT_TOL, 7)
        k = rng.choice(left)
        q[k] = at_home[k] + rng.choice((-1, 1)) * HOME_JOINT_TOL
        T = hand(q)
        # the hands' own check, with its tolerances (base.POSTURE_LIN_TOL, POSTURE_ANG_TOL)
        if (np.linalg.norm(T[:3, 3] - home[:3, 3]) <= 0.035
                and np.linalg.norm(pin.log3(home[:3, :3].T @ T[:3, :3])) <= 0.15):
            tried.append(outside(q))
    assert max(tried) < 0.005
    q = at_home.copy()
    q[joints[1]] += 0.5  # the check of this test itself: an elbow out is outside
    assert outside(q) > 0.05
