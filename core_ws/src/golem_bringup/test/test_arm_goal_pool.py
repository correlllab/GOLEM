"""Check the arm goals GraspFrameTargetGUI draws against the policy's training pool."""
import os

import numpy as np
import pytest

from golem_bringup.arm_goal_pool import ARMS, ArmGoalPool, load_arm_goal_pool
from golem_bringup.grasp_frame_target_gui import RANGES, matrix_to_values

LMG_DEPLOY = os.path.join(os.path.dirname(__file__), '..', '..', 'lmg_deploy')


def _pool(collision_free=lambda *q: True, n=400, tol=0.2, masks=None):
    """Return a pool of n made-up rows per arm: x is the row's number, the torso +-1 rad."""
    rng = np.random.default_rng(0)
    poses, joints = {}, {}
    for arm in ARMS:
        poses[arm] = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (n, 1))
        poses[arm][:, 0] = np.arange(n)
        joints[arm] = np.zeros((n, 8))
        joints[arm][:, 0] = rng.uniform(-1, 1, n)
        joints[arm][:, 1] = np.arange(n)
    masks = masks or {arm: np.ones(n, dtype=int) for arm in ARMS}
    return ArmGoalPool(poses, joints, masks, {arm: np.eye(4) for arm in ARMS}, tol,
                       collision_free)


def _rows(goal):
    """Return a made-up pool's drawn row numbers, {arm: row}."""
    return {arm: int(round(pose[0, 3])) for arm, pose in goal.items()}


@pytest.mark.parametrize('arm', ARMS)
def test_one_arm_draw_is_uniform_over_the_rows(arm):
    """A one-arm draw poses only that arm, each row about equally often."""
    pool, rng = _pool(n=20), np.random.default_rng(1)
    draws = [pool.draw((arm,), rng) for _ in range(4000)]
    assert all(set(goal) == {arm} for goal in draws)
    counts = np.bincount([_rows(goal)[arm] for goal in draws], minlength=20)
    assert counts.min() > 130 and counts.max() < 270    # 200 expected, sd 14


def test_pair_shares_the_torso_and_a_drop():
    """A pair's torso angles are within the tolerance and one pelvis drop reaches both."""
    masks = {'left': np.tile([1, 2], 200), 'right': np.tile([1, 1, 2, 2], 100)}
    pool, rng = _pool(masks=masks), np.random.default_rng(2)
    for _ in range(300):
        rows = _rows(pool.draw(ARMS, rng))
        left, right = (pool.joints[arm][rows[arm], 0] for arm in ARMS)
        assert abs(left - right) <= 0.2
        assert masks['left'][rows['left']] & masks['right'][rows['right']]


def test_pair_never_collides():
    """A colliding pair is drawn again, and without a clear pair there is no goal."""
    pool, rng = _pool(lambda torso, left, right: left[0] > right[0]), np.random.default_rng(3)
    for _ in range(200):
        rows = _rows(pool.draw(ARMS, rng))
        assert rows['left'] > rows['right']
    assert _pool(lambda *q: False).draw(ARMS, rng) is None


def test_grasp_pose_applies_the_hand_offset():
    """The wrist's pose carries the grasp frame's offset, turned with the wrist."""
    pool = _pool()
    pool.wrist_poses['left'][5] = [0.1, 0.2, 0.3, np.sqrt(0.5), 0, 0, np.sqrt(0.5)]  # yaw 90
    pool.wrist_to_grasp['left'] = np.eye(4)
    pool.wrist_to_grasp['left'][0, 3] = 0.232
    pose = pool.grasp_pose('left', 5)
    assert pose[:3, 3] == pytest.approx([0.1, 0.432, 0.3])
    assert pose[:3, 0] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)


@pytest.fixture(scope='module')
def h12_pool():
    """Return the H1-2 policy's own pool, skipping without the robot model or the LFS file."""
    pytest.importorskip('pinocchio')
    path = os.path.join(LMG_DEPLOY, 'policies', 'h12', 'arm_goal_pool.npz')
    if not os.path.isfile(path) or os.path.getsize(path) < 1000:
        pytest.skip('no arm_goal_pool.npz (git lfs pull)')
    return load_arm_goal_pool('h12', LMG_DEPLOY)


def test_shipped_pool_goals_fit_the_sliders(h12_pool):
    """Goals of the shipped pool fit the sliders unclipped and spread over the workspace."""
    rng = np.random.default_rng(4)
    for arm in ARMS:
        values = [matrix_to_values(h12_pool.draw((arm,), rng)[arm]) for _ in range(2000)]
        for axis, (lo, hi) in RANGES.items():
            drawn = np.array([v[axis] for v in values])
            assert lo <= drawn.min() and drawn.max() <= hi, (arm, axis)
        assert np.ptp([v['x'] for v in values]) > 0.5
        assert np.ptp([v['z'] for v in values]) > 1.2


def test_shipped_pool_matches_the_robot_model(h12_pool):
    """
    The pool's joints reach its poses on GOLEM's model, so the frames and joint order agree.

    A crouching goal's joints reach it with the pelvis lowered by its smallest drop, which
    puts the hand that much higher in the pelvis frame than the goal's standing pose.
    """
    from golem_upper_ik.core.robot_model import RobotModel
    from golem_upper_ik.profile import load_profile
    profile = load_profile('h12')
    model = RobotModel(profile)
    torso = model.model_body.joints[model.model_body.getJointId('torso_joint')].idx_q
    drops = np.load(os.path.join(LMG_DEPLOY, 'policies', 'h12', 'arm_goal_pool.npz'))['drops']
    for row in range(0, len(h12_pool), 5000):
        for arm, side, frame in zip(ARMS, (slice(0, 7), slice(7, 14)), profile.grasp_frames):
            body, q = model.zero_q_body, np.zeros(14)
            body[torso] = h12_pool.joints[arm][row, 0]
            q[side] = h12_pool.joints[arm][row, 1:]
            model.rebuild_reduced_model(body)
            reached = model.get_frame_transformation_reduced(frame.name, q)
            goal = h12_pool.grasp_pose(arm, row)
            mask = int(h12_pool.masks[arm][row])
            goal[2, 3] += next(d for i, d in enumerate(drops) if mask >> i & 1)
            # training accepts a goal reached within 1 cm and 5 deg at the wrist, 0.232 m back
            assert np.linalg.norm(reached[:3, 3] - goal[:3, 3]) < 0.031, (arm, row)


def test_robot_without_a_policy_has_no_pool():
    """The G1's empty policy folder raises an error the GUI turns into disabled buttons."""
    with pytest.raises((OSError, KeyError, ValueError)):
        load_arm_goal_pool('g1', LMG_DEPLOY)
