"""
Find hand poses lmg_deploy's arm policy was trained to reach: its arm goal pool.

The policy reaches a pose only near the goals it trained on, which is less than the arm's
kinematics allow (golem_upper_ik's IK passes poses the policy stops short of). The pool,
shipped beside the policy (lmg_deploy's policies/<robot>/arm_goal_pool.npz, its README),
holds those goals: per arm, wrist poses in the stance frame, each with the pelvis drops it
was reached at. GoalPool restates them for the skills' pinch frames and answers which
orientations the policy trained on at a point.

This module imports no ROS package.
"""

import os

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .robots import ARMS


def _load_yaml(path):
    """Return the YAML file at `path` as a dict."""
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_pool_files(share_dir, robot):
    """
    Read lmg_deploy's pool for `robot` from its share directory.

    Returns (wrist frames, wrist poses, standing): arm -> the URDF frame the pool's poses
    are of; arm -> (N, 7) x y z qw qx qy qz in the stance frame; arm -> (N,) bool, the
    rows reached with the pelvis at its standing height (drop 0). Raises OSError,
    KeyError or ValueError when the policy folder lacks a file or a key.
    """
    folder = os.path.join(share_dir, 'policies', robot)
    frames = _load_yaml(os.path.join(folder, f'{robot}.yaml'))['arms']['ee_frames']
    pool_name = _load_yaml(os.path.join(folder, 'export.yaml'))['arm_goal_sampler']['pool']
    data = np.load(os.path.join(folder, pool_name))
    drops = np.asarray(data['drops'], dtype=float)
    if abs(drops[0]) > 1e-9:
        raise ValueError(f'the pool\'s first drop is {drops[0]} m, not 0 (standing)')
    poses = {arm: np.asarray(data[f'poses_{i}'], dtype=float) for i, arm in enumerate(ARMS)}
    standing = {arm: (np.asarray(data[f'masks_{i}']).astype(np.int64) & 1) > 0
                for i, arm in enumerate(ARMS)}
    return dict(zip(ARMS, frames)), poses, standing


class GoalPool:
    """Hold the pinch-frame poses of the policy's standing training goals, per arm."""

    def __init__(self, wrist_poses, standing, wrist_to_pinch):
        """
        Restate the pool's wrist poses as pinch-frame poses.

        `wrist_poses`, `standing`: as load_pool_files returns them; `wrist_to_pinch`:
        arm -> the 4x4 pose of its pinch frame in its wrist frame (rigid on the hand).
        """
        self.positions = {}     # arm -> (M, 3) m, stance frame: the standing rows' pinch points
        self.rotations = {}     # arm -> their pinch-frame orientations (scipy Rotation)
        for arm in ARMS:
            rows = wrist_poses[arm][standing[arm]]
            offset = np.asarray(wrist_to_pinch[arm], dtype=float)
            # the pool's quaternions are w x y z; scipy's are x y z w
            wrist = Rotation.from_quat(rows[:, [4, 5, 6, 3]])
            self.positions[arm] = rows[:, :3] + wrist.apply(offset[:3, 3])
            self.rotations[arm] = wrist * Rotation.from_matrix(offset[:3, :3])

    def orientations_near(self, arm, point, prefer, radius, count):
        """
        Return the trained pinch-frame orientations of `arm` near `point`, best first.

        `point`: (x, y, z) m in the stance frame; rows whose pinch point is within
        `radius` (m) of it count. `prefer`: an orientation (x, y, z, w) in the stance
        frame; the rows turned least from it come first. Returns at most `count`
        quaternions (x, y, z, w), none when no row is that near.
        """
        offsets = self.positions[arm] - np.asarray(point, dtype=float)
        near = np.linalg.norm(offsets, axis=1) < radius
        if not near.any():
            return []
        rows = self.rotations[arm][np.flatnonzero(near)]
        turned = (Rotation.from_quat(np.asarray(prefer, dtype=float)).inv() * rows).magnitude()
        order = np.argsort(np.atleast_1d(turned))[:count]
        return [tuple(float(v) for v in np.atleast_2d(rows.as_quat())[i]) for i in order]
