"""
Draw arm goals as lmg_deploy's policy drew them in training: ArmGoalPool.

The pool beside the policy (lmg_deploy's policies/<robot>/arm_goal_pool.npz, its README)
holds training's arm goals: per arm, wrist poses drawn uniformly over the goal box and
orientation ranges and kept where the arm reaches them, each with the joints that reach it
and the pelvis drops it was reached at. A drop above 0 is a goal the robot crouches for.
"""
import os

import numpy as np
import yaml

ARMS = ('left', 'right')
PAIR_TRIES = 200    # pairs tried before a draw for both arms gives up


def _load_yaml(path):
    """Return the YAML file at path as a dict."""
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def _wrist_matrices(poses):
    """Return the (N, 4, 4) matrices of poses (N, 7): x, y, z in m, then qw, qx, qy, qz."""
    w, x, y, z = (poses[:, 3:] / np.linalg.norm(poses[:, 3:], axis=1, keepdims=True)).T
    m = np.zeros((len(poses), 4, 4))
    m[:, 0, :3] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1)
    m[:, 1, :3] = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1)
    m[:, 2, :3] = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)
    m[:, :3, 3] = poses[:, :3]
    m[:, 3, 3] = 1.0
    return m


class ArmGoalPool:
    """Draw grasp-frame goals, uniform over the pool's rows, for one arm or a matching pair."""

    def __init__(self, wrist_poses, joints, masks, wrist_to_grasp, torso_tol, collision_free):
        """
        Hold the pool's rows, each argument but the last two a dict per arm.

        wrist_poses: (N, 7) x y z qw qx qy qz, pelvis frame of the level standing robot;
        joints: (N, 8) rad, the torso then the arm's 7; masks: (N,) bit i set where the
        row is reached at the pool's i-th pelvis drop; wrist_to_grasp: the 4x4 pose of the
        grasp frame in the wrist frame. torso_tol: rad, how far apart a pair's torso angles
        may be. collision_free(torso, left 7, right 7) says whether those joints are free
        of self-collision.
        """
        self.wrist_poses, self.joints, self.masks = wrist_poses, joints, masks
        self.wrist_to_grasp = wrist_to_grasp
        self.torso_tol = torso_tol
        self.collision_free = collision_free
        self._order = {arm: np.argsort(joints[arm][:, 0]) for arm in ARMS}
        self._torso = {arm: joints[arm][self._order[arm], 0] for arm in ARMS}

    def __len__(self):
        """Return the number of goals per arm."""
        return len(self.wrist_poses['left'])

    def grasp_pose(self, arm, row):
        """Return the 4x4 grasp-frame pose of an arm's row."""
        wrist = _wrist_matrices(np.asarray(self.wrist_poses[arm][row:row + 1], dtype=float))[0]
        return wrist @ self.wrist_to_grasp[arm]

    def _draw_pair(self, rng):
        """
        Return {arm: row}, one draw of training's draw_torso_pairs, or None without a match.

        A random arm leads with a uniform row; the other arm's row is uniform among those
        whose torso angle is within torso_tol of the lead's, as both arms share the torso.
        """
        lead, other = ARMS if rng.random() < 0.5 else ARMS[::-1]
        row = int(rng.integers(len(self.joints[lead])))
        torso = self.joints[lead][row, 0]
        lo = np.searchsorted(self._torso[other], torso - self.torso_tol)
        hi = np.searchsorted(self._torso[other], torso + self.torso_tol, side='right')
        if hi <= lo:
            return None
        return {lead: row, other: int(self._order[other][rng.integers(lo, hi)])}

    def draw(self, arms, rng):
        """
        Return {arm: 4x4 grasp-frame goal pose, pelvis frame} for arms, or None.

        One arm: a uniform row. Both: a pair that shares a torso angle and a pelvis drop
        and whose joints are free of self-collision; None when PAIR_TRIES draws give none.
        rng: a numpy Generator.
        """
        if len(arms) == 1:
            return {arms[0]: self.grasp_pose(arms[0], int(rng.integers(len(self))))}
        for _ in range(PAIR_TRIES):
            rows = self._draw_pair(rng)
            if rows is None or not (self.masks['left'][rows['left']]
                                    & self.masks['right'][rows['right']]):
                continue
            left, right = (self.joints[arm][rows[arm]] for arm in ARMS)
            if self.collision_free((left[0] + right[0]) / 2, left[1:], right[1:]):
                return {arm: self.grasp_pose(arm, rows[arm]) for arm in ARMS}
        return None


def load_arm_goal_pool(robot, share_dir):
    """
    Return the ArmGoalPool of robot's policy in lmg_deploy's share_dir.

    Raises OSError, KeyError or ValueError when the policy folder lacks a file or a key.
    """
    folder = os.path.join(share_dir, 'policies', robot)
    frames = _load_yaml(os.path.join(folder, f'{robot}.yaml'))['arms']['ee_frames']
    sampler = _load_yaml(os.path.join(folder, 'export.yaml'))['arm_goal_sampler']
    with np.load(os.path.join(folder, sampler['pool'])) as data:
        poses, joints, masks = ({arm: data[f'{key}_{i}'] for i, arm in enumerate(ARMS)}
                                for key in ('poses', 'joints', 'masks'))

    from golem_upper_ik.core.robot_model import RobotModel
    from golem_upper_ik.profile import load_profile
    profile = load_profile(robot)
    model = RobotModel(profile)
    if not model.has_collision:
        raise ValueError(f'{robot} has no self-collision model to check a pair of goals with')
    home = profile.named_configs['home']
    offsets = {arm: np.linalg.inv(model.get_frame_transformation_reduced(wrist, home))
               @ model.get_frame_transformation_reduced(grasp.name, home)
               for arm, wrist, grasp in zip(ARMS, frames, profile.grasp_frames)}
    torso = model.model_body.joints[model.model_body.getJointId('torso_joint')].idx_q

    def collision_free(torso_q, left_q, right_q):
        """Return whether the arms at left_q, right_q clear each other and the body."""
        reference = model.zero_q_body
        reference[torso] = torso_q
        model.rebuild_reduced_model(reference)
        return model.check_collision_free_reduced(np.concatenate([left_q, right_q]).astype(float))

    return ArmGoalPool(poses, joints, masks, offsets, float(sampler['pair_torso_tol']),
                       collision_free)
