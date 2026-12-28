"""Refuse a whole-body policy export that the controller would misread."""

import numpy as np

__all__ = ['check_export', 'term_sizes']

# Values set by hand for a robot, or that a fresh export may lack
SET_BY_HAND = ('arm_residual_scales', 'prepose_ranges', 'arm_range')


def term_sizes(num_joints: int, num_arms: int, num_actions: int) -> dict[str, int]:
    """Return the length of every observation term the controller builds for an actor."""
    return {
        'base_ang_vel': 3,
        'projected_gravity': 3,
        'velocity_commands': 3,
        'ee_targets': 7 * num_arms,
        'joint_pos': num_joints,
        'joint_vel': num_joints,
        'gait_phase': 2,
        'gait_phase_cos': 2,
        'actions': num_actions,
        'wrist_poses': 7 * num_arms,
        'wrist_errors': 6 * num_arms,
        'reward_share': 1,
    }


def check_export(cfg: dict, num_joints: int, num_legs: int, num_upper: int) -> None:
    """
    Raise ValueError if cfg does not say what its networks observe and command, or lacks a value.

    SAFETY: refused before the node starts. The first policy step would otherwise fail with the
    robot on its legs, or a joint would silently get another range than the one set for it.
    """
    missing = [key for key in SET_BY_HAND if cfg.get(key) is None]
    if missing:
        raise ValueError(
            f"the policy's config has no {', '.join(missing)}: a fresh export was copied in "
            'without the values set by hand; take them over from the last one'
        )
    num_arms = len(cfg['arms']['ee_frames'])
    for actor, joints, scales in (
        ('legs', num_legs, 'leg_action_scales'),
        ('arms', num_upper, 'arm_residual_scales'),
    ):
        num_actions = int(cfg[actor]['num_actions'])
        if num_actions != joints or np.shape(cfg[scales]) != (joints,):
            raise ValueError(
                f'{actor}: num_actions {num_actions} and {len(cfg[scales])} {scales} for '
                f'{joints} joints'
            )
        sizes = term_sizes(num_joints, num_arms, num_actions)
        terms = cfg.get(f'{actor}_obs_terms') or []
        unknown = [term for term in terms if term not in sizes]
        if unknown:
            raise ValueError(f'{actor}_obs_terms: this controller has no {unknown}')
        total, expected = sum(sizes[term] for term in terms), int(cfg[actor]['num_obs'])
        if total != expected:
            raise ValueError(
                f'{actor}_obs_terms add up to {total} values, the network takes {expected}'
            )
