"""Test that a long unplanned arm goal is cut into short goals."""

import math
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

from golem_skills.arm_planner import PlanOutcome
from golem_skills.base import (DIRECT_GOAL_MAX_M, DIRECT_GOAL_MAX_RAD, SkillsBase,
                               split_direct_goal)
from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.perception_utils import pose_quat, pose_xyz, quat_geodesic
import numpy as np
import pytest


def _turned(point, q):
    """Return a Pose at `point` with quaternion `q` (x, y, z, w)."""
    pose = pose_at(point)
    o = pose.orientation
    o.x, o.y, o.z, o.w = q
    return pose


def _steps(starts, goals, arm):
    """Return the position and rotation steps of `arm` along `goals` from its start."""
    prev = starts[arm]
    out = []
    for g in goals:
        out.append((float(np.linalg.norm(pose_xyz(g[arm]) - pose_xyz(prev))),
                    quat_geodesic(pose_quat(prev), pose_quat(g[arm]))))
        prev = g[arm]
    return out


def test_short_goal_is_one():
    """A goal within one step goes as itself."""
    starts = {'right': pose_at((0.25, -0.28, 0.18))}
    targets = {'right': pose_at((0.30, -0.28, 0.18))}
    goals = split_direct_goal(starts, targets)
    assert goals == [targets]


def test_long_goal_is_split_into_short_steps():
    """A 0.35 m goal becomes four goals of at most DIRECT_GOAL_MAX_M, ending on the target."""
    starts = {'right': pose_at((0.42, -0.30, -0.15))}
    targets = {'right': pose_at((0.25, -0.28, 0.18))}
    goals = split_direct_goal(starts, targets)
    assert len(goals) == 4
    assert goals[-1]['right'] is targets['right']
    assert all(d <= DIRECT_GOAL_MAX_M + 1e-9 for d, _ in _steps(starts, goals, 'right'))


def test_rotation_alone_splits():
    """A goal that only turns the hand 1 rad is split by DIRECT_GOAL_MAX_RAD."""
    q = (0.0, math.sin(0.5), 0.0, math.cos(0.5))
    starts = {'left': pose_at((0.25, 0.28, 0.18))}
    targets = {'left': _turned((0.25, 0.28, 0.18), q)}
    goals = split_direct_goal(starts, targets)
    assert len(goals) == 3
    assert all(a <= DIRECT_GOAL_MAX_RAD + 1e-6 for _, a in _steps(starts, goals, 'left'))


def test_two_arms_advance_together():
    """With both arms, the shorter move holds its target while the longer one finishes."""
    starts = {'left': pose_at((0.25, 0.28, 0.18)), 'right': pose_at((0.25, -0.28, 0.18))}
    targets = {'left': pose_at((0.30, 0.28, 0.18)), 'right': pose_at((0.25, -0.28, -0.12))}
    goals = split_direct_goal(starts, targets)
    assert len(goals) == 3
    assert all(np.allclose(pose_xyz(g['left']), pose_xyz(targets['left'])) for g in goals)


@pytest.mark.parametrize('plan, starts, sent', [
    (False, {'left': None, 'right': None}, 0),
    # one hand measured: the other's move is as unknown
    (False, {'left': pose_at((0.25, 0.28, 0.18)), 'right': None}, 0),
    (False, {'left': pose_at((0.25, 0.28, 0.18)), 'right': pose_at((0.25, -0.28, 0.18))}, 1),
    # a planned move is no direct one: the planner starts from the measured joints
    (True, {'left': None, 'right': None}, 1)])
def test_a_direct_move_of_an_unmeasured_hand_is_not_sent(plan, starts, sent):
    """SAFETY: a direct move of unknown length could be one long goal, so nothing goes out."""
    targets = {'left': pose_at((0.25, 0.28, 0.17)), 'right': pose_at((0.25, -0.28, 0.17))}
    goals, log = [], Mock()
    node = SimpleNamespace(
        _send_one_grasp_goal=lambda goal, *_a: goals.append(goal) or True,
        arm_halt_reason=lambda: None, latest_joint_state=lambda: None,
        arm_planner=SimpleNamespace(
            plan=lambda goal, *_a, **_k: PlanOutcome(ok=True, poses=[goal])),
        get_logger=lambda: log, robot_now=lambda: 0.0)
    node._send_blended = MethodType(SkillsBase._send_blended, node)
    ok = SkillsBase._send_split_or_planned(node, targets, starts, 5.0, None, plan, 'move',
                                           None, 0.01, 0.05)
    assert len(goals) == sent and ok == bool(sent)
    assert log.error.called != bool(sent)
    assert sent or 'right hand is not measured' in log.error.call_args[0][0]
