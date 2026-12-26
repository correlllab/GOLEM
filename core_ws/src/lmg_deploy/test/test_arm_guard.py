"""Test the hold the arm guard puts the arms in (golem_safety's test_arm_guard.py tests what the guard sees).

    python -m pytest test/test_arm_guard.py
"""

import numpy as np
import test_controller as shipped
from golem_safety.arm_guard import ArmGuard
from lmg_deploy.arm_guard import CONFIRM_TICKS, GuardedArms
from lmg_deploy.controller import UPPER_START, RobotState
from shipped_policy import SPHERES, URDF

# rad, policy order: the measured joints of the real H1-2 0.2 s before its right wrist met its head (bag
# 1221_paperv3_200hz_engage_2 at 93.30 s) and their velocities (rad/s), the upper body's
APPROACH_Q = [-0.761, -0.761, 0.039, 0.612, -0.428, 0.846, -0.014, 0.122, -0.189, -2.318, -0.626, -0.381, 2.022, -0.311, -0.174]
APPROACH_DQ = [-0.624, -0.909, 0.372, 0.614, -0.692, 0.876, -0.819, 0.164, -0.199, -2.145, -0.723, -0.591, 2.218, -0.178, -0.133]


def _guard():
    """Return the guard on the shipped policy's joint order."""
    return ArmGuard(URDF, shipped._cfg()["joint_names"], -0.005, 0.06, 5.0, SPHERES)


def _full(upper):
    """Return the 27 joints with the upper body's 15 at upper and the legs at 0."""
    q = np.zeros(27)
    q[UPPER_START:] = upper
    return q


def _state(q, dq=None):
    """Return a level RobotState at q."""
    return RobotState(q=q, dq=np.zeros(27) if dq is None else dq, quat=np.array([1.0, 0.0, 0.0, 0.0]), gyro=np.zeros(3))


def test_a_breach_holds_the_joints_until_a_new_goal():
    """The hold keeps the first pose whatever the policy asks and however the arms coast; a new goal ends it."""
    ctrl, _ = shipped._controller(arms=lambda obs: np.full(15, 10.0))
    arms = GuardedArms(_guard(), settle_s=0.5)
    q = _full(APPROACH_Q)
    ctrl.reset(_state(q))
    assert arms.settled(0.0)
    for tick in range(CONFIRM_TICKS - 1):
        assert arms.step(ctrl, _state(q, _full(APPROACH_DQ)), 0.9 + 0.01 * tick) is None
    assert arms.step(ctrl, _state(q, _full(APPROACH_DQ)), 1.0) is not None
    coasted = q.copy()
    coasted[UPPER_START:] += 0.05
    for tick in range(200):
        assert arms.step(ctrl, _state(coasted, _full(APPROACH_DQ)), 1.0 + 0.01 * tick) is None
        ctrl.step(_state(coasted))
    np.testing.assert_allclose(ctrl.seed_q, q[UPPER_START:])
    np.testing.assert_allclose(ctrl.residual, 0.0)
    np.testing.assert_allclose(ctrl.integral, 0.0)
    assert not arms.settled(1.2) and arms.settled(1.6)
    ctrl.request_arm_goal(ctrl.rest_pose)
    assert not ctrl.joint_hold


def test_a_short_breach_does_not_stop_the_arms():
    """The arms' swing in a walk breaches for a few ticks; only a breach that lasts is a stop."""
    ctrl, _ = shipped._controller()
    arms = GuardedArms(_guard(), settle_s=0.5)
    q = _full(APPROACH_Q)
    ctrl.reset(_state(q))
    for tick in range(40):
        dq = _full(APPROACH_DQ) if tick % CONFIRM_TICKS else np.zeros(27)
        assert arms.step(ctrl, _state(q, dq), 0.01 * tick) is None
    assert not ctrl.joint_hold


def test_the_guard_watches_a_canceled_goals_hold():
    """SAFETY: arms held by a cancel are still checked, and stopped anew where they breach."""
    ctrl, _ = shipped._controller()
    arms = GuardedArms(_guard(), settle_s=0.5)
    q = _full(APPROACH_Q)
    ctrl.reset(_state(q))
    ctrl.hold_joints(q)
    breaches = [arms.step(ctrl, _state(q, _full(APPROACH_DQ)), 0.01 * tick) for tick in range(CONFIRM_TICKS + 3)]
    assert [breach is not None for breach in breaches] == [False] * (CONFIRM_TICKS - 1) + [True] + [False] * 3


def test_the_guard_watches_a_goal_canceled_at_once():
    """SAFETY: a goal that starts and is canceled within one step after the guard's hold leaves a hold that is checked."""
    ctrl, _ = shipped._controller()
    arms = GuardedArms(_guard(), settle_s=0.5)
    q, moving = _full(APPROACH_Q), _full(APPROACH_DQ)
    ctrl.reset(_state(q))
    assert any(arms.step(ctrl, _state(q, moving), 0.0) for _ in range(CONFIRM_TICKS))
    ctrl.request_arm_goal(ctrl.rest_pose)
    ctrl.hold_joints(q)
    assert any(arms.step(ctrl, _state(q, moving), 1.0) for _ in range(CONFIRM_TICKS))
