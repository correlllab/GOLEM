"""Check the hold the arm guard puts the arms in (golem_safety tests what the guard sees)."""

from golem_safety.arm_guard import ArmGuard, spheres_path
import numpy as np
from test_whole_body_node_safety import APPROACH_DQ, APPROACH_Q
from test_whole_body_protections import rest_goal
from whole_body_harness import make_controller, state_at, UPPER

from golem_control.controllers.arm_guard import CONFIRM_TICKS, GuardedArms
from golem_control.model.profile import load_profile


def guard():
    """Return the guard with the node's settings on the H1-2's joint order."""
    profile = load_profile('h12')
    return ArmGuard(profile.urdf_path, list(profile.body_joints), -0.005, 0.06, 5.0,
                    spheres_path('h12'))


def full(upper):
    """Return the 27 joints with the upper body's 15 at upper and the legs at 0."""
    q = np.zeros(27)
    q[UPPER] = upper
    return q


def test_a_breach_holds_the_joints_until_a_new_goal():
    """SAFETY: the hold keeps the first pose however the arms coast; a new goal ends it."""
    ctrl = make_controller()
    arms = GuardedArms(guard(), settle_s=0.5)
    q = full(APPROACH_Q)
    ctrl.reset(state_at(q))
    assert arms.settled(0.0)
    for tick in range(CONFIRM_TICKS - 1):
        assert arms.step(ctrl, q, full(APPROACH_DQ), 0.9 + 0.01 * tick) is None
    assert arms.step(ctrl, q, full(APPROACH_DQ), 1.0) is not None
    coasted = q.copy()
    coasted[UPPER] += 0.05
    for tick in range(200):
        assert arms.step(ctrl, coasted, full(APPROACH_DQ), 1.0 + 0.01 * tick) is None
        ctrl.step(state_at(coasted))
    np.testing.assert_allclose(ctrl.seed_q, q[UPPER])
    np.testing.assert_allclose(ctrl.arm_pipeline.residual, 0.0)
    np.testing.assert_allclose(ctrl.arm_pipeline.integral, 0.0)
    assert not arms.settled(1.2) and arms.settled(1.6)
    ctrl.request_grasp_goal(rest_goal(ctrl))
    ctrl.step(state_at(coasted))
    assert not ctrl.joint_hold


def test_a_short_breach_does_not_stop_the_arms():
    """Only a breach that lasts is a stop: the arms' swing in a walk breaches for a few ticks."""
    ctrl = make_controller()
    arms = GuardedArms(guard(), settle_s=0.5)
    q = full(APPROACH_Q)
    ctrl.reset(state_at(q))
    for tick in range(40):
        dq = full(APPROACH_DQ) if tick % CONFIRM_TICKS else np.zeros(27)
        assert arms.step(ctrl, q, dq, 0.01 * tick) is None
    assert not ctrl.joint_hold


def test_the_guard_watches_a_canceled_goals_hold():
    """SAFETY: arms held by a cancel are still checked, and stopped anew where they breach."""
    ctrl = make_controller()
    arms = GuardedArms(guard(), settle_s=0.5)
    q = full(APPROACH_Q)
    ctrl.reset(state_at(q))
    ctrl.hold_joints(q)
    breaches = [arms.step(ctrl, q, full(APPROACH_DQ), 0.01 * tick)
                for tick in range(CONFIRM_TICKS + 3)]
    stopped = [breach is not None for breach in breaches]
    assert stopped == [False] * (CONFIRM_TICKS - 1) + [True] + [False] * 3


def test_the_guard_watches_a_goal_canceled_at_once():
    """SAFETY: the hold of a goal canceled in the tick it started in is checked too."""
    ctrl = make_controller()
    arms = GuardedArms(guard(), settle_s=0.5)
    q, moving = full(APPROACH_Q), full(APPROACH_DQ)
    ctrl.reset(state_at(q))
    assert any(arms.step(ctrl, q, moving, 0.0) for _ in range(CONFIRM_TICKS))
    ctrl.request_grasp_goal(rest_goal(ctrl))
    ctrl.hold_joints(q)
    assert any(arms.step(ctrl, q, moving, 1.0) for _ in range(CONFIRM_TICKS))
