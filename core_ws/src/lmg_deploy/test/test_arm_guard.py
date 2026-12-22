"""Test the arm guard: what it sees on the H1-2's sphere model, and the hold it puts the arms in.

    python -m pytest test/test_arm_guard.py
"""

import os
import time

import numpy as np
import pytest
import test_controller as shipped
from lmg_deploy.arm_guard import ArmGuard, GuardedArms
from lmg_deploy.controller import UPPER_START, RobotState

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "..", "..", "..", "CL_Assets", "ros_assets")
MARGIN_M, LOOKAHEAD_S = 0.02, 0.20
# rad, policy order: the measured joints of the real H1-2 0.2 s before its right wrist met its head (bag
# 1221_paperv3_200hz_engage_2 at 93.30 s) and their velocities (rad/s), the upper body's
APPROACH_Q = [-0.761, -0.761, 0.039, 0.612, -0.428, 0.846, -0.014, 0.122, -0.189, -2.318, -0.626, -0.381, 2.022, -0.311, -0.174]
APPROACH_DQ = [-0.624, -0.909, 0.372, 0.614, -0.692, 0.876, -0.819, 0.164, -0.199, -2.145, -0.723, -0.591, 2.218, -0.178, -0.133]


def _guard(margin=MARGIN_M, lookahead=LOOKAHEAD_S):
    """Return the guard on the shipped policy's joint order."""
    return ArmGuard(os.path.join(ASSETS, "h1_2_magpie_sphere.urdf"),
                    os.path.join(ASSETS, "h1_2_magpie_sphere_collision.srdf"),
                    shipped._cfg()["joint_names"], margin, lookahead)


def _full(upper):
    """Return the 27 joints with the upper body's 15 at upper and the legs at 0."""
    q = np.zeros(27)
    q[UPPER_START:] = upper
    return q


def _state(q, dq=None):
    """Return a level RobotState at q."""
    return RobotState(q=q, dq=np.zeros(27) if dq is None else dq, quat=np.array([1.0, 0.0, 0.0, 0.0]), gyro=np.zeros(3))


def test_the_recorded_approach_to_the_head_is_stopped_in_time():
    """The real collision is a breach of the right wrist on the torso link, which carries the head, before contact."""
    breach = _guard().check(_full(APPROACH_Q), _full(APPROACH_DQ))
    assert breach is not None
    assert breach.links[0].startswith("right_wrist") or breach.links[1].startswith("right_wrist")
    assert "torso_link" in breach.links
    assert breach.distance > 0.08 and breach.ahead < MARGIN_M


def test_a_still_or_opening_arm_is_no_breach():
    """The same pose at rest, or moving away, is let through, so a stopped arm can be moved off again."""
    guard = _guard()
    assert guard.check(_full(APPROACH_Q), np.zeros(27)) is None
    assert guard.check(_full(APPROACH_Q), -_full(APPROACH_DQ)) is None


def test_the_default_pose_is_clear():
    """The arms' rest pose is outside the margin."""
    q = np.array(shipped._cfg()["default_joint_pos"], dtype=float)
    assert _guard().distances(q).min() > MARGIN_M


def test_only_pairs_with_a_forearm_are_watched():
    """Every watched pair has an elbow or a wrist link."""
    guard = _guard()
    for pair in range(len(guard.distances(np.zeros(27)))):
        assert any("elbow" in link or "wrist" in link for link in guard.links(pair))


@pytest.mark.parametrize("margin, lookahead", [(-0.01, 0.2), (0.02, 0.0), (float("nan"), 0.2)])
def test_bad_settings_are_refused(margin, lookahead):
    """A guard that could never act does not start."""
    with pytest.raises(ValueError):
        _guard(margin, lookahead)


def test_a_check_fits_the_control_tick():
    """A check takes a small part of the 10 ms tick."""
    guard, q, dq = _guard(), _full(APPROACH_Q), _full(APPROACH_DQ)
    times = []
    for _ in range(200):
        start = time.perf_counter()
        guard.check(q, dq)
        times.append(time.perf_counter() - start)
    assert np.median(times) < 1.5e-3


def test_a_breach_holds_the_joints_until_a_new_goal():
    """The hold keeps the first pose whatever the policy asks and however the arms coast; a new goal ends it."""
    ctrl, _ = shipped._controller(arms=lambda obs: np.full(15, 10.0))
    arms = GuardedArms(_guard(), settle_s=0.5)
    q = _full(APPROACH_Q)
    ctrl.reset(_state(q))
    assert arms.settled(0.0)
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
    assert arms.step(ctrl, _state(q, _full(APPROACH_DQ)), 4.0) is not None
