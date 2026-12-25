"""Test the arm guard's model: what it sees on the H1-2, that its shortcuts change no answer, and its time.

    python -m pytest test/test_arm_guard.py
"""

import os
import time

import numpy as np
import pytest
import yaml
from golem_safety.arm_guard import CLOSING_MPS, HEAD, HEAD_EXTRA_M, PROBE_S, ArmGuard

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "..", "..", "..", "CL_Assets", "ros_assets")
MARGIN_M, REACT_S, BRAKE_MPS2 = -0.005, 0.06, 5.0   # lmg_deploy's marl_deploy_node.ARM_GUARD_DEFAULTS
with open(os.path.join(HERE, "..", "robots", "h12.yaml")) as profile:
    JOINTS = [joint["name"] for joint in yaml.safe_load(profile)["joints"]]
UPPER_START = 12   # the first upper slot, the torso
# rad, slot order: the default pose of the policy lmg_deploy ships
DEFAULT_Q = [0.0, -0.375, 0.0, 0.697, -0.322, 0.0, 0.0, -0.375, 0.0,
             0.697, -0.322, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
# rad, slot order: the measured joints of the real H1-2 0.2 s before its right wrist met its head (bag
# 1221_paperv3_200hz_engage_2 at 93.30 s) and their velocities (rad/s), the upper body's
APPROACH_Q = [-0.761, -0.761, 0.039, 0.612, -0.428, 0.846, -0.014, 0.122, -0.189, -2.318, -0.626, -0.381, 2.022, -0.311, -0.174]
APPROACH_DQ = [-0.624, -0.909, 0.372, 0.614, -0.692, 0.876, -0.819, 0.164, -0.199, -2.145, -0.723, -0.591, 2.218, -0.178, -0.133]

# rad, slot order: the full-stack sim's H1-2 with a gripper against its pelvis (a planned skill goal; the meshes 1 mm
# apart)
AT_THE_PELVIS = [-0.093, -0.234, 0.017, 0.657, -0.414, -0.017, 0.007, -0.303, 0.028, 0.671, -0.360, -0.022, -0.062,
                 1.022, -0.044, -0.064, -0.205, 0.065, -0.298, -0.160, 0.956, -0.004, 0.061, -0.230, -0.139, -0.163,
                 0.189]

# rad, slot order: the full-stack sim's H1-2 where the guard stopped its left hand on the way to a camera look
BESIDE_THE_TORSO = [0.029, -0.297, -0.011, 0.670, -0.362, 0.019, -0.025, -0.297, 0.022,
                    0.682, -0.372, -0.033, -0.015, 0.290, 0.847, -1.194, -0.560, -0.567,
                    0.165, 0.898, 0.684, -0.412, 0.070, -0.693, 0.009, 0.010, -0.082]


def _guard(margin=MARGIN_M, react=REACT_S, brake=BRAKE_MPS2):
    """Return the guard on the robot profile's joint order."""
    return ArmGuard(os.path.join(ASSETS, "h1_2_magpie.urdf"), JOINTS, margin, react, brake,
                    os.path.join(HERE, "..", "arm_guard", "h12_spheres.yaml"))


def _full(upper):
    """Return the 27 joints with the upper body's 15 at upper and the legs at 0."""
    q = np.zeros(27)
    q[UPPER_START:] = upper
    return q


def test_the_recorded_approach_to_the_head_is_stopped_in_time():
    """The real collision is a breach of the right wrist on the head before contact."""
    breach = _guard().check(_full(APPROACH_Q), _full(APPROACH_DQ))
    assert breach is not None
    assert breach.links[0].startswith("right_wrist") or breach.links[1].startswith("right_wrist")
    assert HEAD in breach.links
    assert breach.distance > 0.05 and breach.speed > 0.5


def test_a_still_or_opening_arm_is_no_breach():
    """The same pose at rest, or moving away, is let through, so a stopped arm can be moved off again."""
    guard = _guard()
    assert guard.check(_full(APPROACH_Q), np.zeros(27)) is None
    assert guard.check(_full(APPROACH_Q), -_full(APPROACH_DQ)) is None


def test_a_slow_approach_may_come_closer_than_a_fast_one():
    """At a tenth of the recorded speed the same pose has room to stop, so an arm may settle near the body."""
    assert _guard().check(_full(APPROACH_Q), 0.1 * _full(APPROACH_DQ)) is None


def test_the_default_pose_is_clear():
    """The arms' rest pose is outside the margin."""
    q = np.array(DEFAULT_Q)
    assert _guard().distances(q).min() > MARGIN_M


def test_a_hand_at_the_pelvis_is_seen():
    """The pose with a gripper on the pelvis is nearer than the guard lets a hand rest, and names both links."""
    guard, q = _guard(), np.array(AT_THE_PELVIS)
    distances = guard.distances(q)
    pair = int(np.argmin(distances))
    assert "wrist_yaw" in guard.links(pair)[0] and guard.links(pair)[1] == "pelvis"
    assert distances[pair] < MARGIN_M


def test_a_hand_moving_onto_the_hips_is_stopped():
    """From the default pose the arm closing on that place is a breach before it gets there."""
    guard, end = _guard(), np.array(AT_THE_PELVIS)
    start = np.array(DEFAULT_Q)
    start[:UPPER_START] = end[:UPPER_START]
    velocity = (end - start) / 1.0
    shares = np.linspace(0.0, 1.0, 101)
    first = next(s for s in shares if guard.check(start + s * (end - start), velocity) is not None)
    stopped = guard.distances(start + first * (end - start))
    assert first < 1.0 and stopped.min() > MARGIN_M


def test_the_hips_move_with_the_legs():
    """Lifting a thigh changes the hands' distance to it: the legs are the measured ones."""
    guard, q = _guard(), np.array(DEFAULT_Q)
    thigh = [guard.links(pair)[1] == "left_hip_roll_link" for pair in range(len(guard.distances(q)))]
    lifted = q.copy()
    lifted[1] -= 0.8
    assert np.abs(guard.distances(lifted)[thigh] - guard.distances(q)[thigh]).max() > 0.02


def test_only_pairs_with_a_forearm_are_watched():
    """Every watched pair has an elbow or a wrist link."""
    guard = _guard()
    for pair in range(len(guard.distances(np.zeros(27)))):
        assert any("elbow" in link or "wrist" in link for link in guard.links(pair))


@pytest.mark.parametrize("settings", [(-0.006, 0.06, 5.0), (0.0, -0.1, 5.0), (0.0, 0.06, 0.0),
                                      (float("nan"), 0.06, 5.0)])
def test_bad_settings_are_refused(settings):
    """A guard that could never act does not start."""
    with pytest.raises(ValueError):
        _guard(*settings)


def test_a_check_fits_the_control_tick():
    """A check takes a small part of the 10 ms tick."""
    guard, q, dq = _guard(), _full(APPROACH_Q), _full(APPROACH_DQ)
    times = []
    for _ in range(200):
        start = time.perf_counter()
        guard.check(q, dq)
        times.append(time.perf_counter() - start)
    assert np.median(times) < 1.5e-3


def test_leaving_out_the_far_pairs_changes_no_answer(monkeypatch):
    """check() passes over what cannot get near in time; its answer is the one from looking at every pair twice."""
    guard, rng = _guard(), np.random.default_rng(0)
    monkeypatch.setattr("golem_safety.arm_guard.FAR_M", np.inf)   # distances() exact for every pair
    low, high = (limit[guard._q_idx] for limit in (guard._model.lowerPositionLimit, guard._model.upperPositionLimit))
    breaches = 0
    for trial in range(1500):
        q, dq = rng.uniform(low, high), rng.normal(0.0, (0.1, 0.5, 2.0)[trial % 3], 27)
        now = guard.distances(q)
        speed = (now - guard.distances(q + PROBE_S * dq)) / PROBE_S
        room = now - guard._margins - speed * REACT_S - speed ** 2 / (2.0 * BRAKE_MPS2)
        breached = (speed > CLOSING_MPS) & (room < 0.0)
        found = guard.check(q, dq)
        assert (found is not None) == breached.any()
        if found is not None:
            pair = int(np.argmin(np.where(breached, room, np.inf)))
            assert found.links == guard.links(pair) and found.distance == pytest.approx(now[pair])
            breaches += 1
    assert 100 < breaches < 1400


def test_a_far_pairs_distance_is_a_lower_bound_over_far():
    """distances() is exact for what is near, and for the rest under the true distance but over FAR_M."""
    guard, rng = _guard(), np.random.default_rng(2)
    low, high = (limit[guard._q_idx] for limit in (guard._model.lowerPositionLimit, guard._model.upperPositionLimit))
    for _ in range(100):
        q = rng.uniform(low, high)
        exact, quick = guard._distances(q, np.inf), guard.distances(q)
        near = quick <= 0.10
        np.testing.assert_allclose(quick[near], exact[near])
        assert (quick <= exact + 1e-9).all() and (exact[~near] > 0.10).all()


def test_the_spheres_hold_a_hand_that_came_to_rest_beside_the_torso():
    """The gripper that a full-stack sim's guard stopped for the pelvis, 11 mm from the torso on the meshes: the guard
    names the torso, with no more room than that."""
    guard = _guard()
    distances = guard.distances(np.array(BESIDE_THE_TORSO))
    pair = int(np.argmin(distances))
    assert set(guard.links(pair)) == {"left_wrist_yaw_link", "torso_link"} and -0.01 < distances[pair] < 0.011


def test_the_head_gets_more_room_and_the_hands_every_body_they_can_reach():
    """Each forearm link is watched against the torso, the head, the pelvis, the hips, the other arm and what it folds
    back onto."""
    guard = _guard()
    pairs = {tuple(sorted(guard.links(i))) for i in range(len(guard._margins))}
    for to in ("torso_link", HEAD, "pelvis", "left_hip_roll_link", "right_shoulder_yaw_link", "right_wrist_yaw_link",
               "left_shoulder_yaw_link"):
        assert tuple(sorted(("left_wrist_yaw_link", to))) in pairs
    for i, margin in enumerate(guard._margins):
        assert margin == pytest.approx(MARGIN_M + (HEAD_EXTRA_M if HEAD in guard.links(i) else 0.0))
