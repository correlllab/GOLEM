"""Check the search for an arm goal's joints in its own process, without ROS."""

import time

import numpy as np
import pytest
from whole_body_harness import make_controller, state_at

from golem_control.controllers.arm_guard import ABORT_PREFIX
from golem_control.controllers.whole_body import NEAR_M, NEAR_RAD
from golem_control.ik import goal_search
from golem_control.ik.goal_search import (
    GoalSearchProcess,
    NEAR_ITERS,
    REACHED_M,
    search_goal,
    SearchResult,
)
from golem_control.model.robot_model import FixedState
from golem_control.sensors.rotations import quat_from_rotvec, quat_mul

ARMS = slice(13, 27)   # the arms' body joints


def answer(search, timeout=20.0):
    """Return the search's next result, asked for every 5 ms for up to timeout s."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = search.poll()
        if result is not None:
            return result
        time.sleep(0.005)
    pytest.fail('no result')


@pytest.fixture(scope='module')
def searched():
    """Yield (controller, its search process, the wrists' poses at the default joints)."""
    specs = []

    def make(spec):
        """Start the process from the controller's own spec."""
        specs.append(GoalSearchProcess(spec))
        return specs[-1]

    ctrl = make_controller(make_search=make)
    specs[0].wait_ready(60.0)
    poses = np.stack([
        np.concatenate(ctrl.poses.get_frame_pose_body(frame, ctrl.default))
        for frame in ctrl.ee_frames
    ])
    yield ctrl, specs[0], poses
    specs[0].close()


def test_the_process_finds_what_the_solver_finds(searched):
    """The process gives the solution of the same solver in this one."""
    ctrl, search, poses = searched
    poses = poses.copy()
    poses[0, :3] += [0.05, 0.02, 0.05]
    search.start(poses, ctrl.default, False)
    here = search_goal(make_controller().search.solver, poses, ctrl.default, False)
    np.testing.assert_allclose(answer(search).q, here.q, atol=1e-6)
    assert search.poll() is None


def test_a_new_goal_gives_the_last_one_up(searched):
    """SAFETY: the solution of a goal that was replaced or canceled is never handed out."""
    ctrl, search, poses = searched
    far, near = poses.copy(), poses.copy()
    far[0, :3] += [1.5, 0.0, 0.0]
    near[0, :3] += [0.0, 0.0, 0.03]
    search.start(near, ctrl.default, False)
    want = answer(search).q
    search.start(far, ctrl.default, False)
    time.sleep(0.05)
    search.start(near, ctrl.default, False)
    np.testing.assert_allclose(answer(search).q, want, atol=1e-9)
    search.start(near, ctrl.default, False)
    search.cancel()
    time.sleep(0.5)
    assert search.poll() is None


def test_asking_for_the_result_never_waits(searched):
    """SAFETY: a tick that asks while a goal out of reach is searched goes on at once."""
    ctrl, search, poses = searched
    far = poses.copy()
    far[:, :3] += [1.5, 0.0, 0.0]
    search.start(far, ctrl.default, False)
    asked = time.thread_time()
    for _ in range(100):
        search.poll()
    assert time.thread_time() - asked < 0.05
    assert answer(search).failure.startswith('out of reach')


def test_a_process_that_ended_fails_the_goal(searched):
    """SAFETY: when the process dies each goal gets a failure instead of no answer."""
    ctrl, search, poses = searched
    search._process.kill()
    search._process.join(5.0)
    for _ in range(2):
        search.start(poses, ctrl.default, False)
        result = answer(search, 2.0)
        assert result.q is None and 'ended' in result.failure


class Starts:
    """Count the start postures a solver is asked for, on the real solver."""

    def __init__(self, solver, monkeypatch):
        """Watch solver's first iteration from each start."""
        self.used, solve, known = [], solver.solve_steps, [q for _, q in solver.seeds()]

        def watch(q, iters, alpha):
            """Note q when it is a start posture, and solve."""
            self.used += [n for n, start in enumerate(known) if np.array_equal(q, start)]
            self.steps += 1
            return solve(q, iters=iters, alpha=alpha)

        self.steps = 0
        monkeypatch.setattr(solver, 'solve_steps', watch)


@pytest.fixture
def solver_and_starts(monkeypatch):
    """Return (measured joints, a solver, the starts it uses); no two starts are equal."""
    ctrl = make_controller()
    solver, q = ctrl.search.solver, ctrl.default.copy()
    q[ARMS] += 0.05
    solver.robot_model.state_subscriber = FixedState(q)
    return q, solver, Starts(solver, monkeypatch)


@pytest.mark.parametrize('shift, near', [
    (NEAR_M - 0.001, True), (NEAR_M + 0.001, False),
])
def test_the_distance_decides_whether_a_goal_is_near(shift, near):
    """A hand's goal up to NEAR_M from its commanded place is near, one beyond it far."""
    ctrl = make_controller()
    state = state_at(ctrl.default)
    ctrl.reset(state)
    asked = []
    ctrl.search.start = lambda targets, q, is_near: asked.append(is_near)
    pos, quat = ctrl.grasp_poses(state.q)[0]
    ctrl.request_grasp_goal({0: (pos + [shift, 0.0, 0.0], quat)})
    assert asked == [near]


@pytest.mark.parametrize('turn, near', [
    (NEAR_RAD - 0.01, True), (NEAR_RAD + 0.01, False),
])
def test_the_turn_decides_whether_a_goal_is_near(turn, near):
    """A hand's goal turned up to NEAR_RAD is near, one beyond it far, also as the second hand."""
    ctrl = make_controller()
    state = state_at(ctrl.default)
    ctrl.reset(state)
    asked = []
    ctrl.search.start = lambda targets, q, is_near: asked.append(is_near)
    (left, left_quat), (right, right_quat) = ctrl.grasp_poses(state.q)
    turned = quat_mul(right_quat, quat_from_rotvec(np.array([0.0, 0.0, turn])))
    ctrl.request_grasp_goal({0: (left, left_quat), 1: (right, turned)})
    assert asked == [near]


def test_a_near_goal_is_searched_from_the_present_posture_only(solver_and_starts, searched):
    """SAFETY: a near goal out of reach never swings the arms through another start posture."""
    q, solver, starts = solver_and_starts
    targets = searched[2].copy()
    targets[0, :3] += [0.0, 0.0, -1.5]
    result = search_goal(solver, targets, q, True)
    assert result.q is not None
    assert starts.used == [0] and starts.steps == NEAR_ITERS


def test_a_far_goal_out_of_reach_fails(solver_and_starts, searched):
    """SAFETY: a far goal no start reaches moves neither hand, after every start was tried."""
    q, solver, starts = solver_and_starts
    targets = searched[2].copy()
    targets[0, :3] += [1.5, 0.0, 0.0]
    result = search_goal(solver, targets, q, False)
    assert starts.used == list(range(len(solver.seeds())))
    assert result.q is None and result.failure.startswith('out of reach, at best ')


def test_a_far_goal_takes_another_start_only_when_it_reaches(solver_and_starts, searched,
                                                             monkeypatch):
    """Another start is tried when the present posture ends outside, and taken when inside."""
    q, solver, _ = solver_and_starts
    ends = {0: 0.02, 1: 0.02, 2: 0.01}
    names = [start for _, start in solver.seeds()]

    def descend(_solver, start, iters, given_up):
        """Return the start itself, as far off as ends says."""
        number = [np.array_equal(start, name) for name in names].index(True)
        return start, ends[number], 0.0

    monkeypatch.setattr(goal_search, '_descend', descend)
    np.testing.assert_array_equal(search_goal(solver, searched[2], q, False).q, names[2])
    ends[0] = 0.01
    np.testing.assert_array_equal(search_goal(solver, searched[2], q, False).q, names[0])


# Joints (rad) in which a hand touches the torso and no step keeps every distance: the torso, then
# the left and the right arm's seven
TOUCHING = np.array([-0.64, -0.97, 1.29, -0.71, 0.65, -1.32, -0.35, 0.27,
                     0.47, 0.0, 0.35, -0.58, -0.09, 0.03, 0.80])


@pytest.mark.parametrize('near', [True, False])
@pytest.mark.parametrize('arms', [(0, 1), (0,)])
def test_arms_that_touch_the_body_get_away(solver_and_starts, searched, near, arms):
    """SAFETY: from a posture without any solution a goal of both hands or one is still found."""
    ctrl = make_controller()
    q, solver, _ = solver_and_starts
    q = q.copy()
    q[ARMS.start - 1:] = TOUCHING
    targets = np.stack([np.concatenate(ctrl.poses.get_frame_pose_body(frame, q))
                        for frame in ctrl.ee_frames])
    stay = search_goal(solver, targets, q, True)
    targets[list(arms)] = searched[2][list(arms)]
    result = search_goal(solver, targets, q, near)
    assert result.q is not None, (stay, result)
    q[ARMS.start - 1:] = result.q
    for arm in arms:
        pos, _ = ctrl.poses.get_frame_pose_body(ctrl.ee_frames[arm], q)
        assert np.linalg.norm(pos - targets[arm, :3]) < REACHED_M


# rad: torso and left arm in the simulator, one step of 8 cm before the wrist reached the torso
BESIDE_THE_TORSO = [0.234, -0.516, 0.903, -1.874, -0.753, -0.664, 0.201, 1.055]


@pytest.mark.parametrize('near', [True, False])
def test_a_goal_that_puts_the_hand_into_the_body_is_refused(near):
    """SAFETY: a goal no posture reaches without a touch has no solution; the arms stay."""
    ctrl = make_controller()
    q = ctrl.default.copy()
    q[12:20] = BESIDE_THE_TORSO
    state = state_at(q)
    ctrl.reset(state)
    before = ctrl.seed_q.copy()
    turned = quat_mul(quat_from_rotvec(np.array([0.0, 0.0, -np.pi / 4])),
                      quat_from_rotvec(np.array([0.0, np.pi / 4, 0.0])))
    goal = np.array([0.162, 0.107, 0.014])
    if near:
        ctrl.request_grasp_goal({0: (goal, turned)})
        ctrl.step(state)
        fault = ctrl.take_arm_fault()
        assert fault.refused and fault.why.startswith(ABORT_PREFIX)
        assert 'would touch torso_link' in fault.why
        np.testing.assert_allclose(ctrl.seed_q, before, atol=1e-9)
    else:
        targets = ctrl.believed.copy()
        targets[0] = ctrl.grasp_to_wrist_pose(0, goal, turned)
        result = search_goal(ctrl.search.solver, targets, q, False, guard=ctrl.search.guard)
        assert result.q is None and result.failure


def test_arms_too_near_the_body_may_move_away(solver_and_starts, searched):
    """From a posture the arm guard would not allow, a goal that leads out of it is taken."""
    ctrl = make_controller()
    q, solver, _ = solver_and_starts
    q = q.copy()
    q[ARMS.start - 1:] = TOUCHING
    guard = ctrl.search.guard
    assert guard.room(q).min() < 0.0
    result = search_goal(solver, searched[2], q, False, guard=guard)
    assert result.q is not None
    q[ARMS.start - 1:] = result.q
    assert guard.room(q).min() >= 0.0


def test_the_policy_sees_a_goal_only_once_it_is_solved():
    """SAFETY: a goal still searched, or refused, moves neither the arms nor the policy."""
    ctrl = make_controller()
    state = state_at(ctrl.default)
    ctrl.reset(state)
    results = [None, SearchResult(None, 'out of reach'), None, SearchResult(ctrl.default[12:])]
    ctrl.search.start = lambda *_: None
    ctrl.search.poll = lambda: results.pop(0)
    before, still = ctrl.believed.copy(), ctrl.seed_q.copy()
    pos, quat = ctrl.grasp_poses(state.q)[0]
    far, near = pos + [1.5, 0.0, 0.0], pos + [0.03, 0.0, 0.0]
    ctrl.request_grasp_goal({0: (far, quat)})
    for fault in (None, 'out of reach'):
        ctrl.step(state)
        np.testing.assert_allclose(ctrl.believed, before, atol=1e-9)
        np.testing.assert_allclose(ctrl.seed_q, still, atol=1e-9)
        assert not ctrl.goal_arm.any()
        # the node measures the hand against the goal it was sent, not the one still held
        # until that is refused
        ahead = 1.5 if fault is None else 0.0
        np.testing.assert_allclose(ctrl.goal_pose(0)[0] - before[0, 0], ahead, atol=1e-6)
        assert fault is None or fault in ctrl.take_arm_fault().why
    ctrl.request_grasp_goal({0: (near, quat)})
    ctrl.step(state)
    np.testing.assert_allclose(ctrl.believed, before, atol=1e-9)
    ctrl.step(state)
    np.testing.assert_allclose(ctrl.believed[0, 0] - before[0, 0], 0.03, atol=1e-6)
    assert ctrl.goal_arm.tolist() == [True, False]


def test_a_second_hands_goal_keeps_the_first_one_searched():
    """A goal of the other hand joins the one still searched, and is far if either is."""
    ctrl = make_controller()
    state = state_at(ctrl.default)
    ctrl.reset(state)
    asked = []
    ctrl.search.start = lambda targets, q, near: asked.append((targets, near))
    ctrl.search.poll = lambda: None
    (left, left_quat), (right, right_quat) = ctrl.grasp_poses(state.q)
    ctrl.request_grasp_goal({0: (left + [0.3, 0.0, 0.0], left_quat)})
    ctrl.step(state)
    ctrl.request_grasp_goal({1: (right + [0.03, 0.0, 0.0], right_quat)})
    targets, near = asked[-1]
    np.testing.assert_allclose(targets[:, 0] - ctrl.believed[:, 0], [0.3, 0.03], atol=1e-6)
    assert not near


def test_a_pause_at_a_wrists_limit_does_not_end_the_search(solver_and_starts, searched):
    """Hands 14 cm higher are out of reach until the elbows have turned; the search goes on."""
    ctrl = make_controller()
    _, solver, _ = solver_and_starts
    targets = searched[2].copy()
    targets[:, 2] += 0.14
    assert search_goal(solver, targets, ctrl.default, False).q is not None


def test_the_staging_goal_is_found_with_the_torso_ahead(searched):
    """The left hand turned down in front of the body, as stacking begins, is found."""
    ctrl = make_controller()
    poses = ((np.array([0.303, 0.203, 0.056]), np.array([0.76544, -0.00106, 0.6435, -0.00192])),
             (np.array([0.25, -0.281, 0.18]), np.array([0.98606, -0.16402, 0.0014, 0.02783])))
    targets = np.stack([ctrl.grasp_to_wrist_pose(arm, pos, quat / np.linalg.norm(quat))
                        for arm, (pos, quat) in enumerate(poses)])
    q = ctrl.default.copy()
    q[ARMS.start - 1:] = [0.0, 0.69, 0.21, 0.14, -0.69, 0.01, -0.04, -0.19,
                          0.69, -0.19, -0.16, -0.70, -0.02, -0.03, 0.22]
    result = search_goal(ctrl.search.solver, targets, q, False)
    assert result.q is not None, result.failure
    assert abs(result.q[0]) < 0.3
