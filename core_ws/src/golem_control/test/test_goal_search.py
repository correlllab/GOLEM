"""Check the search for an arm goal's joints in its own process, without ROS."""

import time

import numpy as np
import pytest
from whole_body_harness import make_controller, state_at

from golem_control.controllers.whole_body import NEAR_M, NEAR_RAD
from golem_control.ik import goal_search
from golem_control.ik.goal_search import (
    GoalSearchProcess,
    NEAR_ITERS,
    REACHED_M,
    search_goal,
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

    def descend(_solver, start, iters, stalls, given_up):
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
