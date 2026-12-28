"""Check the search for an arm goal's joints in its own process, without ROS."""

import time

import numpy as np
import pytest
from whole_body_harness import make_controller

from golem_control.ik.goal_search import GoalSearchProcess, search_goal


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
    search.start(poses, ctrl.default)
    here = search_goal(make_controller().search.solver, poses, ctrl.default)
    np.testing.assert_allclose(answer(search).q, here.q, atol=1e-6)
    assert search.poll() is None


def test_a_new_goal_gives_the_last_one_up(searched):
    """SAFETY: the solution of a goal that was replaced or canceled is never handed out."""
    ctrl, search, poses = searched
    far, near = poses.copy(), poses.copy()
    far[0, :3] += [1.5, 0.0, 0.0]
    near[0, :3] += [0.0, 0.0, 0.03]
    search.start(near, ctrl.default)
    want = answer(search).q
    search.start(far, ctrl.default)
    time.sleep(0.05)
    search.start(near, ctrl.default)
    np.testing.assert_allclose(answer(search).q, want, atol=1e-9)
    search.start(near, ctrl.default)
    search.cancel()
    time.sleep(0.5)
    assert search.poll() is None


def test_asking_for_the_result_never_waits(searched):
    """SAFETY: a tick that asks while a goal out of reach is searched goes on at once."""
    ctrl, search, poses = searched
    far = poses.copy()
    far[:, :3] += [1.5, 0.0, 0.0]
    search.start(far, ctrl.default)
    asked = time.thread_time()
    for _ in range(100):
        search.poll()
    assert time.thread_time() - asked < 0.05
    assert answer(search).q is not None


def test_a_process_that_ended_fails_the_goal(searched):
    """SAFETY: when the process dies each goal gets a failure instead of no answer."""
    ctrl, search, poses = searched
    search._process.kill()
    search._process.join(5.0)
    for _ in range(2):
        search.start(poses, ctrl.default)
        result = answer(search, 2.0)
        assert result.q is None and 'ended' in result.failure
