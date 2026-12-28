"""Check that the control tick in which an arm goal starts stays cheap, without ROS."""

from collections import deque
import threading
from types import SimpleNamespace

import numpy as np
import pinocchio as pin
from whole_body_harness import make_controller, state_at

from golem_control.controllers import whole_body
from golem_control.model.profile import GraspTolerance
from golem_control.ros.grasp_server import _QueuedGoal, GraspTargetServer
from golem_control.sensors.rotations import projected_gravity, quat_apply


def test_rotations_match_the_rotation_matrix():
    """quat_apply and projected_gravity give what the quaternion's matrix gives."""
    rng = np.random.default_rng(0)
    for _ in range(100):
        quat, vector = rng.normal(size=4), rng.normal(size=3)
        unit = quat / np.linalg.norm(quat)
        matrix = pin.Quaternion(*unit).toRotationMatrix()
        np.testing.assert_allclose(quat_apply(unit, vector), matrix @ vector, atol=1e-12)
        np.testing.assert_allclose(projected_gravity(quat), -matrix[2], atol=1e-12)


def test_a_goal_computes_the_stance_frame_of_a_state_once(monkeypatch):
    """Starting and judging a goal share one stance frame; the next state gets its own."""
    ctrl = make_controller()
    ctrl.search.start = lambda *_: None
    ctrl.search.poll = lambda: None
    ctrl.reset(state_at(ctrl.default))
    computed, compute = [], whole_body.compute_stance_frame
    monkeypatch.setattr(whole_body, 'compute_stance_frame',
                        lambda *args: computed.append(args) or compute(*args))
    ctrl.step(state_at(ctrl.default))
    computed.clear()
    left, right = ctrl.grasp_poses(ctrl.default)
    ctrl.request_grasp_goal({0: left, 1: right})
    ctrl.goal_pose(0), ctrl.goal_pose(1)
    assert len(computed) == 1
    first = ctrl.goal_pose(0)
    tilted = state_at(ctrl.default)
    tilted.quat = np.array([np.cos(0.05), 0.0, np.sin(0.05), 0.0])
    ctrl.step(tilted)
    assert np.linalg.norm(ctrl.goal_pose(0) - first) > 0.01
    assert len(computed) == 2


def test_a_goal_is_judged_from_the_tick_after_its_start():
    """The starting tick measures nothing; the goal then runs, and can be canceled, as before."""
    server = GraspTargetServer.__new__(GraspTargetServer)
    server._lock, server._active, server._next = threading.Lock(), None, None
    server._tolerance = GraspTolerance(0.01, 0.1, 0.0)
    goal = _QueuedGoal(SimpleNamespace(is_cancel_requested=False), {0: None}, 5.0)
    server._queue = deque([goal])
    calls = []

    def tick(now):
        """Run one tick of the server with a hand 1 m from its goal."""
        server.step(now, lambda *_: calls.append('start'),
                    lambda _: calls.append('errors') or [(1.0, 0.0), (0.0, 0.0)],
                    lambda arms: calls.append(f'hold {arms}'))

    tick(0.0)
    assert calls == ['start'] and goal.deadline == 5.0 and server.busy
    tick(0.01)
    assert calls == ['start', 'errors'] and goal.errors[0] == (1.0, 0.0)
    goal.handle.is_cancel_requested = True
    tick(0.02)
    assert calls[-1] == 'hold [0]' and goal.done.is_set() and not server.busy
