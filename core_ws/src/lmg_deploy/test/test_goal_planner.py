"""Test the goal planner: which goals get a motion on the H1-2's own model, and the controller running along one.

    python -m pytest test/test_goal_planner.py
"""

import os
import time

import numpy as np
import pytest
import test_controller as shipped
from lmg_deploy.controller import UPPER_START, RobotState
from lmg_deploy.goal_planner import MIN_ROOM_M, REFUSED, REFUSED_RETRY, GoalPlanner, GoalRefused, Motion, Snapshot, Solver
from shipped_policy import URDF

BODY = os.path.splitext(URDF)[0] + "_sphere"
SPHERES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "arm_guard_spheres.yaml")
TOLERANCE = (0.015, 0.1)
STANCE = (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
# the training pool's rows of the goal that hit the real robot's head (bag 1221_paperv3_200hz_engage_2)
HEAD_ROWS = (60346, 39040)


@pytest.fixture(scope="module")
def solver():
    """Return a Solver on the shipped policy, in this process."""
    return Solver(shipped._cfg(), URDF, f"{BODY}.urdf", f"{BODY}_collision.srdf", SPHERES, 0.02,
                  shipped.ZERO_CALIBRATION)


def _snapshot(solver):
    """Return the snapshot of a robot in its default pose."""
    q = solver.controller.default
    return Snapshot(q[UPPER_START:].copy(), solver.controller.rest_pose.copy(), STANCE, q.copy())


def _near(solver, shift):
    """Return the rest pose's wrist goals, the left one shifted (m)."""
    poses = solver.controller.rest_pose.copy()
    poses[0, :3] += shift
    return poses


def test_the_goal_that_hit_the_head_is_refused(solver):
    """Standing, no joint solution of that goal is clear of the robot, so it gets no motion."""
    poses = np.stack([solver.controller.pool[arm][0][row] for arm, row in enumerate(HEAD_ROWS)])
    with pytest.raises(GoalRefused, match=REFUSED):
        solver.solve(poses, _snapshot(solver), TOLERANCE)


def test_a_reachable_goal_is_solved_clear_and_on_target(solver):
    """Every solution given for a goal reaches it within the tolerance and keeps the least room to the body."""
    snapshot, poses = _snapshot(solver), None
    poses = _near(solver, [0.08, 0.05, 0.10])
    found = solver.solve(poses, snapshot, TOLERANCE)
    assert found
    for joints in found:
        q = solver.controller.default.copy()
        q[UPPER_START:] = joints
        wrists = solver.controller.kin.wrist_positions(q)
        assert np.linalg.norm(wrists - poses[:, :3], axis=1).max() <= TOLERANCE[0]
        assert solver.room([joints], snapshot.measured)[0] >= MIN_ROOM_M


def test_a_goal_out_of_reach_is_refused_with_its_error(solver):
    """A goal a metre away is refused as out of reach."""
    with pytest.raises(GoalRefused, match="out of reach"):
        solver.solve(_near(solver, [1.0, 0.0, 0.0]), _snapshot(solver), TOLERANCE)


def test_a_straight_motion_through_the_body_is_refused(solver):
    """Two clear ends do not make a clear motion: the way between them is checked."""
    start = solver.controller.default[UPPER_START:].copy()
    rng, crossing = np.random.default_rng(0), None
    joints = [solver.controller.pool[arm][1] for arm in (0, 1)]
    legs = solver.controller.default
    for _ in range(3000):
        left, right = joints[0][rng.integers(100000)], joints[1][rng.integers(100000)]
        goal = np.concatenate([[left[0]], left[1:], right[1:]])
        middle = solver.room([start + s * (goal - start) for s in (0.25, 0.5, 0.75)], legs)[0]
        if solver.room([goal], legs)[0] > 0.02 and middle < -0.02:
            crossing = goal
            break
    assert crossing is not None
    with pytest.raises(GoalRefused, match="on the way"):
        solver.straight(start, [crossing], legs)


def test_the_planner_asks_for_a_path_only_when_the_goal_is_planned():
    """In its own process: plan true returns the requested path, plan false a straight motion, checked either way."""
    asked = []

    def request_path(start, goal, measured):
        asked.append(goal)
        return Motion(np.linspace(start, goal, 5), 0.1)
    planner = GoalPlanner((shipped._cfg(), URDF, f"{BODY}.urdf", f"{BODY}_collision.srdf", SPHERES, 0.02,
                  shipped.ZERO_CALIBRATION),
                          request_path, TOLERANCE, lambda text: None)
    try:
        planner.warm_up()
        ctrl, _ = shipped._controller()
        snapshot = Snapshot(ctrl.default[UPPER_START:].copy(), ctrl.rest_pose.copy(), STANCE, ctrl.default.copy())
        poses = ctrl.rest_pose.copy()
        poses[0, 2] += 0.08
        start = time.perf_counter()
        direct = planner.motion(poses, snapshot, planned=False)
        assert time.perf_counter() - start < 0.5
        assert asked == [] and direct.dt == 0.0 and len(direct.path) == 2
        planned = planner.motion(poses, snapshot, planned=True)
        assert len(asked) == 1 and planned.path.shape == (5, 15)
        poses[0, 0] += 1.0
        with pytest.raises(GoalRefused, match="out of reach"):
            planner.motion(poses, snapshot, planned=True)
    finally:
        planner.shutdown()


def _run(ctrl, ticks):
    """Step the controller at its own upper-body command and return that command at every tick."""
    commands = []
    for _ in range(ticks):
        q = ctrl.default.copy()
        q[UPPER_START:] = ctrl.ik_q
        ctrl.step(RobotState(q=q, dq=np.zeros(27), quat=np.array([1.0, 0.0, 0.0, 0.0]), gyro=np.zeros(3)))
        commands.append(ctrl.ik_q.copy())
    return np.array(commands)


def _path(ctrl):
    """Return a bent path: the left elbow goes out and back while the shoulder pitches."""
    s = np.linspace(0.0, 1.0, 40)[:, None]
    path = np.tile(ctrl.ik_q, (40, 1))
    path[:, 1:2] += -0.4 * s
    path[:, 4:5] += 0.5 * np.sin(np.pi * s)
    return path


def _follow(ctrl, path):
    """Start the goal the path ends at along the path, a waypoint every 0.05 s."""
    end = ctrl.default.copy()
    end[UPPER_START:] = path[-1]
    ctrl.request_motion(ctrl.kin.wrist_poses_at(end), [0, 1], path, 0.05)


def test_the_controller_follows_the_path_to_its_end():
    """The trajectory's command stays near the path's waypoints, not on the straight line, and ends on the last."""
    ctrl, _ = shipped._controller()
    path = _path(ctrl)
    _follow(ctrl, path)
    commands = _run(ctrl, 260)
    off = np.array([np.abs(path - command).max(axis=1).min() for command in commands])
    assert off.max() < 0.05
    assert np.abs(commands[:, 4] - path[0, 4]).max() > 0.4
    assert ctrl.path is None


@pytest.mark.parametrize("stop", ["hold_joints", "hold_arms", "request_arm_goal", "reset"])
def test_whatever_stops_the_arms_ends_the_path(stop):
    """A guard stop, a cancel, a new goal and an episode restart each drop the rest of the path."""
    ctrl, _ = shipped._controller()
    _follow(ctrl, _path(ctrl))
    _run(ctrl, 50)
    assert ctrl.path is not None
    q = ctrl.default.copy()
    q[UPPER_START:] = ctrl.ik_q
    state = RobotState(q=q, dq=np.zeros(27), quat=np.array([1.0, 0.0, 0.0, 0.0]), gyro=np.zeros(3))
    {"hold_joints": lambda: ctrl.hold_joints(q), "hold_arms": lambda: ctrl.hold_arms(q, [0]),
     "request_arm_goal": lambda: ctrl.request_arm_goal(ctrl.rest_pose), "reset": lambda: ctrl.reset(state)}[stop]()
    assert ctrl.path is None


def test_a_short_step_moves_every_joint_little(solver):
    """A hand 10 cm from its goal rarely makes a joint jump, with the torso turned as the skills' stops had it.

    The solution of least cost, request_arm_goal()'s, jumped by over 0.8 rad in about a quarter of such steps and swung
    the torso and the hand the wrong way.
    """
    ctrl, rng = solver.controller, np.random.default_rng(1)
    (_, left), (_, right) = ctrl.pool
    moves = []
    while len(moves) < 40:
        row = rng.integers(len(left))
        partners = np.flatnonzero(np.abs(right[:, 0] - left[row, 0]) < 0.1)
        if not 0.25 < abs(left[row, 0]) < 0.7 or not len(partners):
            continue
        start = np.concatenate([left[row], right[rng.choice(partners)][1:]])
        q = ctrl.default.copy()
        q[UPPER_START:] = start
        if solver.room([start], q)[0] < 0.02:
            continue
        at = ctrl.kin.wrist_poses_at(q)
        goal, step = at.copy(), rng.normal(size=3)
        goal[0, :3] += 0.10 * step / np.linalg.norm(step)
        try:
            best = solver.solve(goal, Snapshot(start, at, STANCE, q), TOLERANCE, planned=False)[0]
        except GoalRefused:
            continue
        moves.append(np.abs(best - start).max())
    assert np.median(moves) < 0.5
    assert np.mean(np.array(moves) > 0.8) <= 0.15


def test_a_planned_goal_while_walking_is_refused_as_worth_a_retry():
    """The refusal comes before anything is solved, and says to send the goal again."""
    planner = GoalPlanner.__new__(GoalPlanner)
    snapshot = Snapshot(np.zeros(15), np.zeros((2, 7)), STANCE, np.zeros(27), walking=True)
    with pytest.raises(GoalRefused) as refusal:
        planner.motion(np.zeros((2, 7)), snapshot, planned=True)
    assert str(refusal.value).startswith(REFUSED_RETRY)
