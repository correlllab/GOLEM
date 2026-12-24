"""Test the goal planner: which goals get a motion on the H1-2's own model, and the controller running along one.

    python -m pytest test/test_goal_planner.py
"""

import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import test_controller as shipped
from lmg_deploy import goal_planner
from lmg_deploy.controller import UPPER_START, RobotState
from lmg_deploy.goal_planner import MIN_ROOM_M, REFUSED, REFUSED_RETRY, GoalPlanner, GoalRefused, Motion, Snapshot, Solver
from shipped_policy import URDF

SPHERES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "arm_guard_spheres.yaml")
TOLERANCE = (0.015, 0.1)
STANCE = (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
# the training pool's rows of the goal that hit the real robot's head (bag 1221_paperv3_200hz_engage_2)
HEAD_ROWS = (60346, 39040)


def connect(controller):
    """Stand in for path_client.connect: a straight path of 5 waypoints, or no server for a hand that goes down."""
    def request(start, goal, measured):
        q = measured.copy()
        q[UPPER_START:] = goal
        if controller.kin.wrist_poses_at(q)[0, 2] < controller.rest_pose[0, 2] - 0.02:
            raise GoalRefused("no server", retry=True)
        return Motion(np.linspace(start, goal, 5), 0.1)
    return request


def _solver_args():
    """Return Solver's arguments on the shipped policy with the stand-in planner."""
    return (shipped._cfg(), URDF, SPHERES, -0.005, shipped.ZERO_CALIBRATION, connect)


@pytest.fixture(scope="module")
def solver():
    """Return a Solver on the shipped policy, in this process."""
    return Solver(*_solver_args())


@pytest.fixture(scope="module")
def trained_solver():
    """Return a Solver whose wrists end where the policy trained (no arm_range): the recorded carry in CARRIES is out of
    its reach by its turn alone."""
    cfg, *rest = _solver_args()
    return Solver({**cfg, "arm_range": None}, *rest)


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
    """In its own process: plan true returns the requested path, plan false a straight motion at once."""
    planner = GoalPlanner(_solver_args(), TOLERANCE, lambda text: None)
    try:
        planner.warm_up()
        ctrl, _ = shipped._controller()
        snapshot = Snapshot(ctrl.default[UPPER_START:].copy(), ctrl.rest_pose.copy(), STANCE, ctrl.default.copy())
        poses = ctrl.rest_pose.copy()
        poses[0, 2] += 0.08
        start = time.perf_counter()
        direct = planner.motion(poses, snapshot, False, time.monotonic() + 16.0, threading.Event())
        assert time.perf_counter() - start < 0.5
        assert direct.dt == 0.0 and len(direct.path) == 2
        planned = planner.motion(poses, snapshot, True, time.monotonic() + 16.0, threading.Event())
        assert planned.path.shape == (5, 15) and planned.dt == 0.1
        poses[0, 0] += 1.0
        with pytest.raises(GoalRefused, match="out of reach"):
            planner.motion(poses, snapshot, True, time.monotonic() + 16.0, threading.Event())
        poses[0] = ctrl.rest_pose[0]
        poses[0, 2] -= 0.05
        with pytest.raises(GoalRefused) as refusal:
            planner.motion(poses, snapshot, True, time.monotonic() + 16.0, threading.Event())
        assert str(refusal.value) == REFUSED_RETRY + "no server"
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
    the torso and the hand the wrong way. 200 steps: the share is about 0.13, and one in four samples of 40 is over the
    limit by chance.
    """
    ctrl, rng = solver.controller, np.random.default_rng(1)
    (_, left), (_, right) = ctrl.pool
    moves = []
    while len(moves) < 200:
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
        planner.motion(np.zeros((2, 7)), snapshot, True, time.monotonic() + 16.0, threading.Event())
    assert str(refusal.value).startswith(REFUSED_RETRY)


def test_a_search_ends_with_its_goal_or_its_time(monkeypatch):
    """A canceled goal leaves a running search at once, and a search past its time is refused as worth a retry."""
    release = threading.Event()
    monkeypatch.setattr(goal_planner, "_motion", lambda *args: release.wait(5.0))
    monkeypatch.setattr(GoalPlanner, "_start", lambda self: None)
    planner = GoalPlanner((), TOLERANCE, lambda text: None)
    planner._pool, planner._ended = ThreadPoolExecutor(1), SimpleNamespace(value=0)
    snapshot = Snapshot(np.zeros(15), np.zeros((2, 7)), STANCE, np.zeros(27))
    ended = threading.Event()
    threading.Timer(0.1, ended.set).start()
    try:
        start = time.monotonic()
        assert planner.motion(np.zeros((2, 7)), snapshot, True, start + 16.0, ended) is None
        assert time.monotonic() - start < 1.0
        assert planner._ended.value == 1
        with pytest.raises(GoalRefused) as refusal:
            planner.motion(np.zeros((2, 7)), snapshot, True, time.monotonic() + 0.1, threading.Event())
        assert str(refusal.value).startswith(REFUSED_RETRY) and planner._ended.value == 2
    finally:
        release.set()
        planner._pool.shutdown()


def test_the_path_client_asks_the_server_and_reads_its_path(monkeypatch):
    """Over ROS: the request names the torso and both arms, and the reply comes back in the policy's order."""
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        pytest.skip("publishes on ROS: set ROS_DOMAIN_ID to a non-zero domain")
    import rclpy
    from custom_ros_messages.srv import PlanArmTrajectory
    from lmg_deploy import path_client
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from trajectory_msgs.msg import JointTrajectoryPoint
    ctrl, cfg = shipped._controller()
    names = cfg["joint_names"][UPPER_START:]
    request = path_client.connect(ctrl)
    start = ctrl.default[UPPER_START:].copy()
    goal = start.copy()
    goal[4] += 0.2
    with pytest.raises(GoalRefused) as refusal:
        request(start, goal, ctrl.default)
    assert str(refusal.value).startswith(REFUSED_RETRY) and "not running" in str(refusal.value)

    answering = threading.Event()
    answering.set()

    def answer(req, response):
        answering.wait(5.0)
        assert list(req.start.name) == names and list(req.goal_joints.name) == names and len(req.measured.name) == 27
        response.outcome = PlanArmTrajectory.Response.PLANNED
        response.trajectory.joint_names = names[::-1]
        response.trajectory.points = [JointTrajectoryPoint(positions=list(req.start.position)[::-1]),
                                      JointTrajectoryPoint(positions=list(req.goal_joints.position)[::-1])]
        return response
    context = Context()
    rclpy.init(context=context)
    node = rclpy.create_node("plan_server", context=context)
    node.create_service(PlanArmTrajectory, path_client.PLAN_SERVICE, answer)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10.0
        while True:
            try:
                motion = request(start, goal, ctrl.default)
                break
            except GoalRefused:
                assert time.monotonic() < deadline
                time.sleep(0.1)
        np.testing.assert_allclose(motion.path, [start, goal], atol=1e-6)
        # 0.2 rad between two waypoints is faster than the trajectory follows: the path is slowed as a whole
        assert motion.dt > path_client.WAYPOINT_S
        # a search nobody waits for leaves a server that does not answer
        monkeypatch.setattr(path_client, "search_ended", lambda: True)
        answering.clear()
        began = time.monotonic()
        with pytest.raises(GoalRefused, match="ended"):
            request(start, goal, ctrl.default)
        assert time.monotonic() - began < 1.0
    finally:
        answering.set()
        executor.shutdown()
        thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown(context=context)


def test_a_search_nobody_waits_for_asks_for_no_more_paths(solver, monkeypatch):
    """Once the search is given up, the solver process ends it, so the next goal need not wait for the planner."""
    monkeypatch.setattr(goal_planner, "_solver", solver)
    monkeypatch.setattr(goal_planner, "_ended", SimpleNamespace(value=0))
    monkeypatch.setattr(goal_planner, "_search", 0)
    asked = []

    def request(start, goal, measured):
        """Refuse the path, as the search is given up meanwhile."""
        asked.append(goal)
        goal_planner._ended.value = 1
        raise GoalRefused("no clear path")

    monkeypatch.setattr(solver, "_request_path", request)
    arguments = (_near(solver, [0.08, 0.05, 0.10]), _snapshot(solver), TOLERANCE, True)
    goal_planner._motion(1, *arguments)
    assert len(asked) == 1
    assert goal_planner._motion(1, *arguments)[0] is None and len(asked) == 1
    monkeypatch.setattr(solver, "_request_path", lambda start, goal, measured: Motion(np.stack([start, goal]), 0.1))
    assert goal_planner._motion(2, *arguments)[0] is not None


def test_a_dead_solver_process_is_started_again():
    """The goal that finds it dead is refused as worth a retry, and a later one gets its motion."""
    planner = GoalPlanner(_solver_args(), TOLERANCE, lambda text: None)
    try:
        planner.warm_up()
        ctrl, _ = shipped._controller()
        snapshot = Snapshot(ctrl.default[UPPER_START:].copy(), ctrl.rest_pose.copy(), STANCE, ctrl.default.copy())
        poses = ctrl.rest_pose.copy()
        poses[0, 2] += 0.08
        for pid in list(planner._pool._processes):
            os.kill(pid, signal.SIGKILL)
        with pytest.raises(GoalRefused) as refusal:
            planner.motion(poses, snapshot, False, time.monotonic() + 60.0, threading.Event())
        assert str(refusal.value).startswith(REFUSED_RETRY)
        assert planner.motion(poses, snapshot, False, time.monotonic() + 60.0, threading.Event()) is not None
    finally:
        planner.shutdown()


def _pulls(solver, count):
    """Yield (snapshot, goals) of a left hand pulled 5 cm toward its shoulder, as the skills relieve a lean: from random
    clear poses of the goal pool, the right arm at rest."""
    ctrl, rng = solver.controller, np.random.default_rng(3)
    left = ctrl.pool[0][1]
    while count:
        start = ctrl.default[UPPER_START:].copy()
        row = left[rng.integers(len(left))]
        start[0], start[1:8] = row[0], row[1:]
        q = ctrl.default.copy()
        q[UPPER_START:] = start
        if solver.room([start], q)[0] < 0.02:
            continue
        at = ctrl.kin.wrist_poses_at(q)
        out = at[0, :2] - [0.0, goal_planner.SHOULDER_Y_M]
        if np.linalg.norm(out) < 0.25:
            continue
        goal = at.copy()
        goal[0, :2] -= 0.05 * out / np.linalg.norm(out)
        count -= 1
        yield Snapshot(start, at, STANCE, q), goal


def test_a_hand_pulled_in_is_rarely_refused_as_out_of_reach_and_never_goes_out(solver):
    """A pull-in just out of reach still comes nearer, without a swing of the arm; the hand ends no farther from its
    shoulder than it was. 33 of these 400 pull-ins are out of reach; for 6 no pose nearer by NEARER_M is
    found."""
    near = refused = 0
    for snapshot, goal in _pulls(solver, 400):
        try:
            motion = solver.motion(goal, snapshot, TOLERANCE, False)
        except GoalRefused as error:
            refused += isinstance(error, goal_planner.OutOfReach)
            continue
        if motion.aims is None:
            continue
        near += 1
        assert np.abs(motion.path[-1] - motion.path[0]).max() <= goal_planner.FAR_RAD
        start, end = solver._hands(motion.path[0]), solver._hands(motion.path[-1])
        out = [np.hypot(p[0], p[1] - goal_planner.SHOULDER_Y_M)
               for p in (solver._frames.grasp_pose(0, pose[0, :3], pose[0, 3:])[0] for pose in (start, end))]
        assert out[1] <= out[0] + 1e-3
        assert solver._left(end, goal) < solver._left(start, goal)
    assert near + refused > 20 and near > 3 * refused


def test_a_goal_out_of_reach_goes_to_the_nearest_clear_pose_found(solver, monkeypatch):
    """Of the poses nearer the goal the one with the least left is taken, not the one with the smallest joint move, and
    one without room is passed over."""
    snapshot, goal = _snapshot(solver), _near(solver, [1.0, 0.0, 0.0])
    ends = []
    for shift in (0.03, 0.06, 0.09):
        ends.append(solver.solve(_near(solver, [shift, 0.0, 0.0]), snapshot, (0.005, 0.05))[0])
    monkeypatch.setattr(solver.controller, "solve_candidates", lambda *args: [(joints, (1.0, 1.0)) for joints in ends])
    refusal = goal_planner.OutOfReach("too far")
    np.testing.assert_allclose(solver.near(goal, snapshot, TOLERANCE, refusal).path[-1], ends[2])
    rooms = solver._rooms
    monkeypatch.setattr(solver, "_rooms", lambda joints, measured: rooms(joints, measured) - 1.0 * np.allclose(joints, ends[2]))
    np.testing.assert_allclose(solver.near(goal, snapshot, TOLERANCE, refusal).path[-1], ends[1])


def test_a_planned_goal_out_of_reach_is_refused(solver):
    """Only a direct goal goes part of the way."""
    with pytest.raises(goal_planner.OutOfReach):
        solver.motion(_near(solver, [1.0, 0.0, 0.0]), _snapshot(solver), TOLERANCE, True)


def test_a_cancel_on_a_planned_path_stops_both_arms():
    """The path moves the torso and both arms, so stopping one leaves neither to travel on unchecked."""
    ctrl, _ = shipped._controller()
    _follow(ctrl, _path(ctrl))
    _run(ctrl, 50)
    q = ctrl.default.copy()
    q[UPPER_START:] = ctrl.ik_q
    ctrl.traj_v[:] = 1.0
    ctrl.hold_arms(q, [1])
    np.testing.assert_allclose(ctrl.seed_q, q[UPPER_START:])
    np.testing.assert_allclose(ctrl.traj_v, 0.0)


def _beside_the_torso(solver):
    """Return (snapshot, q): the right hand brought in toward the body until a pair has 3 to 5 mm of room, the left arm at
    rest, and the right arm's joint step (15,) that brought it there."""
    ctrl = solver.controller
    right, rng = ctrl.pool[1][1], np.random.default_rng(4)
    rest = ctrl.default[UPPER_START:].copy()
    while True:
        end = rest.copy()
        end[8:] = right[rng.integers(len(right))][1:]
        for share in np.linspace(0.0, 1.0, 101):
            joints = rest + share * (end - rest)
            room = solver.room([joints], ctrl.default)[0]
            if room < 0.003:
                break
            if room < 0.005 and solver.room([joints + 0.03 * (end - rest)], ctrl.default)[0] < room - 0.002:
                q = ctrl.default.copy()
                q[UPPER_START:] = joints
                return Snapshot(joints, ctrl.kin.wrist_poses_at(q), STANCE, q), 0.03 * (end - rest)


def test_a_hand_resting_near_the_body_does_not_block_the_other_arm(solver):
    """The left hand still gets its goals while the right one rests with under MIN_ROOM_M of room."""
    snapshot, _ = _beside_the_torso(solver)
    goal = snapshot.believed.copy()
    goal[0, :3] += [0.03, 0.02, 0.03]
    motion = solver.motion(goal, snapshot, TOLERANCE, False)
    assert motion.aims is None
    assert solver.room(motion.path, snapshot.measured)[0] >= 0.0


def test_a_pair_already_near_may_part_but_not_close(solver):
    """From 3 to 5 mm of room: closer is refused, closer on the way and then farther is refused, away and level pass."""
    snapshot, inward = _beside_the_torso(solver)
    start, legs = snapshot.joints, snapshot.measured
    away = start - 3.0 * inward
    assert solver.room([away], legs)[0] > solver.room([start], legs)[0]
    solver.check_path(np.stack([start, start]), legs)
    solver.check_path(np.linspace(start, away, 10), legs)
    assert len(solver._clear([start, away], snapshot)) == 2
    with pytest.raises(GoalRefused, match="on the way"):
        solver.check_path(np.linspace(start, start + inward, 10), legs)
    with pytest.raises(GoalRefused, match="on the way"):
        solver.check_path(np.stack([start, start + inward, away]), legs)
    with pytest.raises(GoalRefused, match="touches"):
        solver._clear([start + inward], snapshot)


def test_goals_one_after_the_other_never_bring_a_pair_inside_the_guards_margin(solver, monkeypatch):
    """Each may let go of START_SLACK_M, down to the arm guard's margin and no further; a pair inside it may not close."""
    room = [0.005]
    monkeypatch.setattr(solver, "_rooms", lambda joints, measured: np.array(room))
    for _ in range(10):
        room[0] = float(solver._floors(None, None)[0])
    assert room[0] == 0.0
    room[0] = -0.004
    assert solver._floors(None, None)[0] == -0.004
    room[0] = 0.5
    assert solver._floors(None, None)[0] == MIN_ROOM_M


# Two take-offs of block-stacking runs in the sim, the left wrist yaw at its limit: (measured torso and left arm, the left
# pinch point's goal (m, pelvis frame), to be reached without turning the hand). The first was refused for the turn alone.
CARRIES = (([0.0, -1.187, 0.603, -1.758, -0.233, -2.721, -0.379, 1.105], [0.343, 0.176, 0.112]),)


def _carry(solver, arm, goal):
    """Return (snapshot, wrist goals) of a carry in CARRIES, the right arm at rest."""
    ctrl = solver.controller
    q = ctrl.default.copy()
    q[UPPER_START:UPPER_START + 8] = arm
    q[UPPER_START:] = np.clip(q[UPPER_START:], ctrl.ik_lower, ctrl.ik_upper)
    at = ctrl.kin.wrist_poses_at(q)
    goals = at.copy()
    goals[0] = solver._frames.wrist_goal(0, np.array(goal), solver._frames.grasp_pose(0, at[0, :3], at[0, 3:])[1])
    return Snapshot(q[UPPER_START:].copy(), at, STANCE, q), goals


@pytest.mark.parametrize("arm, goal", CARRIES)
def test_a_goal_whose_turn_alone_is_out_of_reach_gets_the_pinch_point_there(trained_solver, arm, goal):
    """The gripper is at the goal's place, turned by no more than NEAR_TURN_RAD, without a swing or a touch."""
    solver = trained_solver
    snapshot, goals = _carry(solver, arm, goal)
    with pytest.raises(goal_planner.OutOfReach):
        solver.solve(goals, snapshot, TOLERANCE, planned=False)
    motion = solver.motion(goals, snapshot, TOLERANCE, False)
    end, frames = solver._hands(motion.path[-1]), solver._frames
    distance, turn = goal_planner.pose_error(*frames.grasp_pose(0, end[0, :3], end[0, 3:]),
                                             *frames.grasp_pose(0, goals[0, :3], goals[0, 3:]))
    assert distance < 0.003 and TOLERANCE[1] < turn <= goal_planner.NEAR_TURN_RAD
    np.testing.assert_allclose(motion.aims, end)
    assert np.abs(motion.path[-1] - motion.path[0]).max() < 0.5
    ctrl = solver.controller
    assert (motion.path[-1] <= ctrl.ik_upper + 1e-9).all() and (motion.path[-1] >= ctrl.ik_lower - 1e-9).all()
    solver.check_path(np.linspace(*motion.path, 20), snapshot.measured)


@pytest.mark.parametrize("arm, goal", CARRIES)
def test_the_shipped_wrist_range_reaches_the_carry_the_trained_one_does_not(solver, arm, goal):
    """The recorded carry gets the hand to its goal, turn and all, without a swing, and within the solver's range."""
    snapshot, goals = _carry(solver, arm, goal)
    motion = solver.motion(goals, snapshot, TOLERANCE, False)
    assert motion.aims is None and np.abs(motion.path[-1] - motion.path[0]).max() < 0.5
    end = solver._hands(motion.path[-1])
    distance, turn = goal_planner.pose_error(end[0, :3], end[0, 3:], goals[0, :3], goals[0, 3:])
    assert distance <= TOLERANCE[0] and turn <= TOLERANCE[1]
    ctrl = solver.controller
    assert (motion.path[-1] <= ctrl.ik_upper + 1e-9).all() and (motion.path[-1] >= ctrl.ik_lower - 1e-9).all()


def test_a_hand_that_would_have_to_turn_too_far_does_not_go_there_turned(solver):
    """Half a turn asked of the hand at its own place is not answered by going nowhere: the goal is refused."""
    snapshot = _snapshot(solver)
    goals = snapshot.believed.copy()
    place, quat = solver._frames.grasp_pose(0, goals[0, :3], goals[0, 3:])
    turned = goal_planner.quat_mul(goal_planner.quat_from_rotvec(np.array([0.0, 0.0, np.pi])), quat)
    goals[0] = solver._frames.wrist_goal(0, place + [0.0, 0.0, 0.02], turned)
    try:
        motion = solver.motion(goals, snapshot, TOLERANCE, False)
    except GoalRefused:
        return
    start, end = (solver._hands(joints) for joints in motion.path)
    assert solver._left(end, goals) < solver._left(start, goals)
    angle = [goal_planner.pose_error(*solver._frames.grasp_pose(0, pose[0, :3], pose[0, 3:]), place, turned)[1]
             for pose in (start, end)]
    assert angle[1] <= angle[0] + 1e-6


def _carry_on(solver, ctrl, side, count):
    """Carry CARRIES' block up 10 cm and then sideways (m, + left) in count 2 cm goals, the real controller ctrl running
    each motion for 2 s; return (each reached goal's (m, rad) left, the last motion, the controller's state)."""
    frames, left, motion = solver._frames, [], None
    snapshot, _ = _carry(solver, *CARRIES[0])
    q = snapshot.measured.copy()

    def state():
        """Return the robot standing level with the arms at the controller's own command."""
        q[UPPER_START:] = ctrl.ik_q
        return RobotState(q=q.copy(), dq=np.zeros(27), quat=np.array([1.0, 0.0, 0.0, 0.0]), gyro=np.zeros(3))

    ctrl.reset(state())
    ctrl.step(state())
    ctrl.ik_q, ctrl.seed_q, ctrl.traj_v[:] = snapshot.joints.copy(), snapshot.joints.copy(), 0.0
    start = solver._hands(snapshot.joints)
    place, turn = frames.grasp_pose(0, start[0, :3], start[0, 3:])
    for shift in ([[0.0, 0.0, 0.02 * k] for k in range(1, 6)] + [[0.0, side * 0.02 * k, 0.1] for k in range(1, 7)])[:count]:
        at = solver._hands(ctrl.ik_q)
        goals = at.copy()
        goals[0] = frames.wrist_goal(0, place + shift, turn)
        try:
            motion = solver.motion(goals, Snapshot(ctrl.ik_q.copy(), at, ctrl.stance_frame(ctrl.last_state), q.copy()),
                                   TOLERANCE, False)
        except GoalRefused:
            continue
        ctrl.request_motion(goals if motion.aims is None else motion.aims, [0], motion.path, motion.dt,
                            **({} if motion.aims is None else {"center_torso": False}))
        for _ in range(200):
            ctrl.step(state())
        end = solver._hands(ctrl.ik_q)
        left.append(goal_planner.pose_error(*frames.grasp_pose(0, end[0, :3], end[0, 3:]), place + shift, turn))
    return left, motion, state


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_chain_of_goals_past_the_wrists_range_does_not_turn_the_hand_on_and_on(trained_solver, side):
    """The held block stays within NEAR_TURN_RAD of the turn asked for however many goals follow, the hand turns no more
    than 0.12 rad further from one to the next, and it does not turn back and forth."""
    ctrl, _ = shipped._controller(arm_range=None)
    left, _, _ = _carry_on(trained_solver, ctrl, side, 11)
    turns = np.array([turn for _, turn in left])
    assert len(turns) >= 5 and turns.max() <= goal_planner.NEAR_TURN_RAD + 0.01
    steps = np.diff(turns)
    assert steps.max() < 0.12
    ways = np.sign(steps[np.abs(steps) > 0.03])
    assert np.count_nonzero(np.diff(ways)) <= 1


def test_the_hand_stays_at_a_pose_at_its_limits(trained_solver):
    """Sent to the nearer pose of a goal out of reach, the controller keeps the pinch point there. Pulling the torso back
    to 0 meanwhile, as for any other goal, takes it away; the next goal pulls again."""
    solver, (ctrl, _) = trained_solver, shipped._controller(arm_range=None)
    _, motion, state = _carry_on(solver, ctrl, -1.0, 7)
    assert motion.aims is not None and not ctrl.center_torso

    def off():
        """Return how far (m) the pinch point is from the nearer pose's."""
        at, to = solver._hands(ctrl.ik_q)[0], motion.aims[0]
        return np.linalg.norm(solver._frames.grasp_pose(0, at[:3], at[3:])[0] - solver._frames.grasp_pose(0, to[:3], to[3:])[0])

    for _ in range(400):
        ctrl.step(state())
    assert off() < 0.002
    ctrl.center_torso = True
    for _ in range(400):
        ctrl.step(state())
    assert off() > 0.004
    ctrl.center_torso = False
    ctrl.request_arm_goal(ctrl.rest_pose)
    assert ctrl.center_torso


def test_the_node_need_not_wait_for_the_solver_process():
    """The planner is there at once and its process loads beside it, so the node commands the robot no later for it; the
    first goal waits for it instead."""
    start = time.monotonic()
    planner = GoalPlanner(_solver_args(), TOLERANCE, lambda text: None)
    try:
        assert time.monotonic() - start < 0.3
        ctrl, _ = shipped._controller()
        snapshot = Snapshot(ctrl.default[UPPER_START:].copy(), ctrl.rest_pose.copy(), STANCE, ctrl.default.copy())
        poses = ctrl.rest_pose.copy()
        poses[0, 2] += 0.08
        assert planner.motion(poses, snapshot, False, time.monotonic() + 60.0, threading.Event()) is not None
    finally:
        planner.shutdown()


def test_a_solver_process_that_cannot_start_is_reported_and_refuses_the_goals():
    """A missing body model: the log says so without a goal, and a goal is refused, never run unchecked."""
    told = []
    arguments = list(_solver_args())
    arguments[2] = "/nowhere.urdf"
    planner = GoalPlanner(tuple(arguments), TOLERANCE, told.append)
    try:
        end = time.monotonic() + 60.0
        while not told and time.monotonic() < end:
            time.sleep(0.05)
        assert "did not start" in told[0]
        snapshot = Snapshot(np.zeros(15), np.zeros((2, 7)), STANCE, np.zeros(27))
        with pytest.raises(GoalRefused):
            planner.motion(np.zeros((2, 7)), snapshot, False, time.monotonic() + 60.0, threading.Event())
    finally:
        planner.shutdown()
