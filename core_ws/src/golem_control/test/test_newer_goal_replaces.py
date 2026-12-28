"""
Check that a newer arm goal replaces the running one without a stop, in both arm nodes.

The rule itself runs on scripted goals; the nodes then run it on a robot that follows at once.
"""

from collections import deque
import threading
import time
from types import SimpleNamespace

from custom_ros_messages.action import GraspFrameTarget
import numpy as np
import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from unitree_hg.msg import LowCmd, LowState
from whole_body_harness import _built, BEST_EFFORT, Rig, wait_for

from golem_control.model.profile import GraspTolerance, load_profile
from golem_control.ros.grasp_server import _QueuedGoal, GoalTurns, GraspTargetServer, REPLACED
from golem_control.ros.upper_node import UpperControlNode

Result = GraspFrameTarget.Result
LEFT, RIGHT, BOTH = (0,), (1,), (0, 1)
STEP = np.array([0.01, 0.0, 0.01])   # m between the goals of a row, 0.05 s apart


class Script:
    """Run GraspTargetServer.step() on goals added by hand, with a search that takes ticks."""

    def __init__(self, search_ticks=2):
        """Start without a goal; each search takes search_ticks ticks."""
        self.server = GraspTargetServer.__new__(GraspTargetServer)
        self.server._lock, self.server._queue = threading.Lock(), deque()
        self.server._active = self.server._next = None
        self.server._tolerance = GraspTolerance(0.01, 0.1, 0.0)
        self.ticks, self.left, self.now = search_ticks, 0, 0.0
        self.started, self.held, self.count = [], [], 0
        self.error = 1.0   # m: every active goal's

    def add(self, arms, timeout=100.0):
        """Queue a goal for arms and return it."""
        self.count += 1
        goal = _QueuedGoal(SimpleNamespace(is_cancel_requested=False),
                           dict.fromkeys(arms), timeout, self.count)
        self.server._queue.append(goal)
        return goal

    def start(self, targets, replaces):
        """Note a goal's start; its search begins."""
        self.started.append((tuple(targets), replaces))
        self.left = self.ticks

    def hold(self, arms):
        """Note that arms are held, which ends the search."""
        self.held.append(tuple(arms))
        self.left = 0

    def tick(self, count=1, refuse=None, broken=False):
        """
        Run count ticks; refuse: why the search that ends in them has no solution.

        broken: whether the search itself failed.
        """
        for _ in range(count):
            self.now += 0.01
            ending = self.left == 1
            self.left = max(0, self.left - 1)
            if ending and refuse and not self.server.refuse_replacement(refuse, not broken):
                self.server.fail_active(refuse, not broken)
            self.server.step(self.now, self.start, lambda _: [(self.error, 0.0)] * 2, self.hold,
                             searching=self.left > 0)


@pytest.mark.parametrize('first, second', [(LEFT, LEFT), (LEFT, BOTH), (BOTH, BOTH)])
def test_a_newer_goal_replaces_the_active_one_once_it_is_solved(first, second):
    """The active goal goes on during the search, then ends as replaced; no arm is held."""
    script = Script()
    old = script.add(first)
    script.tick(5)
    new = script.add(second)
    script.tick(2)
    assert not old.done.is_set() and script.server.replacing
    script.tick()
    assert old.outcome == (Result.REPLACED, REPLACED) and script.server._active is new
    assert script.started == [(first, False), (second, True)] and not script.held
    script.error = 0.0
    script.tick()
    assert new.outcome[0] == Result.REACHED


@pytest.mark.parametrize('first, second', [(LEFT, RIGHT), (BOTH, LEFT)])
def test_a_goal_for_fewer_or_other_arms_waits(first, second):
    """A goal that leaves an arm of the active one without a target starts when that has ended."""
    script = Script()
    old, new = script.add(first), script.add(second)
    script.tick(10)
    assert len(script.started) == 1 and not old.done.is_set()
    script.error = 0.0
    script.tick()
    assert old.outcome[0] == Result.REACHED and not new.done.is_set()
    script.tick()
    assert script.started[-1] == (second, False)


@pytest.mark.parametrize('broken, outcome', [(False, Result.REFUSED), (True, Result.FAILED)])
def test_a_goal_without_a_solution_replaces_nothing(broken, outcome):
    """The goal ends with the reason, REFUSED or as a fault; the active one goes on."""
    script = Script()
    old = script.add(LEFT)
    script.tick(5)
    new = script.add(LEFT)
    script.tick(3, refuse='out of reach', broken=broken)
    assert new.outcome == (outcome, 'out of reach')
    assert not old.done.is_set() and not script.held
    script.error = 0.0
    script.tick()
    assert old.outcome[0] == Result.REACHED


@pytest.mark.parametrize('broken, outcome', [(False, Result.REFUSED), (True, Result.FAILED)])
def test_a_first_goal_without_a_solution_says_whether_its_pose_is_the_reason(broken, outcome):
    """A caller may try another pose after REFUSED, never after a search that broke."""
    script = Script()
    goal = script.add(LEFT)
    script.tick(4, refuse='out of reach', broken=broken)
    assert goal.outcome == (outcome, 'out of reach')


def test_the_running_goal_can_be_canceled_after_a_newer_one_was_refused():
    """SAFETY: its own cancel still stops the arms once a refused goal has left it running."""
    script = Script()
    old = script.add(LEFT)
    script.tick(5)
    new = script.add(LEFT)
    script.tick(3, refuse='out of reach')
    assert new.outcome[0] == Result.REFUSED and not script.held
    old.handle.is_cancel_requested = True
    script.tick()
    assert old.outcome[0] == Result.CANCELED and script.held == [LEFT]


def test_goals_faster_than_the_search_still_move_the_arms():
    """Each search ends before the newest goal's begins; the goals between end as replaced."""
    script = Script(search_ticks=5)
    goals = []
    for _ in range(30):
        goals.append(script.add(LEFT))
        script.tick(2)
    script.tick(12)
    assert 8 <= len(script.started) < 30 and not script.held
    assert all(goal.outcome == (Result.REPLACED, REPLACED) for goal in goals[:-1])
    assert script.server._active is goals[-1]


@pytest.mark.parametrize('ticks', [0, 1, 5])
def test_canceling_the_newest_goal_stops_the_arms(ticks):
    """SAFETY: the cancel holds the arms before, during and after the newest goal's search."""
    script = Script()
    old = script.add(LEFT)
    script.tick(5)
    new = script.add(BOTH)
    script.tick(ticks)
    new.handle.is_cancel_requested = True
    script.tick()
    assert script.held == [BOTH] and new.outcome[0] == Result.CANCELED
    assert old.outcome == (Result.REPLACED, REPLACED)
    script.tick(10)
    assert not script.server.busy and len(script.started) == (1 if ticks == 0 else 2)


def test_canceling_a_goal_that_a_newer_one_follows_does_not_stop_the_arms():
    """A waiting or searched goal whose cancel comes after a newer one just ends."""
    script = Script(search_ticks=4)
    script.add(LEFT)
    script.tick(6)
    searched = script.add(LEFT)
    script.tick(1)
    waiting, newest = script.add(LEFT), script.add(LEFT)
    searched.handle.is_cancel_requested = waiting.handle.is_cancel_requested = True
    script.tick(6)
    assert searched.outcome[0] == waiting.outcome[0] == Result.CANCELED
    assert not script.held and script.server._active is newest


def test_canceling_every_goal_stops_the_arms_once():
    """The active goal's cancel holds the arms; the newer one, canceled too, never starts."""
    script = Script()
    old = script.add(LEFT)
    script.tick(5)
    new = script.add(LEFT)
    script.tick()
    old.handle.is_cancel_requested = new.handle.is_cancel_requested = True
    script.tick(5)
    assert script.held and old.done.is_set() and new.outcome[0] == Result.CANCELED
    assert not script.server.busy and len(script.started) == 2


def test_a_goal_reached_during_the_next_ones_search_hands_over():
    """The active goal ends reached, and the search for the newer one goes on."""
    script = Script(search_ticks=5)
    old = script.add(LEFT)
    script.tick(7)
    new = script.add(LEFT)
    script.tick()
    script.error = 0.0
    script.tick()
    assert old.outcome[0] == Result.REACHED and script.server._active is new
    script.error = 1.0
    script.tick(10)
    assert not new.done.is_set() and not script.held
    assert script.started == [(LEFT, False), (LEFT, True)]


@pytest.mark.parametrize('refuse', [None, 'out of reach'])
def test_a_timeout_during_the_next_ones_search_waits_for_its_answer(refuse):
    """The next goal takes over without a stop; without a solution the arms are held then."""
    script = Script(search_ticks=5)
    old = script.add(LEFT, timeout=0.09)
    script.tick(7)
    new = script.add(LEFT)
    script.tick(5)
    assert script.now > old.deadline and not old.done.is_set() and not script.held
    script.tick(1, refuse=refuse)
    if refuse is None:
        assert old.outcome == (Result.REPLACED, REPLACED) and not script.held
    else:
        assert new.outcome == (Result.REFUSED, refuse) and script.held == [LEFT]
        assert old.outcome[0] == Result.NOT_REACHED and 'timed out' in old.outcome[1]


def test_turns_of_waiting_threads():
    """A newer goal ends a waiting one at once and runs before others; the rest keep order."""
    turns, ran = GoalTurns(), []
    release = {name: threading.Event() for name in ('first', 'right', 'old', 'new')}

    def goal(name, arms):
        """Take one turn, noting when it starts or that it was replaced."""
        if not turns.begin(arms):
            ran.append(f'{name} replaced')
            return
        ran.append(name)
        release[name].wait(5.0)
        turns.end()

    threads = []
    for name, arms in (('first', LEFT), ('right', RIGHT), ('old', LEFT), ('new', LEFT)):
        threads.append(threading.Thread(target=goal, args=(name, arms), daemon=True))
        threads[-1].start()
        time.sleep(0.05)
        assert name == 'new' or turns.replaced() == (name == 'old')
    assert ran == ['first', 'old replaced'] and turns.replaced()
    for event in release.values():
        event.set()
    for thread in threads:
        thread.join(5.0)
    assert ran == ['first', 'old replaced', 'new', 'right']


class SplitRig:
    """Run UpperControlNode beside a robot whose joints follow the commands at once."""

    def __init__(self):
        """Start the node without its startup moves."""
        self.context = rclpy.Context()
        rclpy.init(context=self.context, domain_id=97)
        self.slots = list(load_profile('h12').upper_slots)
        self.q, self.start = np.zeros(27), time.monotonic()
        self.blocked = lambda q: False   # whether something stops the joints short of q
        self.torque_moves = False   # whether the hold's torque bias moves the joints, as motors do
        self.node = UpperControlNode(init=False, context=self.context, parameter_overrides=[
            Parameter('robot', value='h12'), Parameter('config', value='safety_split')])
        self.plant = rclpy.create_node('split_plant', context=self.context)
        self.state = self.plant.create_publisher(LowState, '/lowstate', BEST_EFFORT)
        self.relay = self.plant.create_publisher(LowCmd, '/lowcmd', BEST_EFFORT)
        self.plant.create_subscription(LowCmd, '/safety/lowcmd_upper_in', self._on_command, 10)
        self.plant.create_timer(0.004, self._send_state)
        self._goals = ActionClient(self.plant, GraspFrameTarget, '/grasp_frame_target')
        self.executor = MultiThreadedExecutor(num_threads=8, context=self.context)
        self.executor.add_node(self.node)
        self.executor.add_node(self.plant)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        self.node.start()

    def _on_command(self, msg):
        """Follow the command unless blocked, and relay it as golem_safety does."""
        q = self.q.copy()
        for slot in self.slots:
            if msg.motor_cmd[slot].mode == 1:
                q[slot] = msg.motor_cmd[slot].q
        if self.torque_moves:
            ctrl = self.node.controller
            q[self.slots] += (ctrl._tau_bias / np.where(ctrl._kp > 0.0, ctrl._kp, np.inf)
                              )[self.slots]
        # the joints go as far of the way as nothing blocks them
        for share in (1.0, 0.5, 0.2, 0.05):
            there = self.q + share * (q - self.q)
            if not self.blocked(there):
                self.q = there
                break
        self.relay.publish(msg)

    def _send_state(self):
        """Publish the joints."""
        msg = LowState()
        msg.tick, msg.mode_machine = int((time.monotonic() - self.start) * 1e3), 6
        for slot, value in enumerate(self.q):
            msg.motor_state[slot].q = float(value)
        msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        self.state.publish(msg)

    grasp_pose, send_goal = Rig.grasp_pose, Rig.send_goal

    def close(self):
        """Stop the node and the plant."""
        self.node.shutdown()
        self.executor.shutdown()
        self.thread.join(timeout=3.0)
        self.node.destroy_node()
        self.plant.destroy_node()
        rclpy.shutdown(context=self.context)


@pytest.fixture(params=['split', 'whole body'])
def rig(request, torch_threads):
    """Yield a running arm node of each kind."""
    if request.param == 'split':
        rig = SplitRig()
    else:
        rig = Rig()
        rig.follow = True
        rig.engage()
    yield rig
    rig.close()


def ended(future, timeout=10.0):
    """Return a goal's (outcome, message)."""
    assert wait_for(future.done, timeout)
    return future.result().result.outcome, future.result().result.message


def test_a_row_of_goals_moves_the_hand_without_a_stop(rig):
    """Twenty goals in 1 s: none is refused, the hand never rests, the last is reached."""
    pos, quat = rig.grasp_pose(0)
    path, futures, sending = [], [], True

    def watch():
        """Note the left hand's position every 20 ms."""
        while sending:
            path.append(rig.grasp_pose(0)[0])
            time.sleep(0.02)

    watcher = threading.Thread(target=watch, daemon=True)
    for i in range(1, 21):
        futures.append(rig.send_goal(0, pos + i * STEP, quat, timeout=8.0)[1])
        if i == 5:
            watcher.start()
        time.sleep(0.05)
    sending = False
    watcher.join()
    for future in futures[:-1]:
        assert ended(future) == (Result.REPLACED, REPLACED)
    assert ended(futures[-1])[0] == Result.REACHED
    path = np.array(path)
    speeds = np.linalg.norm(path[5:] - path[:-5], axis=1) / 0.1
    print('hand speed over 0.1 s, m/s:', speeds.min(), np.median(speeds), speeds.max())
    assert speeds.min() > 0.3 * np.median(speeds) and np.median(speeds) > 0.03


def test_a_reached_goal_is_still_approached(rig):
    """REACHED comes within the tolerance; 1.5 s later the hand is nearer to the pose."""
    pos, quat = rig.grasp_pose(0)
    goal = pos + 10 * STEP
    assert ended(rig.send_goal(0, goal, quat, timeout=8.0)[1])[0] == Result.REACHED
    then = np.linalg.norm(rig.grasp_pose(0)[0] - goal)
    time.sleep(1.5)
    rest = np.linalg.norm(rig.grasp_pose(0)[0] - goal)
    print(f'{then * 1e3:.1f} mm off when reached, {rest * 1e3:.1f} mm at rest')
    assert then < 0.015 and rest < 0.005


@pytest.fixture
def split_rig(torch_threads):
    """Yield a running split arm node."""
    rig = SplitRig()
    yield rig
    rig.close()


def test_a_hand_blocked_within_the_tolerance_does_not_press_harder(split_rig):
    """
    SAFETY: something 10 mm short of a reached goal is pressed with a bounded torque.

    No cancel reaches the arm any more then. When it goes away the hand does not spring past the
    goal; it may stay short of it, as the hold goes on limiting joints it saw blocked.
    """
    rig, ctrl = split_rig, split_rig.node.controller
    start, quat = rig.grasp_pose(0)
    goal, way = start + 10 * STEP, STEP / np.linalg.norm(STEP)
    rig.torque_moves = True

    def offset(q):
        """Return the left grasp frame of joints q from the goal, m."""
        return _built('test').grasp_poses(q)[0][0] - goal

    rig.blocked = lambda q: np.linalg.norm(offset(q)) < 0.010
    outcome, message = ended(rig.send_goal(0, goal, quat, timeout=8.0)[1])
    assert outcome == Result.REACHED, message
    kp = np.where(ctrl._kp > 0.0, ctrl._kp, np.inf)
    pressed = []
    for _ in range(12):
        time.sleep(0.5)
        pressed.append(float(np.max(np.abs(ctrl._tau_bias / kp))))
    print('torque bias over kp, rad:', np.round(pressed, 4).tolist())
    # an integral that is not stopped would reach about 0.15
    assert max(pressed) < 0.05 and pressed[-1] < pressed[3] + 0.002
    ahead = []
    rig.blocked = lambda q: ahead.append(float(offset(q) @ way)) or False
    time.sleep(3.0)
    print(f'past the goal when let go: {max(ahead) * 1e3:.1f} mm, then {ahead[-1] * 1e3:.1f} mm')
    assert max(ahead) < 0.003 and abs(ahead[-1]) < 0.010


def test_a_goal_at_the_measured_pose_stops_a_reached_arm(split_rig):
    """SAFETY: with no goal left to cancel, a skill stops the arm this way."""
    rig = split_rig
    start, quat = rig.grasp_pose(0)
    assert ended(rig.send_goal(0, start + 12 * STEP, quat, timeout=8.0)[1])[0] == Result.REACHED
    here, turned = rig.grasp_pose(0)
    assert ended(rig.send_goal(0, here, turned, timeout=8.0)[1])[0] == Result.REACHED
    time.sleep(1.0)
    assert np.linalg.norm(rig.grasp_pose(0)[0] - here) < 0.003


def test_a_refused_goal_leaves_the_running_one(rig):
    """A goal that is not finite, or out of the whole body's reach, fails; the first is reached."""
    pos, quat = rig.grasp_pose(0)
    _, first = rig.send_goal(0, pos + 8 * STEP, quat, timeout=8.0)
    _, bad = rig.send_goal(0, [np.nan, 0.0, 0.0], quat)
    assert ended(bad)[0] == Result.FAILED
    if isinstance(rig, Rig):
        _, far = rig.send_goal(0, pos + [2.0, 0.0, 0.0], quat)
        outcome, message = ended(far)
        assert outcome == Result.REFUSED and 'no solution' in message
    assert ended(first)[0] == Result.REACHED


def test_a_cancel_stops_the_arm_and_an_old_goals_does_not(rig):
    """The replaced goal's cancel changes nothing; the newest one's stops the hand short."""
    pos, quat = rig.grasp_pose(0)
    old, first = rig.send_goal(0, pos + 4 * STEP, quat, timeout=8.0)
    time.sleep(0.2)
    new, second = rig.send_goal(0, pos + 18 * STEP, quat, timeout=8.0)
    assert ended(first) == (Result.REPLACED, REPLACED)
    old.cancel_goal_async()
    time.sleep(0.1)
    assert not second.done()
    new.cancel_goal_async()
    assert ended(second)[0] == Result.CANCELED
    time.sleep(0.3)
    stopped = rig.grasp_pose(0)[0]
    time.sleep(0.3)
    assert np.linalg.norm(rig.grasp_pose(0)[0] - stopped) < 0.003
    assert np.linalg.norm(stopped - pos - 18 * STEP) > 0.05
