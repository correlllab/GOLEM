"""
Check lowerbody_controller_node in one process, against fake publishers on a test domain.

A helper node stands in for the rest of the robot: /lowstate from an upright H1-2 whose
legs stand near the policy's pre-pose and whose tick counts ms of the wall clock (the
node's clock here), golem_safety's /safety/heartbeat, the arm controller's
/safety/lowcmd_upper_in, the arm controller's /left_grasp_frame_pose and the sim's band toggle,
served under a name of the test's own (TOGGLE_REMAP). The node runs ALMI, its runner
wrapped to record every step and reset, in a MultiThreadedExecutor as main() spins it.
Under use_sim_time a SimClock publishes /clock at other speeds than the wall clock's.
Needs the package, golem_safety and torch installed.
"""

import os
import threading
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
import golem_lowerbody_rl.node as node_module
from golem_lowerbody_rl.imu import apply_trim, IDENTITY, trim_quaternion
from golem_lowerbody_rl.node import LowerBodyControllerNode, main, make_executor
from golem_lowerbody_rl.policy import PolicyRunner
from golem_lowerbody_rl.profile import load_profile
from golem_lowerbody_rl.run_config import load_run_config
from golem_lowerbody_rl.supervisor import Phase
import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState
import yaml

# the shell's ROS_DOMAIN_ID, but never 0 (the real robot) or 1 (the sim): 97 then
_SHELL_DOMAIN = int(os.environ.get('ROS_DOMAIN_ID') or 0)
TEST_DOMAIN = _SHELL_DOMAIN if _SHELL_DOMAIN > 1 else 97
# other tests on the domain may serve /elastic_band/toggle too
TOGGLE_REMAP = '/elastic_band/toggle:=/test_lowerbody_node/toggle'
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
# s of wall time: the 2 s ramp, the settle and 1 s of steady /lowstate, with margin
START_TIMEOUT = 10.0
# s a held step waits at most for the test to let it go
HOLD_TIMEOUT = 1.0


class WatchedRunner(PolicyRunner):
    """Run the policy, record every step and reset, and count a reset that lands mid-step."""

    def __init__(self, *args, **kwargs):
        """Build the policy and empty records."""
        super().__init__(*args, **kwargs)
        self.inputs = []
        self.outputs = []
        self.resets = []  # each reset's seed command (None: re-seed from the last)
        self.overlaps = 0
        self._stepping = False
        # hold(): the next step sets held and waits inside the step until release is set
        self.held = threading.Event()
        self.release = threading.Event()
        self._hold = False

    def hold(self):
        """Make the next step wait, mid-step, until release is set."""
        self.held.clear()
        self.release.clear()
        self._hold = True

    def step(self, inp):
        """Step the policy; a held step waits inside the step first."""
        self._stepping = True
        try:
            if self._hold:
                self._hold = False
                self.held.set()
                self.release.wait(HOLD_TIMEOUT)
            out = super().step(inp)
        finally:
            self._stepping = False
        self.inputs.append(inp)
        self.outputs.append(out)
        return out

    def reset(self, seed_cmd=None):
        """Reset the policy; count it when a step is in progress."""
        if self._stepping:
            self.overlaps += 1
        self.resets.append(None if seed_cmd is None else np.asarray(seed_cmd).tolist())
        super().reset(seed_cmd)


class RecordingNode(LowerBodyControllerNode):
    """The node, its log lines kept in records."""

    def __init__(self, records, **kwargs):
        """Keep records, then build the node."""
        self.records = records
        super().__init__(**kwargs)

    def _log(self, level, message):
        """Record the line, then log it."""
        self.records.append((level, message))
        super()._log(level, message)


class HeldToggle:
    """Stand in for the node's toggle client: there at once, and the test answers the call."""

    def __init__(self):
        """Record no call yet."""
        self.calls = 0
        self.done_callback = None

    def service_is_ready(self):
        """Return that the toggle is there."""
        return True

    def call_async(self, _request):
        """Count the call; return a future whose done callback the test runs."""
        self.calls += 1
        return self

    def add_done_callback(self, callback):
        """Keep the node's reply callback."""
        self.done_callback = callback

    def result(self):
        """Return the toggle's answer: the band is off."""
        return Trigger.Response(success=True, message='disabled')


class Robot:
    """Stand in for the robot and the other nodes: publish what the node reads, record it."""

    def __init__(self, context, legs_q):
        """Create the helper node's publishers, subscriptions and timers."""
        self.node = rclpy.create_node('test_lowerbody_robot', context=context)
        profile = load_profile('h12')
        self.q = np.zeros(len(profile.body_joints))
        self.q[profile.slots(profile.legs)] = legs_q
        self.heartbeat = False
        self.state = True
        self.upper = True
        self.arm_pose = True
        self.cmd = None
        self.lower = []  # (monotonic s, LowCmd) of /safety/lowcmd_lower_in
        self.toggle_calls = []
        self._t0 = time.monotonic()
        self._state = self.node.create_publisher(
            LowState, '/lowstate', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self._beat = self.node.create_publisher(Bool, '/safety/heartbeat', 10)
        self._upper = self.node.create_publisher(LowCmd, '/safety/lowcmd_upper_in', 1)
        self._arm_pose = self.node.create_publisher(PoseStamped, '/left_grasp_frame_pose', 10)
        self._cmd = self.node.create_publisher(Twist, '/cmd_vel', 10)
        self.node.create_subscription(LowCmd, '/safety/lowcmd_lower_in',
                                      lambda m: self.lower.append((time.monotonic(), m)), 10)
        self.node.create_timer(0.004, self._publish_state)
        self.node.create_timer(0.02, self._publish_inputs)
        self.node.create_timer(0.1, self._publish_beat)

    def _publish_state(self):
        """Publish /lowstate while state is on: upright, legs at q, the tick in ms of wall time."""
        if not self.state:
            return
        msg = LowState()
        msg.tick = int((time.monotonic() - self._t0) * 1000.0) & 0xFFFFFFFF
        msg.mode_machine = 6
        for slot, value in enumerate(self.q):
            msg.motor_state[slot].q = float(value)
        msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        self._state.publish(msg)

    def _publish_inputs(self):
        """Publish the arm controller's command, /left_grasp_frame_pose and /cmd_vel as set."""
        if self.upper:
            self._upper.publish(LowCmd())
        if self.arm_pose:
            self._arm_pose.publish(PoseStamped())
        if self.cmd is not None:
            twist = Twist()
            twist.linear.x, twist.linear.y, twist.angular.z = self.cmd
            self._cmd.publish(twist)

    def _publish_beat(self):
        """Publish golem_safety's heartbeat when on."""
        if self.heartbeat:
            self._beat.publish(Bool(data=True))

    def serve_toggle(self, success, message):
        """Serve /elastic_band/toggle (remapped), answering success and message."""
        def serve(_request, response):
            self.toggle_calls.append(time.monotonic())
            response.success, response.message = success, message
            return response
        self.node.create_service(Trigger, '/elastic_band/toggle', serve)

    def latest_policy(self, timeout=2.0):
        """Return /lowerbody/active_policy as a subscriber that joins now gets it."""
        got = []
        sub = self.node.create_subscription(String, '/lowerbody/active_policy',
                                            lambda m: got.append(m.data), LATCHED)
        try:
            _wait(lambda: got, timeout)
        finally:
            self.node.destroy_subscription(sub)
        return got[-1] if got else None


class SimClock:
    """Publish /clock in 2 ms steps of sim time at rate sim s per wall s, from start()."""

    STEP_S = 0.002

    def __init__(self, context, rate):
        """Create the node and its thread; nothing is published before start()."""
        self.node = rclpy.create_node('test_lowerbody_sim_clock', context=context)
        self._pub = self.node.create_publisher(Clock, '/clock', 10)
        self.rate = rate
        self._t_ns = 100 * 10**9
        self.running = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        """Publish a step every STEP_S / rate s of wall time while running."""
        msg = Clock()
        next_at = time.monotonic()
        while not self._stop.is_set():
            if self.running.is_set():
                self._t_ns += int(self.STEP_S * 1e9)
                msg.clock.sec, msg.clock.nanosec = divmod(self._t_ns, 10**9)
                self._pub.publish(msg)
            next_at += self.STEP_S / self.rate
            time.sleep(max(0.0, next_at - time.monotonic()))

    def close(self):
        """Stop the thread and destroy the node."""
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.node.destroy_node()


def _wait(condition, timeout):
    """Poll condition until it holds or timeout s pass; return whether it held."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


def _unattended_sim(directory):
    """Write the H1-2's sim run config with startup.wait_for_confirm false; return its path."""
    path = os.path.join(get_package_share_directory('golem_lowerbody_rl'), 'config', 'h12',
                        'sim.yaml')
    with open(path, encoding='utf-8') as source:
        raw = yaml.safe_load(source)
    raw['startup']['wait_for_confirm'] = False
    os.makedirs(os.path.join(str(directory), 'config', 'h12'), exist_ok=True)
    target = os.path.join(str(directory), 'config', 'h12', 'sim.yaml')
    with open(target, 'w', encoding='utf-8') as sink:
        yaml.safe_dump(raw, sink)
    return target


@pytest.fixture
def rig(monkeypatch, tmp_path):
    """
    Return a function that starts the node and the fake robot, both spinning.

    start(config, policy='almi') -> (node, robot); everything is torn down after the test.
    """
    monkeypatch.setattr(node_module, 'PolicyRunner', WatchedRunner)
    context = rclpy.Context()
    rclpy.init(args=['--ros-args', '-r', TOGGLE_REMAP], context=context,
               domain_id=TEST_DOMAIN)
    spinning = []
    clocks = []

    def start(config, policy='almi', overrides=(), clock_rate=None):
        """
        Start the node on config and policy (and overrides), and the fake robot beside it.

        config 'sim' is the H1-2's sim run config without the operator's confirm, so the
        policy starts unattended once ready.

        clock_rate: run the node with use_sim_time, and return (node, robot, SimClock) with
        the sim clock at that rate, not yet publishing.
        """
        if clock_rate is not None:
            overrides = [*overrides, Parameter('use_sim_time', value=True)]
        if config == 'sim':
            config = _unattended_sim(tmp_path)
        node = RecordingNode([], context=context, parameter_overrides=[
            Parameter('robot', value='h12'), Parameter('config', value=config),
            Parameter('policy', value=policy), *overrides])
        # the legs stand 0.05 rad from the pre-pose: the ramp starts where they are
        robot = Robot(context, node.runner.prepose + 0.05)
        robot_executor = SingleThreadedExecutor(context=context)
        robot_executor.add_node(robot.node)
        for spun, executor in ((node, make_executor(node, context=context)),
                               (robot.node, robot_executor)):
            thread = threading.Thread(target=executor.spin, daemon=True)
            thread.start()
            spinning.append((spun, executor, thread))
        if clock_rate is None:
            return node, robot
        clock = SimClock(context, clock_rate)
        clocks.append(clock)
        return node, robot, clock

    yield start
    for clock in clocks:
        clock.close()
    for spun, executor, thread in spinning:
        executor.shutdown()
        thread.join(timeout=5.0)
        spun.destroy_node()
    rclpy.shutdown(context=context)


def _running(node, robot):
    """Turn the heartbeat on and wait until the policy runs."""
    robot.heartbeat = True
    assert _wait(lambda: node.supervisor.phase is Phase.RUNNING, START_TIMEOUT), (
        node.supervisor.phase, node.supervisor.wait_reason, node.records[-5:])


def _legs(msg, slots):
    """Return a LowCmd's leg (q, kp, kd, mode, dq, tau) arrays in leg order."""
    cmds = [msg.motor_cmd[slot] for slot in slots]
    return tuple(np.array([getattr(c, field) for c in cmds])
                 for field in ('q', 'kp', 'kd', 'mode', 'dq', 'tau'))


def test_publishes_nothing_before_the_first_true_heartbeat(rig):
    """Silent without golem_safety's beat; the first command is the measured legs."""
    node, robot = rig('sim')
    loaded = [m for _, m in node.records if m.startswith('loaded run config ')]
    assert len(loaded) == 1 and loaded[0].endswith('policies/almi.yaml'), node.records
    assert 'config/h12/sim.yaml and policy ' in loaded[0]
    time.sleep(1.5)
    assert robot.lower == []
    assert node.supervisor.phase is Phase.WAITING
    robot.heartbeat = True
    assert _wait(lambda: robot.lower, 3.0)
    slots = load_profile('h12').slots(load_profile('h12').legs)
    q, *_ = _legs(robot.lower[0][1], slots)
    # ramp step 0 is where the legs are
    np.testing.assert_allclose(q, robot.q[slots], atol=1e-6)


def test_sim_time_takes_no_lowstate_before_the_first_clock(rig):
    """Under use_sim_time no /lowstate is taken before the first /clock; the legs start after."""
    node, robot, clock = rig('sim', clock_rate=1.0)
    robot.heartbeat = True
    time.sleep(1.0)
    assert robot.lower == [] and node.supervisor.phase is Phase.WAITING
    assert [m for _, m in node.records if m.startswith('waiting for the first /clock')]
    clock.running.set()
    assert _wait(lambda: robot.lower, 3.0)


def test_sim_time_state_gap_counts_sim_time(rig):
    """Under use_sim_time a /lowstate gap is s of sim time: 0.6 s of wall time at 1/8 is 0.075."""
    node, robot, clock = rig('sim', clock_rate=0.125)
    clock.running.set()
    robot.heartbeat = True
    assert _wait(lambda: node.supervisor.phase in (Phase.RAMPING, Phase.HOLDING), 10.0)
    robot.state = False
    time.sleep(0.6)
    robot.state = True
    time.sleep(0.3)
    assert node.supervisor.fault is None, node.supervisor.fault
    # max_state_gap is 0.25 s of sim time: 2 s of wall time
    robot.state = False
    stopped = time.monotonic()
    assert _wait(lambda: node.supervisor.phase is Phase.FAULTED, 5.0)
    assert time.monotonic() - stopped > 1.5
    assert node.supervisor.fault.startswith('/lowstate stale'), node.supervisor.fault


def test_sim_time_heartbeat_silence_counts_steady_time(rig):
    """SAFETY: under use_sim_time, with /clock stopped, a silent heartbeat still stops the legs."""
    node, robot, clock = rig('sim', clock_rate=1.0)
    clock.running.set()
    robot.heartbeat = True
    assert _wait(lambda: node.supervisor.phase in (Phase.RAMPING, Phase.HOLDING), 5.0)
    clock.running.clear()
    time.sleep(0.1)
    robot.heartbeat = False
    stopped = time.monotonic()
    assert _wait(lambda: node.supervisor.phase is Phase.FAULTED, 3.0)
    assert 0.4 < time.monotonic() - stopped < 1.0
    assert node.supervisor.fault.startswith('no /safety/heartbeat'), node.supervisor.fault


def test_walks_on_cmd_vel_with_the_policy_targets(rig):
    """Running, the node hands the policy /cmd_vel and publishes exactly its targets."""
    node, robot = rig('sim')
    _running(node, robot)
    # a velocity first sent within commands.timeout of the start is ignored
    time.sleep(0.6)
    robot.cmd = (0.5, 0.0, 0.0)
    runner = node.runner
    assert _wait(lambda: any(inp.cmd[0] == 0.5 for inp in runner.inputs), 3.0)
    time.sleep(0.5)
    robot.cmd = None
    profile = load_profile('h12')
    slots = profile.slots(profile.legs)
    targets = {tuple(out.q.tolist()) for out in list(runner.outputs)}
    recent = [msg for _, msg in robot.lower[-10:]]
    assert len(recent) == 10
    for msg in recent:
        q, kp, kd, mode, dq, tau = _legs(msg, slots)
        assert tuple(q.astype(np.float32).tolist()) in targets
        np.testing.assert_allclose(kp, runner.kp, rtol=1e-6)
        np.testing.assert_allclose(kd, runner.kd, rtol=1e-6)
        assert np.all(mode == 1) and not np.any(dq) and not np.any(tau)
        assert (msg.mode_machine, msg.mode_pr) == (profile.mode_machine, profile.mode_pr)
    # the processed command is the policy's: ALMI's gain and smoothing move it off zero
    assert runner.command[0] > 0.0


def test_band_reset_is_serialised_with_steps(rig):
    """A band reply that lands mid-step resets the policy once, after that step."""
    node, robot = rig('sim')
    toggle = HeldToggle()
    node._band_client = toggle
    _running(node, robot)
    assert _wait(lambda: toggle.done_callback is not None, 3.0)
    runner = node.runner
    runner.hold()
    assert runner.held.wait(2.0)
    # the reply arrives on another thread while the step is in progress
    reply = threading.Thread(target=toggle.done_callback, args=(toggle,))
    reply.start()
    time.sleep(0.1)
    resets_mid_step = list(runner.resets)
    runner.release.set()
    reply.join(timeout=2.0)
    assert not reply.is_alive()
    time.sleep(0.2)
    # the engage reset and then the band release's, both from zero velocity
    assert resets_mid_step == [[0.0, 0.0, 0.0]]
    assert runner.resets == [[0.0, 0.0, 0.0]] * 2
    assert runner.overlaps == 0
    assert toggle.calls == 1
    released = [m for _, m in node.records if m.startswith('elastic band released')]
    assert released == ['elastic band released (/elastic_band/toggle: disabled): the policy '
                        'restarts from an empty history']
    assert node.supervisor.phase is Phase.RUNNING


def test_band_released_through_the_toggle_once_it_is_there(rig):
    """Due with no toggle service: one warning; once it is there, one call releases the band."""
    node, robot = rig('sim')
    _running(node, robot)
    assert _wait(lambda: any('not there yet' in m for _, m in node.records), 3.0)
    robot.serve_toggle(True, 'disabled')
    assert _wait(lambda: any(m.startswith('elastic band released') for _, m in node.records),
                 5.0), node.records[-5:]
    time.sleep(1.0)
    assert len(robot.toggle_calls) == 1
    # the engage reset, then the band release's, both from zero velocity
    assert node.runner.resets == [[0.0, 0.0, 0.0]] * 2
    assert sum('not there yet' in m for _, m in node.records) == 1
    assert node.supervisor.phase is Phase.RUNNING


@pytest.mark.parametrize('success, message, level, text', [
    (False, 'nope', 'error', 'elastic band release failed: the service answered "nope"'),
    (True, 'enabled', 'warn', '/elastic_band/toggle answered "enabled"'),
])
def test_band_reply_that_is_no_release_is_final(rig, success, message, level, text):
    """A failed toggle, or one that put the band on, is logged once and never called again."""
    node, robot = rig('sim')
    robot.serve_toggle(success, message)
    _running(node, robot)
    assert _wait(lambda: any(m.startswith(text) for _, m in node.records), 5.0)
    time.sleep(1.0)
    assert len(robot.toggle_calls) == 1
    assert [lvl for lvl, m in node.records if m.startswith(text)] == [level]
    # no band-release reset
    assert node.runner.resets == [[0.0, 0.0, 0.0]]


def test_active_policy_is_latched(rig):
    """A late subscriber gets idle before the policy runs and its name once it does."""
    node, robot = rig('sim')
    assert robot.latest_policy() == 'idle'
    _running(node, robot)
    assert _wait(lambda: robot.latest_policy(0.5) == 'almi', 3.0)


def test_confirm_service(rig):
    """The real run config starts the policy only on a confirm while holding and ready."""
    node, robot = rig('real')
    client = robot.node.create_client(Trigger, '/lowerbody/confirm_engage')
    assert client.wait_for_service(timeout_sec=5.0)

    def call():
        future = client.call_async(Trigger.Request())
        assert _wait(future.done, 5.0)
        return future.result()

    refused = call()
    assert not refused.success and refused.message.startswith('refused: the node is waiting')
    robot.heartbeat = True
    assert _wait(lambda: node.supervisor.wait_reason == 'the operator has not confirmed yet',
                 START_TIMEOUT), (node.supervisor.phase, node.supervisor.wait_reason)
    assert node.supervisor.phase is Phase.HOLDING
    assert robot.latest_policy() == 'idle'
    accepted = call()
    assert accepted.success, accepted.message
    assert node.supervisor.phase is Phase.RUNNING
    assert _wait(lambda: robot.latest_policy(0.5) == 'almi', 3.0)
    again = call()
    assert not again.success and again.message.startswith('refused: the node is running')
    assert any(m.startswith('/lowerbody/confirm_engage: confirmed') for _, m in node.records)


def test_imu_trim_is_live_and_bounded(rig):
    """A start-up override and a later set are applied to /lowstate; over 15 deg is refused."""
    node, robot = rig('real', overrides=[Parameter('imu_trim_pitch_deg', value=-3.0)])
    trim = [node.get_parameter(f'imu_trim_{axis}_deg').value
            for axis in ('roll', 'pitch', 'yaw')]
    # roll and yaw from the run config, pitch from the override
    roll, _, yaw = load_run_config('h12', 'real').imu_trim_deg
    assert trim == [roll, -3.0, yaw]
    seen = []
    on_state = node.supervisor.on_state

    def record(sample, now, node_t, steady):
        """Keep the quaternion the supervisor gets, then hand the sample on."""
        seen.append(np.array(sample.quat_wxyz))
        return on_state(sample, now, node_t, steady)
    node.supervisor.on_state = record

    def applied():
        """Return the newest quaternion the supervisor got."""
        count = len(seen)
        assert _wait(lambda: len(seen) > count + 1, 2.0)
        return seen[-1]

    # the fake robot reads level: what the supervisor gets is the trim alone
    np.testing.assert_allclose(applied(), apply_trim(IDENTITY, trim_quaternion(roll, -3.0, yaw)),
                               atol=1e-7)
    (result,) = node.set_parameters([Parameter('imu_trim_pitch_deg', value=20.0)])
    assert not result.successful
    (result,) = node.set_parameters([Parameter('imu_trim_roll_deg', value=1.0)])
    assert result.successful
    assert any('IMU trim' in m and '+1.000' in m and '-3.000' in m for _, m in node.records)
    np.testing.assert_allclose(applied(), apply_trim(IDENTITY, trim_quaternion(1.0, -3.0, yaw)),
                               atol=1e-7)


def test_out_of_range_trim_override_does_not_start(monkeypatch):
    """main() refuses a trim override over 15 deg with "not starting", exit status 1."""
    # main() joins the shell's domain: the test's, never 0
    monkeypatch.setenv('ROS_DOMAIN_ID', str(TEST_DOMAIN))
    assert main(['--ros-args', '-p', 'robot:=h12', '-p', 'config:=real',
                 '-p', 'imu_trim_pitch_deg:=20.0']) == 1


def test_main_lets_no_log_line_wait_for_the_terminal(monkeypatch):
    """The leg node stops waiting for its terminal before ROS starts, so a pause cannot stop it."""
    calls = []

    def init(**_):
        calls.append('init')
        raise RuntimeError('far enough')

    monkeypatch.setattr(node_module, 'never_wait_for_terminal', lambda: calls.append('console'))
    monkeypatch.setattr(rclpy, 'init', init)
    with pytest.raises(RuntimeError, match='far enough'):
        main([])
    assert calls == ['console', 'init']
