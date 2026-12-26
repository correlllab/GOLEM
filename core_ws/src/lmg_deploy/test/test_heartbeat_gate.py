"""Test that marl_deploy_node commands nothing until golem_safety's first true /safety/heartbeat.

    ROS_DOMAIN_ID=<not 0> python -m pytest test/test_heartbeat_gate.py

A real node runs with the shipped H1-2 policy (policies/h12/) and the H1-2 URDF beside a test node that
plays /lowstate and the heartbeat and records what reaches the safety layer's inputs.
The test publishes on the DDS domain, so it is skipped on domain 0 (the real robots' bus).
"""

import os
import threading
import time

import numpy as np
import pytest
import rclpy
import yaml
from rclpy.executors import SingleThreadedExecutor
from custom_ros_messages.srv import PlanArmTrajectory
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState

from lmg_deploy import marl_deploy_node
from lmg_deploy.marl_deploy_node import MarlDeployNode
from lmg_deploy.policy_key import policy_key

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY = os.path.join(HERE, "..", "policies", "h12", "h12.yaml")
URDF = os.environ.get(
    "H12_URDF", os.path.join(HERE, "..", "..", "..", "..", "CL_Assets", "ros_assets", "h1_2_magpie.urdf"))
H12_MODE_MACHINE = 6
LOWSTATE_HZ = 100.0
BEAT_HZ = 10.0


class Rig:
    """Hold the node under test, a plant publishing /lowstate and the heartbeat, and recorders."""

    def __init__(self, *parameters):
        """Start the node, with more parameters ("name:=value"), and the plant on one executor."""
        rclpy.init(args=["--ros-args", "-p", f"config:={POLICY}", "-p", f"urdf_path:={URDF}",
                         "-p", "disable_elastic_band:=false", *(x for p in parameters for x in ("-p", p))])
        self.node = MarlDeployNode()
        self.plant = rclpy.create_node("heartbeat_gate_plant")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.plant)
        self.lower: list[LowCmd] = []
        self.upper: list[LowCmd] = []
        self.states: list[str] = []
        best_effort = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.plant.create_subscription(LowCmd, "/safety/lowcmd_lower_in", self.lower.append, 10)
        self.plant.create_subscription(LowCmd, "/safety/lowcmd_upper_in", self.upper.append, 10)
        self.plant.create_subscription(String, "/marl_deploy_node/state", lambda m: self.states.append(m.data), latched)
        self._lowstate_pub = self.plant.create_publisher(LowState, "/lowstate", best_effort)
        self._beat_pub = self.plant.create_publisher(Bool, "/safety/heartbeat", 10)
        self.q0 = 0.0
        self.pose = None   # rad, 27: every joint, over q0
        self.beating = False
        self.lowstate_timer = self.plant.create_timer(1.0 / LOWSTATE_HZ, self._publish_lowstate)
        self.plant.create_timer(1.0 / BEAT_HZ, self._publish_beat)

    def _publish_lowstate(self):
        """Publish an H1-2 /lowstate with joint 0 at q0, or every joint at pose."""
        msg = LowState()
        msg.mode_machine = H12_MODE_MACHINE
        msg.motor_state[0].q = float(self.q0)
        if self.pose is not None:
            for motor, q in zip(msg.motor_state, self.pose):
                motor.q = float(q)
        self._lowstate_pub.publish(msg)

    def _publish_beat(self):
        """Publish a true heartbeat while beating."""
        if self.beating:
            self._beat_pub.publish(Bool(data=True))

    def spin(self, seconds, until=None):
        """Spin for up to `seconds`, stopping early once until() holds."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and not (until is not None and until()):
            self.executor.spin_once(timeout_sec=0.005)

    def close(self):
        """Destroy both nodes and shut rclpy down."""
        self.executor.shutdown()
        self.plant.destroy_node()
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def rig():
    """Yield a Rig, skipped on domain 0 (the real robots' bus)."""
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        pytest.skip("publishes /lowstate and /safety/heartbeat: set ROS_DOMAIN_ID to a non-zero domain")
    r = Rig()
    try:
        yield r
    finally:
        r.close()


@pytest.mark.parametrize("source, key", [
    ({"checkpoint": "/logs/PPO-2026-12-21_0347_PaperV3_100Hz/checkpoints/agent_124800.pt"},
     "PPO-2026-12-21_0347_PaperV3_100Hz/agent_124800"),
    ({"checkpoint": "/logs/agent_124800.pt"}, ""),
    ({"checkpoint": "checkpoints/agent_124800.pt"}, ""),
    ({"note": "by hand"}, ""),
    (None, ""),
])
def test_the_policy_is_named_by_run_and_agent(source, key):
    """Only a <run>/checkpoints/<agent>.pt path names a policy; any other export starts unnamed."""
    assert policy_key(source) == key


def test_the_running_policy_is_told_to_who_joins_later(rig):
    """~/policy is latched and is the key of the export the node loaded, before any heartbeat."""
    rig.spin(0.5)
    told = []
    latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
    rig.plant.create_subscription(String, "/marl_deploy_node/policy", lambda m: told.append(m.data), latched)
    rig.spin(5.0, until=lambda: told)
    with open(os.path.join(os.path.dirname(POLICY), "export.yaml")) as f:
        checkpoint = yaml.safe_load(f)["source"]["checkpoint"]
    assert told == [policy_key({"checkpoint": checkpoint})]
    assert told[0]


def test_silent_until_the_first_heartbeat_then_pre_poses_from_the_pose_at_the_beat(rig):
    """The node is silent until the first beat, then pre-poses from the pose at the beat, not at boot."""
    # A fresh /lowstate and no heartbeat: nothing on either input for a second, in a named state.
    rig.spin(1.0)
    assert rig.lower == [] and rig.upper == []
    assert rig.states[-1] == "waiting_heartbeat"

    # The pose moves while waiting.
    rig.q0 = 0.3
    rig.spin(0.3)
    assert rig.lower == [] and rig.upper == []
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.lower and rig.upper and rig.states[-1] == "preposing")

    assert rig.lower and rig.upper
    assert rig.states[-1] == "preposing"
    assert rig.lower[0].motor_cmd[0].q == pytest.approx(0.3, abs=1e-6)
    assert rig.lower[0].mode_machine == H12_MODE_MACHINE


def test_a_planner_that_is_not_there_is_named_before_the_confirm_and_in_its_answer(rig):
    """Without golem_ompl's planner server the node warns while it waits for the confirm and in the answer to it, and
    engages all the same; with the server there it says nothing."""
    node = rig.node
    warned = []
    logger = node.get_logger()
    node.get_logger = lambda: type("Log", (), {
        "info": staticmethod(lambda *a, **k: None), "error": logger.error,
        "warn": staticmethod(lambda text, **k: warned.append(text))})
    rig.pose = node.controller.default.copy()
    node._ramp_min_s = 0.01
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.states and rig.states[-1] == "waiting_confirm" and warned)
    assert rig.states[-1] == "waiting_confirm" and any("ARM PLANNER NOT RUNNING" in text for text in warned)

    server = rig.plant.create_service(PlanArmTrajectory, "/plan_arm_trajectory", lambda _, resp: resp)
    rig.spin(5.0, until=node._planner_cli.service_is_ready)
    warned.clear()
    rig.spin(0.2)
    assert node._planner_missing() is None and warned == []

    rig.plant.destroy_service(server)
    rig.spin(5.0, until=lambda: not node._planner_cli.service_is_ready())
    answer = node._on_confirm(Trigger.Request(), Trigger.Response())
    assert answer.success and "ARM PLANNER NOT RUNNING" in answer.message
    rig.spin(5.0, until=lambda: node._engaged)
    assert node._engaged


def _confirm(rig):
    """Call the node's confirm; return whether it was taken and its answer."""
    answer = rig.node._on_confirm(Trigger.Request(), Trigger.Response())
    return answer.success, answer.message


def test_a_confirm_before_the_pre_pose_is_held_is_refused_and_not_remembered(rig):
    """SAFETY: a confirm before the heartbeat or during the ramp engages nothing, then or later; one while the pre-pose is
    held engages."""
    node = rig.node
    rig.pose = node.controller.default.copy()
    node._ramp_min_s = 1.0
    rig.spin(0.3)
    taken, why = _confirm(rig)
    assert not taken and "has not started (waiting_heartbeat)" in why
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.states[-1] == "preposing")
    rig.spin(0.4)                         # past the settle time: the joints are at the pre-pose all along
    assert rig.states[-1] == "preposing"
    taken, why = _confirm(rig)
    assert not taken and "on their way" in why
    rig.spin(5.0, until=lambda: rig.states[-1] == "waiting_confirm")
    rig.spin(0.5)
    assert rig.states[-1] == "waiting_confirm" and not node._engaged
    taken, why = _confirm(rig)
    assert taken and why.startswith("confirmed: engaging now")
    rig.spin(1.0, until=lambda: node._engaged)
    assert node._engaged


def test_a_joint_out_of_place_is_never_taken_over(rig):
    """SAFETY: with a joint past its range the node holds the pre-pose however long, says which joint it is and refuses
    the confirm; a confirm taken just before the joint leaves its place does not count. Loaded ankles as the policy trained
    with are in place."""
    node = rig.node
    ankle = 4                             # left_ankle_pitch_joint: -0.3 to 0.15 rad
    rig.pose = node.controller.default.copy()
    rig.pose[ankle] -= 0.33
    node._ramp_min_s, node._prepose_max_ticks = 0.01, 5
    warned, logger = [], node.get_logger()
    node.get_logger = lambda: type("Log", (), {
        "info": staticmethod(lambda *a, **k: None), "error": logger.error,
        "warn": staticmethod(lambda text, **k: warned.append(text))})
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.states and rig.states[-1] == "not_settled")
    taken, why = _confirm(rig)
    assert not taken and "left_ankle_pitch_joint -0.330 rad" in why
    n = len(rig.lower)
    rig.spin(1.5)
    assert rig.states[-1] == "not_settled" and not node._engaged
    assert len(rig.lower) > n             # it goes on holding
    assert rig.lower[-1].motor_cmd[ankle].q == pytest.approx(node.controller.default[ankle], abs=1e-6)
    assert any("NOT SETTLED: left_ankle_pitch_joint" in text and "restart the bringup" in text for text in warned)

    rig.pose[ankle] += 0.05               # -0.28 rad
    rig.spin(5.0, until=lambda: rig.states[-1] == "waiting_confirm")
    assert _confirm(rig)[0]
    rig.pose[ankle] -= 0.05               # and out again before the next tick
    node._on_lowstate(_lowstate(rig.pose))
    node._tick()
    rig.spin(0.5)
    assert not node._engaged and any("no longer counts" in text for text in warned)
    rig.pose[ankle] += 0.05
    rig.spin(5.0, until=lambda: rig.states[-1] == "waiting_confirm")
    rig.spin(0.5)
    assert not node._engaged
    assert _confirm(rig)[0]
    rig.spin(1.0, until=lambda: node._engaged)
    assert node._engaged


def test_a_node_latched_silent_refuses_the_confirm(rig):
    """After a false beat the confirm says that the bringup must be restarted, not success."""
    rig.pose = rig.node.controller.default.copy()
    rig.node._ramp_min_s = 0.01
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.states and rig.states[-1] == "waiting_confirm")
    rig.node._on_heartbeat(Bool(data=False))
    taken, why = _confirm(rig)
    assert not taken and "latched silent" in why and "restart the bringup" in why


def _lowstate(pose):
    """Return an H1-2 /lowstate with the joints at pose (rad)."""
    msg = LowState()
    msg.mode_machine = H12_MODE_MACHINE
    for motor, q in zip(msg.motor_state, pose):
        motor.q = float(q)
    return msg


def _slow_prepose(node, seconds):
    """Make the node's pre-pose ticks take seconds longer before they publish."""
    inner = node._prepose

    def slow(*args):
        time.sleep(seconds)
        inner(*args)

    node._prepose = slow


def test_the_tick_right_after_an_overrun_sends_nothing(rig):
    """A tick that starts right after a tick that overran the control period (rclpy's catch-up for the slot it missed)
    is skipped; the timer's next ticks send again."""
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.lower and rig.states[-1] == "preposing")
    node = rig.node
    period = 1.0 / node._control_hz
    time.sleep(0.6 * period)              # not spinning: no timer tick in between
    _slow_prepose(node, 1.5 * period)
    before, ticks = node._last_publish, node._prepose_ticks
    node._tick()                          # overruns: sends late
    sent = node._last_publish
    assert sent > before and node._prepose_ticks == ticks + 1
    node._tick()                          # at once: skipped
    assert node._last_publish == sent and node._prepose_ticks == ticks + 1
    del node._prepose                     # the class's method again
    n = len(rig.lower)
    rig.spin(0.2)
    assert len(rig.lower) > n            # the timer's next ticks send again


def test_a_long_tick_that_did_not_overrun_skips_nothing(rig):
    """A tick that publishes late in its period but within it: the next tick, under half a period after that command,
    still sends."""
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.lower and rig.states[-1] == "preposing")
    node = rig.node
    period = 1.0 / node._control_hz
    time.sleep(0.6 * period)
    _slow_prepose(node, 0.7 * period)
    node._tick()                          # long, within its period
    del node._prepose
    sent, ticks = node._last_publish, node._prepose_ticks
    time.sleep(0.2 * period)              # the next tick on the grid, 0.2 period after the command
    node._tick()
    assert node._last_publish > sent and node._prepose_ticks == ticks + 1


def test_a_policy_step_follows_a_late_one_at_once_and_the_gait_follows_real_time(rig):
    """Engaged: the tick right after a late one steps, the one after a tick of over two periods is skipped once, and the
    gait clock counts the time between the steps' starts."""
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.lower and rig.states[-1] == "preposing")
    node, ctrl = rig.node, rig.node.controller
    node._last_tick_start = node._last_publish = None
    ctrl.reset(node._robot_state(node._lowstate))
    node._engaged = True
    inner, late, starts = ctrl.step, [0.010, 0.020, 0.0], []

    def slow(state, *periods):
        """Step the controller, late."""
        starts.append(node._last_tick_start)
        time.sleep(late[len(starts) - 1])
        return inner(state, *periods)

    ctrl.step = slow
    node._tick()                          # late
    assert len(starts) == 1 and ctrl.gait_clock == 0.0
    node._tick()                          # at once: waits for a new /lowstate
    assert len(starts) == 1
    node._on_lowstate(node._lowstate)     # steps, later still
    assert len(starts) == 2
    assert ctrl.gait_clock == pytest.approx(100.0 * (starts[1] - starts[0]), abs=1e-6)
    node._tick()                          # at once: waits, then skipped
    node._on_lowstate(node._lowstate)
    assert len(starts) == 2
    node._tick()                          # the timer's next: steps, however soon
    assert len(starts) == 3
    assert ctrl.gait_clock == pytest.approx(100.0 * (starts[2] - starts[0]), abs=1e-6)


def _engage(rig):
    """Bring the rig's node to its pre-pose, then engage it as if posed; return the node."""
    rig.beating = True
    rig.spin(5.0, until=lambda: rig.lower and rig.states[-1] == "preposing")
    node = rig.node
    node._last_tick_start = node._last_publish = None
    node.controller.reset(node._robot_state(node._lowstate))
    node._engaged = True
    return node


def _slow_steps(node, seconds, every=1):
    """Make one in every of the node's policy steps take seconds longer; return the list of (start, LowState.tick) they
    fill."""
    inner, steps = node.controller.step, []

    def slow(*args):
        """Step the controller, late."""
        steps.append((node._last_tick_start, node._lowstate.tick))
        if len(steps) % every == 0:
            time.sleep(seconds)
        return inner(*args)

    node.controller.step = slow
    return steps


@pytest.mark.parametrize("late_s, every", [(0.012, 1), (0.0145, 10)])
def test_steps_after_late_ones_each_use_a_new_state_on_the_wall_clock(rig, late_s, every):
    """With the real executor on the wall clock and /lowstate at 500 Hz from another thread, no two steps use one
    /lowstate, and late steps are followed at once: whether every step is late, or one in ten, whose at-once step then
    runs past the timer's next slot itself."""
    node = _engage(rig)
    stop = threading.Event()

    def plant():
        """Publish /lowstate at 500 Hz, numbered by its tick."""
        msg = LowState()
        msg.mode_machine = H12_MODE_MACHINE
        while not stop.wait(0.002):
            msg.tick += 1
            rig._lowstate_pub.publish(msg)

    rig.plant.destroy_timer(rig.lowstate_timer)
    thread = threading.Thread(target=plant)
    thread.start()
    try:
        rig.spin(0.1)
        steps = _slow_steps(node, late_s, every)
        rig.spin(2.0)
    finally:
        stop.set()
        thread.join()
    ticks = [tick for _, tick in steps[1:]]
    assert len(ticks) > 20
    assert len(set(ticks)) == len(ticks), "a policy step reused the last one's /lowstate"
    gaps = [b - a for (a, _), (b, _) in zip(steps[1:], steps[2:])]
    assert np.median(gaps) < 0.0195, "steps did not follow late ones at once"


def test_an_on_time_step_does_not_wait_for_a_late_state(rig):
    """A tick on the timer's grid after a short one steps on time, on the old state if no new one came."""
    node = _engage(rig)
    steps = _slow_steps(node, 0.0)
    node._tick()
    time.sleep(0.005)
    node._tick()
    assert len(steps) == 2


def test_a_late_step_waits_for_a_state_one_slot_at_most(rig):
    """With no new /lowstate after a late step, the next tick sends nothing and the one after steps on the old state;
    past lowstate_timeout none does."""
    node = _engage(rig)
    steps = _slow_steps(node, 0.011)
    node._tick()                          # late
    node._tick()                          # waits
    assert len(steps) == 1
    node._tick()                          # the timer's next slot
    assert len(steps) == 2
    node._lowstate_time -= node._lowstate_timeout
    for _ in range(4):
        node._tick()
    assert len(steps) == 2


def test_main_lets_no_log_line_wait_for_the_terminal(monkeypatch):
    """The policy node stops waiting for its terminal before ROS starts: a paused one cannot stop it."""
    calls = []

    def init(**_):
        calls.append('init')
        raise RuntimeError('far enough')

    monkeypatch.setattr(marl_deploy_node, 'never_wait_for_terminal', lambda: calls.append('console'))
    monkeypatch.setattr(rclpy, 'init', init)
    with pytest.raises(RuntimeError, match='far enough'):
        marl_deploy_node.main()
    assert calls == ['console', 'init']


def test_a_clock_that_was_set_back_pauses_neither_the_loop_nor_a_goals_time(rig):
    """SAFETY: with the wall clock standing still, as after a step back, the node sends on at its rate."""
    from rclpy.time import Time
    rig.beating = True
    rig.spin(3.0, until=lambda: len(rig.lower) > 5)
    clock = rig.node.get_clock()
    clock._set_ros_time_is_active(True)     # the node's clock as its timers see it until the wall clock has caught up
    clock.set_ros_time_override(Time(seconds=1000, clock_type=clock.clock_type))
    sent, robot_time = len(rig.lower), rig.node._robot_time()
    rig.spin(1.0)
    assert len(rig.lower) - sent > 50
    assert 0.9 < rig.node._robot_time() - robot_time < 1.5
