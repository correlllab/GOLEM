"""
Drive WholeBodyController and WholeBodyControlNode with stand-in actors.

The controller helpers need no ROS. Rig runs a real node on its own executor and talks to it over
topics, the service and the action only, so that its tests hold for any way the node is built
inside. Everything runs on the test domain of conftest.py, never 0.
"""

import atexit
import functools
import gc
import os
import threading
import time

from ament_index_python.packages import get_package_share_directory
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import Twist
from golem_control.controllers.whole_body import (
    load_whole_body_config,
    WholeBodyController,
    WholeBodyState,
)
from golem_control.ik.goal_search import GoalSearchProcess
import numpy as np
from rcl_interfaces.msg import Log
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState

SHARE = get_package_share_directory('golem_control')
POLICY_DIR = os.path.join(SHARE, 'policies', 'lmg_h12')
ZERO_CALIBRATION = {'roll_deg': 0.0, 'pitch_deg': 0.0, 'yaw_deg': 0.0, 'rotate_gyro': False}
LEVEL = (1.0, 0.0, 0.0, 0.0)   # wxyz
H12_MODE_MACHINE = 6
UPPER = slice(12, 27)
Result = GraspFrameTarget.Result
BEST_EFFORT = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


def wait_for(condition, timeout, period=0.005):
    """Return True as soon as condition() is, False once timeout s have passed without it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(period)
    return bool(condition())


class Actor:
    """Stand in for an actor: record its observations and return a constant or a function's."""

    def __init__(self, out):
        """Return out (an array, or a function of the observation) on every call."""
        self.out = out
        self.inputs = []
        self.resets = 0

    def reset(self):
        """Count the reset."""
        self.resets += 1

    def __call__(self, obs):
        """Record obs and return the action."""
        self.inputs.append(np.array(obs))
        return np.array(self.out(obs) if callable(self.out) else self.out, dtype=np.float64)


def shipped_cfg(**overrides):
    """Return the shipped H1-2 export's config with keys overridden."""
    cfg = load_whole_body_config(POLICY_DIR, robot='h12')
    cfg.update(overrides)
    return cfg


@functools.lru_cache(maxsize=2)
def _built(owner):
    """
    Return owner's own controller on the shipped export (seconds to build).

    The 'node' one lends its RobotModel to every controller made here; the 'test' one is the
    test thread's, because a RobotModel must not be used by two threads at once.
    """
    del owner
    return WholeBodyController(shipped_cfg(), imu_calibration=ZERO_CALIBRATION,
                               legs_runtime=Actor(np.zeros(12)),
                               arms_runtime=Actor(np.zeros(15)))


@functools.lru_cache(maxsize=1)
def _search_process(spec_key):
    """Return the process that searches the arm goals of every node under test."""
    process = GoalSearchProcess(_SPECS[spec_key])
    process.wait_ready(60.0)
    atexit.register(process.close)
    return process


_SPECS = {}


class SharedSearch:
    """Lend the search process to one node, which must not end it."""

    def __init__(self, spec):
        """Start the process for the first node."""
        _SPECS[spec.robot] = spec
        process = _search_process(spec.robot)
        self.start, self.poll, self.cancel = process.start, process.poll, process.cancel

    def close(self):
        """Give the last search up; the process serves the next node."""
        self.cancel()


def make_controller(legs=None, arms=None, make_search=None, **overrides):
    """
    Return a controller on the shipped export with stand-in actors (default: zeros).

    make_search: as WholeBodyController's; without it the arm goals are solved at once.
    """
    return WholeBodyController(
        shipped_cfg(**overrides), imu_calibration=ZERO_CALIBRATION,
        legs_runtime=legs or Actor(np.zeros(12)), arms_runtime=arms or Actor(np.zeros(15)),
        robot_model=_built('node').robot_model, make_search=make_search)


def state_at(q, dq=None, quat=LEVEL):
    """Return the measured state at joints q (rad), still and level unless given."""
    return WholeBodyState(q=np.array(q, dtype=np.float64),
                          dq=np.zeros(27) if dq is None else np.array(dq, dtype=np.float64),
                          quat=np.array(quat, dtype=np.float64), gyro=np.zeros(3))


def term_slice(cfg, actor, term):
    """Return the slice of term in actor's ('legs' or 'arms') observation."""
    sizes = {'base_ang_vel': 3, 'projected_gravity': 3, 'velocity_commands': 3, 'ee_targets': 14,
             'joint_pos': 27, 'joint_vel': 27, 'gait_phase': 2, 'gait_phase_cos': 2,
             'actions': 12 if actor == 'legs' else 15, 'wrist_poses': 14, 'wrist_errors': 12,
             'reward_share': 1, 'waypoint': 3, 'waypoint_velocity': 3}
    start = 0
    for name in cfg[f'{actor}_obs_terms']:
        if name == term:
            return slice(start, start + sizes[name])
        start += sizes[name]
    raise KeyError(term)


class Command:
    """Hold one command seen on a /safety input: wall time (s), message."""

    def __init__(self, msg):
        """Stamp msg with its arrival."""
        self.t = time.monotonic()
        self.msg = msg

    def q(self, slots):
        """Return the position targets of slots (rad)."""
        return np.array([self.msg.motor_cmd[i].q for i in range(slots.start, slots.stop)])

    def finite(self, slots):
        """Return whether every target and gain of slots is finite."""
        rows = [self.msg.motor_cmd[i] for i in range(slots.start, slots.stop)]
        return bool(np.isfinite([(m.q, m.dq, m.tau, m.kp, m.kd) for m in rows]).all())


class Rig:
    """Run WholeBodyControlNode beside a plant that publishes /lowstate and the heartbeat."""

    LEGS = slice(0, 12)

    def __init__(self, controller=None, prepose_ramp_s=0.05, **parameters):
        """
        Start the node and the plant; the robot stands still at the pre-pose, no beat yet.

        prepose_ramp_s: shortest pre-pose (s), None for the node's own. parameters: more of the
        node's parameters.
        """
        from golem_control.ros.whole_body_node import make_executor, WholeBodyControlNode
        self.ctrl = controller or make_controller(make_search=SharedSearch)
        values = {'robot': 'h12', 'calibration_key': 'h12_sim', **parameters}
        if prepose_ramp_s is not None:
            values['prepose_ramp_s'] = prepose_ramp_s
        self.context = rclpy.Context()
        rclpy.init(context=self.context, domain_id=int(os.environ['ROS_DOMAIN_ID']))
        self.node = WholeBodyControlNode(
            controller=self.ctrl, context=self.context,
            parameter_overrides=[Parameter(name, value=v) for name, v in values.items()])
        self.plant = rclpy.create_node('whole_body_plant', context=self.context)
        self.q = self.ctrl.default.copy()     # rad: the measured joints
        self.dq = np.zeros(27)                # rad/s
        self.quat = list(LEVEL)               # wxyz
        self.gyro = [0.0, 0.0, 0.0]           # rad/s
        self.follow = False                   # whether the joints follow the commands at once
        self.stated, self.beating = True, False   # whether /lowstate and the heartbeat are sent
        self.count = 0                        # /lowstate messages sent
        self.mark = None                      # a joint whose dq carries 1e-3 * count
        self.tau = np.zeros(27)               # Nm, as the motors report it
        self.walk = {}                        # publisher -> vx (m/s) streamed at 20 Hz
        self.log = []                         # the text of the node's /rosout lines
        self.lower, self.upper, self.states = [], [], []
        self.error = None                     # what ended the node's executor, if anything
        plant = self.plant
        plant.create_subscription(LowCmd, '/safety/lowcmd_lower_in', self._on_lower, 50)
        plant.create_subscription(LowCmd, '/safety/lowcmd_upper_in', self._on_upper, 50)
        plant.create_subscription(
            String, '/control/state', lambda m: self.states.append(m.data), LATCHED)
        plant.create_subscription(Log, '/rosout', self._on_log, 50)
        self._state_pub = plant.create_publisher(LowState, '/lowstate', BEST_EFFORT)
        self._beat_pub = plant.create_publisher(Bool, '/safety/heartbeat', 10)
        self.cmd_vel = plant.create_publisher(Twist, '/cmd_vel', 10)
        self.nav_cmd_vel = plant.create_publisher(Twist, '/nav_cmd_vel', 10)
        self._confirm = plant.create_client(Trigger, '/control/confirm_engage')
        self._goals = ActionClient(plant, GraspFrameTarget, '/grasp_frame_target')
        plant.create_timer(0.004, self._send_state)
        plant.create_timer(0.05, self._send_beat)
        plant.create_timer(0.05, self._send_walk)
        self._start = time.monotonic()
        self._executors = [make_executor(self.node, context=self.context),
                           SingleThreadedExecutor(context=self.context)]
        self._executors[1].add_node(plant)
        self._threads = [threading.Thread(target=self._spin, args=(ex, i == 0), daemon=True)
                         for i, ex in enumerate(self._executors)]
        # as main() does: without it the collector stops the ticks to visit the whole test process
        gc.collect()
        gc.freeze()
        for thread in self._threads:
            thread.start()

    def _spin(self, executor, under_test):
        """Spin executor; keep the error that ends the node's."""
        try:
            executor.spin()
        except Exception as error:   # noqa: B902 what a process would die of
            if under_test:
                self.error = error

    def _on_lower(self, msg):
        """Record the legs' command; the joints follow it if told to."""
        self.lower.append(Command(msg))
        if self.follow:
            self.q[self.LEGS] = self.lower[-1].q(self.LEGS)

    def _on_upper(self, msg):
        """Record the upper body's command; the joints follow it if told to."""
        self.upper.append(Command(msg))
        if self.follow:
            self.q[UPPER] = self.upper[-1].q(UPPER)

    def _send_state(self):
        """Publish the measured state while stated."""
        if not self.stated:
            return
        self.count += 1
        msg = LowState()
        msg.mode_machine = H12_MODE_MACHINE
        msg.tick = int((time.monotonic() - self._start) * 1000.0)
        for i in range(27):
            msg.motor_state[i].q = float(self.q[i])
            msg.motor_state[i].dq = float(self.dq[i])
            msg.motor_state[i].tau_est = float(self.tau[i])
        if self.mark is not None:
            msg.motor_state[self.mark].dq = 1e-3 * self.count
        msg.imu_state.quaternion = [float(v) for v in self.quat]
        msg.imu_state.gyroscope = [float(v) for v in self.gyro]
        self._state_pub.publish(msg)

    def _send_beat(self):
        """Publish a true heartbeat while beating."""
        if self.beating:
            self._beat_pub.publish(Bool(data=True))

    def _send_walk(self):
        """Publish the streamed velocity commands."""
        for publisher, vx in list(self.walk.items()):
            msg = Twist()
            msg.linear.x = float(vx)
            publisher.publish(msg)

    def _on_log(self, msg):
        """Record a log line of the node under test."""
        if msg.name.startswith('whole_body_control_node'):
            self.log.append(msg.msg)

    def seen(self, term, last=1):
        """Return term of the legs' last observations, one row each."""
        rows = self.ctrl.legs_net.inputs[-last:]
        return np.array(rows)[:, term_slice(self.ctrl.cfg, 'legs', term)]

    def false_beat(self):
        """Publish one false heartbeat."""
        self._beat_pub.publish(Bool(data=False))

    def confirm(self):
        """Call /control/confirm_engage; return (success, message)."""
        assert self._confirm.wait_for_service(timeout_sec=5.0)
        future = self._confirm.call_async(Trigger.Request())
        assert wait_for(future.done, 5.0), 'no answer to the confirm'
        return future.result().success, future.result().message

    def hold(self):
        """Start the heartbeat and wait until the node waits for the confirm at the pre-pose."""
        self.beating = True
        assert self.reaches('waiting_confirm'), (self.states, self.error)

    def reaches(self, state, timeout=8.0):
        """Return whether /control/state becomes state within timeout (s)."""
        return wait_for(lambda: self.states and self.states[-1] == state, timeout)

    def engage(self):
        """Bring the node from its start to the engaged policy."""
        self.hold()
        success, message = self.confirm()
        assert success, message
        assert wait_for(lambda: self.engaged, 5.0), (self.states, self.error)

    @property
    def engaged(self):
        """Return whether the policy runs: its legs' actor has been asked."""
        return bool(self.ctrl.legs_net.inputs)

    def grasp_pose(self, arm):
        """Return arm's measured grasp pose (position m, quaternion wxyz) in the pelvis frame."""
        return _built('test').grasp_poses(self.q)[arm]

    def send_goal(self, arm, pos, quat, timeout=5.0):
        """Send a one-arm goal in the pelvis frame; return (handle, future of its result)."""
        goal = GraspFrameTarget.Goal()
        target = goal.left if arm == 0 else goal.right
        target.header.frame_id = 'pelvis'
        p, o = target.pose.position, target.pose.orientation
        p.x, p.y, p.z = (float(v) for v in pos)
        o.w, o.x, o.y, o.z = (float(v) for v in quat)
        goal.timeout.sec = int(timeout)
        goal.timeout.nanosec = int(round((timeout % 1.0) * 1e9))
        assert self._goals.wait_for_server(timeout_sec=5.0)
        sent = self._goals.send_goal_async(goal)
        assert wait_for(sent.done, 5.0) and sent.result().accepted
        return sent.result(), sent.result().get_result_async()

    def alive(self):
        """Return whether the node's executor still runs."""
        return self.error is None and self._threads[0].is_alive()

    def sent_during(self, seconds):
        """Return the legs' commands that arrive within seconds from now."""
        first = len(self.lower)
        time.sleep(seconds)
        return self.lower[first:]

    def close(self):
        """Stop both executors and nodes."""
        self.stated = self.beating = False
        gc.unfreeze()
        self.node.shutdown()
        for executor in self._executors:
            executor.shutdown(timeout_sec=3.0)
        for thread in self._threads:
            thread.join(timeout=3.0)
        self.plant.destroy_node()
        self.node.destroy_node()
        if self.context.ok():
            rclpy.shutdown(context=self.context)
