"""
Collect hand-camera calibration views of a fixed checkerboard with the H1-2's two arms.

    ros2 run golem_sys_id collect_hand_calibration --cols 8 --rows 5 --square-mm 40 --no-surface

is for the simulator's Calibration task, which has no table.

Both hands see the one board from home and nobody touches it, or the operator moves it from hand
to hand (--move-board).

It is a client of /grasp_frame_target on a running whole-body bringup (lmg_sim) and writes a
dataset (dataset.py); session.py decides what it does, and reach.py checks each move.

The main thread runs the session; a ROS thread runs every callback and every action client
call. Waits poll Robot.check(), so a lost heartbeat or a Ctrl-C ends any of them. Positions in
time are header stamps, robot time; watchdogs count steady time.

SAFETY: it refuses ROS domain 0, the real robot's, before it makes a node, unless --real-robot
is given, which asks before every move and stops at the first that goes wrong (session.py). It
starts only on a true /safety/heartbeat. A false or lost beat, a Ctrl-C, a silent or frozen robot,
or any error cancels the goal in flight, and the ROS thread lives on until that goal is seen to
end; when it is not, it says so. It publishes nothing: the arm server alone moves the arms.
"""

import argparse
from collections import deque
import contextlib
from dataclasses import asdict, replace
import math
import os
from pathlib import Path
import re
import select
import signal
import sys
import termios
import threading
import time

from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from builtin_interfaces.msg import Duration
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import PoseStamped
from golem_skills.perception_utils import matrix_to_pose, transform_to_matrix
from golem_sys_id.hand_calibration import reach, session
from golem_sys_id.hand_calibration.dataset import Dataset
from golem_sys_id.hand_calibration.session import (
    ArmState, Camera, FAILED, Frame, GO, Look, Moved, NOT_REACHED, ODOM_FROZEN, ODOM_NONE,
    ODOM_OK, REACHED, REFUSED, SKIP, STOP, Stop, STOPPED)
from golem_sys_id.hand_calibration.settings import ARMS, check_surface, load_settings
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException, TransformListener
from unitree_hg.msg import LowState

GRASP_ACTION = '/grasp_frame_target'
CAMERA_INFO_STREAM = 'color/camera_info'
# the lens models OpenCV's five or eight coefficients describe
LENS_MODELS = ('', 'plumb_bob', 'rational_polynomial')

# golem_control's whole_body_control_node refuses a goal before any motion with a FAILED message
# that starts with the first, or with the second and has the third: its arm guard ends a goal
# under way with the second too
NO_SOLUTION_PREFIX = 'the arm IK has no solution'
ARM_GUARD_PREFIX = 'arm guard: '
WOULD_TOUCH = ' would touch '

# Every time below is s of steady time unless it says robot time.
# the longest /safety/heartbeat (10 Hz) and /joint_states (100 Hz) may stay silent
HEARTBEAT_TIMEOUT_S = 0.5
JOINTS_TIMEOUT_S = 0.5
# the longest /lowstate may go without a new tick, and how often its tick is read: at 500 Hz
# reading every message would keep the ROS thread busy
STATE_TIMEOUT_S = 0.5
STATE_READ_S = 0.02
# robot time the newest transforms may lag the newest joint state while the arm moves
TF_LAG_S = 0.5
# robot time the odometry (10 Hz) may lag it before it counts as frozen
ODOM_LAG_S = 1.0
# to find each thing the collector needs at the start
START_WAIT_S = 15.0
ACCEPT_WAIT_S = 10.0
# after which a cancel that was not acknowledged is told and sent again, how often it is told, and
# how long a goal is waited for to end after a stop
CANCEL_WAIT_S = 2.0
WARN_EVERY_S = 5.0
END_WAIT_S = 60.0
# robot time past its timeout a goal's result is waited for
RESULT_MARGIN_S = 10.0
POLL_S = 0.02
# robot time a goal's errors must move less than this for the goal to be ended near its target:
# a hand that settles outside the arm server's tolerance would wait for its timeout
SETTLED_S = 1.0
SETTLED_M = 0.0005
SETTLED_RAD = 0.002
# poses the body's sway is read from, over the window; and s between two readings
SWAY_SAMPLES = 31
SWAY_POLL_S = 0.1

# s an image's stamp may lie behind the newest joint state's when the image arrives, at the best of
# CLOCK_IMAGES images: beyond this the computers' clocks differ, or the images come too late
CLOCK_LAG_S = (-0.05, 0.25)
CLOCK_IMAGES = 10

ANSWERS = (GO, SKIP, STOP)


class Refused(Exception):
    """Say why the collector does not start."""


def checked_domain(text, real_robot=False):
    """
    Return the ROS domain in `text`, ROS_DOMAIN_ID's value; raise Refused for the real robot's.

    SAFETY: only a plain decimal 1-232 passes. Unset means domain 0, and rcl reads octal and hex
    too, so nothing that could mean 0 gets through. With `real_robot` a plain 0 passes as well,
    but not an unset domain.
    """
    if real_robot and text == '0':
        return 0
    if not re.fullmatch(r'[1-9][0-9]{0,2}', text or '') or int(text) > 232:
        raise Refused(f'ROS_DOMAIN_ID is {text!r}: export the simulator\'s domain, 1 to 232. '
                      'Domain 0 is the real robot, which needs --real-robot and a plain 0.')
    return int(text)


def seconds(stamp):
    """Return a builtin_interfaces/Time as float s."""
    return stamp.sec + stamp.nanosec * 1e-9


class HeartbeatWatch:
    """Judge /safety/heartbeat; a false beat latches, as golem_safety's estop does."""

    def __init__(self):
        """Start without a beat."""
        self._last = None
        self._latched = False

    def beat(self, value, now):
        """Take one beat's `value` at `now` (steady s)."""
        self._latched = self._latched or not value
        self._last = now

    def problem(self, now):
        """Return why the arms must not move at `now` (steady s), or None."""
        if self._latched:
            return 'golem_safety\'s estop has latched (/safety/heartbeat is false)'
        if self._last is None:
            return 'no /safety/heartbeat yet'
        if now - self._last > HEARTBEAT_TIMEOUT_S:
            return f'/safety/heartbeat has been silent for {now - self._last:.1f} s'
        return None


class StateWatch:
    """
    Judge /lowstate, the robot's own state.

    /joint_states stops with /lowstate, but cannot show a robot that froze: a /lowstate that
    goes on with the same tick is republished with new stamps. The tick has to advance; by how
    much differs between the robot, whose tick counts ms, and Isaac, whose counts publishes.
    """

    def __init__(self):
        """Start without a state."""
        self._tick = None
        self._advanced = None
        self._last = None

    def add(self, tick, now):
        """Take one message's `tick` at `now` (steady s)."""
        self._last = now
        if tick != self._tick:
            self._tick, self._advanced = tick, now

    def problem(self, now):
        """Return why the robot's state is not to be trusted at `now` (steady s), or None."""
        if self._last is None:
            return 'no /lowstate yet'
        if now - self._last > STATE_TIMEOUT_S:
            return '/lowstate has gone silent'
        if now - self._advanced > STATE_TIMEOUT_S:
            return '/lowstate is frozen: its tick does not advance'
        return None


class JointHistory:
    """Keep the last joint states of every publisher, by header stamp (s of robot time)."""

    def __init__(self, length=1000):
        """Keep `length` samples of each set of joints."""
        self._length = length
        self._lock = threading.Lock()
        self._samples = {}

    def add(self, stamp, names, positions):
        """Add one sample (rad); one that is not newer than its set's last is dropped."""
        with self._lock:
            samples = self._samples.setdefault(tuple(names), deque(maxlen=self._length))
            if not samples or stamp > samples[-1][0]:
                samples.append((stamp, np.array(positions, dtype=float)))

    def _copies(self):
        """Return {names: (stamps, positions (N, joints))}."""
        with self._lock:
            copies = {names: list(samples) for names, samples in self._samples.items()}
        return {names: (np.array([s for s, _ in samples]), np.array([p for _, p in samples]))
                for names, samples in copies.items()}

    def latest(self, name):
        """Return (stamp, names, positions) of the newest sample that has joint `name`, or None."""
        with self._lock:
            found = [(samples[-1][0], names, samples[-1][1])
                     for names, samples in self._samples.items() if name in names]
        return max(found, key=lambda sample: sample[0]) if found else None

    def at(self, stamp):
        """Return {joint: rad} at `stamp`, between the samples around it; joints without skip."""
        joints = {}
        for names, (stamps, positions) in self._copies().items():
            if stamps[0] <= stamp <= stamps[-1]:
                for column, name in enumerate(names):
                    joints[name] = float(np.interp(stamp, stamps, positions[:, column]))
        return joints

    def travel(self, joints, start, end):
        """Return the most any of `joints` moved (rad) in [start, end]; inf when not covered."""
        for names, (stamps, positions) in self._copies().items():
            if set(joints) <= set(names):
                if stamps[0] > start or stamps[-1] < end:
                    return math.inf
                window = positions[(stamps >= start) & (stamps <= end)]
                columns = [names.index(joint) for joint in joints]
                return float(np.ptp(window[:, columns], axis=0).max()) if len(window) else math.inf
        return math.inf


class Settled:
    """Notice that a goal's errors have stopped changing."""

    def __init__(self):
        """Start without a message."""
        self._reference = None

    def add(self, now, error_m, error_rad):
        """Take a feedback's errors at `now` (robot s); return whether they held SETTLED_S."""
        if self._reference is None or (
                abs(error_m - self._reference[1]) > SETTLED_M
                or abs(error_rad - self._reference[2]) > SETTLED_RAD):
            self._reference = (now, error_m, error_rad)
        return now - self._reference[0] >= SETTLED_S


def outcome_of(outcome, message):
    """Return the session's name for a GraspFrameTarget result's `outcome` and `message`."""
    Result = GraspFrameTarget.Result
    if outcome == Result.FAILED and (message.startswith(NO_SOLUTION_PREFIX) or (
            message.startswith(ARM_GUARD_PREFIX) and WOULD_TOUCH in message)):
        return REFUSED
    return {Result.REACHED: REACHED, Result.NOT_REACHED: NOT_REACHED}.get(outcome, FAILED)


def spread(poses):
    """Return the most (m, rad) that any two of the 4x4 `poses` are apart."""
    gaps = [reach.pose_gap(a, b) for i, a in enumerate(poses) for b in poses[:i]]
    return tuple(float(most) for most in np.max(gaps, axis=0))


class Robot(Node):
    """Give Session the running robot: its state, its hand cameras and its arm server."""

    def __init__(self, settings, arms, interrupted, say, real_robot=False):
        """
        Subscribe to what a run with `arms` needs.

        `interrupted`: a threading.Event that a signal sets. `say(text)` tells the operator.
        `real_robot`: check the clocks at the start.
        """
        super().__init__('collect_hand_calibration')
        self.settings, self.arms, self.say = settings, arms, say
        self._interrupted, self._real_robot = interrupted, real_robot
        self._heartbeat = HeartbeatWatch()
        self._state = StateWatch()
        self._state_read = -math.inf
        self._joints = JointHistory()
        self._joints_at = None
        self._static = {}
        self._images = {arm: deque(maxlen=60) for arm in arms}
        # s each image's stamp was behind the newest joint state's when it came
        self._lags = {arm: deque(maxlen=CLOCK_IMAGES) for arm in arms}
        self._infos = {}
        self.color_topics = {}
        # SAFETY: False once a goal was not seen to end: the arm may still move
        self.goals_ended = True
        self._had_odometry = False
        self._ros_error = None
        self._closing = False
        profile = reach_profile(settings.robot)
        self.grasp_frames = dict(profile.pinch_frames)
        self.moving_joints = {arm: [] for arm in ARMS}

        self.create_subscription(Bool, '/safety/heartbeat', self._on_heartbeat, 10)
        # raw: only the messages that are read are worth unpacking
        self.create_subscription(LowState, '/lowstate', self._on_state, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
        self.create_subscription(JointState, '/joint_states', self._on_joints, 50)
        self._policy = None
        self.create_subscription(
            String, '/control/active_policy',
            lambda message: setattr(self, '_policy', message.data),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(TFMessage, '/tf_static', self._on_static, QoSProfile(
            depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE))
        for arm in arms:
            namespace = getattr(settings.arms, arm).camera_ns
            self.create_subscription(
                CameraInfo, f'{namespace}/{CAMERA_INFO_STREAM}',
                lambda message, arm=arm: self._infos.__setitem__(arm, message),
                qos_profile_sensor_data)
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)
        self._client = ActionClient(self, GraspFrameTarget, GRASP_ACTION)

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self)
        self._thread = threading.Thread(target=self._spin, name='ros', daemon=True)
        self._thread.start()

    # -- the ROS thread ---------------------------------------------------------------

    def _spin(self):
        """
        Run the callbacks until close().

        SAFETY: an error in one of them stops the run (check()) but not this thread, which has
        to cancel the goal in flight.
        """
        while not self._closing and self.context.ok():
            try:
                self._executor.spin_once()
            except Exception as error:
                if self._ros_error is None:
                    self._ros_error = f'{type(error).__name__}: {error}'

    def _on_heartbeat(self, message):
        """Take a /safety/heartbeat."""
        self._heartbeat.beat(message.data, time.monotonic())

    def _on_state(self, message):
        """Take a serialized /lowstate."""
        now = time.monotonic()
        if now - self._state_read >= STATE_READ_S:
            self._state_read = now
            self._state.add(deserialize_message(message, LowState).tick, now)

    def _on_joints(self, message):
        """Take a /joint_states."""
        self._joints_at = time.monotonic()
        self._joints.add(seconds(message.header.stamp), message.name, message.position)

    def _on_image(self, arm, message):
        """Take an image of `arm`'s camera."""
        self._images[arm].append(message)
        newest = self._joints.latest('torso_joint')
        if newest is not None:
            self._lags[arm].append(newest[0] - seconds(message.header.stamp))

    def _on_static(self, message):
        """Take a /tf_static."""
        for edge in message.transforms:
            self._static[edge.child_frame_id] = (edge.header.frame_id, edge.child_frame_id,
                                                 transform_to_matrix(edge.transform))

    def _on_ros_thread(self, call, timeout_s=ACCEPT_WAIT_S):
        """
        Run `call()` on the ROS thread and return what it returns, or raise what it raises.

        Stop when it does not begin, or end, in `timeout_s` each.

        Humble's action client drops a reply that is taken before the request is noted, which
        only a call on the executor's own thread rules out; the goal would run without anyone
        holding its handle.

        SAFETY: a call that did not begin in time never does: whoever takes the one token, the
        call or the caller that gave up, decides.
        """
        token, done, box = [None], threading.Event(), {}

        def run():
            """Do the call, unless its caller has given up."""
            try:
                token.pop()
            except IndexError:
                return
            try:
                box['value'] = call()
            except BaseException as error:  # the caller's to raise; it would end the spin here
                box['error'] = error
            done.set()

        self._executor.create_task(run)
        if not self._ran(done, timeout_s):
            try:
                token.pop()
            except IndexError:
                if not self._ran(done, timeout_s):
                    self.goals_ended = False
                    raise Stop('error', 'the ROS thread hangs in a request') from None
            else:
                raise Stop('error', 'the ROS thread does not answer')
        if 'error' in box:
            raise box['error']
        return box['value']

    def _ran(self, done, timeout_s):
        """Wait for the event `done` while the ROS thread lives; return whether it came."""
        deadline = time.monotonic() + timeout_s
        while not done.wait(POLL_S / 4):
            if not self._thread.is_alive() or time.monotonic() > deadline:
                return done.is_set()
        return True

    # -- stopping ---------------------------------------------------------------------

    def check(self):
        """Raise Stop when the arms must not move: Session and every wait here call it."""
        if self._interrupted.is_set():
            raise Stop('interrupted', 'interrupted (Ctrl-C or a signal)')
        now = time.monotonic()
        problem = self._heartbeat.problem(now)
        if problem is not None:
            raise Stop('heartbeat', problem)
        problem = self._state.problem(now)
        if problem is not None:
            raise Stop('robot_state', problem)
        if self._joints_at is None or now - self._joints_at > JOINTS_TIMEOUT_S:
            raise Stop('robot_state', '/joint_states has gone silent')
        if self._ros_error is not None:
            raise Stop('error', f'the ROS thread failed: {self._ros_error}')
        if not self._thread.is_alive():
            raise Stop('error', 'the ROS thread has ended')

    def _wait(self, ready, timeout_s):
        """Return `ready()`'s first true value, or None after `timeout_s`; Stop as check()."""
        deadline = time.monotonic() + timeout_s
        while True:
            value = ready()
            if value:
                return value
            self.check()
            if time.monotonic() > deadline:
                return None
            time.sleep(POLL_S)

    # -- starting ---------------------------------------------------------------------

    def _find(self, ready, missing):
        """Return `ready()`'s first true value; Refused, saying `missing`, without one in time."""
        deadline = time.monotonic() + START_WAIT_S
        while not (value := ready()):
            if self._interrupted.is_set():
                raise Refused('interrupted')
            if time.monotonic() > deadline:
                raise Refused(missing)
            time.sleep(POLL_S)
        return value

    def prepare(self):
        """Wait for everything a run needs; Refused, naming what is missing, without it."""
        settings = self.settings
        beating = self._find(
            lambda: self._heartbeat.problem(time.monotonic()) != 'no /safety/heartbeat yet',
            'no /safety/heartbeat: start the bringup (lmg_sim) on this domain first')
        problem = self._heartbeat.problem(time.monotonic())
        if beating and problem is not None:
            raise Refused(problem)
        self._find(lambda: self._state.problem(time.monotonic()) is None,
                   'no /lowstate whose tick advances')
        self._find(self._client.server_is_ready,
                   f'no arm server on {GRASP_ACTION}: start lmg_sim with '
                   'start_position_verified:=true')
        self._find(lambda: self._joints.latest('torso_joint'), 'no body joints on /joint_states')
        names = self._joints.latest('torso_joint')[1]
        # the controllers may turn the torso with an arm
        self.moving_joints = {arm: [name for name in names if name == 'torso_joint'
                                    or name.startswith(tuple(f'{arm}_{part}' for part in
                                                             ('shoulder', 'elbow', 'wrist')))]
                              for arm in ARMS}
        frames = [settings.fixed_frame, settings.feet.left, settings.feet.right,
                  *self.grasp_frames.values(),
                  *(getattr(settings.arms, arm).mount_frame for arm in self.arms)]
        for frame in frames:
            self._find(lambda: self._latest(settings.base_frame, frame) is not None,
                       f'TF has no {frame} under {settings.base_frame}: '
                       'robot_state_publisher gives it, so is the bringup complete?')
        for arm in self.arms:
            self._prepare_camera(arm)

    def _prepare_camera(self, arm):
        """Subscribe to `arm`'s colour topic; wait for an image, its intrinsics and TF."""
        names = getattr(self.settings.arms, arm)
        topic = f'{names.camera_ns}/{self.settings.color_stream}'
        self._find(lambda: self.count_publishers(topic),
                   f"no publisher of the {arm} hand's colour images on {topic}")
        self.color_topics[arm] = topic
        self.say(f'{arm} hand images: {topic}')
        self.create_subscription(CompressedImage, topic,
                                 lambda message: self._on_image(arm, message),
                                 qos_profile_sensor_data)
        info = self._find(lambda: self._infos.get(arm),
                          f'no {names.camera_ns}/{CAMERA_INFO_STREAM}')
        if info.distortion_model not in LENS_MODELS:
            raise Refused(f'the {arm} hand camera\'s lens model is {info.distortion_model!r}; '
                          f'only {", ".join(filter(None, LENS_MODELS))} can be used')
        self._find(lambda: self._images[arm], f'no image on {topic}')
        optical = self._images[arm][-1].header.frame_id
        self._find(lambda: self._latest(names.mount_frame, optical) is not None,
                   f'TF has no {optical!r} (the {arm} hand camera\'s frame) under '
                   f'{names.mount_frame}')
        if self._real_robot:
            self._check_clocks(arm)

    def _check_clocks(self, arm):
        """
        Refuse when `arm`'s images and the joint states are not stamped by clocks that agree.

        Only an offset beyond CLOCK_LAG_S shows: an image's own delay looks like a small one.
        """
        lags = self._lags[arm]
        self._find(lambda: len(lags) == CLOCK_IMAGES, f'the {arm} hand\'s images have stopped')
        lag, (low, high) = min(lags, key=abs), CLOCK_LAG_S
        self.say(f'{arm} hand images: stamped {lag:.3f} s before the newest joint state')
        if not low <= lag <= high:
            raise Refused(
                f'the {arm} hand\'s images are stamped {lag:.3f} s before the newest joint state, '
                f'and only {low:g} to {high:g} s is allowed: compare the clocks of the computers '
                'the cameras and the robot run on')

    # -- the robot's state ------------------------------------------------------------

    def _latest(self, target, source):
        """Return the newest TransformStamped from `source` to `target`, or None."""
        try:
            return self._tf.lookup_transform(target, source, Time())
        except TransformException:
            return None

    def _pose(self, target, source):
        """Return `source`'s newest 4x4 pose in `target`; Stop when TF lost it or lags."""
        found = self._latest(target, source)
        if found is None:
            raise Stop('robot_state', f'TF no longer gives {source} in {target}')
        stamp = seconds(found.header.stamp)
        newest = self._joints.latest('torso_joint')[0]
        # 0: every edge between them is static
        if stamp > 0.0 and newest - stamp > TF_LAG_S:
            raise Stop('robot_state', f'TF of {source} lags the joints by {newest - stamp:.1f} s')
        return transform_to_matrix(found.transform)

    def camera(self, arm):
        """Return `arm`'s session.Camera."""
        info = self._infos[arm]
        contents = {'width': info.width, 'height': info.height,
                    'distortion_model': info.distortion_model, 'd': list(info.d),
                    'k': list(info.k), 'r': list(info.r), 'p': list(info.p),
                    'frame_id': self._images[arm][-1].header.frame_id,
                    'mount_frame': getattr(self.settings.arms, arm).mount_frame,
                    'image_topic': self.color_topics[arm]}
        return Camera(np.array(info.k, dtype=float).reshape(3, 3), np.array(info.d, dtype=float),
                      (info.width, info.height), contents)

    def arm_state(self, arm):
        """Return `arm`'s session.ArmState."""
        settings, frame = self.settings, self.grasp_frames[arm]
        _, names, positions = self._joints.latest('torso_joint')
        T_grasp_cam = np.eye(4)
        if arm in self.arms:
            T_grasp_cam = self._pose(frame, self._images[arm][-1].header.frame_id)
        T_pelvis_grasp = self._pose(settings.base_frame, frame)
        T_fixed_pelvis = self._pose(settings.fixed_frame, settings.base_frame)
        return ArmState(tuple(names), tuple(float(q) for q in positions), T_fixed_pelvis,
                        T_fixed_pelvis @ T_pelvis_grasp, T_grasp_cam)

    def feet(self):
        """Return {'left', 'right'}: the feet's newest poses in the pelvis frame."""
        return {side: self._pose(self.settings.base_frame, getattr(self.settings.feet, side))
                for side in ARMS}

    def foot_in_odom(self):
        """
        Return (the left foot's newest 4x4 pose in the odometry frame, ODOM_OK).

        (None, ODOM_NONE) without odometry, and (None, ODOM_FROZEN) once it stopped coming: its
        last pose says nothing about a foot that has moved since.
        """
        found = self._latest(self.settings.odom_frame, self.settings.feet.left)
        if found is None:
            return None, ODOM_FROZEN if self._had_odometry else ODOM_NONE
        self._had_odometry = True
        lag = self._joints.latest('torso_joint')[0] - seconds(found.header.stamp)
        if lag > ODOM_LAG_S:
            return None, ODOM_FROZEN
        return transform_to_matrix(found.transform), ODOM_OK

    def static_transforms(self):
        """Return every static transform heard, as [(parent, child, 4x4)]."""
        return sorted(self._static.values(), key=lambda edge: edge[:2])

    def arm_servers(self):
        """Return the names of the nodes that may serve the arm goals."""
        return sorted({'upper_control_node', 'whole_body_control_node'}
                      & set(self.get_node_names()))

    def need_policy(self, wanted):
        """Refused unless the whole-body controller runs the policy named `wanted`."""
        # SAFETY: the moves are predicted with that policy's arm settings (body_moves.py)
        running = self._find(lambda: self._policy, 'no /control/active_policy: the moves can only '
                             'be checked against the robot\'s body for the whole-body controller '
                             '(lmg_sim or lmg_real)')
        if running != wanted:
            raise Refused(f'the policy {running} is running, and the moves are checked for '
                          f'{wanted}')

    # -- moving -----------------------------------------------------------------------

    def move(self, targets, timeout_s, watch):
        """
        Send one goal and wait for its end; return a session.Moved.

        `targets`: {arm: the grasp frame's 4x4 pelvis pose}; the other arm keeps its place.
        `timeout_s`: s of robot time. `watch`: a session.Watch, or None. Raises Stop, the goal
        canceled, as check() does.
        """
        self.check()
        goal = GraspFrameTarget.Goal()
        for arm, T in targets.items():
            setattr(goal, arm, pose_message(T, self.settings.base_frame))
        goal.timeout = Duration(sec=int(timeout_s), nanosec=int(timeout_s % 1.0 * 1e9))
        errors = {}

        def on_feedback(message):
            """Keep the largest errors over the arms that move."""
            feedback = message.feedback
            errors['m'] = max(getattr(feedback, f'{arm}_error_m') for arm in targets)
            errors['rad'] = max(getattr(feedback, f'{arm}_error_rad') for arm in targets)
            errors['still'] = settled.add(self._joints.latest('torso_joint')[0],
                                          errors['m'], errors['rad'])

        settled = Settled()

        def send():
            """Send the goal. SAFETY: nothing may have gone wrong while this call waited."""
            self.check()
            return self._client.send_goal_async(goal, feedback_callback=on_feedback)

        accepted = self._on_ros_thread(send)
        result = None
        try:
            handle = self._wait(lambda: accepted.done() and accepted.result(), ACCEPT_WAIT_S)
            if handle is None:
                stopped = Moved(FAILED, 'the arm server did not answer the goal in time')
            elif not handle.accepted:
                return Moved(FAILED, 'the arm server rejected the goal')
            else:
                result = self._on_ros_thread(handle.get_result_async)
                stopped = self._follow(result, timeout_s, watch, errors)
        except BaseException:
            # SAFETY: whatever it is, the goal does not outlive it
            self._end_goal(accepted, result)
            raise
        if stopped is not None:
            if not self._end_goal(accepted, result):
                raise Stop('fault', f'{stopped.message}, and the goal was not seen to end')
            return stopped
        answer = result.result().result
        return Moved(outcome_of(answer.outcome, answer.message), answer.message)

    def _follow(self, result, timeout_s, watch, errors):
        """Wait for `result`; return a Moved when the goal has to be canceled, else None."""
        move = self.settings.move
        started, best_m = self._joints.latest('torso_joint')[0], -math.inf
        while not result.done():
            self.check()
            if watch is not None:
                clearance, nearest = self.clearance(watch)
                best_m = max(best_m, clearance)
                if clearance < watch.limit(best_m):
                    return Moved(STOPPED, f'{nearest} came to {clearance * 1e3:.0f} mm '
                                          'under way, off the checked line')
            if errors.get('still') and (errors['m'] <= move.near_enough_m
                                        and errors['rad'] <= move.near_enough_rad):
                return Moved(NOT_REACHED, f'settled {errors["m"] * 1e3:.1f} mm '
                                          f'{errors["rad"]:.3f} rad from the target')
            if self._joints.latest('torso_joint')[0] - started > timeout_s + RESULT_MARGIN_S:
                return Moved(FAILED, 'the arm server sent no result')
            time.sleep(POLL_S)
        return None

    def clearance(self, watch):
        """Return (m, between what) for `watch`'s arm and scene as measured now."""
        fixed = self.settings.fixed_frame
        links = {link: self._pose(fixed, f'{watch.arm}_{link}')[:3, 3]
                 for link in reach.ARM_LINKS}
        return reach.arm_clearance(watch.scene, self._pose(fixed, self.grasp_frames[watch.arm]),
                                   links)

    def _end_goal(self, accepted, result):
        """
        Cancel a goal and wait until it is seen to end; return whether it was.

        `accepted`: the future of its handle, maybe still unanswered. `result`: the future of
        its result, or None when it was not asked for yet.

        SAFETY: an answer that comes late is waited for, up to END_WAIT_S, since the goal would
        run without anyone to cancel it. Meanwhile the operator is told to use the estop, and a
        cancel that was not acknowledged is sent again.
        """
        started = time.monotonic()
        reply, sent, told = None, 0.0, started + CANCEL_WAIT_S - WARN_EVERY_S
        while True:
            now, state = time.monotonic(), 'THE GOAL WAS NOT ANSWERED, so it cannot be canceled'
            try:
                if accepted.done():
                    handle = accepted.result()
                    if not handle.accepted or (result is not None and result.done()):
                        break
                    acknowledged = reply is not None and reply.done() and (
                        reply.result().goals_canceling or reply.result().return_code
                        == CancelGoal.Response.ERROR_GOAL_TERMINATED)
                    state = 'The cancel was acknowledged but the goal has not ended' \
                        if acknowledged else 'THE CANCEL WAS NOT ACKNOWLEDGED'
                    if reply is None or (not acknowledged and now - sent > CANCEL_WAIT_S):
                        reply, sent = self._on_ros_thread(
                            handle.cancel_goal_async, CANCEL_WAIT_S), now
                    if result is None:
                        result = self._on_ros_thread(handle.get_result_async, CANCEL_WAIT_S)
            except Exception as error:  # whatever it is, the goal still has to be ended
                state = f'THE GOAL COULD NOT BE CANCELED YET ({error})'
                if not self._thread.is_alive():
                    started = -math.inf
            if now - told >= WARN_EVERY_S:
                told = now
                self.say(f'*** {state}: the arm may be moving, or start to. Use the estop. ***')
            if now - started > END_WAIT_S:
                self.goals_ended = False
                self.say(f'*** {state}, and this program no longer waits for it: USE THE ESTOP. '
                         '***')
                return False
            time.sleep(POLL_S)
        if now - started > CANCEL_WAIT_S:
            self.say('The goal has ended.')
        self.goals_ended = True
        return True

    def pause(self, wait_s):
        """Send nothing for `wait_s` (s, steady); Stop as check()."""
        self._wait(lambda: False, wait_s)

    # -- looking ----------------------------------------------------------------------

    def _sway_in(self, frame):
        """Return the most (m, rad) the body moved in `frame` in the last window, or None."""
        sway = self.settings.sway
        found = self._latest(frame, sway.body_frame)
        if found is None:
            return None
        newest, step_ns = Time.from_msg(found.header.stamp), sway.window_s * 1e9 / (
            SWAY_SAMPLES - 1)
        try:
            return spread([transform_to_matrix(self._tf.lookup_transform(
                frame, sway.body_frame, Time(
                    nanoseconds=newest.nanoseconds - int(number * step_ns),
                    clock_type=newest.clock_type)).transform) for number in range(SWAY_SAMPLES)])
        except (TransformException, ValueError):
            return None

    def swaying(self):
        """
        Return why the body sways too much to look, with how far it went, or None.

        The leg joints tell how far it moves over the left foot, and live odometry how far it
        moves over the floor, which also shows a sole that rocks. The larger one counts.
        """
        settings, sway = self.settings, self.settings.sway
        # Stop when the transforms lag
        self._pose(settings.fixed_frame, sway.body_frame)
        found = [self._sway_in(settings.fixed_frame)]
        if self.foot_in_odom()[1] == ODOM_OK:
            found.append(self._sway_in(settings.odom_frame))
        if None in found:
            return f'its transforms do not cover the last {sway.window_s:g} s yet'
        m, rad = np.max(found, axis=0)
        if m <= sway.limit_m and rad <= sway.limit_rad:
            return None
        return (f'{sway.body_frame} moved {m * 1e2:.1f} cm and {math.degrees(rad):.1f} deg end to '
                f'end within {sway.window_s:g} s; at most {sway.limit_m * 1e2:.1f} cm and '
                f'{math.degrees(sway.limit_rad):.1f} deg can be used')

    def quiet(self):
        """Wait up to sway.timeout_s for a quiet spell; return None, or swaying()'s last text."""
        deadline = time.monotonic() + self.settings.sway.timeout_s
        while (why := self.swaying()) is not None and time.monotonic() < deadline:
            self._wait(lambda: False, SWAY_POLL_S)
        return why

    def look(self, arm):
        """Wait until `arm` is still, then return a session.Look of a burst taken after that."""
        capture, joints = self.settings.capture, self.moving_joints[arm]

        def still():
            """Return the newest joint stamp once the joints have been still up to it."""
            newest = self._joints.latest('torso_joint')[0]
            travel = self._joints.travel(joints, newest - capture.still_s, newest)
            return newest if travel <= capture.still_rad else None

        since = self._wait(still, capture.still_timeout_s)
        if since is None:
            return Look(problem=f'the arm did not come to rest in {capture.still_timeout_s:g} s')
        images, last = [], since
        deadline = time.monotonic() + capture.burst_timeout_s
        while len(images) < capture.frames and time.monotonic() < deadline:
            self.check()
            for image in list(self._images[arm]):
                stamp = seconds(image.header.stamp)
                if stamp > since and (not images or stamp >= last + capture.frame_gap_s):
                    images.append(image)
                    last = stamp
                    if len(images) == capture.frames:
                        break
            time.sleep(POLL_S)
        if not images:
            return Look(problem=f'no new image on {self.color_topics[arm]} in '
                                f'{capture.burst_timeout_s:g} s')
        frames, dropped = [], []
        for image in images:
            frame, why = self._frame(arm, image, joints)
            if why is None:
                frames.append(frame)
            else:
                dropped.append(why)
        return Look(tuple(frames), tuple(dropped))

    def _at(self, target, source, stamp):
        """Return `source`'s 4x4 pose in `target` at header `stamp`; TransformException without."""
        return transform_to_matrix(self._tf.lookup_transform(
            target, source, Time.from_msg(stamp)).transform)

    def _frame(self, arm, image, joints):
        """
        Return (session.Frame, None) of a CompressedImage, or (None, why it is dropped).

        Every pose is the one at the image's own stamp; the newest never stands in for a missing
        one, since the pelvis sways.
        """
        settings, stamp = self.settings, image.header.stamp
        base, optical = settings.base_frame, image.header.frame_id
        mount = getattr(settings.arms, arm).mount_frame
        time_s, problem = seconds(stamp), []

        def poses():
            """Return the frame's required poses, or None while TF does not have them all."""
            try:
                return (self._at(base, mount, stamp), self._at(mount, optical, stamp),
                        {side: self._at(base, getattr(settings.feet, side), stamp)
                         for side in ARMS},
                        self._at(settings.fixed_frame, optical, stamp))
            except TransformException as error:
                problem[:] = [str(error)]
                return None

        found = self._wait(poses, settings.capture.tf_wait_s)
        if found is None:
            return None, f'no transforms at its stamp ({problem[0]})'
        covered = self._wait(lambda: self._joints.latest('torso_joint')[0] >= time_s,
                             settings.capture.tf_wait_s)
        travel = self._joints.travel(joints, time_s - settings.capture.still_s, time_s)
        if covered is None or not travel <= settings.capture.still_rad:
            return None, 'the arm moved'
        return Frame(bytes(image.data), 'png' if 'png' in image.format else 'jpg',
                     (stamp.sec, stamp.nanosec), *found, self._odometry(stamp),
                     self._joints.at(time_s)), None

    def _odometry(self, stamp):
        """Return the pelvis's 4x4 pose in the odometry frame at `stamp`, or None without one."""
        settings = self.settings
        if self.foot_in_odom()[1] != ODOM_OK:
            return None

        def pose():
            """Return the pose once odometry has reached the stamp."""
            try:
                return [self._at(settings.odom_frame, settings.base_frame, stamp)]
            except TransformException:
                return None
        found = self._wait(pose, settings.capture.tf_wait_s)
        return None if found is None else found[0]

    def close(self):
        """Stop the ROS thread and destroy the node."""
        self._closing = True
        # an empty task ends the wait it may be in. The executor's shutdown() destroys what that
        # wait uses, so the thread has to be out of it first
        self._executor.create_task(lambda: None)
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            # it hangs in a callback, and ends with the process
            return
        self._executor.shutdown(timeout_sec=2.0)
        self.destroy_node()


def pose_message(T, frame):
    """Return 4x4 pose `T` in `frame` as a PoseStamped."""
    message = PoseStamped(pose=matrix_to_pose(T))
    message.header.frame_id = frame
    return message


def reach_profile(robot):
    """Return golem_skills' RobotProfile of `robot`, which names the grasp frames."""
    from golem_skills.robots import robot_profile
    return robot_profile(robot)


class Operator:
    """Ask on the terminal before each move, or let every move go with `auto`."""

    def __init__(self, auto, check, say, stream=None):
        """`check()` runs while waiting for an answer and may raise; `stream`: the terminal."""
        self._auto, self._check, self._say = auto, check, say
        self._stream = sys.stdin if stream is None else stream

    def ask(self, text, always=False):
        """Show `text`, return GO, SKIP or STOP; `always` waits for an answer even with `auto`."""
        self._check()
        self._say(text)
        if self._auto and not always:
            return GO
        descriptor = self._stream.fileno()
        # SAFETY: what was typed before the question does not answer it
        termios.tcflush(descriptor, termios.TCIFLUSH)
        self._say(f'  {" / ".join(ANSWERS)}?')
        typed = b''
        while True:
            self._check()
            if not select.select([descriptor], [], [], 0.1)[0]:
                continue
            try:
                data = os.read(descriptor, 1024)
            except OSError:
                data = b''
            if not data:
                # the terminal is gone
                return STOP
            typed += data
            while b'\n' in typed:
                entry, typed = typed.split(b'\n', 1)
                answer = entry.decode(errors='replace').strip().lower()
                if answer in ANSWERS:
                    return answer
                self._say(f'  {" / ".join(ANSWERS)}?')


def default_out():
    """Return the package's bags folder in the source tree; Refused when it is not there."""
    workspace = Path(get_package_prefix('golem_sys_id')).parents[1]
    bags = workspace / 'src' / 'golem_sys_id' / 'bags'
    if not bags.is_dir():
        raise Refused(f'{bags} does not exist: give a folder with --out')
    return bags


def parse_arguments(arguments):
    """Return the parsed command line."""
    parser = argparse.ArgumentParser(
        # SAFETY: --real-robot is typed out, never completed from a shorter word
        prog='collect_hand_calibration', allow_abbrev=False,
        description='Collect hand-camera calibration views of a fixed checkerboard. Needs a '
                    'running lmg_sim, both grippers open and the board in view of '
                    "both hand cameras from the 'home' posture, or with --move-board of the "
                    "first arm's. Stay out of both arms' reach until it ends or asks for you.")
    parser.add_argument('--cols', type=int, required=True, help='inner corners along a row')
    parser.add_argument('--rows', type=int, required=True, help='inner corners along a column')
    parser.add_argument('--square-mm', type=float, required=True, help="a square's side, mm")
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS),
                        help='the arms to use, in this order (default: left right)')
    parser.add_argument('--move-board', action='store_true',
                        help='one hand at a time sees the board: stop between the arms, both at '
                             'home, to have it moved to the other hand')
    parser.add_argument('--surface-below-mm', type=float,
                        help="how far below the board's centre a table or other surface is, mm "
                             "(default: the settings'). This and --surface-extent-mm, or "
                             '--no-surface, must be given. With --move-board both must hold for '
                             'both places')
    parser.add_argument('--surface-extent-mm', type=float,
                        help="the distance from the board's centre to that surface's farthest "
                             "corner, mm (default: the settings')")
    parser.add_argument('--no-surface', action='store_true',
                        help="nothing but the board's stand is within reach of either arm: no "
                             'surface is checked')
    parser.add_argument('--color-stream',
                        help="the colour stream under each camera's namespace (default: the "
                             "settings', color/image_rect_raw/compressed)")
    parser.add_argument('--auto', action='store_true',
                        help='move without asking; otherwise each move is confirmed here. '
                             'With --move-board, moving the board is confirmed here anyway')
    parser.add_argument('--real-robot', action='store_true',
                        help='allow ROS domain 0, the real robot: the arms go home before the '
                             'board is placed, every move and the start of the second arm are '
                             'confirmed here, and the first goal that goes wrong ends the run. '
                             'Goes with neither --auto nor --move-board. On another domain it '
                             'keeps the same rules, to rehearse')
    parser.add_argument('--out', type=Path,
                        help="the folder the run's folder goes in (default: golem_sys_id/bags)")
    parser.add_argument('--config', type=Path,
                        help='the settings file (default: config/h12/hand_calibration.yaml)')
    options = parser.parse_args(arguments)
    if len(set(options.arms)) != len(options.arms):
        parser.error('--arms names an arm twice')
    # SAFETY: a moved board would bring a person within reach of a powered hand
    if options.real_robot and (options.auto or options.move_board):
        parser.error('--real-robot goes with neither --auto nor --move-board')
    surface = (options.surface_below_mm, options.surface_extent_mm)
    if options.no_surface and surface != (None, None):
        parser.error('--no-surface goes with neither --surface-below-mm nor --surface-extent-mm')
    return options


def make_settings(options):
    """Return the Settings of the command line's file, with what the command line changes."""
    path = options.config or (Path(get_package_share_directory('golem_sys_id')) / 'config'
                              / 'h12' / 'hand_calibration.yaml')
    try:
        settings = load_settings(path)
    except OSError as error:
        raise Refused(f'the settings file cannot be read: {error}') from None
    given = {name: value * 1e-3 for name, value in (
        ('surface_below_m', options.surface_below_mm),
        ('surface_extent_m', options.surface_extent_mm)) if value is not None}
    settings = replace(settings, scene=replace(settings.scene, **given))
    # SAFETY: whether a surface is within the arms' reach is stated, never assumed
    if (settings.scene.surface_below_m is None) != options.no_surface:
        raise Refused(
            f'--no-surface, but {path} has scene.surface_below_m' if options.no_surface else
            "it is not known whether a table is within the arms' reach: give --surface-below-mm "
            'and --surface-extent-mm for one, or --no-surface when there is none')
    check_surface(settings.scene)
    if options.color_stream is not None:
        settings = replace(settings, color_stream=options.color_stream)
    if options.real_robot:
        settings = replace(settings, limits=replace(settings.limits, faults_in_a_row=1))
    return settings


def collect(options, domain, interrupted, say):
    """Run a collection; return the process's exit code (main's docstring)."""
    from golem_sys_id.hand_calibration.belief import BoardBelief
    from golem_sys_id.hand_calibration.board import BoardSpec, detect
    from golem_sys_id.hand_calibration.body_moves import shipped_policy
    from golem_sys_id.hand_calibration.view_planner import PlannerConfig, ViewPlanner
    spec = BoardSpec(options.cols, options.rows, options.square_mm * 1e-3)
    settings = make_settings(options)
    planner_config = PlannerConfig(**{
        key: tuple(value) if isinstance(value, list) else value
        for key, value in settings.planner.items()})
    parent = options.out or default_out()

    # SAFETY: rclpy's own handler would end the context before a goal could be canceled
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO, domain_id=domain)
    robot = checker = None
    try:
        # builds while the robot is found
        robot = Robot(settings, options.arms, interrupted, say, options.real_robot)
        checker = reach.ReachProcess(settings.robot, poll=robot.check)
        robot.prepare()
        robot.need_policy(shipped_policy(settings.robot))
        say("waiting for the arm's model")
        # before the run's folder is made, so one that says `running` really was
        checker.wait_ready()
        dataset = Dataset(parent, {
            'arguments': vars(options),
            'board': {'cols': spec.cols, 'rows': spec.rows, 'square_m': spec.square_m},
            'robot': settings.robot, 'domain': domain, 'arm_server': robot.arm_servers(),
            'topics': {'color': dict(robot.color_topics)}, 'settings': asdict(settings)})
        dataset.static_transforms(robot.static_transforms())
        say(f'images: {dataset.images}')
        outcome = session.Session(
            robot, checker, Operator(options.auto, robot.check, say), dataset, settings, spec,
            options.arms, detect=detect, make_belief=BoardBelief,
            make_planner=lambda camera: ViewPlanner(spec, camera.K, camera.D, camera.size,
                                                    planner_config),
            move_board=options.move_board, real_robot=options.real_robot, say=say).run()
        dataset.static_transforms(robot.static_transforms())
        say_outcome(outcome, dataset, say)
        if outcome.get('kind') == 'setup':
            return 2
        return 0 if outcome['state'] == 'complete' else 1
    finally:
        if checker is not None:
            checker.close()
        if robot is not None:
            robot.close()
        rclpy.try_shutdown()


def say_outcome(outcome, dataset, say):
    """Tell the operator how the run ended and where its data is."""
    if outcome['state'] == 'stopped':
        say(f'STOPPED ({outcome["kind"]}): {outcome["reason"]}')
        say('The arms hold where they are; nothing moves them home.' if outcome['arms_held'] else
            '*** The last goal was not seen to end: the arm may still move. USE THE ESTOP. ***')
    else:
        say(f'{outcome["state"]}: both arms are home')
    for arm, report in outcome['arms'].items():
        say(f'{arm} arm: {report["end"]}'
            + (f': {session.coverage_text(session.ArmReport(**report))}'
               if report['coverage'] else ''))
    say(f'run: {dataset.root}')
    say(f'images: {dataset.images}')


def main(arguments=None):
    """
    Run the collector.

    Exits 0 when every arm covered its views, 1 when the run ended short of that, and 2 when it
    refused to start.
    """
    options = parse_arguments(remove_ros_args(sys.argv if arguments is None else
                                              ['', *arguments])[1:])
    interrupted = threading.Event()

    def say(text):
        """Tell the operator `text`."""
        # SAFETY: a closed terminal must not keep a goal from being canceled
        with contextlib.suppress(OSError, ValueError):
            print(text, flush=True)

    try:
        domain = checked_domain(os.environ.get('ROS_DOMAIN_ID'), options.real_robot)
        # SAFETY: the operator reaches in to move the board, which --auto cannot confirm
        moved_board = options.move_board and len(options.arms) > 1
        if not sys.stdin.isatty() and (moved_board or not options.auto):
            raise Refused('stdin is not a terminal, so ' + (
                'nobody could confirm that the board was moved to the other hand: run it in a '
                'terminal, or without --move-board when both hands see it' if moved_board else
                'no move could be confirmed: run it in a terminal, or give --auto to move '
                'without asking'))
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, lambda *_: interrupted.set())
        sys.exit(collect(options, domain, interrupted, say))
    except (Refused, Stop, reach.ReachError, ValueError, TypeError) as error:
        say(f'not started: {error}')
        sys.exit(2)


if __name__ == '__main__':
    main()
