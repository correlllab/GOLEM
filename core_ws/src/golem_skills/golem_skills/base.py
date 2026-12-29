#!/usr/bin/env python3
"""
Hold the machinery every skill shares: clients, camera caches, perception, motion.

SkillsBase is the node every skill mixin plugs into (SkillsNode in node.py
inherits from it and from every mixin under skills/). It owns:

  * the clients: /grasp_frame_target (the arm controller) and the measured
    grasp-frame poses it publishes, the per-arm gripper services,
    gemini_query, sam_segment and graspgen;
  * the head-camera caches (color, aligned depth, intrinsics), the hand
    cameras' recent frames (hand_camera.HandCameraCache: color, aligned depth
    and intrinsics, paired by stamp in hand_frame) and TF;
  * action and service calls via actions.clients (goal state lives in actions.execution);
  * the perception pipeline (query_gemini, segment, detect_object_cloud,
    head_sighting, plan_grasp) and the motion primitives (move_frame_to,
    servo_frame_to_world, goto_posture, the gripper calls);
  * the arm halt on /safety/heartbeat (arm_halt_reason).

Skill deadlines, arm-move waits, the grip-hold period and the camera waits count robot time
(robot_now): the node's clock, the sim's /clock, under use_sim_time, and the steady clock
otherwise. The heartbeat's silence counts the steady clock always, and so do the waits on
services, the action accepts and the cancels: host and link latency, not robot time.
"""

import collections
import copy
import functools
import math
import threading
import time

import numpy as np

from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import (Point, Pose, PoseStamped, Quaternion, TransformStamped,
                               Vector3Stamped)
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import Bool

from tf2_ros import (Buffer, StaticTransformBroadcaster, TransformBroadcaster,
                     TransformListener, TransformException)

from custom_ros_messages.srv import GeminiPoint, GeminiQuery, SamSegment, GraspGen
from custom_ros_messages.action import GraspFrameTarget
from custom_ros_messages.action import (
    SkillNavigate, SkillGrasp, SkillPlace,
    SkillStep, SkillFrontierExplore, SkillLocate, SkillApplyWrench,
)
from magpie_msgs.srv import SetGripperPosition, SetGripperForce
from magpie_msgs.msg import GripperState
from std_srvs.srv import Trigger

from .actions.clients import ROBOT_WAIT_POLL_SEC, SkillClients
from .arm_planner import ArmPlanClient
from .perception import Perception
from .perception_utils import (line_waypoints, matrix_to_pose, pose_quat, pose_to_matrix,
                               pose_xyz, quat_geodesic, transform_to_matrix)
from .box_sources import BOX_SOURCES, DETECTIONS_SUFFIX, make_box_source
from .target_memory import ObjectMemory
from .hand_camera import HandCameraCache, HEAD_FRAME_HISTORY
from .grasp_synthesis import DEFAULT_METHOD, METHODS, method_name
from model_server.model_logging import _log_root
from .hands import DEX3_NS
from .robots import ARMS, DEFAULT_ROBOT, ROBOTS, SLAM_FRAME, arm_of, robot_profile
from .contact_guard import ContactGuard, guarded, load_arm_joints
from .balance_guard import (LEG_FLOOR_MARGIN_RAD, LEG_RECOVERED_MARGIN_RAD,
                            LEG_STATE_MAX_AGE_SEC, LEG_TREND_MARGIN_RAD, PULL_IN_MAX_M,
                            PULL_IN_STEP_M, RELIEVE_SLACK_M, LeanTrend, arm_extension,
                            lean_warning, load_estop_limits, load_leg_limits, pull_in,
                            relieves, worst_margin)
from .joint_log import OrderReader
from .run_telemetry import RunRecorder, describe_goal, run_dir


CAMERA_NS = '/realsense/head'
# The RealSense streams under a camera namespace: color (JPEG), depth aligned to
# the color grid (compressedDepth, uint16 mm), intrinsics. The hand cameras' color
# has another name: cl_realsense's h12_hand_cameras.launch.py.
COLOR_STREAM = 'color/image_raw/compressed'
HAND_COLOR_STREAM = 'color/image_rect_raw/compressed'
DEPTH_STREAM = 'aligned_depth_to_color/image_raw/compressedDepth'
CAMERA_INFO_STREAM = 'color/camera_info'
COLOR_IMAGE_TOPIC = f'{CAMERA_NS}/{COLOR_STREAM}'
DEPTH_IMAGE_TOPIC = f'{CAMERA_NS}/{DEPTH_STREAM}'
CAMERA_INFO_TOPIC = f'{CAMERA_NS}/{CAMERA_INFO_STREAM}'

# per-arm gripper namespace: the magpie driver and the sims serve <ns>/set_position,
# <ns>/set_force, <ns>/open and <ns>/close and publish <ns>/state; all but
# Isaac's sim also serve <ns>/reset_overload
GRIPPER_NS = {'left': '/left/gripper', 'right': '/right/gripper'}

# N, the grip-force limit set before every close. The magpie driver gives each finger
# half of it as a Dynamixel torque limit (magpie_control's Gripper.N_to_load): 25.7 N is
# limit 601, the driver's default, about 12.9 N per finger; 15 N is limit 341, 7.5 N.
# In 60 s holds of a soft object on the H1-2's left gripper (2026-12-08) the driver
# logged 126 overload errors at 25.7 N and 13 at 15 N; the grip-hold loop cleared them,
# and no service call failed. Pass a lower force_n to close_gripper for fragile objects.
# golem_robocasa's bridge applies the value to each pad, clipped at 32 N.
GRIP_FORCE_N = 25.7
# Hz of the grip-hold loop (close_gripper, _grip_hold_loop). The magpie fingers
# are Dynamixels that trip into OVERLOAD while holding against an object and
# then go limp, dropping it; reset_overload clears that without opening the
# fingers, so a thread per arm calls reset_overload then close every tick. The
# loop prevents those gripper overload crashes. It outlives the skill that
# started it (the object is still held after /skill/grasp returns) and stops
# only when the gripper is commanded to an aperture again (open_gripper,
# set_gripper) or the node exits (daemon thread).
GRIP_HOLD_RATE_HZ = 5.0
# s per service call inside the loop: well under the 1/rate period so a stalled
# gripper service cannot drag the loop off cadence; a timed-out tick is retried
GRIP_HOLD_CALL_TIMEOUT_SEC = 0.15
# A dead gripper service fails two calls per tick; warn once per this many
# consecutive failed ticks. Failures are never fatal: a flaky gripper service
# must not turn a good grasp into a failed goal.
GRIP_HOLD_WARN_EVERY = 25
# s of ROS time (sim time in the sim) waited after an open or close before the
# arm moves: the /close Trigger returns before the fingers have finished
# travelling, so without it the arm moves while the gripper is still moving
GRIPPER_SETTLE_SEC = 1.0
# mm, full-open aperture: the magpie driver clamps set_position to 0-106 mm, so
# open_gripper maps 0..1 onto 0..106 mm
GRIPPER_MAX_WIDTH_MM = 106.0
# mm: an aperture at or above this after the close means the fingers did not
# close: the jaws open to 106 mm on the real MAGPIE (108 in the sim), and
# every part the battery sweep held read under 60 mm. Its closes that stayed
# this open (fingertips blocked on the part's top) moved the part 0-4.9 cm on
# a 10 cm lift, dragged rather than held; held parts rose 5-10.5 cm. A part
# wider than this cannot be grasped.
OPEN_GRIP_MIN_MM = 90.0
# s of robot time to wait for the Magpie's state to read open after the open
# command's own settle (gripper_released)
RELEASE_OPEN_WAIT_SEC = 2.0
# mm: the opening must exceed the released object's width (the aperture held before
# the open) by this before the hand moves, besides OPEN_GRIP_MIN_MM
RELEASE_OPEN_MARGIN_MM = 20.0
# mm: a state may read this much less than the one before it and still count as
# opening or settled; a larger drop is fingers closing again
RELEASE_OPEN_SETTLE_TOL_MM = 2.0
# s; debug TF frames are re-broadcast at this period so they stay visible in RViz
TF_REPUBLISH_PERIOD_SEC = 0.1

# m: once the measured world error exceeds the best so far by this much, the
# drift fixes are moving the base rather than the hand (arm blocked by contact,
# the balance controller stepping away from the reach) and only chase the target
SERVO_DIVERGE_M = 0.01


def servo_stalled(lin, best_lin, progress_min):
    """
    Return whether a drift fix brought the world error less than progress_min below the best.

    lin and best_lin are the measured world-frame position errors (m) after this fix and the
    best before it, progress_min in m; None for progress_min never stalls (the servo's
    default).
    """
    if progress_min is None or best_lin is None:
        return False
    return lin > best_lin - progress_min


def bounded_shift(position, anchor, max_shift):
    """
    Return position (m, pelvis frame) moved to within max_shift (m) of anchor.

    None for max_shift leaves it where it is. A drift fix's target re-resolved from the world
    moves in the pelvis frame as the robot turns; bounded, a robot turned by its own push on
    a blocked hand does not walk the target further into what blocks it.
    """
    position = np.asarray(position, dtype=float)
    if max_shift is None:
        return position
    anchor = np.asarray(anchor, dtype=float)
    shift = position - anchor
    norm = float(np.linalg.norm(shift))
    if norm <= max_shift:
        return position
    return anchor + shift * (max_shift / norm)


# Early stop of an arm move (_send_grasp_move's stable_stop_msgs): a feedback
# counts as unchanged when both errors stay within these bands of the running
# reference. Above the arm's steady-state jitter (~0.1 mm, <1 mrad), so a
# settled hold is recognized, and well below real motion.
ARM_MOVE_STABLE_EPS_LIN = 0.0005    # m
ARM_MOVE_STABLE_EPS_ANG = 0.002     # rad
# Unchanged feedbacks in a row (25 Hz from the arm controller) that end a
# move early: the arm has settled short of the controller's own tolerance
# (golem_upper_ik's configs' threshold_linear and threshold_angular), where
# it would hover until the goal's timeout. The grasp and place skills
# pass it to the moves they command.
ARM_MOVE_STABLE_STOP_MSGS = 20

# SAFETY: s of robot time a hand may come no nearer to its goal while it is farther off than
# NO_PROGRESS_OFF_M / NO_PROGRESS_OFF_RAD; then the goal ends, so that a hand held by
# furniture does not press on until the timeout. NEARER_M / NEARER_RAD: how much nearer counts
NO_PROGRESS_SEC = 1.5
NO_PROGRESS_OFF_M = 0.010
NO_PROGRESS_OFF_RAD = 0.10
NEARER_M = 0.002
NEARER_RAD = 0.01

# How an arm controller ended a /grasp_frame_target goal that did not reach its
# target without a fault: its timeout or a hold pinned at a joint limit
# (NOT_REACHED). Every other abort (outcome FAILED: a stale /lowstate, an
# execution failure, a fault, a bad target) halts the arms for the rest of the
# skill goal (_note_arm_move_status). Path planning runs in golem_skills
# (arm_planner.ArmPlanClient) before any command is sent to the controller.
NOT_REACHED = GraspFrameTarget.Result.NOT_REACHED
FAILED = GraspFrameTarget.Result.FAILED
# s past its timeout a direct /grasp_frame_target goal's result is waited for
ARM_RESULT_MARGIN_SEC = 10.0


# s of robot time a posture move may take, planning, the path and the hold
# included (the controllers' default is 5 s)
POSTURE_TIMEOUT_SEC = 60.0
# m, rad: the largest step one UNPLANNED /grasp_frame_target goal may ask of a
# pinch frame at once; a longer one is passed through at BLEND_ROW_SPEED
# (_send_grasp_move). golem_upper_ik runs a direct goal as fast as its joint
# limits allow: 0.5-1.15 m/s for a 0.3-0.4 m move, and two such returns from a
# stretched reach made the ALMI-standing H1-2 walk 0.72 m and fall (RoboCasa
# Blocks sim); a hand near 0.2 m/s keeps the lean as at 0.08 m/s. Planned
# goals are timed by the planner (0.30 m/s).
DIRECT_GOAL_MAX_M = 0.10
DIRECT_GOAL_MAX_RAD = 0.35
# m, rad: a hand that stops on the way of a move within these of its goal goes on to the
# next one; only the last goal uses the caller's tolerance
SPLIT_LIN_TOL = 0.025
SPLIT_ANG_TOL = 0.10
# m, rad: how far apart the goals of an arm move are; each is
# replaced by the next once every hand is within BLEND_NEAR_M / BLEND_NEAR_RAD of it.
# The whole-body controller solves each goal from the arms' present posture: with goals 5 cm
# apart it can stop at a joint limit up to 5 cm short, with 2 cm it follows the planned path
BLEND_STEP_M = 0.02
BLEND_STEP_RAD = 0.07
BLEND_NEAR_M = 0.02
BLEND_NEAR_RAD = 0.10
# m, rad: the last stretch of a way that is one goal. The arm controller refuses an end pose
# in which the arm would touch the body; the hand then stands this far from it and not beside
# it, where the next move could not start. SAFETY: no longer: a hand goes to a goal 0.10 m
# off at 0.5 m/s in the sim, too fast for the arm guard near the hips.
LAST_GOAL_M = 0.05
LAST_GOAL_RAD = 0.175
# s of robot time a whole move may fall behind its plan
BLEND_LATE_MAX_SEC = 20.0
# s of delay (feedback, a slow hand) the goals after it may make up; the rest shifts the plan
BLEND_CATCH_UP_SEC = 0.1
# m/s: the mean speed of a straight row of goals passed through, its rotation counted as an
# arc of BLEND_ROT_RADIUS_M; it starts and stops slowly, so its peak is 1.5 times this: 0.30,
# the mean speed golem_ompl plans at
BLEND_ROW_SPEED = 0.20
BLEND_ROT_RADIUS_M = 0.20
# s of robot time each goal of a retraction after a balance trip may take
RETRACT_GOAL_SEC = 6.0
# the tag of the contact guard's back-off move, which the guard itself does not judge
CONTACT_BACKOFF_TAG = 'contact back-off'


def split_direct_goal(starts, targets, step_m=DIRECT_GOAL_MAX_M,
                      step_rad=DIRECT_GOAL_MAX_RAD):
    """
    Return the goals (arm -> Pose dicts) that move each arm from `starts` to `targets` in steps.

    `starts` and `targets`: arm -> Pose in one frame. Each arm's straight line is
    cut into waypoints at most `step_m` / `step_rad` apart (line_waypoints); the
    goals advance every arm together, an arm with fewer waypoints holding its
    target, and the last goal is `targets` itself.
    """
    lines = {arm: line_waypoints(starts[arm], pose, step_m, step_rad)
             for arm, pose in targets.items()}
    n = max(len(w) for w in lines.values())
    goals = [{arm: w[min(k, len(w) - 1)] for arm, w in lines.items()} for k in range(n)]
    goals[-1] = dict(targets)
    return goals


def with_one_last_goal(goals, times):
    """
    Return a path's (goals, times) with one goal in place of its last short stretch.

    `goals`: arm -> Pose dicts. Dropped are those before the last from which every hand has
    at most LAST_GOAL_M / LAST_GOAL_RAD left to go.
    """
    first = len(goals) - 1
    while first > 0 and all(pose_within(pose, goals[-1][arm], LAST_GOAL_M,
                                        LAST_GOAL_RAD)
                            for arm, pose in goals[first - 1].items()):
        first -= 1
    # a goal is due where its own time says, but nothing waits for the last one's
    return [*goals[:first], goals[-1]], times[:first + 1]


def row_times(count, start, target, speed=BLEND_ROW_SPEED):
    """
    Return when a hand is due at each of `count` poses evenly spaced from `start` to `target`.

    s from the start, for a smoothstep in time of mean speed `speed` [m/s] along the line,
    its turn counted as an arc of BLEND_ROT_RADIUS_M.
    """
    length = max(float(np.linalg.norm(pose_xyz(target) - pose_xyz(start))),
                 BLEND_ROT_RADIUS_M * quat_geodesic(pose_quat(start), pose_quat(target)))
    # where 3t^2 - 2t^3 reaches each share of the way
    share = np.arange(1, count + 1) / count
    return tuple(length / speed * (0.5 - np.sin(np.arcsin(1.0 - 2.0 * share) / 3.0)))


class Progress:
    """Watch whether the hands still come nearer to an arm goal."""

    def __init__(self, since):
        """Start at robot time `since` [s]; a later start does not count as standing."""
        self.lin, self.ang, self.at = math.inf, math.inf, since

    def add(self, lin, ang, now):
        """Take the error (m, rad) read at robot time `now` [s]."""
        if lin < self.lin - NEARER_M or ang < self.ang - NEARER_RAD:
            self.lin, self.ang = min(self.lin, lin), min(self.ang, ang)
            self.at = max(self.at, now)

    def ends(self):
        """Return the robot time [s] at which the hands have stood for NO_PROGRESS_SEC."""
        return self.at + NO_PROGRESS_SEC


# m: after a posture's plan fails, each hand first climbs this far straight up
# (pelvis +Z) and the plan is tried once more from there; the climb also lifts a
# hand left low over the table.
POSTURE_RETRY_CLIMB_M = 0.05


def pose_within(pose, target, lin_tol, ang_tol):
    """Return whether Pose `pose` is within `lin_tol` m and `ang_tol` rad of Pose `target`."""
    d = math.dist((pose.position.x, pose.position.y, pose.position.z),
                  (target.position.x, target.position.y, target.position.z))
    a = quat_geodesic(
        (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
        (target.orientation.x, target.orientation.y, target.orientation.z,
         target.orientation.w))
    return d <= lin_tol and a <= ang_tol


# m, rad: a posture counts as reached when its move ends within these, also when
# the controller ends it short (NOT_REACHED). The H1-2's postures (prep, staging,
# the looks) put a wrist yaw at its limit, where the hold ends pinned short: in the
# RoboCasa Blocks batches 95 of the 98 posture moves logged as failed ended so,
# 14-28 mm and up to 0.115 rad from the posture (two more were planning failures,
# one ended 12 mm short). A posture only clears the hands from the head camera's
# view or starts a move that measures where the hand is (the approaches, the
# looks), so that is reached for its purpose (goto_posture).
POSTURE_LIN_TOL = 0.035
POSTURE_ANG_TOL = 0.15
# s of robot time to wait for a measured grasp-frame pose published after the request
GRASP_POSE_WAIT_SEC = 0.5

# s of steady time; default of the `heartbeat_timeout` parameter: the longest
# /safety/heartbeat (10 Hz) may stay silent before arm motion halts
HEARTBEAT_TIMEOUT_SEC = 0.5

# Skills whose runs get a run_telemetry directory
RECORDED_SKILLS = frozenset({'grasp', 'place'})

# skill name -> (action type, action server name); SkillsNode serves every
# entry
SKILL_ACTIONS = {
    'navigate':    (SkillNavigate,   '/skill/navigate'),
    'grasp':       (SkillGrasp,      '/skill/grasp'),
    'place':       (SkillPlace,      '/skill/place'),
    'frontier_explore': (SkillFrontierExplore, '/skill/frontier_explore'),
    'step':        (SkillStep,       '/skill/step'),
    'locate':      (SkillLocate,     '/skill/locate'),
    'apply_wrench': (SkillApplyWrench, '/skill/apply_wrench'),
}


class SkillsBase(SkillClients, Perception, Node):
    """Hold the clients, camera caches, call plumbing, perception and motion every skill uses."""

    def __init__(self, node_name='golem_skills'):
        """Create the clients, caches, subscriptions and parameters every skill uses."""
        super().__init__(node_name)

        # One reentrant group for everything, so a skill's execute callback can
        # block on inner futures while the executor's other threads complete
        # them.
        self._cb_group = ReentrantCallbackGroup()

        # The robot the skills drive (robots.py): its grasp frames, named
        # configurations and grasp planner gripper. Read once: a running node
        # serves one robot.
        self.robot = robot_profile(self.declare_parameter(
            'robot', DEFAULT_ROBOT, ParameterDescriptor(
                description=f'robot the skills drive, one of {sorted(ROBOTS)}',
                read_only=True)).value)
        # TF frame a detected target is anchored in and re-resolved from before
        # each arm move (servo_frame_to_world), which cancels what the pelvis
        # moved in between
        self.world_frame = SLAM_FRAME
        self.get_logger().info(f'golem_skills: robot {self.robot.name}')

        # The hand the robot grasps with (hands.py): the Magpie gripper's
        # services below, or the Dex3-1 driver's open and close.
        magpie_ns = GRIPPER_NS if self.robot.hand == 'magpie' else {}
        self.gripper_clis = {
            arm: self.create_client(SetGripperPosition, f'{ns}/set_position',
                                    callback_group=self._cb_group)
            for arm, ns in magpie_ns.items()
        }
        self.gripper_open_clis = {
            arm: self.create_client(Trigger, f'{ns}/open', callback_group=self._cb_group)
            for arm, ns in magpie_ns.items()
        }
        self.gripper_close_clis = {
            arm: self.create_client(Trigger, f'{ns}/close', callback_group=self._cb_group)
            for arm, ns in magpie_ns.items()
        }
        self.gripper_force_clis = {
            arm: self.create_client(SetGripperForce, f'{ns}/set_force',
                                    callback_group=self._cb_group)
            for arm, ns in magpie_ns.items()
        }
        # clears a Dynamixel overload without opening the fingers; the grip-hold
        # loop's other call
        self.gripper_reset_clis = {
            arm: self.create_client(Trigger, f'{ns}/reset_overload',
                                    callback_group=self._cb_group)
            for arm, ns in magpie_ns.items()
        }
        # arm -> (thread, stop Event) of the running grip-hold loop
        self._grip_hold = {}
        # mm, the driver's published aperture per arm; tracks every close,
        # including the force-based /close, so it shows whether an object is held
        self._gripper_state_mm = {}
        # s of robot time each arm's last state arrived
        self._gripper_state_t = {}
        # each arm's recent states as (robot time s, mm): 20 s at the driver's 10 Hz
        self._gripper_trace = {arm: collections.deque(maxlen=200) for arm in magpie_ns}
        self.gripper_state_subs = {
            arm: self.create_subscription(
                GripperState, f'{ns}/state',
                lambda msg, a=arm: self._on_gripper_state(a, msg),
                10, callback_group=self._cb_group)
            for arm, ns in magpie_ns.items()
        }
        # mm, the aperture the driver reported after the last set_gripper per
        # arm; gripper_aperture's fallback before any state message
        self._gripper_actual_mm = {}
        # the Dex3-1 driver's named poses, per arm
        dex3_ns = DEX3_NS if self.robot.hand == 'dex3' else {}
        self.hand_open_clis = {
            arm: self.create_client(Trigger, f'{ns}/open', callback_group=self._cb_group)
            for arm, ns in dex3_ns.items()
        }
        self.hand_close_clis = {
            arm: self.create_client(Trigger, f'{ns}/close', callback_group=self._cb_group)
            for arm, ns in dex3_ns.items()
        }
        # joint name -> (position [rad], robot time it arrived [s]) from every
        # /joint_states message. More than one node publishes there, each its
        # own joints (golem_upper_ik's joint_state_publisher the body from
        # /lowstate; on the G1 dex_3's driver the fingers too), so the joints
        # are kept per name rather than as the last message. The grasp reach
        # check starts its IK at them.
        self._joints = {}
        self._joints_lock = threading.Lock()
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self._on_joint_state, 10,
            callback_group=self._cb_group)

        # gemini_query: image (+ text) -> text; gemini_point: image + prompt ->
        # pixel points; sam_segment: image + text/boxes -> mono8 mask;
        # graspgen: object cloud -> ranked 6-DOF grasps
        self.gemini_cli = self.create_client(
            GeminiQuery, 'gemini_query', callback_group=self._cb_group)
        self.gemini_point_cli = self.create_client(
            GeminiPoint, 'gemini_point', callback_group=self._cb_group)
        self.sam_cli = self.create_client(
            SamSegment, 'sam_segment', callback_group=self._cb_group)
        self.graspgen_cli = self.create_client(
            GraspGen, 'graspgen', callback_group=self._cb_group)

        # the arm controller's grasp-frame action and golem_ompl's path planner
        self.grasp_target_cli = ActionClient(
            self, GraspFrameTarget, '/grasp_frame_target', callback_group=self._cb_group)
        self.arm_planner = ArmPlanClient(
            self, self.robot.name, callback_group=self._cb_group)
        # arm -> (measured pinch-frame Pose in the pelvis frame, robot time it
        # arrived [s]) from the controller's /<arm>_grasp_frame_pose (25 Hz)
        self._grasp_poses = {}
        self.grasp_pose_subs = {
            arm: self.create_subscription(
                PoseStamped, f'/{arm}_grasp_frame_pose',
                lambda msg, a=arm: self._on_grasp_pose(a, msg),
                10, callback_group=self._cb_group)
            for arm in ARMS
        }
        # frame -> its 4x4 transform to its arm's pinch frame (fixed), read
        # from TF once (_pinch_offset)
        self._pinch_offsets = {}

        # SAFETY: arm motion halts on golem_safety's /safety/heartbeat. Nothing
        # beats until golem_safety can relay, then True at 10 Hz, then False
        # once its estop latches (until restart). No arm goal is sent before the
        # first true beat, after a false one (for the node's life), or while no
        # beat has come for `heartbeat_timeout`, and a goal in flight is
        # canceled on the server; a /grasp_frame_target goal the controller
        # ABORTS with any outcome but NOT_REACHED (a stale robot state, an
        # execution failure, a fault) halts the arms for the rest of the skill
        # goal; a planning failure fails only that move. See arm_halt_reason().
        self.declare_parameter('heartbeat_timeout', HEARTBEAT_TIMEOUT_SEC)
        self.arm_goal_min_timeout = float(self.declare_parameter(
            'arm_goal_min_timeout', 0.0, ParameterDescriptor(
                description='s of robot time: the least timeout of every /grasp_frame_target '
                            'goal; 0 keeps each goal\'s own')).value)
        # SAFETY: the steady clock, whatever use_sim_time says, so a golem_safety that has
        # stopped halts the arms while a sim's /clock stands still; a fake in the tests
        self._monotonic = time.monotonic
        # robot time is the node's clock (the sim's /clock) under use_sim_time
        self._sim_time = bool(self.get_parameter('use_sim_time').value)
        # self._monotonic() at the last beat
        self._last_beat = None
        self._safety_latched = False
        self._arm_halt_reason = None
        # whether the last arm goal ended in a planning failure (goto_posture's fallback),
        # and whether that failure was an obstacle at the goal itself
        self._last_planning_failed = False
        self._last_plan_message = ''
        self._last_goal_blocked = False
        # whether nobody checked its way against the obstacles (OBSTACLES_UNKNOWN, NO_PLANNER)
        self._last_way_unchecked = False
        # {leg joint: (lower, upper)} [rad] where golem_safety latches its estop, which the
        # balance guard measures to (balance_guard.py)
        self._estop_limits = self._load_estop_limits()
        # {leg joint: (lower, upper)} [rad], the end stops
        self._leg_limits = load_leg_limits(self.robot.name)
        # self._monotonic() when a leg joint last came on /joint_states, None before the first
        self._last_leg_reading = None
        # the least leg margin over the last seconds (the guard's trend term), and the
        # reason the guard stopped the arm move in flight (None while it has not)
        self._lean_trend = LeanTrend()
        self._balance_trip = None
        self._last_move_tripped = False
        self._stance_halt = None
        self.safety_heartbeat_sub = self.create_subscription(
            Bool, '/safety/heartbeat', self._on_safety_heartbeat, 10,
            callback_group=self._cb_group)

        # results still to come of goals canceled before they ended (_send_action); the
        # node waits for them before another skill may run
        self._open_results = []
        # GraspOutcome (skills/grasp.py) of the last successful grasp, or None: the
        # SkillGrasp result carries only success and message, so the grasp leaves it
        # here for the place
        self._last_grasp_outcome = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # Planned grasp and place targets for RViz, re-sent on a timer
        # (publish_tf, _republish_tfs) so they do not expire; the skill that
        # registered a frame drops it (drop_tf) when its goal ends.
        self.tf_broadcaster = TransformBroadcaster(self)
        # The grasp and pinch frames the robot's URDF lacks, latched on
        # /tf_static, so every TF lookup of them works as it does on a URDF
        # frame: golem_upper_ik's grasp frames defined on a parent link (the
        # G1's, on the Dex3-1 palms) and the profile's tool frames
        # (robots.RobotProfile.tool_frames). None on the H1-2.
        self._tool_tf = StaticTransformBroadcaster(self)
        self._broadcast_tool_frames()
        # child_frame_id -> TransformStamped
        self._persistent_tfs = {}
        self._tf_lock = threading.Lock()
        self.create_timer(TF_REPUBLISH_PERIOD_SEC, self._republish_tfs,
                          callback_group=self._cb_group)
        # visual-servo residual (object minus setpoint) in the hand-camera
        # optical frame, one per iteration, for live plotting
        self.servo_error_pub = self.create_publisher(
            Vector3Stamped, '/skill/grasp/servo_error', 10)
        # visual-servo executed move (gripper TF pose after the move minus
        # before), pelvis frame: how much of each correction the arm delivered
        self.servo_move_pub = self.create_publisher(
            Vector3Stamped, '/skill/grasp/servo_move', 10)
        # executed move minus the commanded correction, pelvis frame: the move's
        # tracking shortfall (zero = the arm did exactly as asked)
        self.servo_move_residual_pub = self.create_publisher(
            Vector3Stamped, '/skill/grasp/servo_move_residual', 10)
        # Annotated hand-camera frame per servo iteration: the measured object,
        # the setpoint with its X/Y tolerance and the commanded correction. Raw
        # sensor_msgs/Image, like yolo_server's '/annotated', because RViz's
        # Image display lists only raw topics. Depth 1 and published only while
        # a servo runs, so the bandwidth is bounded.
        self.servo_image_pub = self.create_publisher(
            Image, '/skill/grasp/servo_image', 1)

        # color CompressedImage, the gemini/sam input, and when it came (s of robot time)
        self._latest_image, self._latest_image_at = None, -math.inf
        self.declare_parameter('head_frame_max_age', 1.0, ParameterDescriptor(
            description=('s of robot time since the last head-camera picture came after which '
                         'it is not used; 0 uses any. It counts from the arrival, so pictures '
                         'that come late but steadily pass')))
        # the recent color, aligned depth and intrinsics, paired by stamp (head_frame)
        self._head_cam = HandCameraCache(history=HEAD_FRAME_HISTORY, depth_names_frame=True)
        # color CameraInfo (intrinsics and optical frame)
        self._latest_caminfo = None
        self.create_subscription(
            CompressedImage, COLOR_IMAGE_TOPIC, self._on_color_image,
            qos_profile_sensor_data, callback_group=self._cb_group)
        self.create_subscription(
            CompressedImage, DEPTH_IMAGE_TOPIC, self._on_depth_image,
            qos_profile_sensor_data, callback_group=self._cb_group)
        self.create_subscription(
            CameraInfo, CAMERA_INFO_TOPIC, self._on_caminfo,
            qos_profile_sensor_data, callback_group=self._cb_group)
        # arm -> its hand camera's recent frames, for the visual servo (none
        # on a robot without hand cameras)
        self._hand_cams = {}
        for arm, ns in self.robot.hand_camera_ns.items():
            cam = self._hand_cams[arm] = HandCameraCache()
            for typ, stream, cb in ((CompressedImage, HAND_COLOR_STREAM, cam.add_color),
                                    (CompressedImage, DEPTH_STREAM, cam.add_depth),
                                    (CameraInfo, CAMERA_INFO_STREAM, cam.set_info)):
                self.create_subscription(typ, f'{ns}/{stream}', cb,
                                         qos_profile_sensor_data,
                                         callback_group=self._cb_group)
        # What locates the servo's target in a hand-camera frame
        # (box_sources.py); read once, since a source subscribes at start-up
        box_source = self.declare_parameter(
            'servo_box_source', 'gemini', ParameterDescriptor(
                description=('what boxes the visual servo\'s target in the hand-camera '
                             f'frame, one of {sorted(BOX_SOURCES)}: gemini asks the '
                             'gemini_query service, detections reads a detector\'s '
                             'DetectionBundle topic per hand camera '
                             '(servo_detection_topic_<arm>)'),
                read_only=True)).value
        detection_topics = {
            arm: self.declare_parameter(
                f'servo_detection_topic_{arm}', f'{ns}/{HAND_COLOR_STREAM}/{DETECTIONS_SUFFIX}',
                ParameterDescriptor(
                    description=(f'DetectionBundle topic of the {arm} hand camera, read '
                                 'with servo_box_source detections; the default is '
                                 'yolo_server\'s'),
                    read_only=True)).value
            for arm, ns in self.robot.hand_camera_ns.items()}
        # where each named object was last seen (target_memory.py): a hint for
        # aiming a hand camera, written by grasp, place and locate
        self.object_memory = ObjectMemory()
        self.declare_parameter('memory_refresh', True, ParameterDescriptor(
            description=('true: every hand-camera look frame also refreshes the object '
                         'memory for the other objects it knows (hand_look.py, one box '
                         'query and one mask each); read per look')))
        self.declare_parameter('place_pair_correction', False, ParameterDescriptor(
            description=('true: place measures the held block against its target in one '
                         'head-camera frame at the pre-release pose and moves the release '
                         'by the difference (pair_measure.py), when the target stands far '
                         'enough ahead for the head to see it; read per place')))
        self.declare_parameter('visual_servoing', False, ParameterDescriptor(
            description=('true: every grasp on a robot with hand cameras runs the hand-camera '
                         'visual servo (as SkillGrasp.visual_servo) with its jaw-yaw term, '
                         'and place servoes its descent on the free hand\'s camera '
                         '(place_servo.py); read per goal')))
        self.declare_parameter('place_reoriented_releases', False, ParameterDescriptor(
            description=('true: place also tries set-down poses with the held cube turned '
                         'onto another face (90 and 180 deg about its horizontal axes), and '
                         'ranks every reachable pose by joint margin; read per place')))
        self.declare_parameter('place_look_guard', False, ParameterDescriptor(
            description=('true: place\'s verification looks go no wider (|y|, pelvis) '
                         'than the hand after the climb, and stop once the legs\' least '
                         'margin falls under the look gate between looks (skills/place.py '
                         '_verify_place); read per place')))
        self._init_contact_guard()
        self.servo_box_source = make_box_source(
            box_source, self, detection_topics, self._cb_group)

        # With `wait_for_services`, wait for the perception and hand services
        # and the arm actions, 10 s in total; a missing one is not fatal.
        wait_for_services = bool(
            self.declare_parameter('wait_for_services', True).value)
        if wait_for_services:
            self.get_logger().info(
                'Waiting for gemini/sam/graspgen, grippers, grasp_frame_target...')
            deadline = time.monotonic() + 10.0
            for cli in (self.gemini_cli, self.gemini_point_cli, self.sam_cli,
                        self.graspgen_cli,
                        *self.gripper_clis.values(), *self.gripper_open_clis.values(),
                        *self.gripper_close_clis.values(),
                        *self.gripper_force_clis.values(),
                        *self.hand_open_clis.values(), *self.hand_close_clis.values()):
                rem = max(0.0, deadline - time.monotonic())
                if rem <= 0.0:
                    break
                cli.wait_for_service(timeout_sec=rem)
            rem = max(0.0, deadline - time.monotonic())
            if rem > 0.0:
                self.grasp_target_cli.wait_for_server(timeout_sec=rem)

        # `record_runs`: each RECORDED_SKILLS run writes run_telemetry files under
        # <package>/logs/runs/<skill>/. One recorder is active at a time
        # (_active_run).
        self._record_runs = bool(
            self.declare_parameter('record_runs', True).value)
        self._run_log_root = _log_root('golem_skills', __file__)
        self._run_lock = threading.Lock()
        self._active_run = None
        # arm joint name -> its motor's slot; {} without golem_safety's profile
        self._arm_slots = {name: joint[0] for joints in load_arm_joints(self.robot.name).values()
                           for name, joint in joints.items()}
        self._order_reader = OrderReader(self.context) if self._record_runs else None

        # read per goal, so `ros2 param set /golem_skills grasp_method <name>`
        # applies to the next grasp; _check_grasp_method refuses unknown names
        self.declare_parameter('grasp_method', DEFAULT_METHOD, ParameterDescriptor(
            description=('grasp_synthesis method for /skill/grasp, one of '
                         f'{sorted(METHODS)}; goal.top_down overrides it')))
        self.add_on_set_parameters_callback(self._check_grasp_method)
        # Grasp execution depths, read per goal like grasp_method; the defaults
        # are the grasp skill's constants, imported here because its modules
        # import this one.
        from .skills.grasp import CONTACT_OFFSET
        from .skills.grasp_servo import VISUAL_SERVO_DEPTH_M
        self.declare_parameter('contact_offset', CONTACT_OFFSET, ParameterDescriptor(
            description=('metres the open-loop contact move stops short of the '
                         'grasp pose along its approach axis (0 = full pose)')))
        self.declare_parameter('grasp_prefer_pitch_deg', 0.0, ParameterDescriptor(
            description=('deg below horizontal: top_down takes a candidate at this approach '
                         'pitch first whenever one passes the reach check with '
                         'MARGIN_ENOUGH_RAD (grasp_reach), over one at another pitch with more '
                         'margin; 0 = no preference (the margin ranking)')))
        self.declare_parameter('held_look', False, ParameterDescriptor(
            description=('true: after the lift the grasp moves the arms to prep and measures '
                         'the held object in the head camera, logging its bottom in the hand '
                         'beside the one from the close (GraspOutcome.bottom_in_hand_look); '
                         'it costs a planned move and one detection')))
        self.declare_parameter('servo_box_only', False, ParameterDescriptor(
            description=('true: the visual servo lifts the central quarter of the '
                         'box instead of a SAM mask of it, for a box source without '
                         'a segmenter (grasp_servo.GraspServo._servo_measure says '
                         'what that loses); read per goal')))
        self.declare_parameter('servo_depth', VISUAL_SERVO_DEPTH_M, ParameterDescriptor(
            description=('deepest visual-servo camera->object depth [m]; the servo '
                         'stops shallower when the closing fingertips would reach '
                         'the surface under the part (grasp_servo.servo_depth_floor)')))

    def publish_tf(self, transform):
        """
        Broadcast a debug TransformStamped now and re-stamp it every TF_REPUBLISH_PERIOD_SEC.

        Keyed by child_frame_id: a second call with the same child moves the
        frame, drop_tf(child) stops it.
        """
        with self._tf_lock:
            self._persistent_tfs[transform.child_frame_id] = transform
        self.tf_broadcaster.sendTransform(transform)

    def _broadcast_tool_frames(self):
        """
        Send the grasp and pinch frames the URDF lacks on /tf_static (none on the H1-2).

        golem_upper_ik's grasp frames that its profile defines on a parent link,
        then the skills profile's tool frames.
        """
        # imported here: it reads golem_control's and golem_safety's installed
        # data, for the one robot this node drives
        from golem_control.model.profile import load_profile
        frames = [(f.name, f.parent, np.asarray(f.offset))
                  for f in load_profile(self.robot.name).grasp_frames if f.parent]
        frames += [(name, tool.parent, tool.matrix())
                   for name, tool in self.robot.tool_frames.items()]
        tfs = []
        stamp = self.get_clock().now().to_msg()
        for name, parent, T in frames:
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = parent
            t.child_frame_id = name
            p = matrix_to_pose(T)
            t.transform.translation.x = p.position.x
            t.transform.translation.y = p.position.y
            t.transform.translation.z = p.position.z
            t.transform.rotation = p.orientation
            tfs.append(t)
        if tfs:
            self._tool_tf.sendTransform(tfs)

    def drop_tf(self, child_frame_id):
        """Stop re-broadcasting a frame registered with publish_tf."""
        with self._tf_lock:
            self._persistent_tfs.pop(child_frame_id, None)

    def _republish_tfs(self):
        """Re-stamp every registered debug frame to now and broadcast it."""
        with self._tf_lock:
            tfs = list(self._persistent_tfs.values())
        if not tfs:
            return
        stamp = self.get_clock().now().to_msg()
        for t in tfs:
            t.header.stamp = stamp
        self.tf_broadcaster.sendTransform(tfs)

    def _check_grasp_method(self, params):
        """Refuse a `grasp_method` value that is not in METHODS."""
        for p in params:
            if p.name == 'grasp_method' and p.value not in METHODS:
                return SetParametersResult(
                    successful=False,
                    reason=f'grasp_method must be one of {sorted(METHODS)}')
        return SetParametersResult(successful=True)

    def move_frame_to(self, frame, pose,
                      outer_gh=None, duration_sec=3, do_plan=True,
                      label='', stable_stop_msgs=None,
                      lin_tol=0.01, ang_tol=0.05):
        """
        Drive `frame` to `pose` (pelvis frame) with one /grasp_frame_target goal; return reached.

        `frame` is one of the robot's grasp or pinch frames (robots.py). The
        goal targets its arm's pinch frame, the frame the controller drives,
        at the pose that puts `frame` at `pose` (_pinch_offset). Pass the
        skill's goal handle as `outer_gh` so a skill cancel cancels the arm
        goal too.

        `duration_sec` is the goal's timeout, s of robot time (planning and
        the path included). `do_plan` asks the controller for a planned path.

        `label` names what the move is for (e.g. 'contact descent') and is in
        every log line of the move.

        `stable_stop_msgs` (int, or None to disable): return early once the
        controller's feedback stays unchanged for this many messages
        (_send_grasp_move).

        `lin_tol` / `ang_tol` [m, rad]: the pinch frame's final error within
        which a move the controller did not report reached counts as reached;
        loosen them for a rough staging move.
        """
        arm = arm_of(self.robot, frame)
        offset = self._pinch_offset(frame) if arm is not None else None
        if offset is None:
            self.get_logger().error(
                f'arm move {frame} | {label}: no fixed transform from {frame!r} to its '
                'arm\'s pinch frame; not sent')
            return False
        target = matrix_to_pose(pose_to_matrix(pose) @ offset)
        tag = f'{frame} | {label}' if label else frame
        if frame != self.robot.pinch_frames[arm]:
            tag = f'{tag} via {self.robot.pinch_frames[arm]}'
        return self._send_grasp_move({arm: target}, duration_sec, outer_gh, do_plan,
                                     tag=tag, stable_stop_msgs=stable_stop_msgs,
                                     lin_tol=lin_tol, ang_tol=ang_tol)

    def move_frame_along(self, frame, start, target, *, speed, duration_sec, outer_gh, label,
                         lin_tol, ang_tol, live=None):
        """
        Move `frame` straight from Pose `start` to `target` without a stop; return reached.

        Unplanned goals BLEND_STEP_M / BLEND_STEP_RAD apart, each replacing the one before
        (_send_blended), at the mean `speed` [m/s] or as fast as the arm follows. `start`,
        `target`: the pelvis frame, or the frame of `live`, a callable that returns such a
        pose in the pelvis frame as it is now, or None; it is asked as each goal goes out.
        The goals on the way count as reached within `lin_tol` / `ang_tol` [m, rad], and
        the last one is a goal like move_frame_to's.
        """
        arm = arm_of(self.robot, frame)
        offset = self._pinch_offset(frame) if arm is not None else None
        if offset is None:
            self.get_logger().error(f'arm move {frame} | {label}: no fixed transform from '
                                    f'{frame!r} to its arm\'s pinch frame; not sent')
            return False

        def goal_at(pose):
            """Return the pinch frame's goal for `frame` at `pose` now, or None."""
            now = pose if live is None else live(pose)
            return None if now is None else {arm: matrix_to_pose(pose_to_matrix(now) @ offset)}

        poses = line_waypoints(start, target, BLEND_STEP_M, BLEND_STEP_RAD)
        last = goal_at(target)
        if last is None:
            return False
        row = ([functools.partial(goal_at, pose) for pose in poses],
               row_times(len(poses), start, target, speed))
        return self._send_grasp_move(last, duration_sec, outer_gh, False, f'{frame} | {label}',
                                     stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                                     lin_tol=lin_tol, ang_tol=ang_tol, row=row)

    def _pinch_offset(self, frame):
        """
        Return `frame`'s fixed 4x4 transform to its arm's pinch frame, or None.

        A target T for `frame` is T @ offset for the pinch frame. Read from TF
        once (both are rigid on the hand) and kept; None while TF lacks it.
        """
        offset = self._pinch_offsets.get(frame)
        if offset is not None:
            return offset
        pinch = self.robot.pinch_frames[arm_of(self.robot, frame)]
        if frame == pinch:
            offset = np.eye(4)
        else:
            try:
                tf = self.tf_buffer.lookup_transform(
                    frame, pinch, Time(), timeout=RclpyDuration(seconds=1.0))
            except TransformException as e:
                self.get_logger().warn(f'TF {frame!r} -> {pinch!r} failed: {e}')
                return None
            offset = transform_to_matrix(tf.transform)
        self._pinch_offsets[frame] = offset
        return offset

    def _on_grasp_pose(self, arm, msg):
        """Keep `arm`'s latest measured pinch-frame pose and the robot time it arrived."""
        self._grasp_poses[arm] = (msg.pose, self.robot_now())

    def measured_frame_pose(self, frame, wait_sec=GRASP_POSE_WAIT_SEC):
        """
        Return `frame`'s measured Pose in the pelvis frame, or None.

        A grasp or pinch frame of an arm comes from the arm controller's
        /<arm>_grasp_frame_pose, a message published after this call (it waits
        up to `wait_sec` s of robot time for one), composed with the frame's
        fixed offset from the pinch frame. Any other frame comes from TF.
        """
        arm = arm_of(self.robot, frame)
        if arm is None:
            return self._transform_pose(Pose(orientation=Quaternion(w=1.0)), frame, 'pelvis')
        offset = self._pinch_offset(frame)
        if offset is None:
            return None
        since = self.robot_now()
        deadline = since + wait_sec
        while True:
            got = self._grasp_poses.get(arm)
            if got is not None and got[1] > since:
                return matrix_to_pose(pose_to_matrix(got[0]) @ np.linalg.inv(offset))
            if self.robot_now() >= deadline:
                self.get_logger().warn(
                    f'no /{arm}_grasp_frame_pose within {wait_sec:.1f} s: is the arm '
                    'controller up?')
                return None
            self._sleep_robot(ROBOT_WAIT_POLL_SEC, threading.Event())

    def _on_safety_heartbeat(self, msg):
        """Record a /safety/heartbeat; a false beat latches the arm halt for the node's life."""
        if not msg.data:
            self._safety_latched = True
        self._last_beat = self._monotonic()

    def arm_halt_reason(self):
        """
        Return why arm motion must stop for the current skill goal, or None.

        SAFETY: while this returns a reason, no /grasp_frame_target goal is
        sent and the one in flight is canceled, so a skill aborts rather than
        try another target. Halted after a false /safety/heartbeat (for the
        node's life: golem_safety's estop latches until restart), before the
        first beat, while the last beat is older than `heartbeat_timeout`, before the
        first leg reading and while the leg readings are silent (_legs_silent_reason),
        and for the rest of the goal after a move the controller aborted for a fault
        (_note_arm_move_status) or a halt that canceled a move in flight.
        """
        if self._safety_latched:
            return ('golem_safety estop latched; once the robot runs again, restart golem_skills '
                    '(the desktop launch) too')
        if self._last_beat is None:
            return 'safety heartbeat not received yet'
        silent = self._monotonic() - self._last_beat
        if silent > self.get_parameter('heartbeat_timeout').value:
            return f'safety heartbeat silent for {silent:.1f} s'
        return self._arm_halt_reason or self._legs_silent_reason()

    def _legs_silent_reason(self):
        """
        Return why the balance guard is blind, or None.

        SAFETY: without leg readings the guard stops nothing, so the arms and the steps
        halt instead: before the first reading, and once none has come for
        LEG_STATE_MAX_AGE_SEC of steady time, which a sim that stands still reaches too.
        Always None without leg limits: the guard is off then.
        """
        if not self._leg_limits:
            return None
        if self._last_leg_reading is None:
            return ('no leg reading on /joint_states received yet, so the balance guard '
                    'cannot judge the stance')
        silent = self._monotonic() - self._last_leg_reading
        if silent <= LEG_STATE_MAX_AGE_SEC:
            return None
        return (f'no leg reading on /joint_states for {silent:.1f} s, so the balance guard '
                'cannot judge the stance')

    def _load_estop_limits(self):
        """Return balance_guard.load_estop_limits of the robot; log when it had to fall back."""
        limits, problem = load_estop_limits(self.robot.name)
        if problem is not None:
            self.get_logger().error('balance guard: the angles of the estop are unknown, so it '
                                    f'measures to the end stops and stops late: {problem}')
        return limits

    def _worst_leg_margin(self, limits=None):
        """
        Return balance_guard.worst_margin of the fresh leg readings, or None without any.

        `limits`: what it measures to; None: the estop (_estop_limits).
        """
        limits = self._estop_limits if limits is None else limits
        if not limits:
            return None
        now = self.robot_now()
        with self._joints_lock:
            positions = {name: v[0] for name, v in self._joints.items()
                         if name in limits
                         and now - v[1] <= LEG_STATE_MAX_AGE_SEC}
        return worst_margin(positions, limits)

    def leg_balance(self):
        """
        Return (least leg margin [rad] or None, joint name or None, marginal) now.

        For a skill deciding whether to make a move that may lean the robot (e.g.
        place's verification look). The margin and the joint are the leg nearest its end
        stop. `marginal` is True when a leg is inside LEG_TREND_MARGIN_RAD of its estop,
        where the guard watches the trend and a far reach may trip it, or when no fresh
        leg reading is there to judge (None margin).
        Cheap: reads the latest /joint_states, sends nothing.
        """
        worst, stop = self._worst_leg_margin(), self._worst_leg_margin(self._leg_limits)
        if worst is None or stop is None:
            return None, None, True
        return stop[1], stop[0], worst[1] < LEG_TREND_MARGIN_RAD

    def balance_halt_reason(self):
        """
        Return why the legs are too close to a limit for the arms to keep moving, or None.

        SAFETY: a move in flight is stopped while this returns a reason
        (_arm_move_halt_reason) and its arms then retract (_retract_after_trip), so a
        reach that leans the robot toward a leg joint's estop limit is undone before
        golem_safety latches. It stops inside LEG_WARN_MARGIN_RAD, or inside
        LEG_TREND_MARGIN_RAD while the margin shrinks fast (balance_guard.lean_warning).
        It does not latch. Only leg readings newer than LEG_STATE_MAX_AGE_SEC are judged;
        None without one, which halts the arms by itself (_legs_silent_reason).
        """
        worst = self._worst_leg_margin()
        if worst is None:
            return None
        self._lean_trend.add(self.robot_now(), worst[1])
        return lean_warning(worst, self._lean_trend.shrink_rate())

    def _arm_move_halt_reason(self, targets=None, do_plan=True, starts=None):
        """
        Return why the arm goal in flight must stop: an arm halt, or the balance guard.

        `targets`, `starts`: arm -> Pose of the goal's targets and of the hands when it
        was sent (pelvis frame); `do_plan`: whether it is planned.

        SAFETY: while the guard warns, it stops a goal unless that goal relieves the
        lean: unplanned, and every targeted hand ends no farther from its shoulder
        than it starts and turns little (balance_guard.relieves). Stopping a move that
        brings the arm in keeps the arm out, which is what kept the lean in the
        pd/pb falls. A planned goal never counts as relieving: its path is the
        planner's and may swing out (g#2). Inside LEG_FLOOR_MARGIN_RAD every goal stops.
        """
        halt = self.arm_halt_reason()
        if halt is not None:
            return halt
        balance = self.balance_halt_reason()
        if balance is None:
            return None
        worst = self._worst_leg_margin()
        floor = worst is not None and worst[1] < LEG_FLOOR_MARGIN_RAD
        if not floor and not do_plan and targets and starts and all(
                starts.get(arm) is not None and relieves(
                    arm, starts[arm], targets[arm],
                    quat_geodesic(pose_quat(starts[arm]), pose_quat(targets[arm])))
                for arm in targets):
            return None
        if self._balance_trip is None:
            self.get_logger().error(f'arm move canceled: {balance}')
        self._balance_trip = balance
        self._stance_halt = balance
        return balance

    def _move_halt_check(self, targets, do_plan, starts, tag):
        """Return the halt check of one arm goal: the arm halts and balance guard, then contact."""
        base = functools.partial(self._arm_move_halt_reason, targets, do_plan, starts)
        if (getattr(self, '_contact_guard', None) is None or not guarded(tag)
                or CONTACT_BACKOFF_TAG in tag):
            return base
        with self._contact_lock:
            self._contact_guard.reset()
        self._contact_seen = set()

        def check():
            """Return the first reason to stop: arm halt or balance, then contact."""
            return base() or self._contact_halt_reason(list(targets), tag)
        return check

    def _retract_after_trip(self, starts, outer_gh, tag):
        """
        Bring the arms the balance guard stopped in, never out; return whether the lean eased.

        `starts`: arm -> the pinch pose (pelvis frame) the move started from. An arm
        whose start is nearer its shoulder (balance_guard.arm_extension) than where it
        stopped goes back there; every other arm is pulled in: straight toward its
        shoulder at its height and orientation, PULL_IN_STEP_M at a time and at most
        PULL_IN_MAX_M, until the margin is back at LEG_RECOVERED_MARGIN_RAD.

        SAFETY: no goal here moves a hand farther from its shoulder than it is, so the
        guard lets these goals run (they relieve) except inside LEG_FLOOR_MARGIN_RAD;
        they are direct and split to DIRECT_GOAL_MAX_M, so the arm moves slowly.
        """
        now = {arm: self._latest_pinch_pose(arm) for arm in starts}
        back = {arm: starts[arm] for arm in starts
                if starts[arm] is not None and now[arm] is not None
                and arm_extension(arm, starts[arm]) < arm_extension(arm, now[arm])}
        ok = True
        if back:
            self.get_logger().warn(
                f'arm move [{tag}]: retracting {", ".join(back)} to where the move started '
                '(nearer the body)')
            ok = self._send_relieving(back, outer_gh, f'{tag} retract')
        pull = [arm for arm in starts if arm not in back and now[arm] is not None]
        pulled = 0.0
        while ok and pull and pulled < PULL_IN_MAX_M - 1e-6:
            worst = self._worst_leg_margin()
            if worst is None or worst[1] >= LEG_RECOVERED_MARGIN_RAD:
                break
            goal = {}
            for arm in pull:
                cur = self._latest_pinch_pose(arm)
                xy = None if cur is None else pull_in(arm, cur, PULL_IN_STEP_M)
                if xy is not None:
                    goal[arm] = Pose(position=Point(x=xy[0], y=xy[1], z=cur.position.z),
                                     orientation=cur.orientation)
            if not goal:
                break
            self.get_logger().warn(
                f'arm move [{tag}]: pulling {", ".join(goal)} in '
                f'{PULL_IN_STEP_M * 100:.0f}cm (least leg margin {worst[1]:.3f} rad)')
            ok = self._send_relieving(goal, outer_gh, f'{tag} pull-in')
            pulled += PULL_IN_STEP_M
        worst = self._worst_leg_margin()
        return worst is not None and worst[1] >= LEG_RECOVERED_MARGIN_RAD

    def _send_relieving(self, targets, outer_gh, tag):
        """Send the hands to `targets` in split direct goals the guard judges as relieving."""
        now = {arm: self._latest_pinch_pose(arm) for arm in targets}
        goals = split_direct_goal(now, targets)
        for k, goal in enumerate(goals, 1):
            if not self._send_one_grasp_goal(
                    goal, RETRACT_GOAL_SEC, outer_gh, False, f'{tag} {k}/{len(goals)}',
                    ARM_MOVE_STABLE_STOP_MSGS, SPLIT_LIN_TOL, SPLIT_ANG_TOL):
                return False
        return True

    def _note_arm_move_status(self, response, what):
        """
        Latch an arm halt for the rest of the goal after a failed arm move `what`.

        Latched when the controller aborted the move for anything but not
        reaching its target (NOT_REACHED), or when the move has no result
        because a halt canceled it.
        """
        if (response is not None and response.status == GoalStatus.STATUS_ABORTED
                and response.result.outcome != NOT_REACHED):
            self._arm_halt_reason = (
                f'{what} was aborted by the arm controller: {response.result.message}')
            self.get_logger().error(f'arm halted: {self._arm_halt_reason}')
        elif response is None:
            halt = self.arm_halt_reason()
            if halt is not None:
                self._arm_halt_reason = halt
                self.get_logger().error(f'{what} canceled: {halt}')

    def _send_grasp_move(self, targets, duration_sec, outer_gh, do_plan, tag,
                         stable_stop_msgs=None, lin_tol=0.01, ang_tol=0.05, row=None,
                         travel_max=None):
        """
        Move the pinch frames to `targets` (pelvis frame); return reached.

        `travel_max`: arm -> the most (rad) a plan may move any joint of it; a plan that moves
        one further is not sent and counts as a planning failure.

        SAFETY: every arm goal of the skills passes here, and an unplanned one
        that asks a pinch frame for more than DIRECT_GOAL_MAX_M or
        DIRECT_GOAL_MAX_RAD from its measured pose is sent as a straight line of
        goals BLEND_STEP_M apart at BLEND_ROW_SPEED, so the arm controller never
        runs a long direct move at full speed. A planned move goes as the waypoints
        of its path (arm_planner.sample_trajectory_poses), at the plan's pace. The
        last of either's way is one goal (with_one_last_goal). The
        hands pass through all goals but the last without stopping (_send_blended);
        the last is `_send_one_grasp_goal` with the caller's arguments, sharing
        the `duration_sec` budget. When the pose of an arm in `targets` is
        not measured within GRASP_POSE_WAIT_SEC, no unplanned goal is sent: how long
        the move is, is not known. `row`: (goals, times) of move_frame_along, sent in
        place of that straight line; `lin_tol` / `ang_tol` then hold on the way too.

        SAFETY: when the balance guard stops the move (balance_halt_reason), the
        arms go back to the poses the move started from (_retract_after_trip) and
        the move returns False.
        """
        # an unplanned move waits for a fresh pose to split from; a planned one takes the
        # latest, only for a retraction
        starts = {arm: (self._latest_pinch_pose(arm) if do_plan
                        else self.measured_frame_pose(self.robot.pinch_frames[arm]))
                  for arm in targets}
        self._balance_trip = None
        self._contact_trip = None
        ok = self._send_split_or_planned(targets, starts, duration_sec, outer_gh, do_plan, tag,
                                         stable_stop_msgs, lin_tol, ang_tol, row, travel_max)
        if self._balance_trip is not None:
            self._last_move_tripped = True
            self._retract_after_trip(starts, outer_gh, tag)
            self._balance_trip = None
            return False
        if getattr(self, '_contact_trip', None) is not None:
            self._contact_back_off(targets, starts, tag)
            self.last_contact_trip = self._contact_trip
            self._contact_trip = None
            return False
        return ok

    def _latest_pinch_pose(self, arm):
        """Return `arm`'s latest measured pinch pose (pelvis frame) without waiting, or None."""
        got = self._grasp_poses.get(arm)
        return None if got is None else got[0]

    def _send_split_or_planned(self, targets, starts, duration_sec, outer_gh, do_plan, tag,
                               stable_stop_msgs, lin_tol, ang_tol, row=None, travel_max=None):
        """Plan via golem_ompl (when `do_plan`) or lay a straight line, then send identically."""
        self._last_planning_failed = self._last_goal_blocked = self._last_way_unchecked = False
        self._last_plan_message = ''
        halt = self.arm_halt_reason()
        if halt is not None:
            self.get_logger().error(f'arm move [{tag}] not sent: {halt}')
            return False
        deadline = self.robot_now() + float(duration_sec)
        approximate = False
        way_tol = (max(lin_tol, SPLIT_LIN_TOL), max(ang_tol, SPLIT_ANG_TOL))
        if do_plan:
            plan = self.arm_planner.plan(
                targets, self.latest_joint_state(), deadline,
                BLEND_STEP_M, BLEND_STEP_RAD,
                outer_gh=outer_gh, halt_check=self.arm_halt_reason)
            if not plan.ok:
                self._last_planning_failed = True
                self._last_way_unchecked = plan.way_unchecked
                self._last_goal_blocked = plan.goal_blocked
                self._last_plan_message = plan.message
                self.get_logger().warn(
                    f'arm move [{tag}]: planning failed: {plan.message}; the arms did not move')
                return False
            swung = [f'{arm} arm by {plan.travel.get(arm, math.inf):.2f} rad (at most {most:.2f})'
                     for arm, most in (travel_max or {}).items()
                     if plan.travel.get(arm, math.inf) > most]
            if swung:
                self._last_planning_failed = True
                self._last_plan_message = f'the way swings the {" and the ".join(swung)}'
                self.get_logger().warn(
                    f'arm move [{tag}] not sent: {self._last_plan_message}')
                return False
            goals, times = plan.poses, plan.times
            approximate = plan.approximate
            self.get_logger().info(
                f'arm move [{tag}]: planned via golem_ompl, sent as {len(goals)} pose goal(s)')
        else:
            unmeasured = [arm for arm in targets if starts.get(arm) is None]
            if unmeasured:
                self.get_logger().error(
                    f'arm move [{tag}] not sent: the pose of the {" and ".join(unmeasured)} hand '
                    'is not measured, so the move cannot be split into short goals')
                return False
            if row is not None:
                (goals, times), way_tol = row, (lin_tol, ang_tol)
            elif len(split_direct_goal(starts, targets)) == 1:
                goals, times = [targets], (0.0,)
            else:
                goals = split_direct_goal(starts, targets, BLEND_STEP_M, BLEND_STEP_RAD)
                # as slow as the hand with the longest way needs
                times = max((row_times(len(goals), starts[arm], targets[arm])
                             for arm in targets), key=lambda due: due[-1])
                self.get_logger().info(
                    f'arm move [{tag}]: unplanned, sent as {len(goals)} pose goals')
        if row is None:
            goals, times = with_one_last_goal(goals, times)
        ok = self._send_blended(goals, times, deadline, outer_gh, tag, do_plan, way_tol,
                                stable_stop_msgs, lin_tol, ang_tol)
        # An approximate plan stops short of `targets` by design; judge against `targets`.
        if ok and approximate:
            return all(
                pose_within(goals[-1][arm], targets[arm], lin_tol, ang_tol)
                for arm in targets)
        return ok

    def _send_blended(self, goals, times, deadline, outer_gh, tag, planned, way_tol,
                      stable_stop_msgs, lin_tol, ang_tol):
        """
        Pass the arms through all but the last of a path's `goals`; return reached.

        A goal is arm -> Pose, or a callable that returns it as it is when its turn comes, or
        None. `planned`: whether the path is golem_ompl's. `way_tol` (m, rad): how far off a
        goal on the way a hand may stand and still go on to the next.

        Each goal goes out while the one before still runs, which the arm controller then ends
        as replaced: once every hand is within BLEND_NEAR_M / BLEND_NEAR_RAD of the running one
        and not before its time in the plan (`times`, s from the start), so the arms never
        outrun the plan. A slow hand is waited for (_pass_goal), until the move is
        BLEND_LATE_MAX_SEC behind its plan. A goal passed
        more than BLEND_CATCH_UP_SEC late moves the times of all later ones: after a gap in the
        feedback the arms go on at the plan's pace and do not rush after it.

        SAFETY: whatever ends the move early, a goal that still runs then is canceled. One halt
        check judges the whole path, so that the contact guard's count goes on from goal to goal.
        Each unplanned goal is judged from where the hands are as it goes out to its target,
        so the balance guard lets the move go on only while it relieves.
        """
        # the halt check reads both dicts, which change goal by goal
        aim, starts = {}, {}
        check = self._move_halt_check(aim, planned, starts, tag) if len(goals) > 1 else None
        near = (min(BLEND_NEAR_M, way_tol[0]), min(BLEND_NEAR_RAD, way_tol[1]))
        began, running, ok = self.robot_now(), None, False
        late_at = began + BLEND_LATE_MAX_SEC
        try:
            for k, goal in enumerate(goals[:-1]):
                left = min(deadline, late_at + times[k]) - self.robot_now()
                if left <= 0.0:
                    self.get_logger().warn(f'arm move [{tag}] ended on the way: out of time')
                    return False
                goal = goal() if callable(goal) else goal
                if goal is None:
                    return False
                aim.update(goal)
                starts.update({arm: self._latest_pinch_pose(arm) for arm in goal})
                handle, passed = self._pass_goal(
                    goal, began + times[k], left, outer_gh, f'{tag} {k + 1}/{len(goals)}', check,
                    near, way_tol)
                running = handle or running
                if not passed:
                    return False
                late = self.robot_now() - (began + times[k])
                began += max(0.0, late - BLEND_CATCH_UP_SEC)
            left = deadline - self.robot_now()
            last = goals[-1]() if callable(goals[-1]) else goals[-1]
            if left > 0.0 and last is not None:
                ok = self._send_one_grasp_goal(last, left, outer_gh, planned, tag,
                                               stable_stop_msgs, lin_tol, ang_tol)
            return ok
        finally:
            if not ok and running is not None and not running.get_result_async().done():
                self._cancel_action(running)

    def _pass_goal(self, targets, due, left, outer_gh, tag, halt_check, near_tol, stood_tol):
        """
        Send one goal of a path the arms pass through; return (its handle or None, passed).

        Returns while the goal still runs, once every hand is within `near_tol` (m, rad) of it
        and robot time `due` [s] has come, or passed False when it ended elsewhere, was halted
        or not accepted. A hand that is due and comes no nearer for NO_PROGRESS_SEC has stopped
        there: passed if within `stood_tol` (m, rad).
        `left`: s of robot time the goal may run.
        """
        halt = self.arm_halt_reason()
        if halt is not None:
            self.get_logger().error(f'arm move [{tag}] not sent: {halt}')
            return None, False
        near, last, ended = threading.Event(), {}, Future()
        progress = Progress(max(due, self.robot_now()))

        def on_feedback(feedback_msg):
            """Note whether every hand is near its target and the plan's time has come."""
            fb = feedback_msg.feedback
            errors = {'left': (fb.left_error_m, fb.left_error_rad),
                      'right': (fb.right_error_m, fb.right_error_rad)}
            last['lin'] = max(float(errors[arm][0]) for arm in targets)
            last['ang'] = max(float(errors[arm][1]) for arm in targets)
            progress.add(last['lin'], last['ang'], self.robot_now())
            if (last['lin'] < near_tol[0] and last['ang'] < near_tol[1]
                    and self.robot_now() >= due and not near.is_set()):
                near.set()
                ended.set_result(None)

        handle = self._start_action(
            self.grasp_target_cli, self._grasp_goal(targets, left), on_feedback,
            outer_gh=outer_gh, halt_check=halt_check)
        if handle is None:
            self._note_arm_move_status(None, f'arm move {tag!r}')
            return None, False
        result = handle.get_result_async()
        result.add_done_callback(ended.set_result)
        until, stood = self.robot_now() + left, False
        while not ended.done():
            # it moves on while the hand comes nearer
            end = min(until, progress.ends())
            # wakes at once for either: the goals are closer together than the wait's polls
            self._wait_future(ended, end - self.robot_now(), outer_gh, halt_check=halt_check,
                              robot_time=True)
            if self.robot_now() < end:
                break   # ended, halted or canceled
            if end < until and progress.ends() <= end:
                stood = bool(last) and last['lin'] < stood_tol[0] and last['ang'] < stood_tol[1]
                break
            if end >= until:
                break
        response = result.result() if result.done() else None
        if (near.is_set() or stood) and response is None:
            return handle, True
        self._note_arm_move_status(response, f'arm move {tag!r}')
        at = (f'{last["lin"] * 1000:.1f}mm {last["ang"]:.3f}rad off' if last
              else 'no feedback came')
        if response is None:
            self.get_logger().warn(f'arm move [{tag}] ended on the way: {at}')
            return handle, False
        # the controller ended it by itself: at the goal, or held off it
        there = response.status == GoalStatus.STATUS_SUCCEEDED or (
            response.result.outcome == NOT_REACHED and bool(last)
            and last['lin'] < near_tol[0] and last['ang'] < near_tol[1])
        if not there:
            self.get_logger().warn(
                f'arm move [{tag}] ended on the way: {at}: {response.result.message}')
            return None, False
        self._sleep_robot(max(0.0, due - self.robot_now()), threading.Event())
        return None, True

    def _grasp_goal(self, targets, duration_sec):
        """Return the /grasp_frame_target goal to `targets` (arm -> Pose, pelvis frame)."""
        goal = GraspFrameTarget.Goal()
        for arm, pose in targets.items():
            target = PoseStamped()
            target.header.frame_id = 'pelvis'
            target.pose = pose
            setattr(goal, arm, target)
        # keeps the fractional seconds of the budget
        whole = int(duration_sec)
        goal.timeout = Duration(
            sec=whole, nanosec=int(round((float(duration_sec) - whole) * 1e9)))
        return goal

    def _send_one_grasp_goal(self, targets, duration_sec, outer_gh, do_plan, tag,
                             stable_stop_msgs=None, lin_tol=0.01, ang_tol=0.05):
        """
        Send ONE direct /grasp_frame_target goal moving the pinch frames to `targets`.

        `targets`: arm -> Pose of its pinch frame in the pelvis frame; an arm
        without one stays where it is. `duration_sec` is the goal's timeout
        (s of robot time), at least the arm_goal_min_timeout parameter.
        `do_plan` marks whether this waypoint came from a planned path (for the
        balance guard's relieving check); the controller always receives a direct
        pose goal.
        """
        halt = self.arm_halt_reason()
        if halt is not None:
            self.get_logger().error(f'arm move [{tag}] not sent: {halt}')
            return False
        # where the hands are as the goal goes out: the balance guard's relieving test
        goal_starts = {arm: self._latest_pinch_pose(arm) for arm in targets}
        duration_sec = max(float(duration_sec), getattr(self, 'arm_goal_min_timeout', 0.0))
        goal = self._grasp_goal(targets, duration_sec)

        where = ', '.join(
            f'{arm} ({p.position.x:.3f}, {p.position.y:.3f}, {p.position.z:.3f})'
            for arm, p in targets.items())
        self.get_logger().info(f'arm move [{tag}]: {where} in {duration_sec}s')

        # the latest streamed errors (max over the targeted arms), for the
        # throttled convergence log and the final reached test
        last = {}
        stop_event = threading.Event()
        stable = {'ref': None, 'n': 0}
        progress = Progress(self.robot_now())

        def _log_feedback(feedback_msg):
            """Log the streamed convergence; stop a hand that has settled or comes no nearer."""
            fb = feedback_msg.feedback
            errors = {'left': (fb.left_error_m, fb.left_error_rad),
                      'right': (fb.right_error_m, fb.right_error_rad)}
            last['lin'] = max(float(errors[arm][0]) for arm in targets)
            last['ang'] = max(float(errors[arm][1]) for arm in targets)
            self.get_logger().info(
                f'arm move [{tag}] converging: '
                f'lin={last["lin"] * 1000:.1f}mm ang={last["ang"]:.3f}rad',
                throttle_duration_sec=0.5)
            progress.add(last['lin'], last['ang'], self.robot_now())
            if (self.robot_now() >= progress.ends() and not stop_event.is_set()
                    and (last['lin'] > NO_PROGRESS_OFF_M or last['ang'] > NO_PROGRESS_OFF_RAD)):
                self.get_logger().warn(
                    f'arm move [{tag}] stopped: the hand came no nearer for {NO_PROGRESS_SEC} s, '
                    f'{last["lin"] * 1000:.1f}mm {last["ang"]:.3f}rad off')
                stop_event.set()
            if stable_stop_msgs and not stop_event.is_set():
                # Within a band of the running reference, not exact equality:
                # steady-state feedback jitters ~0.1 mm. The reference moves only
                # when a reading leaves the band, so real motion keeps resetting
                # the count while a settled hold accrues it.
                ref = stable['ref']
                if (ref is not None
                        and abs(last['lin'] - ref[0]) <= ARM_MOVE_STABLE_EPS_LIN
                        and abs(last['ang'] - ref[1]) <= ARM_MOVE_STABLE_EPS_ANG):
                    stable['n'] += 1
                else:
                    stable['ref'], stable['n'] = (last['lin'], last['ang']), 1
                if stable['n'] >= stable_stop_msgs:
                    self.get_logger().info(
                        f'arm move [{tag}] feedback stable (within '
                        f'{ARM_MOVE_STABLE_EPS_LIN * 1000:.1f}mm/'
                        f'{ARM_MOVE_STABLE_EPS_ANG:.3f}rad) for {stable_stop_msgs} '
                        f'msgs (lin={last["lin"] * 1000:.1f}mm '
                        f'ang={last["ang"]:.3f}rad) — stopping early')
                    stop_event.set()

        response = self._send_action(
            self.grasp_target_cli, goal, feedback_cb=_log_feedback,
            result_timeout=float(duration_sec) + ARM_RESULT_MARGIN_SEC,
            outer_gh=outer_gh, stop_event=stop_event,
            halt_check=self._move_halt_check(targets, do_plan, goal_starts, tag))
        self._note_arm_move_status(response, f'arm move {tag!r}')
        stopped = stop_event.is_set()
        succeeded = (response is not None
                     and response.status == GoalStatus.STATUS_SUCCEEDED
                     and response.result.success)
        not_reached = (response is not None
                       and response.status == GoalStatus.STATUS_ABORTED
                       and response.result.outcome == NOT_REACHED)
        ok = succeeded or (
            (stopped or not_reached) and bool(last)
            and last['lin'] < lin_tol and last['ang'] < ang_tol)
        if response is not None and response.result.message:
            self.get_logger().info(f'arm move [{tag}]: {response.result.message}')
        if last:
            self.get_logger().info(
                f'arm move [{tag}] done: lin={last["lin"] * 1000:.1f}mm '
                f'ang={last["ang"]:.3f}rad success={ok}')
        return ok

    def _transform_pose(self, pose, source_frame, target_frame):
        """
        Return `pose` (a Pose in `source_frame`) expressed in `target_frame`, or None.

        Uses the latest available transform (Time()), which avoids
        extrapolation-into-the-future errors on a lagging SLAM/odometry link.
        """
        try:
            tf = self.tf_buffer.lookup_transform(
                target_frame, source_frame, Time(), timeout=RclpyDuration(seconds=1.0))
        except TransformException as e:
            self.get_logger().warn(
                f'_transform_pose: TF {source_frame!r} -> {target_frame!r} failed: {e}')
            return None
        return matrix_to_pose(transform_to_matrix(tf.transform) @ pose_to_matrix(pose))

    def _world_frame_error(self, frame, target_pos, target_quat):
        """
        Return (lin [m], ang [rad]) between `frame`'s actual self.world_frame pose and a target.

        The target is an xyz array and an (x, y, z, w) quaternion in
        self.world_frame; (None, None) when TF fails.
        """
        try:
            tf = self.tf_buffer.lookup_transform(
                self.world_frame, frame, Time(), timeout=RclpyDuration(seconds=0.5))
        except TransformException as e:
            self.get_logger().warn(f'servo: lookup {self.world_frame} -> {frame!r}: {e}')
            return None, None
        t, q = tf.transform.translation, tf.transform.rotation
        lin = float(np.linalg.norm(np.array([t.x, t.y, t.z]) - target_pos))
        ang = quat_geodesic((q.x, q.y, q.z, q.w), target_quat)
        return lin, ang

    def reoriented_releases_on(self):
        """Return whether the place_reoriented_releases parameter is on."""
        return bool(self.get_parameter('place_reoriented_releases').value)

    def visual_servoing_on(self):
        """Return whether the visual_servoing parameter is on and the hands have cameras."""
        return (bool(self.get_parameter('visual_servoing').value)
                and bool(self.robot.hand_cameras))

    def goto_posture(self, name, posture, outer_gh=None, timeout_sec=POSTURE_TIMEOUT_SEC,
                     climb=True, travel_max=None):
        """
        Move both pinch frames to `posture`; return reached.

        `posture`: arm -> pinch-frame pose (x, y, z, qx, qy, qz, qw) in the
        pelvis frame (the profile's prep_posture or staging_postures); `name`
        names it in the log. Planned, since the arms start wherever
        the last move left them. Reached within POSTURE_LIN_TOL /
        POSTURE_ANG_TOL. Pass the skill goal handle as
        `outer_gh` so a skill cancel cancels the arm move.

        When the planned move ends in a planning failure (the arms have not
        moved), each hand climbs POSTURE_RETRY_CLIMB_M straight up and the plan
        is tried once more, unless an obstacle at the posture itself refused it,
        which a climb does not change. All within `timeout_sec`. Without `climb` the hands
        stay where they are then, and _last_plan_message says why. `travel_max`: as
        _send_grasp_move's.

        SAFETY: without a plan no hand goes to the posture: what stands there or on the way
        may be a person. The climb is unplanned, so it is made only when a planner looked at
        the way and knew the obstacles (_last_way_unchecked).
        """
        targets = {}
        for arm, (x, y, z, qx, qy, qz, qw) in posture.items():
            targets[arm] = Pose(
                position=Point(x=float(x), y=float(y), z=float(z)),
                orientation=Quaternion(x=float(qx), y=float(qy), z=float(qz), w=float(qw)))
        if self.balance_halt_reason() is not None:
            return self._posture_under_warning(name, targets, timeout_sec, outer_gh)
        deadline = self.robot_now() + float(timeout_sec)
        ok = self._posture_move(targets, timeout_sec, outer_gh, True, f'posture {name!r}',
                                travel_max)
        if not ok and climb and self._last_planning_failed and not (
                self._last_goal_blocked or self._last_way_unchecked):
            ok = self._posture_fallback(name, targets, deadline, outer_gh)
        self.get_logger().info(f'posture {name!r}: {"reached" if ok else "FAILED"}')
        return ok

    def _posture_under_warning(self, name, targets, timeout_sec, outer_gh):
        """
        Reach a posture while the balance guard warns: unplanned and inward only; return reached.

        A hand already within POSTURE_LIN_TOL / POSTURE_ANG_TOL of its posture stays.
        The others go straight, unplanned (split to DIRECT_GOAL_MAX_M and
        DIRECT_GOAL_MAX_RAD, so each goal relieves) when each ends no farther from its
        shoulder than it is now; otherwise nothing moves and the posture is refused
        with the guard's reason.

        SAFETY: no planned path runs while the guard warns (it may swing out) and no
        hand is sent outward.
        """
        reason = self.balance_halt_reason()
        now = {arm: self._latest_pinch_pose(arm) for arm in targets}
        moving = {arm: t for arm, t in targets.items() if now[arm] is None or not pose_within(
            now[arm], t, POSTURE_LIN_TOL, POSTURE_ANG_TOL)}
        if not moving:
            self.get_logger().info(f'posture {name!r}: already there')
            return True
        outward = [arm for arm in moving if now[arm] is None or arm_extension(
            arm, moving[arm]) > arm_extension(arm, now[arm]) + RELIEVE_SLACK_M]
        if outward or reason is None:
            if reason is not None:
                self._stance_halt = reason
                self.get_logger().error(
                    f'posture {name!r} refused: it takes the {", ".join(outward)} hand '
                    f'outward while {reason}')
            return False if reason is not None else self._posture_move(
                targets, timeout_sec, outer_gh, True, f'posture {name!r}')
        self.get_logger().warn(
            f'posture {name!r}: the stance is marginal; moving {", ".join(moving)} in '
            'straight, unplanned')
        ok = self._posture_move(moving, timeout_sec, outer_gh, False,
                                f'posture {name!r} (unplanned, inward)')
        self.get_logger().info(f'posture {name!r}: {"reached" if ok else "FAILED"}')
        return ok

    def _posture_move(self, targets, timeout_sec, outer_gh, plan, tag, travel_max=None):
        """Send one posture move (planned or not) at the posture tolerances; return reached."""
        return self._send_grasp_move(targets, timeout_sec, outer_gh, plan, tag=tag,
                                     stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                                     lin_tol=POSTURE_LIN_TOL, ang_tol=POSTURE_ANG_TOL,
                                     travel_max=travel_max)

    def _posture_fallback(self, name, targets, deadline, outer_gh):
        """
        Reach `targets` after a planning failure: climb and plan once more; return reached.

        Only the hands not yet within POSTURE_LIN_TOL / POSTURE_ANG_TOL of their
        posture climb; the others hold their posture. Stops at a halt or the
        deadline.

        SAFETY: every move here starts with the hands going up, so a posture that
        cannot be planned leaves no hand lower over the table than it found it.
        """
        starts = {arm: self.measured_frame_pose(self.robot.pinch_frames[arm])
                  for arm in targets}
        if any(p is None for p in starts.values()):
            return False
        away = [arm for arm in targets if not pose_within(
            starts[arm], targets[arm], POSTURE_LIN_TOL, POSTURE_ANG_TOL)]
        if not away:
            return True
        self.get_logger().warn(
            f'posture {name!r}: no plan from here; climbing {", ".join(away)} '
            f'{POSTURE_RETRY_CLIMB_M * 100:.0f}cm and planning once more')
        climb = {}
        for arm in away:
            climb[arm] = copy.deepcopy(starts[arm])
            climb[arm].position.z += POSTURE_RETRY_CLIMB_M
        left = deadline - self.robot_now()
        if left <= 0.0 or not self._send_grasp_move(
                climb, left, outer_gh, False, tag=f'posture {name!r} climb',
                stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                lin_tol=SPLIT_LIN_TOL, ang_tol=SPLIT_ANG_TOL):
            return False
        left = deadline - self.robot_now()
        if left <= 0.0:
            return False
        return self._posture_move(targets, left, outer_gh, True, f'posture {name!r} re-plan')

    def servo_frame_to_world(self, frame, world_pose, fallback_pose, outer_gh=None,
                             duration_sec=10.0, *, max_iter, lin_tol, ang_tol,
                             do_plan=True, label='',
                             stable_stop_msgs=None, progress_min=None, max_shift=None):
        """
        Drive `frame` to `world_pose` (self.world_frame), cancelling pelvis drift; return reached.

        Each iteration re-resolves the fixed world target into the LIVE pelvis
        frame, commands the arm controller there, then measures the frame's actual
        world pose, and stops once within (`lin_tol` m, `ang_tol` rad).

        Returns True on convergence, and also best-effort after `max_iter`
        iterations or once the error diverges; False when the first move
        leaves the frame far from the target (unreachable: the caller tries
        its next candidate).

        SAFETY: False as well once the balance guard stops a move (_last_move_tripped is True
        then): the hand was pulled in from where it stopped, so it is not at the target, and
        the caller must not open or close it as if it were.

        With `world_pose` None (no world anchor: navigation or odometry down),
        or when the world TF drops mid-servo, it makes ONE direct pelvis-frame
        move to `fallback_pose` without drift compensation.

        `progress_min` (m, or None): a drift fix that leaves the world error no
        more than this below the best so far ends the drift fixes, best-effort:
        the frame is not approaching (a hand held by what it presses on).
        `max_shift` (m, or None): every drift fix's pelvis-frame target stays
        within this of the first move's, so the robot turning under its own push
        does not walk the target. None for either keeps the unbounded servo.

        `do_plan`, `label` and `stable_stop_msgs` are forwarded to every move.
        Pass do_plan=False for a short, committed straight-in move (pre-grasp
        -> contact), where collision-aware planning would fight the approach
        into the object. `duration_sec` is the first move's timeout; each
        drift fix after it gets 3 s.
        """
        tag = f'{frame} | {label}' if label else frame
        if world_pose is None:
            self.get_logger().warn(
                f'servo[{tag}]: no {self.world_frame} anchor; direct pelvis move '
                '(pelvis-drift compensation OFF)')
            return self.move_frame_to(frame, fallback_pose, outer_gh=outer_gh,
                                      duration_sec=duration_sec, do_plan=do_plan,
                                      label=label,
                                      stable_stop_msgs=stable_stop_msgs)
        tp = np.array([world_pose.position.x, world_pose.position.y,
                       world_pose.position.z])
        tq = (world_pose.orientation.x, world_pose.orientation.y,
              world_pose.orientation.z, world_pose.orientation.w)
        ok, lin, ang = False, None, None
        best_lin = None
        anchor = None  # the first move's pelvis-frame target position (m)
        self._last_move_tripped = False
        for i in range(int(max_iter)):
            if outer_gh is not None and outer_gh.is_cancel_requested:
                return False
            pelvis_pose = self._transform_pose(world_pose, self.world_frame, 'pelvis')
            if pelvis_pose is None:
                self.get_logger().warn(
                    f'servo[{tag}]: lost {self.world_frame} TF; pelvis fallback')
                return self.move_frame_to(frame, fallback_pose, outer_gh=outer_gh,
                                          duration_sec=duration_sec, do_plan=do_plan,
                                          label=label,
                                          stable_stop_msgs=stable_stop_msgs)
            p = pelvis_pose.position
            if anchor is None:
                anchor = np.array([p.x, p.y, p.z])
            else:
                held = bounded_shift([p.x, p.y, p.z], anchor, max_shift)
                p.x, p.y, p.z = (float(v) for v in held)
            # iteration 0 is the full approach; later ones are short drift fixes
            dur = duration_sec if i == 0 else 3.0
            iter_label = (f'{label} (drift fix {i})' if label and i else label)
            ok = self.move_frame_to(frame, pelvis_pose, outer_gh=outer_gh,
                                    duration_sec=dur, do_plan=do_plan,
                                    label=iter_label,
                                    stable_stop_msgs=stable_stop_msgs)
            if self._last_move_tripped:
                self.get_logger().warn(
                    f'servo[{tag}]: the balance guard stopped the move; not at the target')
                return False
            lin, ang = self._world_frame_error(frame, tp, tq)
            # unmeasurable in the world frame: report the pelvis-frame result
            if lin is None:
                return ok
            self.get_logger().info(
                f'servo[{tag}] iter {i}: {self.world_frame} err lin={lin * 1000:.1f}mm '
                f'ang={ang:.3f}rad (tol {lin_tol * 1000:.0f}mm/{ang_tol:.3f}rad, '
                f'reached={ok})')
            if lin <= lin_tol and ang <= ang_tol:
                return True
            # first move unconverged in the pelvis frame AND far off in the
            # world: unreachable, so the caller moves on to its next candidate
            if i == 0 and not ok and (lin > 0.05 or ang > 0.20):
                self.get_logger().warn(
                    f'servo[{tag}]: unreachable; caller tries next grasp')
                return False
            if best_lin is not None and lin > best_lin + SERVO_DIVERGE_M:
                self.get_logger().warn(
                    f'servo[{tag}]: diverging (lin {lin * 1000:.1f}mm vs best '
                    f'{best_lin * 1000:.1f}mm); stopping drift fixes, proceeding '
                    'best-effort')
                return True
            if i > 0 and servo_stalled(lin, best_lin, progress_min):
                self.get_logger().warn(
                    f'servo[{tag}]: not approaching (lin {lin * 1000:.1f}mm vs best '
                    f'{best_lin * 1000:.1f}mm, needs {progress_min * 1000:.1f}mm less); '
                    'stopping drift fixes, proceeding best-effort')
                return True
            best_lin = lin if best_lin is None else min(best_lin, lin)
        # Out of iterations without meeting the tolerance: proceed best-effort
        # from the near-converged pose; real unreachability fails at iteration 0.
        self.get_logger().warn(
            f'servo[{tag}]: tol not met in {max_iter} iters; proceeding '
            f'best-effort (last lin={lin * 1000:.1f}mm ang={ang:.3f}rad)')
        return True

    def _on_gripper_state(self, arm, msg):
        """Cache the driver's published gripper aperture [mm] for `arm`, and when it came."""
        self._gripper_state_mm[arm] = float(msg.position)
        self._gripper_state_t[arm] = self.robot_now()
        self._gripper_trace[arm].append((self._gripper_state_t[arm], float(msg.position)))

    def _on_joint_state(self, msg):
        """Keep each joint's latest /joint_states position and when it arrived."""
        t = self.robot_now()
        if any(name in self._leg_limits for name in msg.name):
            self._last_leg_reading = self._monotonic()
        with self._joints_lock:
            for name, position in zip(msg.name, msg.position):
                self._joints[name] = (float(position), t)
        if getattr(self, '_contact_guard', None) is not None:
            with self._contact_lock:
                self._contact_guard.update(t, dict(zip(msg.name, msg.position)))

    def _init_contact_guard(self):
        """
        Declare the contact guard's parameters and, unless it is off, start it.

        Proximity reads /joint_states against golem_safety's profile; the logged tracking
        error also reads golem_safety's relayed targets on /lowcmd (unitree_hg, imported
        only here, and without it only that error is not logged). Without golem_safety's
        profile the guard stays off, with a warning.
        """
        mode = str(self.declare_parameter('contact_guard', 'off', ParameterDescriptor(
            description=('off | observe | on: during servo, descent, release and climb arm '
                         'moves, watch each moving arm: a joint past its target clip '
                         '(contact_guard_clip_inset inside its profile limit) for '
                         'contact_guard_proximity_sec, and its elbow and wrist tracking error '
                         'over contact_guard_rad for contact_guard_sec; observe logs both, on '
                         'also stops the move on the first and backs the hand off '
                         'contact_guard_backoff_m along the reverse of the move '
                         '(contact_guard.py); read at start'))).value)
        self.contact_guard_clip_inset = float(self.declare_parameter(
            'contact_guard_clip_inset', 0.0175 + 0.084, ParameterDescriptor(
                description=('rad inside each arm joint\'s profile limit where the arm '
                             'policy\'s targets are clipped: golem_safety\'s e-stop 1 deg '
                             'inside it, the clip 0.084 rad inside that'))).value)
        self.contact_guard_proximity_sec = float(self.declare_parameter(
            'contact_guard_proximity_sec', 0.05, ParameterDescriptor(
                description='s of robot time a joint past its clip stops the move')).value)
        self.contact_guard_depth = float(self.declare_parameter(
            'contact_guard_depth', 0.0, ParameterDescriptor(
                description=('rad past the clip a joint must be to count: under lmg_deploy a '
                             'wrist pinned at its clip rests up to 0.07 rad past it without '
                             'contact'))).value)
        self.contact_guard_rad = float(self.declare_parameter(
            'contact_guard_rad', 0.15, ParameterDescriptor(
                description='rad: the logged tracking-error threshold')).value)
        self.contact_guard_sec = float(self.declare_parameter(
            'contact_guard_sec', 0.1, ParameterDescriptor(
                description='s of robot time the error must stay over it to be logged')).value)
        self.contact_guard_backoff_m = float(self.declare_parameter(
            'contact_guard_backoff_m', 0.02, ParameterDescriptor(
                description='m the hand backs off after a contact stop')).value)
        if mode not in ('off', 'observe', 'on'):
            raise ValueError(f"contact_guard must be off, observe or on, not {mode!r}")
        self.contact_guard_mode = mode
        self._contact_guard = None
        self._contact_lock = threading.Lock()
        # (arm, joint, rad past the clip, move tag) of the stop in the move in flight
        self._contact_trip = None
        # the move tags whose proximity and tracking crossings were logged
        self._contact_seen = set()
        # the last stop's (arm, joint, rad past the clip, tag), for a skill to read
        self.last_contact_trip = None
        if mode == 'off':
            return
        joints = load_arm_joints(self.robot.name)
        if not joints:
            self.get_logger().warn('contact guard: no golem_safety profile; off')
            self.contact_guard_mode = 'off'
            return
        self._contact_guard = ContactGuard(
            joints, self.contact_guard_clip_inset, self.contact_guard_proximity_sec,
            self.contact_guard_rad, self.contact_guard_sec, self.contact_guard_depth)
        try:
            from unitree_hg.msg import LowCmd
            self.create_subscription(LowCmd, '/lowcmd', self._on_lowcmd, 1,
                                     callback_group=self._cb_group)
        except ImportError:
            self.get_logger().warn('contact guard: no unitree_hg; tracking error not logged')
        self.get_logger().info(
            f'contact guard {mode}: a joint {self.contact_guard_depth:.3f} rad past its clip '
            f'({self.contact_guard_clip_inset:.4f} rad inside its limit) for '
            f'{self.contact_guard_proximity_sec:.2f} s; tracking error '
            f'{self.contact_guard_rad:.3f} rad for {self.contact_guard_sec:.2f} s logged')

    def _on_lowcmd(self, msg):
        """Keep golem_safety's latest relayed targets for the contact guard."""
        with self._contact_lock:
            self._contact_guard.set_targets([m.q for m in msg.motor_cmd])

    def _contact_halt_reason(self, arms, tag):
        """
        Return why the contact guard stops the guarded move `tag` in flight, or None.

        Each crossing is logged once per move; only 'on' stops, and only past the clip.
        """
        now = self.robot_now()
        with self._contact_lock:
            past = self._contact_guard.past_clip(arms, now)
            track = self._contact_guard.tracking(arms, now)
        if track is not None and ('track', tag) not in self._contact_seen:
            self._contact_seen.add(('track', tag))
            self.get_logger().warn(
                f'contact guard: arm move [{tag}]: {track[0]} tracking error {track[1]:.3f} rad '
                f'for {self.contact_guard_sec:.2f} s')
        if past is None:
            return None
        arm, joint, rad = past
        if self.contact_guard_mode == 'observe':
            if ('past', tag) not in self._contact_seen:
                self._contact_seen.add(('past', tag))
                self.get_logger().warn(
                    f'contact guard (observe): arm move [{tag}]: {joint} {rad:.3f} rad past its '
                    f'clip for {self.contact_guard_proximity_sec:.2f} s')
            return None
        if self._contact_trip is None:
            self._contact_trip = (arm, joint, rad, tag)
            self.get_logger().error(
                f'contact guard: arm move [{tag}] stopped: {joint} {rad:.3f} rad past its clip '
                f'for {self.contact_guard_proximity_sec:.2f} s (pushed toward its e-stop)')
        return f'contact: {joint} past its clip'

    def _contact_back_off(self, targets, starts, tag):
        """Back the tripped arm's hand off along the reverse of its move (starts -> targets)."""
        arm = self._contact_trip[0]
        cur = self._latest_pinch_pose(arm)
        if cur is None or arm not in targets:
            return
        c = np.array([cur.position.x, cur.position.y, cur.position.z])
        start = starts.get(arm)
        d = np.array([targets[arm].position.x, targets[arm].position.y, targets[arm].position.z])
        d = d - (c if start is None else np.array(
            [start.position.x, start.position.y, start.position.z]))
        n = float(np.linalg.norm(d))
        # no direction to reverse: straight up, away from a support under the hand
        back = c + (np.array([0.0, 0.0, 1.0]) * self.contact_guard_backoff_m if n < 1e-4
                    else -d / n * self.contact_guard_backoff_m)
        goal = {arm: Pose(position=Point(x=float(back[0]), y=float(back[1]), z=float(back[2])),
                          orientation=cur.orientation)}
        self.get_logger().warn(
            f'contact guard: backing {arm} off {self.contact_guard_backoff_m * 100:.0f}cm')
        self._send_one_grasp_goal(goal, RETRACT_GOAL_SEC, None, False,
                                  f'{CONTACT_BACKOFF_TAG} after [{tag}]',
                                  ARM_MOVE_STABLE_STOP_MSGS, SPLIT_LIN_TOL, SPLIT_ANG_TOL)

    def _measured_joints(self):
        """Return {name: (position [rad], s of robot time it came)} of every joint heard."""
        with self._joints_lock:
            return dict(self._joints)

    def latest_joint_state(self):
        """
        Return every joint heard on /joint_states as one JointState, or None before the first.

        Each joint has its latest position, whichever publisher sent it.
        """
        with self._joints_lock:
            if not self._joints:
                return None
            msg = JointState()
            msg.name = list(self._joints)
            msg.position = [p for p, _ in self._joints.values()]
        return msg

    def joint_positions_since(self, names, since, wait_sec):
        """
        Return {name: position [rad]} of `names`, each from a message after `since`, or None.

        `since` and `wait_sec` are s of robot time; waits up to `wait_sec` for
        every one of `names` to be published after `since`. None when one is
        not, e.g. its publisher is down.
        """
        deadline = self.robot_now() + wait_sec
        while True:
            with self._joints_lock:
                got = {n: self._joints.get(n) for n in names}
            if all(v is not None and v[1] > since for v in got.values()):
                return {n: v[0] for n, v in got.items()}
            if self.robot_now() >= deadline:
                return None
            self._sleep_robot(ROBOT_WAIT_POLL_SEC, threading.Event())

    def gripper_aperture_since(self, arm, since, wait_sec):
        """
        Return `arm`'s gripper opening [mm] from a state published after `since`, or None.

        `since` and `wait_sec` are s of robot time; waits up to `wait_sec` for
        such a state. None when none arrives, e.g. the driver is down.
        """
        deadline = self.robot_now() + wait_sec
        while self._gripper_state_t.get(arm, -float('inf')) <= since:
            if self.robot_now() >= deadline:
                return None
            self._sleep_robot(ROBOT_WAIT_POLL_SEC, threading.Event())
        return self._gripper_state_mm[arm]

    def gripper_released(self, arm, since, held_mm):
        """
        Wait until `arm`'s Magpie reads open past the released object; return (open, last mm).

        `since`: robot time (s) the open was commanded; only states arriving after
        it count. Open means two successive such states both read at least
        OPEN_GRIP_MIN_MM and `held_mm` (the object's width, mm, or None) plus
        RELEASE_OPEN_MARGIN_MM, the second no more than RELEASE_OPEN_SETTLE_TOL_MM
        below the first (still opening or settled). Gives up after
        RELEASE_OPEN_WAIT_SEC of robot time; last mm is None when no state came.
        """
        need = OPEN_GRIP_MIN_MM
        if held_mm is not None:
            need = max(need, held_mm + RELEASE_OPEN_MARGIN_MM)
        deadline = self.robot_now() + RELEASE_OPEN_WAIT_SEC
        prev = last = None
        while True:
            left = deadline - self.robot_now()
            if left <= 0.0:
                return False, last
            width = self.gripper_aperture_since(arm, since, left)
            if width is None:
                return False, last
            # the next reading must be a state that arrives after this one
            since = self.robot_now()
            if (prev is not None and prev >= need and width >= need
                    and width >= prev - RELEASE_OPEN_SETTLE_TOL_MM):
                return True, width
            prev = last = width

    def gripper_trace(self, arm, t0, t1):
        """Return `arm`'s gripper states [(robot time s, mm)] that arrived from `t0` to `t1`."""
        return [(t, mm) for t, mm in list(self._gripper_trace.get(arm, ()))
                if t0 <= t <= t1]

    def gripper_aperture(self, arm):
        """
        Return `arm`'s latest gripper opening [mm], or None.

        The driver's published state (which follows every close, including the
        force-based /close) wins; the last set_gripper result is the fallback
        before any state has arrived.
        """
        val = self._gripper_state_mm.get(arm)
        return val if val is not None else self._gripper_actual_mm.get(arm)

    def set_gripper(self, arm, position_mm, speed=1.0):
        """
        Command `arm`'s gripper to `position_mm` [mm]; return the driver's success.

        Every aperture command (open_gripper included) goes through here, and
        it first stops the arm's grip-hold loop, so an explicit position always
        wins over a hold that would keep re-closing on top of it.
        """
        self._stop_grip_hold(arm)
        req = SetGripperPosition.Request()
        req.position = float(position_mm)
        req.speed = float(speed)
        result = self._call_service(
            self.gripper_clis[arm], req, f'SetGripperPosition({arm})')
        if result is None:
            return False
        self._gripper_actual_mm[arm] = float(result.actual_position)
        self.get_logger().info(
            f'gripper {arm}: success={result.success} '
            f'actual={result.actual_position:.2f} mm — {result.message}')
        return result.success

    def set_gripper_force(self, arm, max_force_n=GRIP_FORCE_N):
        """Set `arm`'s grip-force limit [N] before a close; return the driver's success."""
        req = SetGripperForce.Request()
        req.max_force = float(max_force_n)
        result = self._call_service(
            self.gripper_force_clis[arm], req, f'SetGripperForce({arm})')
        if result is None:
            return False
        self.get_logger().info(
            f'gripper {arm} force limit {max_force_n:.1f} N: '
            f'success={result.success} — {result.message}')
        return result.success

    def _trigger_gripper(self, client, name):
        """Call a gripper Trigger service; return its success (False when unavailable)."""
        result = self._call_service(client, Trigger.Request(), name)
        if result is None:
            return False
        self.get_logger().info(f'{name}: success={result.success} — {result.message}')
        return result.success

    def open_gripper(self, arm, amount=1.0):
        """
        Open `arm`'s gripper to `amount` of its range (0 closed, 1 fully open); return success.

        A position command, so partial openings hold, followed by
        GRIPPER_SETTLE_SEC so the fingers stop before the arm moves. Opening
        ends the arm's grip-hold loop (through set_gripper). A Dex3-1 opens
        fully whatever `amount` (its driver's `open` pose).
        """
        if self.robot.hand == 'dex3':
            if not self._trigger_gripper(self.hand_open_clis[arm], f'hand open({arm})'):
                return False
            self.get_clock().sleep_for(RclpyDuration(seconds=GRIPPER_SETTLE_SEC))
            return True
        amount = min(max(float(amount), 0.0), 1.0)
        if not self.set_gripper(arm, amount * GRIPPER_MAX_WIDTH_MM):
            return False
        self.get_clock().sleep_for(RclpyDuration(seconds=GRIPPER_SETTLE_SEC))
        return True

    def close_gripper(self, arm, force_n=GRIP_FORCE_N):
        """
        Close `arm`'s gripper on an object at `force_n` [N] and start its grip-hold loop.

        Sets the force limit (set_force), then triggers the driver's /close,
        which drives the fingers shut and holds against the object at that
        force whatever its width. Waits GRIPPER_SETTLE_SEC, since /close
        returns before the fingers finish, then starts the grip-hold loop
        (_grip_hold_loop), which keeps running after this call and after the
        skill returns, until the gripper is opened. Returns success.

        A Dex3-1 has no force limit or overload: its driver's `close` pose,
        which the driver keeps commanding, then GRIPPER_SETTLE_SEC; no
        grip-hold loop.
        """
        if self.robot.hand == 'dex3':
            if not self._trigger_gripper(self.hand_close_clis[arm], f'hand close({arm})'):
                return False
            self.get_clock().sleep_for(RclpyDuration(seconds=GRIPPER_SETTLE_SEC))
            return True
        if not self.set_gripper_force(arm, force_n):
            return False
        if not self._trigger_gripper(self.gripper_close_clis[arm], f'close({arm})'):
            return False
        self.get_clock().sleep_for(RclpyDuration(seconds=GRIPPER_SETTLE_SEC))
        # after the settle, so the loop's first tick cannot race the initial close
        self._start_grip_hold(arm)
        return True

    def _start_grip_hold(self, arm):
        """Start `arm`'s grip-hold loop, stopping a running one first (one loop per arm)."""
        self._stop_grip_hold(arm)
        stop = threading.Event()
        thread = threading.Thread(target=self._grip_hold_loop, args=(arm, stop),
                                  name=f'grip_hold_{arm}', daemon=True)
        self._grip_hold[arm] = (thread, stop)
        thread.start()
        self.get_logger().info(
            f'gripper {arm}: grip-hold loop started at {GRIP_HOLD_RATE_HZ:.0f} Hz '
            '(reset_overload + close); runs until the gripper is opened')

    def _stop_grip_hold(self, arm):
        """
        Stop `arm`'s grip-hold loop and wait (2 s at most) for its thread to end.

        Waiting means no tick is in flight when the caller then commands the
        gripper, so a stray re-close cannot race the open it is about to send.
        """
        entry = self._grip_hold.pop(arm, None)
        if entry is None:
            return
        thread, stop = entry
        stop.set()
        thread.join(timeout=2.0)
        if thread.is_alive():
            self.get_logger().warn(
                f'gripper {arm}: grip-hold thread did not stop within 2s; '
                'it will exit on its next tick')
        else:
            self.get_logger().info(f'gripper {arm}: grip-hold loop stopped')

    def _grip_hold_loop(self, arm, stop):
        """
        Re-assert the grip on `arm` every 1/GRIP_HOLD_RATE_HZ s of robot time until `stop`.

        This loop prevents gripper overload crashes: each tick calls
        reset_overload (clears a Dynamixel overload without releasing) then
        close (re-drives the fingers shut at the force close_gripper set), so
        an overload cannot leave the fingers limp and drop the object.

        Runs on its own thread, which is safe because the node spins a
        MultiThreadedExecutor over one reentrant group, so blocking on a
        service future here does not deadlock it. It calls _wait_future
        directly, not _call_service, so failures can be logged throttled
        (GRIP_HOLD_WARN_EVERY). A failed tick is never fatal; the next one
        tries again. A driver that serves no reset_overload (Isaac's sim)
        gets the close alone.
        """
        period = 1.0 / GRIP_HOLD_RATE_HZ
        calls = ((self.gripper_reset_clis[arm], 'reset_overload'),
                 (self.gripper_close_clis[arm], 'close'))
        fails = 0
        while not stop.is_set():
            ok, failed = True, ''
            for client, label in calls:
                if stop.is_set():
                    return
                if label == 'reset_overload' and not client.service_is_ready():
                    continue
                result = None
                if client.service_is_ready():
                    result = self._wait_future(
                        client.call_async(Trigger.Request()),
                        GRIP_HOLD_CALL_TIMEOUT_SEC)
                if result is None or not result.success:
                    ok, failed = False, label
            if ok:
                fails = 0
            else:
                if fails % GRIP_HOLD_WARN_EVERY == 0:
                    self.get_logger().warn(
                        f'gripper {arm}: grip-hold {failed} failed '
                        f'({fails + 1} consecutive tick(s)); still retrying')
                fails += 1
            if self._sleep_robot(period, stop):
                break

    def _validated_arm(self, goal):
        """Return goal.arm normalized to 'left' or 'right', or None for any other value."""
        arm = goal.arm.strip().lower()
        if arm not in ARMS:
            return None
        return arm

    def _start_run_telemetry(self, skill, goal_handle):
        """
        Start a run_telemetry recorder for `skill`; return it, or None when not recording.

        None when `record_runs` is off, `skill` is not in RECORDED_SKILLS, or
        a recorder is already active. The caller hands the return value to _finish_run_telemetry.
        """
        if not self._record_runs or skill not in RECORDED_SKILLS:
            return None
        goal = getattr(goal_handle, 'request', None)
        with self._run_lock:
            if self._active_run is not None:
                return None
            arm = (getattr(goal, 'arm', '') or '').strip().lower()
            out_dir = run_dir(self._run_log_root, skill,
                              getattr(goal, 'target_object', ''))
            request = describe_goal(goal)
            # grasp goals
            if hasattr(goal, 'top_down'):
                request['grasp_method'] = method_name(
                    goal.top_down, self.get_parameter('grasp_method').value)
            try:
                rec = RunRecorder(
                    self, skill, out_dir, self.world_frame, self.robot.grasp_frames,
                    arm=arm if arm in ARMS else None,
                    request=request, joints=(
                        self._arm_slots, self._measured_joints, self._order_reader.latest,
                        self.robot_now) if self._arm_slots else None).start()
            # recording must never break a skill
            except Exception as e:
                self.get_logger().warn(f'run telemetry: start failed: {e}')
                return None
            self._active_run = rec
            return rec

    def _note_run_arm(self, arm):
        """Tell the active run recorder, if any, which arm the skill chose."""
        rec = self._active_run
        if rec is not None:
            rec.note_arm(arm)

    def _note_run_target(self, xyz):
        """Tell the active run recorder, if any, the task target (a world Pose or (x, y, z))."""
        rec = self._active_run
        if rec is not None:
            rec.note_target(xyz)

    def _finish_run_telemetry(self, rec, success=None, message=None):
        """
        Stop `rec` (what _start_run_telemetry returned) and write its result.json.

        None does nothing. Only the starter clears the active slot, so a
        nested call cannot stop the outer recorder.
        """
        if rec is None:
            return
        try:
            rec.finish(success=success, message=message)
        finally:
            with self._run_lock:
                if self._active_run is rec:
                    self._active_run = None
