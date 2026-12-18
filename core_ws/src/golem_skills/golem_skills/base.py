#!/usr/bin/env python3
"""
Hold the machinery every skill shares: clients, camera caches, perception, motion.

SkillsBase is the node every skill mixin plugs into (SkillsNode in node.py
inherits from it and from every mixin under skills/). It owns:

  * the clients: /grasp_frame_target (the arm controller) and the measured
    grasp-frame poses it publishes, the per-arm gripper services,
    gemini_query, sam_segment and graspgen, and the node's own /skill/grasp (for pick_place);
  * the head-camera caches (color, aligned depth, intrinsics), the hand
    cameras' recent frames (hand_camera.HandCameraCache: color, aligned depth
    and intrinsics, paired by stamp in hand_frame) and TF;
  * the executor-safe call plumbing (_wait_future, _call_service,
    _send_action) and the per-goal context _Run;
  * the perception pipeline (query_gemini, segment, detect_object_cloud,
    mask_to_cloud, plan_grasp) and the motion primitives (move_frame_to,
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

from rclpy.action import ActionClient, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import (Point, Pose, PoseStamped, Quaternion, TransformStamped,
                               Vector3Stamped)
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import Bool, Header

from sensor_msgs_py import point_cloud2
from tf2_ros import (Buffer, StaticTransformBroadcaster, TransformBroadcaster,
                     TransformListener, TransformException)

from custom_ros_messages.srv import GeminiPoint, GeminiQuery, SamSegment, GraspGen
from custom_ros_messages.action import GraspFrameTarget
from custom_ros_messages.action import (
    SkillCloseDoor, SkillOpenDoor, SkillCloseLid, SkillOpenLid,
    SkillNavigate, SkillGrasp, SkillPickPlace, SkillPlace, SkillPress, SkillSlideRack,
    SkillStep,
    SkillTurnLever, SkillTwistKnob, SkillFrontierExplore, SkillLocate,
)
from magpie_msgs.srv import SetGripperPosition, SetGripperForce
from magpie_msgs.msg import GripperState
from std_srvs.srv import Trigger

from .action_wait import await_acceptance
from .perception_utils import (
    transform_to_matrix, pose_to_matrix, matrix_to_pose, quat_geodesic,
    gemini_boxes, line_waypoints, pose_quat,
)
from .box_sources import BOX_SOURCES, DETECTIONS_SUFFIX, make_box_source
from .target_memory import ObjectMemory
from .hand_camera import HandCameraCache, HandFrame, lift, make_hand_frame
from .grasp_synthesis import DEFAULT_METHOD, METHODS, method_name
from model_server.model_logging import _log_root
from .hands import DEX3_NS
from .robots import ARMS, DEFAULT_ROBOT, ROBOTS, SLAM_FRAME, arm_of, robot_profile
from .contact_guard import ContactGuard, guarded, load_arm_joints
from .balance_guard import (LEG_FLOOR_MARGIN_RAD, LEG_RECOVERED_MARGIN_RAD,
                            LEG_STATE_MAX_AGE_SEC, LEG_TREND_MARGIN_RAD, PULL_IN_MAX_M,
                            PULL_IN_STEP_M, RELIEVE_SLACK_M, LeanTrend, arm_extension,
                            lean_warning, load_leg_limits, pull_in, relieves, worst_margin)
from .run_telemetry import RunRecorder, describe_goal, run_dir


CAMERA_NS = '/realsense/head'
# The RealSense streams under a camera namespace, head and hands alike: color
# (JPEG), depth aligned to the color grid (compressedDepth, uint16 mm), intrinsics
COLOR_STREAM = 'color/image_raw/compressed'
DEPTH_STREAM = 'aligned_depth_to_color/image_raw/compressedDepth'
CAMERA_INFO_STREAM = 'color/camera_info'
COLOR_IMAGE_TOPIC = f'{CAMERA_NS}/{COLOR_STREAM}'
DEPTH_IMAGE_TOPIC = f'{CAMERA_NS}/{DEPTH_STREAM}'
CAMERA_INFO_TOPIC = f'{CAMERA_NS}/{CAMERA_INFO_STREAM}'

# per-arm gripper namespace: the magpie driver and the sims serve <ns>/set_position,
# <ns>/set_force, <ns>/open and <ns>/close and publish <ns>/state; the driver
# alone serves <ns>/reset_overload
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
# s, the skill deadline when goal.timeout is zero, for the skills on _Run
# (grasp, pick_place; frontier_explore has its `default_timeout` parameter).
# Infinite: a goal with no timeout runs until it finishes, fails or is
# canceled, because a long skill (a visual-servo grasp, a pick_place carrying
# one) has no meaningful upper bound. With it, _Run.remaining() is inf, every
# caller that spends it bounds it with min(finite, ...), and pick_place sends
# its inner grasp a zero Duration. Send a non-zero goal.timeout for a bound.
DEFAULT_SKILL_TIMEOUT = float('inf')
# s, the gemini_query call timeout: the grasp-detection model can take minutes
# to answer, far beyond _call_service's 30 s default
GEMINI_TIMEOUT_SEC = 240.0

# A box that FULLY ENCOMPASSES the object, because it prompts SAM, whose mask
# must cover the whole object for the cloud that GraspGenX planning and the
# place-target localization use. box_2d is [y1, x1, y2, x2] normalized to 0-1000.
GEMINI_GRASP_PROMPT = (
    'Locate the {obj} so a segmentation model can be prompted with a bounding box. '
    'Return a JSON array with exactly one box that FULLY ENCOMPASSES the entire '
    '{obj} — every visible part of it (including any handle, spout, lid, or other '
    'protrusion) must fall inside the box, with the edges snug to the object\'s '
    'outermost extent. Do not box just one part and do not crop the object: '
    '[{{"box_2d": [y1, x1, y2, x2], "label": "{obj}", "score": 0.9}}], integer '
    'coordinates normalized to 0-1000 with y first. Always return a 4-number '
    '"box_2d" bounding box — never a single point. '
    'If the {obj} is not visible, return [].'
)
# m, the depth range back-projected into clouds
DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 3.0
# Fewest object points worth planning on. Keep equal to
# graspgen_server.MIN_OBJECT_POINTS so a cloud the server would refuse is
# dropped here with an accurate message.
MIN_GRASP_POINTS = 30
# px: half-size of the square depth patch sampled around a /gemini_point pixel
# (9x9 pixels: smooths depth speckle while staying tight on a surface spot)
POINT_PATCH_RADIUS_PX = 4
# Fewest valid depth pixels required in that patch to accept a 3-D place point
MIN_POINT_PATCH_SAMPLES = 5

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
# it would hover until the goal's timeout. The grasp and pick_place skills
# pass it to every move they command.
ARM_MOVE_STABLE_STOP_MSGS = 20

# How an arm controller ended a /grasp_frame_target goal that did not reach its
# target without a fault (its timeout, a hold pinned at a joint limit). Every
# other abort (outcome FAILED: a stale /lowstate, an execution failure, a fault,
# a bad target) halts the arms for the rest of the skill goal
# (_note_arm_move_status), except a planning failure (PLANNING_FAILED_PREFIX).
NOT_REACHED = GraspFrameTarget.Result.NOT_REACHED
FAILED = GraspFrameTarget.Result.FAILED
# The start of golem_upper_ik's FAILED message when its planner found no path
# (frame_task_server._grasp_path): the plan comes before any motion and a stale
# state is reported apart, so the arms have not moved and nothing is faulted.
PLANNING_FAILED_PREFIX = 'planning failed:'


def is_planning_failure(outcome, message):
    """Return whether an arm goal's result is a planning failure: FAILED before any motion."""
    return outcome == FAILED and str(message).startswith(PLANNING_FAILED_PREFIX)


def goal_blocked(message):
    """
    Return whether a planning failure names an obstacle at the goal pose itself.

    golem_ompl's arm_planner_server says 'goal brings <link> within <d> m of an obstacle'
    when the goal is too near an observed obstacle, which no start pose changes.
    """
    m = str(message)
    return 'goal brings' in m and 'obstacle' in m


# s of robot time a posture move may take, planning, the path and the hold
# included (the controllers' default is 5 s)
POSTURE_TIMEOUT_SEC = 60.0
# m, rad: the largest step one UNPLANNED /grasp_frame_target goal may ask of a
# pinch frame; a longer one is sent as a straight line of goals this size
# (_send_grasp_move). golem_upper_ik runs a direct goal as fast as its joint
# limits allow: 0.5-1.15 m/s for a 0.3-0.4 m move, and two such returns from a
# stretched reach made the ALMI-standing H1-2 walk 0.72 m and fall (RoboCasa
# Blocks sim); 0.10 m goals keep the hand near 0.2 m/s and the lean as at 0.08
# m/s. Planned goals are timed by the planner (0.30 m/s) and never split.
DIRECT_GOAL_MAX_M = 0.10
DIRECT_GOAL_MAX_RAD = 0.35
# m, rad: an intermediate goal of a split move counts as reached within these
# (the straight-line approach's tolerances); only the last uses the caller's
SPLIT_LIN_TOL = 0.025
SPLIT_ANG_TOL = 0.10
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
    target, and the last goal is `targets` itself. An arm with no start keeps its
    target in every goal.
    """
    lines = {arm: (line_waypoints(starts[arm], pose, step_m, step_rad)
                   if starts.get(arm) is not None else [pose])
             for arm, pose in targets.items()}
    n = max(len(w) for w in lines.values())
    goals = [{arm: w[min(k, len(w) - 1)] for arm, w in lines.items()} for k in range(n)]
    goals[-1] = dict(targets)
    return goals


# m: after a posture's plan fails, each hand first climbs this far straight up
# (pelvis +Z) and the plan is tried once more from there; the climb also lifts a
# hand left low over the table. The route fallback then runs that much above the
# higher of the hand and the posture.
POSTURE_RETRY_CLIMB_M = 0.05


def raised_route(start, target, clearance=POSTURE_RETRY_CLIMB_M):
    """
    Return the waypoints (Poses) of a hand's route from `start` to `target` over the top.

    Straight up to `clearance` above the higher of the two (start's orientation),
    across at that height to above the target (target's orientation), then
    straight to the target. One frame for all, the pelvis frame's +Z up.
    """
    z = max(start.position.z, target.position.z) + clearance
    up = Pose(position=Point(x=start.position.x, y=start.position.y, z=z),
              orientation=start.orientation)
    over = Pose(position=Point(x=target.position.x, y=target.position.y, z=z),
                orientation=target.orientation)
    return [up, over, target]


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

# s of steady time: the longest a robot-time wait goes without checking its stop event
ROBOT_WAIT_POLL_SEC = 0.01
# s of steady time; default of the `heartbeat_timeout` parameter: the longest
# /safety/heartbeat (10 Hz) may stay silent before arm motion halts
HEARTBEAT_TIMEOUT_SEC = 0.5

# Skills whose runs get a run_telemetry directory: the implemented manipulation
# skills that move the base. pick_place's in-process grasp shares the outer
# pick_place recorder.
RECORDED_SKILLS = frozenset({'grasp', 'pick_place'})

# skill name -> (action type, action server name); SkillsNode serves every
# entry and the grasp client below uses the grasp entry
SKILL_ACTIONS = {
    'close_door':  (SkillCloseDoor,  '/skill/close_door'),
    'open_door':   (SkillOpenDoor,   '/skill/open_door'),
    'close_lid':   (SkillCloseLid,   '/skill/close_lid'),
    'open_lid':    (SkillOpenLid,    '/skill/open_lid'),
    'navigate':    (SkillNavigate,   '/skill/navigate'),
    'grasp':       (SkillGrasp,      '/skill/grasp'),
    'pick_place':  (SkillPickPlace,  '/skill/pick_place'),
    'place':       (SkillPlace,      '/skill/place'),
    'press':       (SkillPress,      '/skill/press'),
    'slide_rack':  (SkillSlideRack,  '/skill/slide_rack'),
    'turn_lever':  (SkillTurnLever,  '/skill/turn_lever'),
    'twist_knob':  (SkillTwistKnob,  '/skill/twist_knob'),
    'frontier_explore': (SkillFrontierExplore, '/skill/frontier_explore'),
    'step':        (SkillStep,       '/skill/step'),
    'locate':      (SkillLocate,     '/skill/locate'),
}


class _Run:
    """
    Track one skill goal: feedback, result, cancel and its deadline in robot time.

    In an execute callback:

        run = _Run(self, goal_handle, SkillGrasp, 'grasp')
        if not run.phase('detect_object', 0.0):
            return run.result            # canceled or timed out
        ...
        return run.succeed('grasped')       # or run.abort('reason')
    """

    def __init__(self, node, goal_handle, action_type, label):
        """Start the goal's deadline and clear the previous goal's arm halt."""
        self._node = node
        self._gh = goal_handle
        self._label = label
        self.feedback = action_type.Feedback()
        self.result = action_type.Result()
        self.deadline = node.robot_now() + node._timeout_sec(goal_handle.request)
        # an aborted arm move halts the arms for the goal that saw it only
        node._arm_halt_reason = None
        # the balance guard's last marginal-stance stop in this goal (abort() appends it)
        node._stance_halt = None

    def remaining(self):
        """Return the s of robot time left before the deadline (0 when past; inf without one)."""
        return max(0.0, self.deadline - self._node.robot_now())

    def _finish_canceled(self):
        """End the goal as canceled and return its result."""
        self.result.success = False
        self.result.message = 'canceled'
        self._gh.canceled()
        self._node.get_logger().info(f'[{self._label}] canceled')
        return self.result

    def phase(self, name, progress):
        """
        Publish feedback phase `name` at `progress`; return False if the goal has ended.

        A requested cancel ends the goal as canceled, a passed deadline aborts
        it with 'skill timeout'; either way self.result is filled in.
        """
        if self._gh.is_cancel_requested:
            self._finish_canceled()
            return False
        if self._node.robot_now() > self.deadline:
            self.result.success = False
            self.result.message = 'skill timeout'
            self._gh.abort()
            self._node.get_logger().error(f'[{self._label}] timed out')
            return False
        self.feedback.phase = name
        self.feedback.progress = float(progress)
        self._gh.publish_feedback(self.feedback)
        self._node.get_logger().info(f'[{self._label}] phase={name}')
        return True

    def abort(self, message):
        """Abort the goal with `message`, or end it as canceled if a cancel was requested."""
        # a step that failed because the goal was canceled mid-motion ends as canceled
        if self._gh.is_cancel_requested:
            return self._finish_canceled()
        # a goal that fails after the balance guard stopped an arm move says so, with
        # the step that re-places the feet (the caller chains 'step dx= dy=')
        stance = getattr(self._node, '_stance_halt', None)
        if stance and 'step dx=' not in message:
            message = f'{message}; {stance}'
        self.result.success = False
        self.result.message = message
        self._node.get_logger().error(f'[{self._label}] {message}')
        self._gh.abort()
        return self.result

    def succeed(self, message='ok'):
        """Succeed the goal with `message`, or end it as canceled if a cancel was requested."""
        if self._gh.is_cancel_requested:
            return self._finish_canceled()
        self.feedback.phase = 'done'
        self.feedback.progress = 1.0
        self._gh.publish_feedback(self.feedback)
        self.result.success = True
        self.result.message = message
        self._node.get_logger().info(f'[{self._label}] done: {message}')
        self._gh.succeed()
        return self.result


class SkillsBase(Node):
    """Hold the clients, camera caches, call plumbing, perception and motion every skill uses."""

    def __init__(self, node_name='golem_skills'):
        """Create the clients, caches, subscriptions and parameters every skill uses."""
        super().__init__(node_name)

        # One reentrant group for everything, so a skill's execute callback can
        # block on inner futures while the executor's other threads complete
        # them, and pick_place can call this node's own /skill/grasp.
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

        # the arm controller's grasp-frame action
        self.grasp_target_cli = ActionClient(
            self, GraspFrameTarget, '/grasp_frame_target', callback_group=self._cb_group)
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
        self._last_goal_blocked = False
        # posture names a plan was refused for an obstacle at the posture itself, during
        # the current skill goal (goto_posture takes the raised route for them at once);
        # a skill clears it when its goal starts
        self.blocked_postures = set()
        # {leg joint: (lower, upper)} [rad] the balance guard checks (balance_guard.py)
        self._leg_limits = load_leg_limits(self.robot.name)
        # the least leg margin over the last seconds (the guard's trend term), and the
        # reason the guard stopped the arm move in flight (None while it has not)
        self._lean_trend = LeanTrend()
        self._balance_trip = None
        self._stance_halt = None
        self.safety_heartbeat_sub = self.create_subscription(
            Bool, '/safety/heartbeat', self._on_safety_heartbeat, 10,
            callback_group=self._cb_group)

        # pick_place runs the grasp through this node's own /skill/grasp server
        # (safe under the reentrant group and multithreaded executor). The
        # server comes up with this node, so there is no wait_for_server. The
        # SkillGrasp result carries only success and message, so the grasp
        # hands its GraspOutcome to the caller on the instance (skills/grasp.py).
        self.grasp_skill_cli = ActionClient(
            self, SkillGrasp, SKILL_ACTIONS['grasp'][1],
            callback_group=self._cb_group)
        # GraspOutcome of the last successful grasp, or None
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

        # color CompressedImage, the gemini/sam input
        self._latest_image = None
        # aligned depth CompressedImage [mm]
        self._latest_depth = None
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
            for typ, stream, cb in ((CompressedImage, COLOR_STREAM, cam.add_color),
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
                f'servo_detection_topic_{arm}', f'{ns}/{COLOR_STREAM}/{DETECTIONS_SUFFIX}',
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
        self.reach_margin_from_clip = bool(self.declare_parameter(
            'reach_margin_from_clip', False, ParameterDescriptor(
                description=('true: the reach model measures each candidate\'s joint margin '
                             "from lmg_deploy's installed target clip (its export's "
                             'target_limits) where that is nearer than the joint limit, so '
                             'grasp and place rank candidates by how far they stay from where '
                             'the arm policy stops commanding; read at start'))).value)
        self.declare_parameter('place_reoriented_releases', False, ParameterDescriptor(
            description=('true: place also tries set-down poses with the held cube turned '
                         'onto another face (90 and 180 deg about its horizontal axes), and '
                         'ranks every reachable pose by joint margin then by distance from '
                         "lmg_deploy's arm goal pool (when installed); read per place")))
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
        # (_active_run), so pick_place's inner grasp shares the outer one.
        self._record_runs = bool(
            self.declare_parameter('record_runs', True).value)
        self._run_log_root = _log_root('golem_skills', __file__)
        self._run_lock = threading.Lock()
        self._active_run = None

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

    def _on_color_image(self, msg: CompressedImage):
        """Cache the latest head-camera color frame."""
        self._latest_image = msg

    def _on_depth_image(self, msg: CompressedImage):
        """Cache the latest head-camera aligned-depth frame."""
        self._latest_depth = msg

    def _on_caminfo(self, msg: CameraInfo):
        """Cache the latest head-camera color CameraInfo."""
        self._latest_caminfo = msg

    def latest_image(self):
        """Return the latest head-camera color frame (CompressedImage), or None."""
        return self._latest_image

    def latest_caminfo(self):
        """Return the latest head-camera color CameraInfo, or None."""
        return self._latest_caminfo

    def hand_frame(self, arm, after=None, stamp=None):
        """
        Return `arm`'s hand-camera HandFrame (color, aligned depth, intrinsics), or None.

        With `stamp` ((sec, nanosec)), the frame captured then; otherwise the
        newest one stamped strictly after `after`. Its depth is the one stamped
        nearest the color frame, within hand_camera.HAND_PAIR_MAX_SKEW_SEC; a
        frame without one is not returned (warned, throttled).
        """
        cam = self._hand_cams.get(arm)
        if cam is None:
            return None
        frame, why = cam.frame(after=after, stamp=stamp)
        if why is not None:
            self.get_logger().warn(f'{arm} hand camera: {why}',
                                   throttle_duration_sec=2.0)
        return frame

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
        # imported here: it reads golem_upper_ik's and golem_safety's installed
        # data, for the one robot this node drives
        from golem_upper_ik.profile import load_profile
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

    def _on_skill_cancel(self, _cancel_request):
        """Accept every cancel request of a skill goal."""
        return CancelResponse.ACCEPT

    def robot_now(self):
        """Return robot time, s: the node's clock under use_sim_time, else the steady clock."""
        if self._sim_time:
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _sleep_robot(self, seconds, stop):
        """
        Wait `seconds` of robot time, or less once `stop` (a threading.Event) is set.

        Return whether `stop` is set. Without use_sim_time it is stop.wait(seconds); under
        it the wait ends with the deadline of sim time, so it lasts while /clock stands
        still, and checks `stop` every ROBOT_WAIT_POLL_SEC of steady time.
        """
        if not self._sim_time:
            return stop.wait(seconds)
        end = self.robot_now() + seconds
        while self.robot_now() < end:
            if stop.wait(ROBOT_WAIT_POLL_SEC):
                return True
        return stop.is_set()

    def _timeout_sec(self, goal, default=DEFAULT_SKILL_TIMEOUT):
        """Return goal.timeout in seconds, or `default` when it is zero."""
        t = float(goal.timeout.sec) + float(goal.timeout.nanosec) * 1e-9
        return t if t > 0.0 else default

    def _wait_future(self, future, timeout_sec, outer_gh=None, stop_event=None,
                     halt_check=None, robot_time=False):
        """
        Block this executor worker thread until `future` resolves; return its result or None.

        Safe under the MultiThreadedExecutor: the other threads keep spinning.
        Polls every 0.1 s of steady time and returns None on timeout, when the
        outer skill goal `outer_gh` is asked to cancel, when `stop_event` (a
        threading.Event) is set, or when `halt_check` (a callable) returns a
        reason. `timeout_sec` is s of steady time (a service's or a link's
        latency), or of robot time with `robot_time` (a robot's motion). A
        wait on sim time also returns None once the node's context has shut
        down, so a stopped /clock cannot hold it at exit.
        """
        now = self.robot_now if robot_time else time.monotonic
        on_sim_time = robot_time and self._sim_time
        event = threading.Event()
        future.add_done_callback(lambda _f: event.set())
        deadline = now() + max(0.0, timeout_sec)
        while not event.is_set():
            if outer_gh is not None and outer_gh.is_cancel_requested:
                return None
            if stop_event is not None and stop_event.is_set():
                return None
            if halt_check is not None and halt_check() is not None:
                return None
            if on_sim_time and not self.context.ok():
                return None
            remaining = deadline - now()
            if remaining <= 0.0:
                return None
            event.wait(timeout=min(0.1, remaining))
        return future.result()

    def _call_service(self, client, request, name, timeout_sec=30.0, outer_gh=None):
        """
        Call `client` and block (executor-safe) for the response; return it or None.

        Returns None at once when the service is not ready. Pass the skill's
        goal handle as `outer_gh` so a cancel of that goal ends the wait.
        """
        if not client.service_is_ready():
            self.get_logger().error(f'{name} service not available')
            return None
        result = self._wait_future(
            client.call_async(request), timeout_sec, outer_gh)
        if result is None:
            self.get_logger().error(f'{name} call failed or timed out')
        return result

    def _send_action(self, client, goal, feedback_cb=None,
                     accept_timeout=10.0, result_timeout=120.0, outer_gh=None,
                     stop_event=None, halt_check=None):
        """
        Send an action goal, wait for acceptance, then for the result; return it or None.

        The result response has .status and .result. `accept_timeout` is s of
        steady time, `result_timeout` s of robot time. When the result wait
        ends early (timeout, outer-skill cancel, `stop_event` set or
        `halt_check` returning a reason), the goal is canceled ON THE SERVER.
        Arm goals pass `halt_check=self.arm_halt_reason`.
        """
        if result_timeout <= 0.05:
            self.get_logger().error('no time left to send action goal')
            return None
        handle = await_acceptance(
            client.send_goal_async(goal, feedback_callback=feedback_cb),
            lambda pending: self._wait_future(
                pending, accept_timeout, outer_gh, stop_event=stop_event, halt_check=halt_check),
            self.get_logger())
        if handle is None or not handle.accepted:
            self.get_logger().error('action goal rejected or send timed out')
            return None
        # the result comes when the robot has moved: robot time
        response = self._wait_future(handle.get_result_async(), result_timeout,
                                     outer_gh, stop_event=stop_event,
                                     halt_check=halt_check, robot_time=True)
        if response is None:
            # SAFETY: cancel on the server; dropping the local future would
            # leave the robot executing an orphaned goal
            self.get_logger().warn('canceling in-flight inner action goal')
            self._wait_future(handle.cancel_goal_async(), 2.0)
        return response

    def query_gemini(self, prompt, image=None, timeout_sec=GEMINI_TIMEOUT_SEC,
                     outer_gh=None):
        """
        Ask the gemini_query service `prompt` about `image`; return Gemini's text or None.

        `image` defaults to the latest head-camera frame. Latency-sensitive
        callers pass a smaller `timeout_sec` (e.g. the skill's remaining
        budget); pass the skill goal handle as `outer_gh` so a cancel ends the
        possibly minutes-long call.
        """
        img = image if image is not None else self.latest_image()
        if img is None:
            self.get_logger().error('query_gemini: no head-camera image yet')
            return None
        req = GeminiQuery.Request()
        req.image = img
        req.prompt = prompt
        resp = self._call_service(self.gemini_cli, req, 'GeminiQuery',
                                  timeout_sec=timeout_sec, outer_gh=outer_gh)
        if resp is None or not resp.success:
            return None
        return resp.response

    def point_gemini(self, prompt, image=None, timeout_sec=GEMINI_TIMEOUT_SEC,
                     outer_gh=None):
        """
        Ask the gemini_point service for pixel locations matching `prompt`.

        `image` defaults to the latest head-camera frame. Returns
        `(points_xy, labels)` where `points_xy` is a list of `(x_px, y_px)`
        tuples and `labels` is a matching list of strings, or `(None, None)`
        when the call fails.
        """
        img = image if image is not None else self.latest_image()
        if img is None:
            self.get_logger().error('point_gemini: no head-camera image yet')
            return None, None
        req = GeminiPoint.Request()
        req.image = img
        req.prompt = prompt
        resp = self._call_service(self.gemini_point_cli, req, 'GeminiPoint',
                                  timeout_sec=timeout_sec, outer_gh=outer_gh)
        if resp is None or not resp.success:
            if resp is not None and resp.message:
                self.get_logger().error(f'point_gemini: {resp.message}')
            return None, None
        points_xy = [(float(p.x), float(p.y)) for p in resp.points]
        labels = list(resp.labels)
        if len(labels) < len(points_xy):
            labels.extend([''] * (len(points_xy) - len(labels)))
        return points_xy, labels[:len(points_xy)]

    def segment(self, text='', positive_boxes=None, negative_boxes=None,
                image=None, outer_gh=None):
        """
        Run the sam_segment service on `image`; return the mono8 mask (Image) or None.

        `image` defaults to the latest head-camera frame. Prompts are a text
        and/or pixel-xyxy box exemplars. Pass the skill goal handle as
        `outer_gh` so a cancel ends the wait.
        """
        img = image if image is not None else self.latest_image()
        if img is None:
            self.get_logger().error('segment: no head-camera image yet')
            return None
        req = SamSegment.Request()
        req.image = img
        req.text = text or ''
        req.positive_boxes = [float(v) for v in (positive_boxes or [])]
        req.negative_boxes = [float(v) for v in (negative_boxes or [])]
        resp = self._call_service(self.sam_cli, req, 'SamSegment',
                                  outer_gh=outer_gh)
        if resp is None or not resp.success:
            return None
        return resp.mask

    def _gemini_box(self, obj, run, gh):
        """
        Ask Gemini for one box around `obj` in the head camera; return pixel [x1, y1, x2, y2].

        Returns None when Gemini gives no usable box (SAM then uses the text
        prompt alone). The call is capped at the skill's remaining budget and
        GEMINI_TIMEOUT_SEC, and a cancel of `gh` ends it.
        """
        timeout = min(GEMINI_TIMEOUT_SEC, run.remaining())
        txt = self.query_gemini(GEMINI_GRASP_PROMPT.format(obj=obj),
                                timeout_sec=timeout, outer_gh=gh)
        info = self.latest_caminfo()
        if info is None or not info.width or not info.height:
            return None
        boxes = gemini_boxes(txt, info.width, info.height)
        return boxes[0] if boxes else None

    def detect_object_cloud(self, obj, run, gh):
        """
        Locate `obj` in the head camera and return (obj_cloud, scene_cloud, None).

        Gemini box -> SAM mask -> pelvis-frame object cloud, plus the
        whole-frame scene cloud as obstacle context; (None, None, reason) on
        failure. pick_place uses it for the place target (the grasp skill has
        its own detect_object / segment_object). SAM always gets the object
        name, and Gemini's box too when there is one, so text and box together
        pick the right instance.
        """
        box = self._gemini_box(obj, run, gh)
        # None from Gemini is also a legitimate "no box", so tell a cancel or
        # timeout apart here before spending the SAM call
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, None, 'detection canceled or timed out'
        mask = self.segment(text=obj, positive_boxes=box, outer_gh=gh)
        if mask is None:
            return None, None, f'no mask for {obj!r}'
        obj_cloud = self.mask_to_cloud(mask, target_frame='pelvis')
        if obj_cloud is None:
            return None, None, f'{obj!r} mask produced no usable cloud'
        scene = self.scene_to_cloud(target_frame='pelvis')
        return obj_cloud, scene, None

    def head_frame(self):
        """Return the latest head-camera HandFrame (color, aligned depth, intrinsics), or None."""
        color, depth_msg, info = self._latest_image, self._latest_depth, self._latest_caminfo
        if color is None or depth_msg is None or info is None:
            self.get_logger().error('head_frame: missing color, depth or caminfo')
            return None
        frame, why = make_hand_frame(color, depth_msg, info)
        if frame is None:
            self.get_logger().error(f'head_frame: {why}')
            return None
        # the depth's header names the optical frame the aligned depth is in
        return HandFrame(color, frame.depth, info, depth_msg.header.frame_id or None)

    def frame_to_cloud(self, frame, mask, target_frame, min_depth=DEPTH_MIN_M, latest_ok=True):
        """
        Back-project `mask` of a HandFrame into (N, 3) points in `target_frame`, or None.

        `mask` is bool HxW on the color grid, or None for every pixel with
        depth in (`min_depth`, DEPTH_MAX_M) [m]. The camera's pose is TF's at
        the frame's color stamp, so a camera that moved since is placed where
        it took the frame; with `latest_ok`, TF's latest when the stamp is not
        (yet) in the buffer. None when TF has neither or the mask is off the
        depth grid.
        """
        cam_frame = frame.frame_id
        tf = None
        stamps = (Time.from_msg(frame.color.header.stamp),) + ((Time(),) if latest_ok else ())
        for when in stamps:
            try:
                tf = self.tf_buffer.lookup_transform(
                    target_frame, cam_frame, when, timeout=RclpyDuration(seconds=0.5))
                break
            except TransformException as e:
                self.get_logger().warn(
                    f'frame_to_cloud: TF {cam_frame!r} -> {target_frame!r} at '
                    f'{"the frame stamp" if when.nanoseconds else "latest"} failed: {e}')
        if tf is None:
            return None
        pts = lift(frame, mask, transform_to_matrix(tf.transform), min_depth, DEPTH_MAX_M)
        if pts is None:
            self.get_logger().error(
                f'frame_to_cloud: mask {mask.shape} != depth {frame.depth.shape}')
        return pts

    def _depth_to_cloud(self, mask, target_frame):
        """
        Back-project `mask` with the latest head depth into (N, 3) points in `target_frame`.

        `mask` is bool HxW on the color grid, or None for every valid pixel.
        Returns None when depth, intrinsics or TF are unavailable.
        """
        frame = self.head_frame()
        return None if frame is None else self.frame_to_cloud(frame, mask, target_frame)

    def mask_to_cloud(self, mask_msg, target_frame='pelvis'):
        """
        Back-project a mono8 mask with the latest head depth into an (N, 3) object cloud.

        The cloud is in `target_frame`; None when fewer than MIN_GRASP_POINTS
        are valid. The mask must be on the color grid, which the aligned depth
        shares.
        """
        if mask_msg is None:
            self.get_logger().error('mask_to_cloud: missing mask')
            return None
        mask = (np.frombuffer(bytes(mask_msg.data), dtype=np.uint8)
                .reshape(mask_msg.height, mask_msg.width) > 127)
        pts = self._depth_to_cloud(mask, target_frame)
        if pts is None:
            return None
        if len(pts) < MIN_GRASP_POINTS:
            self.get_logger().warn(f'mask_to_cloud: only {len(pts)} valid points')
            return None
        return pts

    def box_to_cloud(self, box, target_frame='pelvis'):
        """
        Back-project every valid pixel inside the pixel-xyxy `box` into an (N, 3) cloud.

        For small parts (screws, nuts, bolts) where SAM is unreliable, the
        detector box and depth are the object cloud. The box is clamped to the
        image and also picks up any surface showing around the part. Returns
        None when fewer than MIN_GRASP_POINTS are valid.
        """
        info = self.latest_caminfo()
        if box is None or info is None or not info.width or not info.height:
            self.get_logger().error('box_to_cloud: missing box or caminfo')
            return None
        w, h = int(info.width), int(info.height)
        x1, y1, x2, y2 = box
        u0, u1 = max(0, int(round(min(x1, x2)))), min(w, int(round(max(x1, x2))))
        v0, v1 = max(0, int(round(min(y1, y2)))), min(h, int(round(max(y1, y2))))
        if u1 <= u0 or v1 <= v0:
            self.get_logger().warn(f'box_to_cloud: degenerate box {box}')
            return None
        mask = np.zeros((h, w), dtype=bool)
        mask[v0:v1, u0:u1] = True
        pts = self._depth_to_cloud(mask, target_frame)
        if pts is None:
            return None
        if len(pts) < MIN_GRASP_POINTS:
            self.get_logger().warn(f'box_to_cloud: only {len(pts)} valid points')
            return None
        return pts

    def scene_to_cloud(self, target_frame='pelvis'):
        """Back-project the whole latest head depth frame into an (N, 3) scene cloud, or None."""
        return self._depth_to_cloud(None, target_frame)

    def pixel_to_point(self, x_px, y_px, target_frame='pelvis',
                       radius_px=POINT_PATCH_RADIUS_PX):
        """
        Back-project a small depth patch around `(x_px, y_px)` into one 3-D point, or None.

        Samples a `(2 * radius_px + 1)` square around `(x_px, y_px)` in the
        latest head depth image, transforms valid points into `target_frame`,
        and returns their component-wise median `(x, y, z)` when at least
        MIN_POINT_PATCH_SAMPLES are valid.
        """
        info = self.latest_caminfo()
        if info is None or not info.width or not info.height:
            self.get_logger().error('pixel_to_point: missing caminfo')
            return None
        w, h = int(info.width), int(info.height)
        u = int(round(float(x_px)))
        v = int(round(float(y_px)))
        if not (0 <= u < w and 0 <= v < h):
            self.get_logger().warn(
                f'pixel_to_point: ({x_px:.1f}, {y_px:.1f}) outside {w}x{h}')
            return None
        r = max(0, int(radius_px))
        u0, u1 = max(0, u - r), min(w, u + r + 1)
        v0, v1 = max(0, v - r), min(h, v + r + 1)
        mask = np.zeros((h, w), dtype=bool)
        mask[v0:v1, u0:u1] = True
        pts = self._depth_to_cloud(mask, target_frame)
        if pts is None or len(pts) < MIN_POINT_PATCH_SAMPLES:
            n = 0 if pts is None else len(pts)
            self.get_logger().warn(
                f'pixel_to_point: only {n} valid depth point(s) near ({u}, {v})')
            return None
        return np.median(pts, axis=0)

    def detect_place_points(self, prompt, run, gh, target_frame='pelvis'):
        """
        Point to place locations for `prompt` via /gemini_point and back-project them to 3-D.

        Returns `(points_3d, labels, None)` where each point is a `(3,)` array
        in `target_frame` (in Gemini's order, dropping pixels with invalid
        depth), or `(None, None, reason)` on failure.
        """
        timeout = min(GEMINI_TIMEOUT_SEC, run.remaining())
        points_xy, labels = self.point_gemini(
            prompt, timeout_sec=timeout, outer_gh=gh)
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, None, 'pointing canceled or timed out'
        if points_xy is None:
            return None, None, f'gemini_point failed for {prompt!r}'
        if not points_xy:
            return None, None, f'no point found for {prompt!r}'
        points_3d, kept_labels = [], []
        for (x_px, y_px), label in zip(points_xy, labels):
            pt = self.pixel_to_point(x_px, y_px, target_frame=target_frame)
            if pt is not None:
                points_3d.append(pt)
                kept_labels.append(label)
        if not points_3d:
            return None, None, f'{prompt!r} pointed pixels produced no usable depth'
        return points_3d, kept_labels, None

    def plan_grasp(self, cloud, frame, gripper_name, scene_cloud=None, arm=''):
        """
        Send an (N, 3) object cloud to the graspgen service; return its response or None.

        The response holds ranked `grasps` (PoseStamped[] in `frame`),
        `scores` and `gripper_width`. An optional (M, 3) `scene_cloud` in the
        same frame lets the server collision-filter the grasps; `arm` is
        recorded in the server's call log.
        """
        if cloud is None or len(cloud) < MIN_GRASP_POINTS:
            self.get_logger().error('plan_grasp: empty/too-small cloud')
            return None
        header = Header()
        header.frame_id = frame
        header.stamp = self.get_clock().now().to_msg()
        cloud_msg = point_cloud2.create_cloud_xyz32(
            header, np.asarray(cloud, dtype=np.float32))
        req = GraspGen.Request()
        req.object_cloud = cloud_msg
        if scene_cloud is not None and len(scene_cloud):
            req.scene_cloud = point_cloud2.create_cloud_xyz32(
                header, np.asarray(scene_cloud, dtype=np.float32))
        req.gripper_name = gripper_name
        req.arm = arm
        resp = self._call_service(self.graspgen_cli, req, 'GraspGen', timeout_sec=60.0)
        if resp is None or not resp.success or not resp.grasps:
            if resp is not None and resp.message:
                self.get_logger().error(f'plan_grasp: {resp.message}')
            return None
        return resp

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
        first beat, while the last beat is older than `heartbeat_timeout`, and
        for the rest of the goal after a move the controller aborted for a
        fault (_note_arm_move_status) or a halt that canceled a move in flight.
        """
        if self._safety_latched:
            return 'golem_safety estop latched'
        if self._last_beat is None:
            return 'safety heartbeat not received yet'
        silent = self._monotonic() - self._last_beat
        if silent > self.get_parameter('heartbeat_timeout').value:
            return f'safety heartbeat silent for {silent:.1f} s'
        return self._arm_halt_reason

    def _worst_leg_margin(self):
        """Return balance_guard.worst_margin of the fresh leg readings, or None without any."""
        if not self._leg_limits:
            return None
        now = self.robot_now()
        with self._joints_lock:
            positions = {name: v[0] for name, v in self._joints.items()
                         if name in self._leg_limits
                         and now - v[1] <= LEG_STATE_MAX_AGE_SEC}
        return worst_margin(positions, self._leg_limits)

    def leg_balance(self):
        """
        Return (least leg margin [rad] or None, joint name or None, marginal) now.

        For a skill deciding whether to make a move that may lean the robot (e.g.
        place's verification look): `marginal` is True when the least margin is inside
        LEG_TREND_MARGIN_RAD, where the guard watches the trend and a far reach may
        trip it, or when no fresh leg reading is there to judge (None margin).
        Cheap: reads the latest /joint_states, sends nothing.
        """
        worst = self._worst_leg_margin()
        if worst is None:
            return None, None, True
        return worst[1], worst[0], worst[1] < LEG_TREND_MARGIN_RAD

    def balance_halt_reason(self):
        """
        Return why the legs are too close to a limit for the arms to keep moving, or None.

        SAFETY: a move in flight is stopped while this returns a reason
        (_arm_move_halt_reason) and its arms then retract (_retract_after_trip), so a
        reach that leans the robot toward a leg joint's estop limit is undone before
        golem_safety latches. It stops inside LEG_WARN_MARGIN_RAD, or inside
        LEG_TREND_MARGIN_RAD while the margin shrinks fast (balance_guard.lean_warning).
        It does not latch. Only leg readings newer than LEG_STATE_MAX_AGE_SEC are judged.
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
        reaching its target (outcome NOT_REACHED) or a planning failure, or when
        the move has no result because a halt canceled it.

        SAFETY: a planning failure (is_planning_failure) does not latch: the
        controller plans before it moves and reports a stale state apart, so the
        arms are where the move found them and the next move may still run. Every
        other FAILED abort (a stale state, an execution failure, a fault) latches.
        """
        if (response is not None and response.status == GoalStatus.STATUS_ABORTED
                and is_planning_failure(response.result.outcome, response.result.message)):
            self.get_logger().warn(f'{what}: {response.result.message}; the arms did not move')
        elif (response is not None and response.status == GoalStatus.STATUS_ABORTED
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
                         stable_stop_msgs=None, lin_tol=0.01, ang_tol=0.05):
        """
        Move the pinch frames to `targets` (pelvis frame); return reached.

        SAFETY: every arm goal of the skills passes here, and an unplanned one
        that asks a pinch frame for more than DIRECT_GOAL_MAX_M or
        DIRECT_GOAL_MAX_RAD from its measured pose is sent as a straight line of
        goals that size (split_direct_goal), each reached before the next, so
        the arm controller never runs a long direct move at full speed. The
        intermediate goals count as reached within SPLIT_LIN_TOL / SPLIT_ANG_TOL;
        the last is `_send_one_grasp_goal` with the caller's arguments, sharing
        the `duration_sec` budget. A planned goal goes as one. An arm whose
        pose is not measured within GRASP_POSE_WAIT_SEC is not split.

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
                                         stable_stop_msgs, lin_tol, ang_tol)
        if self._balance_trip is not None:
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
                               stable_stop_msgs, lin_tol, ang_tol):
        """Send a planned move as one goal, an unplanned one split from `starts`; return ok."""
        if do_plan:
            return self._send_one_grasp_goal(targets, duration_sec, outer_gh, True, tag,
                                             stable_stop_msgs, lin_tol, ang_tol)
        goals = split_direct_goal(starts, targets)
        if len(goals) > 1:
            self.get_logger().info(
                f'arm move [{tag}]: unplanned, sent as {len(goals)} goals of at most '
                f'{DIRECT_GOAL_MAX_M * 100:.0f}cm / {DIRECT_GOAL_MAX_RAD:.2f}rad')
        deadline = self.robot_now() + float(duration_sec)
        for k, goal in enumerate(goals[:-1], 1):
            left = deadline - self.robot_now()
            if left <= 0.0 or not self._send_one_grasp_goal(
                    goal, left, outer_gh, False, f'{tag} {k}/{len(goals)}',
                    ARM_MOVE_STABLE_STOP_MSGS, max(lin_tol, SPLIT_LIN_TOL),
                    max(ang_tol, SPLIT_ANG_TOL)):
                return False
        left = deadline - self.robot_now()
        if left <= 0.0:
            return False
        return self._send_one_grasp_goal(goals[-1], left, outer_gh, False, tag,
                                         stable_stop_msgs, lin_tol, ang_tol)

    def _send_one_grasp_goal(self, targets, duration_sec, outer_gh, do_plan, tag,
                             stable_stop_msgs=None, lin_tol=0.01, ang_tol=0.05):
        """
        Send ONE /grasp_frame_target goal moving the pinch frames to `targets`; return reached.

        `targets`: arm -> Pose of its pinch frame in the pelvis frame; an arm
        without one stays where it is. `duration_sec` is the goal's timeout
        (s of robot time), at least the arm_goal_min_timeout parameter.
        Reached means the controller reported the goal
        reached, or the move ended without reaching it (an early stop, its
        timeout, a hold pinned at a joint limit) with the last streamed errors
        (the largest over the targeted arms) within (`lin_tol`, `ang_tol`).

        `stable_stop_msgs`: if set, cancel the goal and return once the
        streamed (lin, ang) feedback stays within ARM_MOVE_STABLE_EPS_* of
        its running reference for that many messages: the arm has settled
        short of the controller's tolerance. A planned move stops so only
        within (`lin_tol`, `ang_tol`): its feedback holds still between the
        waypoints of a slow stretch of its path.
        """
        halt = self.arm_halt_reason()
        if halt is not None:
            self.get_logger().error(f'arm move [{tag}] not sent: {halt}')
            return False
        goal = GraspFrameTarget.Goal()
        for arm, pose in targets.items():
            target = PoseStamped()
            target.header.frame_id = 'pelvis'
            target.pose = pose
            setattr(goal, arm, target)
        goal.plan = bool(do_plan)
        # where the hands are as the goal goes out: the balance guard's relieving test
        goal_starts = {arm: self._latest_pinch_pose(arm) for arm in targets}
        duration_sec = max(float(duration_sec), getattr(self, 'arm_goal_min_timeout', 0.0))
        # keeps the fractional seconds of the budget
        whole = int(duration_sec)
        goal.timeout = Duration(
            sec=whole, nanosec=int(round((float(duration_sec) - whole) * 1e9)))

        where = ', '.join(
            f'{arm} ({p.position.x:.3f}, {p.position.y:.3f}, {p.position.z:.3f})'
            for arm, p in targets.items())
        self.get_logger().info(
            f'arm move [{tag}]: {where} in {duration_sec}s'
            + (' [planned]' if do_plan else ''))

        # the latest streamed errors (max over the targeted arms), for the
        # throttled convergence log and the final reached test
        last = {}
        stable_event = threading.Event() if stable_stop_msgs else None
        stable = {'ref': None, 'n': 0}

        def _log_feedback(feedback_msg):
            """Log the streamed convergence and count unchanged feedbacks for the early stop."""
            fb = feedback_msg.feedback
            errors = {'left': (fb.left_error_m, fb.left_error_rad),
                      'right': (fb.right_error_m, fb.right_error_rad)}
            last['lin'] = max(float(errors[arm][0]) for arm in targets)
            last['ang'] = max(float(errors[arm][1]) for arm in targets)
            self.get_logger().info(
                f'arm move [{tag}] converging: '
                f'lin={last["lin"] * 1000:.1f}mm ang={last["ang"]:.3f}rad',
                throttle_duration_sec=0.5)
            if stable_event is not None and not stable_event.is_set():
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
                within = last['lin'] < lin_tol and last['ang'] < ang_tol
                if stable['n'] >= stable_stop_msgs and (within or not do_plan):
                    self.get_logger().info(
                        f'arm move [{tag}] feedback stable (within '
                        f'{ARM_MOVE_STABLE_EPS_LIN * 1000:.1f}mm/'
                        f'{ARM_MOVE_STABLE_EPS_ANG:.3f}rad) for {stable_stop_msgs} '
                        f'msgs (lin={last["lin"] * 1000:.1f}mm '
                        f'ang={last["ang"]:.3f}rad) — stopping early')
                    stable_event.set()

        response = self._send_action(
            self.grasp_target_cli, goal, feedback_cb=_log_feedback,
            result_timeout=float(duration_sec) + 10.0, outer_gh=outer_gh,
            stop_event=stable_event,
            halt_check=self._move_halt_check(targets, do_plan, goal_starts, tag))
        self._note_arm_move_status(response, f'arm move {tag!r}')
        self._last_planning_failed = (
            response is not None and response.status == GoalStatus.STATUS_ABORTED
            and is_planning_failure(response.result.outcome, response.result.message))
        self._last_goal_blocked = (self._last_planning_failed
                                   and goal_blocked(response.result.message))
        stable_stopped = stable_event is not None and stable_event.is_set()
        succeeded = (response is not None
                     and response.status == GoalStatus.STATUS_SUCCEEDED
                     and response.result.success)
        not_reached = (response is not None
                       and response.status == GoalStatus.STATUS_ABORTED
                       and response.result.outcome == NOT_REACHED)
        ok = succeeded or (
            (stable_stopped or not_reached) and bool(last)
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

    def goto_posture(self, name, posture, outer_gh=None, plan=True,
                     timeout_sec=POSTURE_TIMEOUT_SEC):
        """
        Move both pinch frames to `posture`; return reached.

        `posture`: arm -> pinch-frame pose (x, y, z, qx, qy, qz, qw) in the
        pelvis frame (the profile's prep_posture or staging_postures); `name`
        names it in the log. Planned by default, since the arms start wherever
        the last move left them. Reached within POSTURE_LIN_TOL /
        POSTURE_ANG_TOL. Pass the skill goal handle as
        `outer_gh` so a skill cancel cancels the arm move.

        When the planned move ends in a planning failure (the arms have not
        moved), each hand climbs POSTURE_RETRY_CLIMB_M straight up and the plan
        is tried once more; when that fails too, the hands take raised_route,
        unplanned (so in short goals, _send_grasp_move). All within `timeout_sec`.
        """
        targets = {}
        for arm, (x, y, z, qx, qy, qz, qw) in posture.items():
            targets[arm] = Pose(
                position=Point(x=float(x), y=float(y), z=float(z)),
                orientation=Quaternion(x=float(qx), y=float(qy), z=float(qz), w=float(qw)))
        if self.balance_halt_reason() is not None:
            return self._posture_under_warning(name, targets, timeout_sec, outer_gh)
        deadline = self.robot_now() + float(timeout_sec)
        blocked_set = getattr(self, 'blocked_postures', set())
        if plan and name in blocked_set:
            self.get_logger().info(
                f'posture {name!r}: blocked at the goal earlier in this goal; the raised '
                'straight route at once')
            ok = self._posture_fallback(name, targets, deadline, outer_gh, replan=False)
        else:
            ok = self._posture_move(targets, timeout_sec, outer_gh, plan, f'posture {name!r}')
            if not ok and plan and self._last_planning_failed:
                blocked = getattr(self, '_last_goal_blocked', False)
                if blocked:
                    self.blocked_postures = blocked_set | {name}
                ok = self._posture_fallback(name, targets, deadline, outer_gh,
                                            replan=not blocked)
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

    def _posture_move(self, targets, timeout_sec, outer_gh, plan, tag):
        """Send one posture move (planned or not) at the posture tolerances; return reached."""
        return self._send_grasp_move(targets, timeout_sec, outer_gh, plan, tag=tag,
                                     stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                                     lin_tol=POSTURE_LIN_TOL, ang_tol=POSTURE_ANG_TOL)

    def _posture_fallback(self, name, targets, deadline, outer_gh, replan=True):
        """
        Reach `targets` after a planning failure: climb, re-plan once, then a raised route.

        Without `replan` (the plan was refused for an obstacle at the posture itself,
        which a climb does not change: Blocks sim, a tower under the staging posture,
        about 12 s a refused plan) the raised route is taken at once.

        Only the hands not yet within POSTURE_LIN_TOL / POSTURE_ANG_TOL of their
        posture climb and take the route; the others hold their posture. A route
        waypoint the hand stops short of (outside reach, not halted) is passed
        over: only the last leg decides. Returns reached; stops at a halt or the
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
        if not replan:
            return self._raised_route(name, targets, away, deadline, outer_gh)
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
        if self._posture_move(targets, left, outer_gh, True, f'posture {name!r} re-plan'):
            return True
        if not self._last_planning_failed:
            return False
        self.get_logger().warn(
            f'posture {name!r}: still no plan; taking the raised straight route')
        return self._raised_route(name, targets, away, deadline, outer_gh)

    def _raised_route(self, name, targets, away, deadline, outer_gh):
        """
        Take the hands in `away` to `targets` by raised_route, unplanned; return reached.

        A route waypoint the hand stops short of (outside reach, not halted) is passed
        over: only the last leg decides. Stops at a halt, a cancel or the deadline.
        """
        starts = {arm: self.measured_frame_pose(self.robot.pinch_frames[arm]) for arm in away}
        if any(p is None for p in starts.values()):
            return False
        routes = {arm: raised_route(starts[arm], targets[arm]) for arm in away}
        for k in range(3):
            left = deadline - self.robot_now()
            if left <= 0.0:
                return False
            leg = {arm: routes[arm][k] for arm in away}
            last = k == 2
            ok = self._send_grasp_move(
                leg, left, outer_gh, False, tag=f'posture {name!r} route {k + 1}/3',
                stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                lin_tol=POSTURE_LIN_TOL if last else SPLIT_LIN_TOL,
                ang_tol=POSTURE_ANG_TOL if last else SPLIT_ANG_TOL)
            if last or (not ok and (self.arm_halt_reason() is not None
                                    or (outer_gh is not None
                                        and outer_gh.is_cancel_requested))):
                return ok
        return False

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
        tries again. A driver that serves no reset_overload (the sims, which
        model no overload) gets the close alone.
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
        a recorder is already active (pick_place's in-process grasp shares the
        outer one). The caller hands the return value to _finish_run_telemetry.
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
            # grasp and pick_place goals
            if hasattr(goal, 'top_down'):
                request['grasp_method'] = method_name(
                    goal.top_down, self.get_parameter('grasp_method').value)
            try:
                rec = RunRecorder(
                    self, skill, out_dir, self.world_frame, self.robot.grasp_frames,
                    arm=arm if arm in ARMS else None,
                    request=request).start()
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
