"""
Execute /skill/grasp: perception, a pluggable synthesis method, one executor.

The flow (_exec_grasp):

    prep -> detect_object (Gemini box) -> segment_object (SAM mask -> cloud)
         -> get_grasp_candidates (the selected grasp_synthesis method)
         -> for a margin-ranked method (top_down), check the candidates on the
            reach model before the arm moves, approach and lift, and keep the
            reachable ones, most joint-limit margin first (_rank_by_margin)
         -> per candidate, in the method's order: for a reach-checked method,
            skip it when the IK or the scene says the approach fails
            (grasp_reach.py); take off in Z, transit to the pre-grasp, then
            in along the grasp axis (or the visual servo); a candidate whose
            pre-grasp or contact is not reached is dropped and the next one
            tried
         -> close -> check the hand holds something
         -> lift LIFT_HEIGHT straight up -> check the hand still holds it

Perception and execution are the same for every synthesis method; only the
candidate list differs (grasp_synthesis/__init__.py has the methods and how a
goal selects one). The same path runs in the sim and on the robot, with no
switches: head-camera detection is grasp_detection.py, the visual servo
grasp_servo.py, the reach check grasp_reach.py, the RViz markers
grasp_markers.py.

SAFETY: every arm move is refused once golem_safety's heartbeat halts the arms
or the arm controller aborts a move for a fault (SkillsBase.arm_halt_reason);
the skill then aborts instead of trying more candidates or retreating.
"""

import copy
import math
import time
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from geometry_msgs.msg import Pose
from rclpy.duration import Duration as RclpyDuration
from rclpy.time import Time
from tf2_ros import TransformException

from custom_ros_messages.action import SkillGrasp

from ..actions.execution import MotionRun
from ..base import (ARM_MOVE_STABLE_STOP_MSGS, BLEND_ROW_SPEED, GRIPPER_MAX_WIDTH_MM,
                    OPEN_GRIP_MIN_MM)
from ..grasp_synthesis import METHODS, SynthesisInput, method_name
from ..grasp_synthesis.common import (above_support, EXTENT_PERCENTILE, pose_at, reordered,
                                      robust_extents)
from ..hands import (dex3_closing_joints, dex3_closure, dex3_closure_text,
                     dex3_grip_failure)
from ..perception_utils import (approach_pose, line_waypoints, matrix_to_pose,
                                pose_quat, pose_to_matrix, pose_xyz, quat_geodesic,
                                transform_to_matrix)
from ..robots import ARMS
from .grasp_detection import GraspDetection, perception_name
from .grasp_markers import TARGET_FRAME, GraspMarkers
from .grasp_reach import (MARGIN_ENOUGH_RAD, MARGIN_FLOOR_RAD, GraspReach, closest_miss,
                          pick_by_margin, scene_obstacles)
from .grasp_servo import GraspServo
from .hand_look import HandLook, look_arms


# ---- failure retreat (_retreat_after_failure) -------------------------------
# m: before reporting a failure the hand lifts straight up so it is not left
# parked in the workspace. Skipped when 'prep' fails before detection (the arm
# has not moved) and when arm motion is halted.
FAILURE_RETRACT_M = 0.15
# s of robot time, the lift's timeout
FAILURE_RETRACT_SEC = 12.0


# ---- motion and execution ---------------------------------------------------
# Fraction of the gripper's range opened before the approach (1.0 fully open).
# The final close is force-based, so there is no closed fraction.
OPEN_PERCENT = 1.0

# m from the pelvis's middle (y = 0): an object nearer to it keeps the arm whose camera
# saw it, so a reading that moves across the middle does not switch arms. In the Blocks
# sim the arm across the body reached only blocks within 0.09 m of the middle (4 of 16),
# and 3 of 4 blocks within 0.05 m were reached with the arm the grasp had; unmeasured on
# the real robots
ARM_MIDDLE_BAND_M = 0.05
# m backed off along the grasp's +Z approach axis for the pre-grasp. A visual
# servo starts from there, so this is also its starting standoff; 10 cm starts
# it close to the object.
APPROACH_DIST = 0.10
# m every grasp is shifted along its own approach axis before execution
# (positive = deeper); the pre-grasp moves with it
GRASP_OFFSET = 0.0
# s before the close: an arm move ends (reached, or stopped early as settled)
# while the arm may still settle by several mm, and closing during that drags
# the part
PRE_CLOSE_SETTLE_SEC = 1.0
# s after the close (on top of close_gripper's settle), so the grip is at full
# force before the lift
POST_CLOSE_SETTLE_SEC = 4.0
# m the contact move stops short of the grasp pose; default of the node's
# `contact_offset` parameter, which the move reads
CONTACT_OFFSET = 0.25 * APPROACH_DIST
# Fraction of the in-along-the-axis move that must be covered before the
# gripper closes where the move stopped. In the battery sweep, a move stopped
# at its first step (nothing covered) left the part outside the fingers in 16
# of 17 trials, one stopped on its last step (5-5.6 of 7.5 cm) lifted the part
# in 17 of 22: the fingers had reached it. Less is a missed candidate.
AXIS_APPROACH_MIN_FRACTION = 0.25
# m: for a margin-ranked method (top_down) an axis move that stops short closes only
# with the grasp frame within this of the planned contact along the grasp axis; farther
# short, the candidate is missed and the next tried. In the Blocks sim a far-middle grasp
# that closed 6 cm short under the fraction rule closed on the block's edge (22 mm).
AXIS_CLOSE_DEPTH_TOL_M = 0.015


# ---- post-grasp lift ---------------------------------------------------------
# m, total straight-up lift after the grasp closes and holds
LIFT_HEIGHT = 0.10
# m per lift rung. The rise is a ladder of LIFT_STEP moves rather than one
# move, so the arm clears the pick site in short, interruptible hops. The
# ladder is anchored once at the executed grasp (outcome.pose) and every rung
# is an ABSOLUTE offset from that anchor, so rung errors do not accumulate and
# each rung pulls the hand back onto the grasp's own vertical.
#
# The anchor is in self.world_frame whenever the grasp had a world TF, and each
# rung is re-servoed against the measured world pose (_servo_pose). "Up" there is
# the pelvis's +Z at the lift's start stated in the world frame (lift_up), not the
# world frame's +Z: FAST-LIO's camera_init is the H1-2 MID-360's raw frame, which
# is mounted upside down, so its +Z points at the floor. Fixing the direction
# once keeps the later rungs off the torso, which pitches and sways under the
# balancing lower body and would drag the held object sideways.
LIFT_STEP = 0.05
# s of commanded motion per rung
LIFT_STEP_DURATION_SEC = 4.0
# The lift drives the robot's PINCH-POINT frame (robots.RobotProfile.pinch_frames),
# not the GraspGenX gripper-base frame the targets are computed for. On the H1-2 the
# URDF puts the pinch point 0.147 m along the GraspGenX frame's +Z, beyond the
# 0.1146 m (GRIPPER_BASE_TO_CONTACT_M) the synthesis puts the object at, so with the
# contact move stopping CONTACT_OFFSET short the pinch point ends about 7 mm beyond
# the object's centre along the approach; on the G1 the GraspGenX frame is a tool
# frame 0.1146 m behind the pinch point (robots.CONVENTION_CONTACT_M). Nulling the
# error at the base would let a wrist orientation residual swing the fingertips
# through about that distance x ang_tol unnoticed; on a small part held in the
# fingertips that arc rolls it out of the jaws.

# ---- grip check --------------------------------------------------------------
# mm: an aperture at or below this after the close means the pads met with
# nothing between them. An empty close reads 0.0-0.1 mm in the sim; unmeasured
# on the real H1-2.
EMPTY_GRIP_MAX_MM = 2.0
# Fraction of the object's width across the jaws (closing_width) below which an
# aperture after the close is a close on air: the fingers met past where the object
# would stop them. A 5 cm cube held reads 49.7 mm in the H1-2 sim; closes on air
# read 1.3-8.4 mm there. Half the width leaves room for a cloud that overstates it
# (depth speckle, the mask's bleed) and for a part squeezed or held across a corner.
# Unmeasured on the real H1-2.
GRIP_MIN_WIDTH_FRACTION = 0.5
# s of robot time to wait for a gripper state published after the close (the
# Magpie driver and the H1-2 sims publish at 10 Hz, dex_3's driver its finger
# joints at 50 Hz)
GRIP_STATE_WAIT_SEC = 1.0


# ---- held-object geometry (held_object_bottom) -----------------------------
# What /skill/place needs to set the object down: the point on its bottom face
# under its centre. The bottom is the support the object stood on (the table,
# or the top of the block under it), measured in the scene cloud on a ring
# around the object's footprint: the head camera sees a cube's top and part of
# its front face, so the object cloud's own lowest points may stop above the
# support, while the support around the object is in view.
# m: the ring's inner and outer distance from the object cloud's footprint
# (its robust horizontal extents): outside the mask's bleed onto the support,
# inside the gap to a neighbouring block. Unmeasured in the sim.
SUPPORT_RING_IN_M = 0.01
SUPPORT_RING_OUT_M = 0.04
# m: the support may lie at most this far below the object cloud's lowest
# point: a hand camera looking down sees a 5 cm cube's top face and at most
# slivers of its sides, so the whole cube may be unseen below its top. A surface
# further down is not what the object stands on (a block on a block of its own
# footprint hides the support under it), and the bottom is then unknown. Too
# large a value takes a lower surface for the support, and place then releases
# higher: the object drops, it is not pressed. Unmeasured in the sim.
SUPPORT_MAX_UNSEEN_M = 0.06
# m above the object cloud's lowest point still counted as support: the mask's
# edge reaches a few mm into the support
SUPPORT_ABOVE_LOW_M = 0.01
# scene points the ring needs at the support's height, fewer is no support seen
SUPPORT_MIN_POINTS = 20


def held_object_bottom(obj_cloud, scene):
    """
    Return the point on the object's bottom face under its centre (x, y, z), or None.

    `obj_cloud`, `scene`: (N, 3) clouds in one z-up frame (pelvis), m. The
    centre is the midpoint of the object cloud's robust horizontal extents, taken clear
    of its support (above_support; a cube's visible top and front faces span its whole
    footprint, where their mean leans toward the camera); the bottom is the median height of the
    scene points on a ring around that footprint, within SUPPORT_MAX_UNSEEN_M
    below and SUPPORT_ABOVE_LOW_M above the object cloud's lowest point. None
    when the ring holds fewer than SUPPORT_MIN_POINTS such points.
    """
    obj = np.asarray(obj_cloud, dtype=float)
    if scene is None or len(obj) == 0 or len(scene) == 0:
        return None
    lo, hi = robust_extents(obj)
    lo[:2], hi[:2] = robust_extents(above_support(obj)[:, :2])
    s = np.asarray(scene, dtype=float)
    dx = np.maximum(np.maximum(lo[0] - s[:, 0], s[:, 0] - hi[0]), 0.0)
    dy = np.maximum(np.maximum(lo[1] - s[:, 1], s[:, 1] - hi[1]), 0.0)
    d = np.hypot(dx, dy)
    band = ((d > SUPPORT_RING_IN_M) & (d < SUPPORT_RING_OUT_M)
            & (s[:, 2] >= lo[2] - SUPPORT_MAX_UNSEEN_M)
            & (s[:, 2] <= lo[2] + SUPPORT_ABOVE_LOW_M))
    if int(band.sum()) < SUPPORT_MIN_POINTS:
        return None
    return np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]),
                     float(np.median(s[band, 2]))])


def lift_up(transform_pose, world_frame):
    """
    Return the pelvis's +Z as a unit vector in `world_frame`, or None without the TF.

    `transform_pose(pose, source, target)` is SkillsBase._transform_pose.
    """
    o = transform_pose(pose_at((0.0, 0.0, 0.0)), 'pelvis', world_frame)
    t = transform_pose(pose_at((0.0, 0.0, 1.0)), 'pelvis', world_frame)
    if o is None or t is None:
        return None
    v = np.array([t.position.x - o.position.x, t.position.y - o.position.y,
                  t.position.z - o.position.z])
    return v / np.linalg.norm(v)


def object_height(obj_cloud, bottom):
    """
    Return the object's height (m): its cloud's top above `bottom`, or None without a bottom.

    `bottom`: held_object_bottom's point, in the cloud's z-up frame, or None. The
    top is the cloud's 95th-percentile z, as place's top-face estimate takes it.
    """
    if bottom is None or len(obj_cloud) == 0:
        return None
    return float(np.percentile(np.asarray(obj_cloud, dtype=float)[:, 2], 95)) - float(bottom[2])


# points the head camera's cloud of a held object needs for held_bottom
MIN_HELD_LOOK_POINTS = 30


def held_bottom(cloud, height=None):
    """
    Return the bottom point under a held object's centre from its head-camera cloud (pelvis).

    The fingers hide parts of the object, so its centre is the midpoint of the cloud's
    robust horizontal extents, not the mean. The bottom's height is the cloud's robust
    lowest point, or its top less `height` (m, the object's height at the grasp) when
    the cloud spans less than that, the bottom face being out of the camera's view.
    """
    pts = np.asarray(cloud, dtype=float)
    lo, hi = robust_extents(pts)
    z = lo[2] if height is None or hi[2] - lo[2] >= 0.8 * height else hi[2] - height
    return np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), z])


def point_in_hand(point, hand_pose):
    """
    Return `point` in the frame of `hand_pose`, its closing-axis (X) component zeroed.

    `point` (x, y, z) and the GraspGenX-convention Pose `hand_pose` share a
    frame. The jaws centre what they close on along +X, so the held object's
    offset along it is zero whatever the estimate said.
    """
    T = pose_to_matrix(hand_pose)
    v = T[:3, :3].T @ (np.asarray(point, dtype=float) - T[:3, 3])
    v[0] = 0.0
    return v


# ---- reach budgets ----------------------------------------------------------
# servo_frame_to_world budgets, shared with place: a long first IK move and
# many world-frame refinement passes; the iteration-0 unreachable check still
# drops dead candidates quickly
SERVO_DURATION_SEC = 15   # s, first (iteration-0) contact move
# s per approach move, a timeout rather than a trajectory time: generous so a
# long transit is never cut off; a rejected plan returns in well under a second
APPROACH_DURATION_SEC = 180.0
SERVO_MAX_ITER = 12       # world-frame refinement passes per pose
# m, rad: servo_frame_to_world tolerances of the CONTACT move, shared with
# place; real-robot IK plus pelvis drift rarely settles a 6-DOF grasp pose
# tighter than this
SERVO_LIN_TOL = 0.0125
SERVO_ANG_TOL = 0.05
# m: the CONTACT move's world-frame correction (servo_frame_to_world's progress_min and
# max_shift). A drift fix must bring the hand at least CONTACT_PROGRESS_M closer than the
# best so far, or the correction ends: a hand held by what it touches does not approach, and
# each further fix pressed it harder (in the H1-2 RoboCasa sim, 11 fixes on the Battery's top
# kept it 20-26 mm off while their target walked 0.1 m into the battery). Its target stays
# within CONTACT_MAX_SHIFT_M of the first correction's, so the robot turning under that press
# cannot walk it. Above the arm's ~1 mm hold noise; unmeasured on the real robots
CONTACT_PROGRESS_M = 0.002
CONTACT_MAX_SHIFT_M = 0.01
# m, rad: looser, for the PRE-GRASP approach only. The pre-grasp is a standoff
# the visual servo refines from, and a tighter tolerance rejects reachable
# candidates as unreachable and burns the pool.
APPROACH_LIN_TOL = 0.025
APPROACH_ANG_TOL = 0.10
# Every candidate is approached in three straight-line, unplanned stages of
# short goals (_straight_line_move), so the arm controller does not stray far
# from the line between the goals. In the H1-2 sim, golem_upper_ik's IK follows
# a 3 cm step within about 7 mm of the line:
#   1. take off straight up (pelvis +Z), holding the orientation, to
#      APPROACH_CLEARANCE_M above the higher of the hand and the pre-grasp;
#   2. transit to the pre-grasp, position and orientation interpolated;
#   3. in along the grasp's own +Z axis to the contact pose
#      (_move_in_along_axis), orientation held.
# The visual servo, when requested, replaces stage 3. A failed candidate is
# followed by a planned reset to the prep posture (a staged method: its staging
# posture).
APPROACH_CLEARANCE_M = 0.05
# stage 1-2 segment limits [m, rad] per arm goal, so no single goal asks for a
# large reorientation or strays far from the line
LINEAR_APPROACH_SEG_M = 0.10
LINEAR_APPROACH_SEG_RAD = 0.35
# s of robot time per stage 1-2 segment, a timeout well beyond what
# LINEAR_APPROACH_SEG_M takes
LINEAR_APPROACH_SEG_SEC = 10.0
# stage 3 step along the grasp axis [m] and its budget [s]
AXIS_APPROACH_STEP_M = 0.025
AXIS_APPROACH_STEP_SEC = 6.0


def closing_width(obj_cloud, grasp_pose):
    """
    Return the object's width (mm) along the grasp's closing axis (+X), or None.

    `obj_cloud`: (N, 3) points and `grasp_pose` a Pose in one frame (pelvis). The
    width is between the cloud's EXTENT_PERCENTILE and 100 - EXTENT_PERCENTILE
    projections, so a few stray points do not widen it, of the cloud clear of its
    support (above_support): the table a too large mask takes in behind a 5 cm block
    makes it up to 15 cm wide, and a full grip would read as an empty one.
    """
    pts = above_support(np.asarray(obj_cloud, dtype=float))
    if len(pts) < 3:
        return None
    d = pts @ pose_to_matrix(grasp_pose)[:3, 0]
    lo, hi = np.percentile(d, (EXTENT_PERCENTILE, 100.0 - EXTENT_PERCENTILE))
    return float(hi - lo) * 1000.0


def held_reach(obj_cloud, bottom, pinch):
    """
    Return how far (m) an object reaches from the pinch point that holds it, or None.

    `obj_cloud`: (N, 3) points, `bottom`: its bottom point or None, and `pinch`: (x, y, z), all in
    one frame. Of the cloud clear of its support, without the farthest EXTENT_PERCENTILE percent.
    """
    pts = above_support(np.asarray(obj_cloud, dtype=float))
    if len(pts) < 3:
        return None
    reach = np.percentile(np.linalg.norm(pts - np.asarray(pinch, dtype=float), axis=1),
                          100.0 - EXTENT_PERCENTILE)
    return float(max(reach, 0.0 if bottom is None else math.dist(bottom, pinch)))


def within_jaws(cands, obj_cloud):
    """
    Return (`cands` without those the open jaws cannot span the object at, narrowest mm).

    For methods that close on the object's middle: a grasp on a rim spans less than the
    object. An unknown width stays in. The candidates are None when none is left.
    """
    widths = [closing_width(obj_cloud, g.pose) for g in cands.grasps]
    keep = [i for i, w in enumerate(widths) if w is None or w <= GRIPPER_MAX_WIDTH_MM]
    narrowest = min((w for w in widths if w is not None), default=None)
    return (reordered(cands, keep) if keep else None), narrowest


def axis_approach_closes(covered_m, depth_m):
    """Return whether an axis move that covered `covered_m` of its `depth_m` m may close there."""
    return depth_m <= 0.0 or covered_m >= AXIS_APPROACH_MIN_FRACTION * depth_m


def grip_failure(aperture_mm, width_mm=None):
    """
    Return why the gripper holds nothing, given its aperture after the close (mm), else None.

    `width_mm`: the object's width across the jaws (closing_width), or None when
    unknown; an aperture under GRIP_MIN_WIDTH_FRACTION of it is a close on air.
    """
    if aperture_mm is None:
        return 'no gripper state arrived after the close'
    if aperture_mm <= EMPTY_GRIP_MAX_MM:
        return f'the gripper closed on nothing ({aperture_mm:.1f} mm)'
    if width_mm is not None and aperture_mm < GRIP_MIN_WIDTH_FRACTION * width_mm:
        return (f'the gripper closed on nothing ({aperture_mm:.1f} mm, the object is '
                f'{width_mm:.0f} mm across the jaws)')
    if aperture_mm >= OPEN_GRIP_MIN_MM:
        return f'the fingers did not close ({aperture_mm:.1f} mm open)'
    return None


def passed_through(waypoints, target, last_m):
    """Return the leading `waypoints` of a line that lie `last_m` m or more before `target`."""
    return [wp for wp in waypoints
            if np.linalg.norm(pose_xyz(target) - pose_xyz(wp)) >= last_m - 1e-6]


def approach_waypoints(cur, pregrasp, contact):
    """
    Return the executor's approach from hand pose `cur` as GraspReach.reach_check waypoints.

    The take-off, the transit to `pregrasp` and the axis steps to `contact`,
    laid out as _approach_pregrasp and _move_in_along_axis lay them out (all
    Poses in the pelvis frame), each with the tolerance its move must meet:
    the take-off, every transit step and the pre-grasp the approach tolerances (a
    transit step the arm cannot follow stops the straight move there), the axis steps
    the contact tolerances until axis_approach_closes would close, and none
    after that. The pre-grasp and the axis steps are near the object, so
    they are the ones tested against the scene.
    """
    approach_tol = (APPROACH_LIN_TOL, APPROACH_ANG_TOL)
    out = []
    lift_z = max(cur.position.z, pregrasp.position.z) + APPROACH_CLEARANCE_M
    start = cur
    if lift_z - cur.position.z > 1e-3:
        start = copy.deepcopy(cur)
        start.position.z = lift_z
        up = line_waypoints(cur, start, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD)
        for k, wp in enumerate(up, 1):
            out.append((wp, 'take-off', approach_tol if k == len(up) else None, False))
    transit = line_waypoints(start, pregrasp, LINEAR_APPROACH_SEG_M,
                             LINEAR_APPROACH_SEG_RAD)
    for k, wp in enumerate(transit, 1):
        last = k == len(transit)
        out.append((wp, 'pre-grasp' if last else f'transit {k}/{len(transit)}',
                    approach_tol, last))
    depth = float(np.linalg.norm(pose_xyz(contact) - pose_xyz(pregrasp)))
    n = max(1, int(math.ceil(depth / AXIS_APPROACH_STEP_M)))
    for k in range(1, n + 1):
        must = not axis_approach_closes(depth * (k - 1) / n, depth)
        out.append((approach_pose(pregrasp, depth * k / n), f'axis step {k}/{n}',
                    (SERVO_LIN_TOL, SERVO_ANG_TOL) if must else None, True))
    return out


def lift_waypoints(contact):
    """
    Return the post-grasp lift from Pose `contact` as GraspReach.reach_check waypoints.

    LIFT_STEP rungs straight up the pelvis's +Z to LIFT_HEIGHT, orientation
    held, as _lift_grasped lays them out (pelvis frame); the top rung must be
    reached within the approach tolerances. The held object is not scene.
    """
    n = int(round(LIFT_HEIGHT / LIFT_STEP))
    out = []
    for k in range(1, n + 1):
        wp = copy.deepcopy(contact)
        wp.position.z += LIFT_STEP * k
        out.append((wp, 'lift top' if k == n else f'lift {k}/{n}',
                    (APPROACH_LIN_TOL, APPROACH_ANG_TOL) if k == n else None, False))
    return out


def ranked_approach_waypoints(cur, pregrasp, contact):
    """
    Return (waypoints, margin indices) of approach_waypoints followed by lift_waypoints.

    The margin indices are the contact (the last axis step) and the lift's top,
    the configurations the grasp holds the object in.
    """
    approach = approach_waypoints(cur, pregrasp, contact)
    lift = lift_waypoints(contact)
    return approach + lift, (len(approach) - 1, len(approach) + len(lift) - 1)


# m from the pelvis an object must at least stay ahead of it: the body and the hand need it
NEAREST_AHEAD_M = 0.3
# m: the step a no-reachable abort asks for when no shortfall was measured, and its
# least: a shorter step lands within the step skill's tolerance (4 cm) of where it was
MIN_STEP_HINT_M = 0.06
# m: a pre-grasp the arm stops within this of is short by reach (a step helps); one it
# stops farther from was not reached for its route (a joint pinned on the way), which
# no step measures (Blocks sim: stops 17-34 cm out became 19-35 cm step hints)
SHORTFALL_NEAR_M = 0.05
# m, deg: the pelvis moving this far from where the grasp saw the object voids every
# plan made since (the standing robot walked 32 cm toward the table under a reach in
# the Blocks sim); the grasp stops and the hand climbs. The turn bound is above the
# lean a reach itself causes (6-12 deg measured; RobotProfile.reach_lean).
PELVIS_WALK_MAX_M = 0.10
PELVIS_WALK_MAX_DEG = 15.0
# candidates, those that missed by the least, a no-reachable refusal re-checks at each
# displacement step_search tries (at most 8 + 4 x 6): about 0.2 s a check, so at most
# about 13 s
STEP_SEARCH_CANDIDATES = 2
# m from the Magpie's GraspGenX gripper base to its hand camera along the approach
# (grasp_servo's FINGERTIP_REACH_M are measured from the camera)
MAGPIE_CAMERA_AHEAD_M = 0.044
# m the closed pads' far edges stay above the support the object stands on
PAD_SUPPORT_CLEARANCE_M = 0.005


def support_clear_shift(grasp, bottom_z, contact_offset, width_m):
    """
    Return m to back `grasp` off along its approach so the closing pads clear the support.

    `grasp`: the GraspGenX-frame Pose of a top-down grasp (pelvis frame); the contact
    move stops `contact_offset` m short of it. Closing on a part `width_m` wide the
    Magpie's linkage swings the pads' far edges to grasp_servo.close_reach ahead of the
    hand camera, about 2 cm deeper than open; where that lies below `bottom_z` (m, pelvis
    z of the support) + PAD_SUPPORT_CLEARANCE_M the pads would press the support and push
    the hand up. 0 when they clear it.
    """
    from .grasp_servo import close_reach
    T = pose_to_matrix(grasp)
    a = T[:3, 2]
    reach = MAGPIE_CAMERA_AHEAD_M + close_reach(width_m) - contact_offset
    tip_z = T[2, 3] + reach * a[2]
    below = bottom_z + PAD_SUPPORT_CLEARANCE_M - tip_z
    return max(0.0, below / max(-a[2], 1e-6)) if a[2] < 0.0 else 0.0


def moved_points(points, D):
    """Return (N, 3) `points` transformed by the 4x4 `D` (None stays None)."""
    if points is None:
        return None
    p = np.asarray(points, dtype=float)
    return p @ D[:3, :3].T + D[:3, 3]


def step_phrase(target, length):
    """
    Return 'step dx=+0.03 dy=+0.00': `length` m from the pelvis toward `target`, pelvis frame.

    The fixed phrase a caller parses to chain /skill/step (x forward, y left, m, two
    decimals, signed); `target` is (x, y, ...) in the pelvis frame.
    """
    d = np.asarray(target[:2], dtype=float)
    n = float(np.linalg.norm(d))
    dx, dy = (d / n * length) if n > 1e-6 else (length, 0.0)
    return f'step dx={dx + 0.0:+.2f} dy={dy + 0.0:+.2f}'


def too_far(point, arm, reach):
    """
    Return why `arm` cannot grasp at `point` (pelvis, m), with one step that helps, or None.

    `reach`: RobotProfile.grasp_reach. The step goes straight toward the point, to REACH_FAR_X
    from it or as much nearer as its height asks for. Where the height alone is too much for
    the arm in front of the body, no step helps, and none is named.
    """
    if reach is None:
        return None
    (x, y, z), most = reach
    side = y if arm == 'left' else -y
    away = math.dist(point, (x, side, z))
    if away <= most:
        return None
    from .place import REACH_FAR_X
    said = f'out of reach: {away:.2f} m from the {arm} shoulder, at most {most:.2f} m'
    # m the point may be ahead of the pelvis, wherever the shoulder's side is
    level = math.sqrt(max(0.0, most**2 - (point[2] - z)**2)) - y
    if level < NEAREST_AHEAD_M:
        return f'{said}; it is too {"high" if point[2] > z else "low"} for the arm, no step helps'
    length = math.hypot(point[0], point[1]) - min(REACH_FAR_X, level)
    length = max(length, MIN_STEP_HINT_M)
    return f'{said}; come {length:.2f} m nearer ({step_phrase(point, length)})'


def lean_transform(lean, arm):
    """
    Return the 4x4 pelvis displacement a reach by `arm` leans the robot by (pelvis frame).

    `lean`: RobotProfile.reach_lean, (m back, m out to the arm's side, deg turned
    toward it), or () for none (the identity).
    """
    T = np.eye(4)
    if not lean:
        return T
    side = 1.0 if arm == 'left' else -1.0
    back, out, turn = lean
    a = math.radians(side * turn)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T[0, 3], T[1, 3] = -back, side * out
    return T


def leaned(waypoints, lean_T, start='pre-grasp'):
    """
    Return reach_check waypoints as the pelvis sees them once it has moved by `lean_T`.

    The waypoints before the one labelled `start` (the take-off and the transit: the
    arm still near the body) are left as they are; from it on (for the grasp the
    pre-grasp, the axis steps and the lift; for place the pre-release pose, the
    descent and the release) they are the world-anchored target re-expressed in the
    leaned pelvis frame, inv(lean_T) @ pose.
    """
    inv = np.linalg.inv(lean_T)
    out, near = [], False
    for p, label, tol, scene in waypoints:
        near = near or label == start
        out.append((matrix_to_pose(inv @ pose_to_matrix(p)) if near else p, label, tol, scene))
    return out


def approach_choice_text(pitch, yaw, margin, joint):
    """Return the result message's note of a top_down approach, or '' for the default."""
    from ..grasp_synthesis.top_down import TOP_DOWN_PITCH_DEG
    if abs(pitch - TOP_DOWN_PITCH_DEG) < 0.5 and abs(yaw) < 0.5:
        return ''
    return (f'; approach pitched {pitch:.0f} deg, yaw {yaw:+.0f} deg, '
            f'{margin:.2f} rad from the {joint} limit')


@dataclass
class GraspOutcome:
    """
    Carry what the place skill needs from an executed grasp.

    Handed back on the node's `_last_grasp_outcome` attribute, because the
    SkillGrasp result carries only success and message.
    """

    # arm that executed it (resolved, so an auto-select caller learns it)
    arm: str
    # executed contact pose of the GraspGenX gripper-base frame, in `frame`
    pose: Pose
    # self.world_frame when the world TF was available, else 'pelvis'
    frame: str
    # confidence of the executed grasp
    score: float
    # why the lift after the grasp did not finish, or None: the hand is
    # LIFT_HEIGHT above `pose`
    lift_error: Optional[str] = None
    # m: the point on the held object's bottom face under its centre, in the
    # GraspGenX frame as measured at the close (held_object_bottom,
    # point_in_hand); X is 0. Body-fixed to the hand, so it stays valid however
    # the hand moves while the grip holds, and +X is the closing axis on both
    # robots. None when the support under the object was not seen.
    bottom_in_hand: Optional[np.ndarray] = None
    # m: the held object's height, its top above its bottom (object_height); None
    # when the support under it was not seen
    height: Optional[float] = None
    # m: the bottom point as the head camera measures the held object at 'prep' after
    # the lift (the node's `held_look` parameter; held_bottom), in the GraspGenX frame
    # like bottom_in_hand; None when not measured or not seen
    bottom_in_hand_look: Optional[np.ndarray] = None


@dataclass
class _Targets:
    """Hold every candidate's executable poses, frozen once by _snapshot_targets."""

    # the candidates' planning frame ('pelvis')
    frame: str
    # GRASP_OFFSET-shifted grasp poses, planning frame
    grasps_p: list
    # pre-grasp standoffs (APPROACH_DIST back), planning frame
    approaches_p: list
    # world-frame snapshots of grasps_p (entries None when TF was down)
    grasps_w: list
    # world-frame snapshots of approaches_p
    approaches_w: list
    # every snapshot resolved: drive with drift compensation
    have_world: bool
    # object centroid as a world Pose (None without TF)
    centroid_w: object


@dataclass
class _Contact:
    """Hold where a candidate's approach left the gripper for the close."""

    # index of the candidate in Candidates
    idx: int
    # pelvis-frame contact pose (None when the servo's TF lookup failed)
    pose_p: object
    # the same in self.world_frame, or None without world anchoring
    pose_w: object


class GraspSkill(GraspDetection, HandLook, GraspServo, GraspMarkers, GraspReach):
    """Provide /skill/grasp's execute callback and its pipeline to SkillsNode."""

    def _exec_grasp(self, gh):
        """
        Grasp goal.target_object and leave it held, lifted LIFT_HEIGHT; return the result.

        prep -> detect_object -> segment_object -> get_grasp_candidates ->
        _reach_candidate -> close -> grip check (grip_failure) -> lift
        (_lift_grasped) -> grip check. A lift that stops short leaves the
        grasp a success, its message saying why; an object lost in the lift
        fails it. The method is
        the `grasp_method` parameter, or `top_down` when the goal sets it
        (_resolve_grasp_method).

        Optional goal fields (SkillGrasp.action; zero / false = off):
          top_down: use the top_down synthesis method for this goal;
          min_downward_pitch_deg: keep only grasps approaching at least this
            far below horizontal;
          visual_servo: replace the contact move with servo().

        `self._last_grasp_outcome` is cleared at the start and set only by a
        successful grasp, so a failed grasp never leaks a stale outcome to
        a place; one grasp goal runs at a time. TARGET_FRAME is broadcast
        while the goal runs and dropped when it ends, however it ends.
        """
        try:
            return self._grasp(gh)
        finally:
            self.drop_tf(TARGET_FRAME)

    def _grasp(self, gh):
        """Run the grasp goal's body (see _exec_grasp)."""
        goal = gh.request
        run = MotionRun(self, gh, SkillGrasp, 'grasp')
        self._last_grasp_outcome = None
        self._seen_from = None
        arm = self._validated_arm(goal)
        if arm is None and goal.arm.strip().lower() not in ('', 'none'):
            return run.abort(f'invalid arm {goal.arm!r}')
        method, err = self._resolve_grasp_method(goal)
        if err:
            return run.abort(err)
        err = self._robot_refusal(method, goal)
        if err:
            return run.abort(err)
        obj = perception_name(goal.target_object)
        self._servo_on = bool(goal.visual_servo) or self.visual_servoing_on()
        self.get_logger().info(
            f'grasp: {obj!r} with synthesis method {method.name!r}'
            f'{" + visual servo" if self._servo_on else ""}')
        if method.reach_check or method.rank_by_margin:
            # built in the background while perception runs
            self._reach_model_start()

        if not run.phase('detect_object', 0.0):
            return run.result
        # Arms to the robot's prep posture first, out of the head camera's
        # view (an arm across the object corrupts the box, mask and cloud),
        # unless the memory places the object outside the head's image
        # (clear_head_view); planned, because the arms start wherever the last
        # skill left them. The only failure without a retreat: the skill has
        # not moved the arm yet.
        if not self.clear_head_view(obj, gh):
            return run.abort("move to 'prep' before detection failed")

        def fail(message):
            """Lift the hand clear of the workspace, then abort with `message`."""
            self._retreat_after_failure(arm, gh)
            return run.abort(message)

        # A grasp the caller asks of a hand opens that hand (the pre-open below), so
        # what the memory says it holds is let go where it was last seen.
        held = self.object_memory.held_by(arm) if arm is not None else None
        if held is not None:
            self.get_logger().warn(
                f'grasp: the memory says the {arm} hand holds {held!r}; the grasp opens it')
            self.object_memory.let_go(held)
        # The head camera first; what it cannot see (below its image, behind an
        # edge) a hand camera looks for, aimed where the memory last saw it, else
        # from the fixed look postures (hand_look.py). Hands that hold something
        # do not look.

        def find():
            """Look for the target from where the robot stands."""
            return self.find_target(
                obj, run, gh, [a for a in look_arms(arm, self.robot.look_postures)
                               if self.object_memory.held_by(a) is None],
                lambda: self.detect_whole(obj, run, gh, arm), fresh_last=True)

        found, err = find()
        if err and self._grasp_may_walk(obj, run, gh):
            # not here: search for it, then look again with every camera
            _, why = self.find_object(obj, run, gh, self.explore_limit(goal), looked=True)
            if why:
                return fail(f'{err}; {why}')
            found, err = find()
        if err:
            return fail(err)
        obj_cloud, scene = found.obj_cloud, found.scene
        seen_by = 'head camera' if found.arm is None else f'{found.arm} hand camera'
        if found.camera == 'memory':
            # a fresh memory entry stands in for the cloud: its centroid is the
            # grasp's coarse target, its bottom and top the object's height
            seen_by = f'fresh memory entry ({found.entry.source})'
            obj_cloud, bottom_p, held_height, err = self._memory_target(found.entry)
            if err:
                return fail(err)
        else:
            bottom_p = held_object_bottom(obj_cloud, scene)
            held_height = object_height(obj_cloud, bottom_p)
        centroid_p = obj_cloud.mean(axis=0)
        # one pose for the clouds and every anchor: a second lookup would lose the sway between
        seen_from = found.seen_from if found.seen_from is not None else self._pelvis_in_world()
        bottom = self._anchor_point(bottom_p, seen_from)
        # the pelvis in the world frame as the object was seen: the arm moves below lean
        # the standing robot, so the clouds are re-expressed in the pelvis frame of the
        # moment the candidates are made (follow_pelvis)
        self._seen_from = seen_from
        if arm is None:
            arm = self._free_near_arm(centroid_p, found.arm)
            if arm is None:
                return fail(f'no free hand to grasp {obj!r}: both hold something')
        # the other hand looked and may still be over the object
        crossed = found.arm is not None and found.arm != arm
        self._note_run_arm(arm)

        why = too_far(centroid_p, arm, self.robot.grasp_reach)
        if why:
            # seen, but no arm move helps; the memory keeps it for the look after the step
            return run.abort(f'{obj!r} is {why}')

        # Opened after 'prep' and before staging, so the arm travels to the
        # staging pose and everything after it with the gripper open.
        if not self.open_gripper(arm, OPEN_PERCENT):
            return fail('gripper pre-open failed')

        # A staged method starts from the arm's staging posture: a repeatable
        # posture above the workspace for a steep top-down approach, with the
        # other arm at prep. Other methods start from prep, or from the look's posture
        # when the grasping arm itself looked.
        # SAFETY: a hand that looked for the other arm's grasp is cleared from the object
        # first, or the grasp ends here: the approach does not check against that hand.
        if method.staged or crossed:
            name, posture = ((f'staging {arm}', self.robot.staging_postures[arm])
                             if method.staged else ('prep', self.robot.prep_posture))
            why = self._stage_or_stay(name, posture, gh, must_arrive=crossed)
            if why:
                return fail(why)

        if not run.phase('approach_grasp', 0.4):
            return run.result
        obj_cloud, scene, bottom_p, centroid_p, planned_from = self._follow_pelvis(
            seen_from, obj_cloud, scene, bottom_p, centroid_p)
        cands, err = self.get_grasp_candidates(method, goal, obj, arm,
                                               obj_cloud, scene, bottom_p)
        if err:
            return fail(err)

        obstacles = (scene_obstacles(scene, obj_cloud)
                     if method.reach_check or method.rank_by_margin else None)
        if method.rank_by_margin:
            cands, _, err = self._rank_by_margin(obj, arm, cands, obstacles,
                                                 toward=centroid_p)
            if err:
                # seen but out of reach before the arm moved: say which way
                from .place import reach_hint
                return run.abort(
                    f'{err}; {reach_hint(centroid_p, arm, what=f"{obj!r} centre")}')

        if method.rank_by_margin and bottom_p is not None and self.robot.hand == 'magpie':
            self._clear_support(cands, float(bottom_p[2]))
        targets = self._snapshot_targets(cands, centroid_p, planned_from)
        # the run_telemetry target is the object centroid in the world frame
        if targets.centroid_w is not None:
            self._note_run_target(targets.centroid_w)
        reset = ((f'staging {arm}', self.robot.staging_postures[arm]) if method.staged
                 else ('prep', self.robot.prep_posture))
        self._axis_shortfall = None
        self._route_failed = False
        contact, err = self._reach_candidate(run, gh, goal, obj, arm, cands,
                                             targets, reset,
                                             method.reach_check, obstacles,
                                             strict_depth=method.rank_by_margin)
        if err:
            if err.startswith('no reachable grasp'):
                # seen but out of reach: say where it is and which way, so the
                # caller can step; the detection stays in the memory, so the
                # next call aims a look there
                from .place import REACH_FAR_X, reach_hint
                if self._axis_shortfall is None and self._route_failed:
                    err += ('; the arm could not get to the approach from where it was (a '
                            'joint pinned on the way): try the other arm, or this one again '
                            'from prep')
                elif self._axis_shortfall is not None:
                    length = max((math.ceil(self._axis_shortfall * 100) + 1) / 100.0,
                                 MIN_STEP_HINT_M)
                    err += (f'; the arm stopped {self._axis_shortfall * 100:.0f} cm short: '
                            f'step about {length * 100:.0f} cm toward it '
                            f'({step_phrase(centroid_p, length)})')
                elif ('step dx=' not in err and 'scene beside it' not in err
                      and not self._route_failed):
                    # no shortfall measured: to where an arm reaches ahead, but at least the
                    # smallest step that changes the reach
                    length = max(float(centroid_p[0]) - REACH_FAR_X, MIN_STEP_HINT_M)
                    err += (f'; no shortfall measured: step about {length * 100:.0f} cm toward '
                            f'it ({step_phrase(centroid_p, length)})')
                if 'step dx=' not in err:   # one step to take, not two
                    err = f'{err}; {reach_hint(centroid_p, arm, what=f"{obj!r} centre")}'
            # A failed walk ends with the arms reset and a halted
            # arm must not move, so only a servo cut short retreats.
            if contact is not None:
                return fail(err)
            return run.abort(err)

        if not run.phase('close_gripper', 0.75):
            self._leave_contact(arm, gh, obj)
            return run.result
        walked = self._pelvis_walked()
        if walked:
            self._leave_contact(arm, gh, obj)
            return run.abort(walked)
        self.get_clock().sleep_for(RclpyDuration(seconds=PRE_CLOSE_SETTLE_SEC))
        closed_at = self.robot_now()
        if not self.close_gripper(arm):
            return fail('gripper close failed')
        self.get_clock().sleep_for(RclpyDuration(seconds=POST_CLOSE_SETTLE_SEC))
        width_mm = (cands.closing_widths[contact.idx] * 1000.0
                    if cands.closing_widths and cands.closing_widths[contact.idx] is not None
                    else closing_width(obj_cloud, targets.grasps_p[contact.idx]))
        reason, held = self._grip_check(arm, closed_at, width_mm)
        if reason is not None:
            return fail(f'grasp of {obj!r} with {method.name} candidate '
                        f'{cands.labels[contact.idx]} failed: {reason}')

        # the CONTACT pose, where the hand actually is, in the world snapshot's
        # frame when there is one
        if contact.pose_w is not None:
            out_pose, out_frame = contact.pose_w, self.world_frame
        else:
            out_pose, out_frame = contact.pose_p, 'pelvis'
        outcome = GraspOutcome(
            arm=arm, pose=out_pose, frame=out_frame, score=cands.scores[contact.idx],
            bottom_in_hand=self._bottom_in_hand(arm, bottom), height=held_height)
        self._last_grasp_outcome = outcome
        self.object_memory.hold(obj, arm, self.robot_now(), self._held_reach(
            obj, arm, *self._follow_pelvis(planned_from, obj_cloud, scene, bottom_p,
                                           centroid_p)[:3:2]))

        # Lift the object clear of what it stood on, then check it came along.
        if not run.phase('lift', 0.9):
            self._leave_contact(arm, gh, obj)
            return run.result
        outcome.lift_error = self._lift_grasped(outcome, run, gh)
        halt = self.arm_halt_reason()
        if halt is not None:
            return run.abort(f'arm halted during the lift: {halt}')
        reason, held = self._grip_check(arm, self.robot_now(), width_mm)
        if reason is not None:
            self._last_grasp_outcome = None
            if found.camera != 'memory':
                self.remember_seen(obj, obj_cloud, found.camera, seen_from=planned_from,
                                   by_name=found.entry.by_name)
            return fail(f'{obj!r} was lost in the lift after the grasp with {method.name} '
                        f'candidate {cands.labels[contact.idx]}: {reason}')
        if bool(self.get_parameter('held_look').value) and self.robot.hand == 'magpie':
            self._held_look(run, gh, arm, obj, outcome)
        lifted = (f'lifted {LIFT_HEIGHT * 100:.0f}cm' if outcome.lift_error is None
                  else f'NOT lifted: {outcome.lift_error}')
        return run.succeed(
            f'grasped {obj!r} (found by the {seen_by}) with {method.name} candidate '
            f'{cands.labels[contact.idx]} (score {cands.scores[contact.idx]:.2f}, '
            f'{held}; {lifted}{self._executed_text(method, cands, contact.idx)})')

    def _grasp_may_walk(self, obj, run, gh):
        """Return whether a grasp that did not find `obj` may walk to search for it."""
        entry = self.object_memory.recall(obj)
        return (self.memory_navigate_on()
                and (entry is None or entry.held_by is None)
                and self.arm_halt_reason() is None
                and not gh.is_cancel_requested and run.remaining() > 0.0)

    def _executed_text(self, method, cands, idx):
        """
        Return the result's note of the approach executed: candidate `idx`'s pitch and yaw.

        For a margin-ranked method always, from the executed candidate's own pose (the
        ranking's first may have been missed and the next executed), with its margin
        from the ranking; '' for other methods.
        """
        if not method.rank_by_margin:
            return ''
        from ..grasp_synthesis.top_down import pitch_yaw
        pitch, yaw = pitch_yaw(cands.grasps[idx].pose)
        margin = getattr(self, '_approach_margins', {}).get(cands.labels[idx])
        text = f'; executed approach pitched {pitch:.0f} deg, yaw {yaw:+.0f} deg'
        if margin is not None:
            text += f', {margin[0]:.2f} rad from the {margin[1]} limit'
        return text

    def _held_look(self, run, gh, arm, obj, outcome):
        """
        Measure the held object's bottom in the hand from the head camera at 'prep'; log it.

        Moves the arms to 'prep' (planned), boxes and segments `obj` in the head camera,
        and sets outcome.bottom_in_hand_look from the cloud (held_bottom) and the hand's
        pose (pelvis frame, the arm at rest). Logs it beside outcome.bottom_in_hand and
        the time taken; leaves it None when the object is not seen.
        """
        t0 = time.monotonic()
        if not self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh):
            self.get_logger().warn('grasp: held look: prep not reached; not measured')
            return
        box = self.detect_object(obj, run, gh, arm)
        cloud, _, err, _, _ = self.segment_object(obj, box, gh, held=True)
        hand = self._frame_pose_in_pelvis(self.robot.grasp_frames[arm])
        took = time.monotonic() - t0
        if err or cloud is None or len(cloud) < MIN_HELD_LOOK_POINTS or hand is None:
            self.get_logger().info(
                f'grasp: held look: {obj!r} not measured in the head camera '
                f'({err or "too few points or no hand pose"}; {took:.1f}s)')
            return
        bottom = held_bottom(cloud, outcome.height)
        v = point_in_hand(bottom, hand)
        outcome.bottom_in_hand_look = v
        b = outcome.bottom_in_hand
        diff = (f'{np.linalg.norm(v - b) * 100:.1f}cm from the close\'s ({b[0]:.3f}, '
                f'{b[1]:.3f}, {b[2]:.3f})' if b is not None else 'none at the close')
        self.get_logger().info(
            f'grasp: held look: bottom at ({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}) m in '
            f'{self.robot.grasp_frames[arm]}, {diff}; {len(cloud)} points; {took:.1f}s')

    def _memory_target(self, entry):
        """
        Return (cloud, bottom, height, None) of a fresh memory entry, pelvis frame, or an error.

        The cloud is one point: the entry's top-face centre (its horizontal
        position the midpoint of the top face's robust extents, place.top_face_centre)
        at the top's height when the entry has a bottom, so top_down grasps midway
        between the two; without a bottom, or without a top, the entry's point (the
        sighting cloud's mean). Methods that need the object's shape find too
        little there. The bottom and the height are None when the entry has no
        bottom.
        """
        pts = {'point': entry.point, 'top': entry.top, 'bottom': entry.bottom}
        out = {}
        for k, v in pts.items():
            if v is None:
                out[k] = None
                continue
            out[k] = self.memory_point_in_pelvis(replace(entry, point=v))
            if out[k] is None:
                return None, None, None, f'TF {entry.frame} -> pelvis unavailable'
        height = (float(out['top'][2] - out['bottom'][2])
                  if out['top'] is not None and out['bottom'] is not None else None)
        point = np.asarray(out['point'], dtype=float)
        if out['top'] is not None:
            point = np.array([out['top'][0], out['top'][1],
                              out['top'][2] if out['bottom'] is not None else point[2]])
        return point[None, :], out['bottom'], height, None

    def _follow_pelvis(self, seen_from, obj_cloud, scene, bottom_p, centroid_p):
        """
        Return the object's clouds and points in the pelvis frame now, and that pelvis pose.

        `seen_from`: the pelvis's world pose when they were measured (_pelvis_in_world),
        or None (they are returned as they are, and so without the world TF now). The
        staging move leans the standing robot by centimetres (ground truth in the Blocks
        sim: up to 4 cm and 6 deg), which a grasp planned in the pelvis frame of the
        sighting would miss by. The pose returned is the one to freeze the candidates with
        (_snapshot_targets): `seen_from` without the world TF now.
        """
        now = self._pelvis_in_world()
        if seen_from is None or now is None:
            return (obj_cloud, scene, bottom_p, centroid_p,
                    seen_from if now is None else now)
        D = np.linalg.inv(now) @ seen_from
        moved = float(np.linalg.norm(D[:2, 3]))
        if moved > 0.005:
            self.get_logger().info(
                f'grasp: the pelvis moved {moved * 100:.1f} cm and '
                f'{math.degrees(math.atan2(D[1, 0], D[0, 0])):+.1f} deg since the object '
                'was seen; its cloud follows')
        return (moved_points(obj_cloud, D), moved_points(scene, D),
                None if bottom_p is None else moved_points(np.asarray(bottom_p)[None, :], D)[0],
                moved_points(np.asarray(centroid_p)[None, :], D)[0], now)

    def _anchor_point(self, point_p, seen_from=None):
        """
        Return (`point_p` anchored, its frame): in self.world_frame when TF has it, else pelvis.

        `point_p`: (x, y, z) in the pelvis frame, or None (then (None, None)); `seen_from`:
        the pelvis's world pose it is expressed in (None: the latest).
        """
        if point_p is None:
            self.get_logger().warn(
                'grasp: no support seen around the object; its bottom is unknown to /skill/place')
            return None, None
        w = self.pelvis_point_in_world(point_p, seen_from)
        if w is None:
            return np.asarray(point_p, dtype=float), 'pelvis'
        return pose_xyz(w), self.world_frame

    def _held_reach(self, obj, arm, obj_cloud, bottom_p):
        """
        Return held_reach of `obj` in `arm`'s hand as measured now, or None when unknown.

        `obj_cloud`, `bottom_p`: the object in the pelvis frame now, or None without its bottom.
        SAFETY: what walks with it counts an unknown one as large, one the picture cut too.
        """
        pinch = self.measured_frame_pose(self.robot.pinch_frames[arm])
        seen = self.object_memory.recall(obj)
        reach = None
        if pinch is not None and not (seen is not None and seen.cut):
            reach = held_reach(obj_cloud, bottom_p, pose_xyz(pinch))
        self.get_logger().info(f'grasp: {obj!r} reaches ' + (
            'an unknown length' if reach is None else f'{reach:.3f} m') + ' from the pinch point')
        return reach

    def _bottom_in_hand(self, arm, bottom):
        """
        Return the object's bottom point in `arm`'s GraspGenX frame as measured now, or None.

        `bottom`: (point, frame) from _anchor_point. Measured after the close,
        so the offset is to where the hand holds the object.
        """
        point, frame = bottom
        if point is None:
            return None
        hand = self._frame_pose_in_pelvis(self.robot.grasp_frames[arm])
        if hand is not None and frame != 'pelvis':
            hand = self._transform_pose(hand, 'pelvis', frame)
        if hand is None:
            self.get_logger().warn(
                f'grasp: no pose of {self.robot.grasp_frames[arm]}; the held object\'s '
                'bottom is unknown to /skill/place')
            return None
        v = point_in_hand(point, hand)
        self.get_logger().info(
            f'grasp: held object bottom at ({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}) m in '
            f'{self.robot.grasp_frames[arm]}')
        return v

    def _grip_check(self, arm, closed_at, width_mm=None):
        """
        Return (why `arm`'s hand holds nothing, or None; its state for the result message).

        `closed_at` is the robot time the close was sent; only hand state
        published after it counts. The Magpie's aperture (grip_failure, against
        the object's width across the jaws `width_mm` when known), or how far
        the Dex3-1's fingers closed (hands.dex3_grip_failure).
        """
        if self.robot.hand == 'dex3':
            positions = self.joint_positions_since(
                dex3_closing_joints(arm), closed_at, GRIP_STATE_WAIT_SEC)
            reason = dex3_grip_failure(arm, positions)
            held = ('fingers closed ' + dex3_closure_text(dex3_closure(arm, positions))
                    if positions is not None else '')
            return reason, held
        aperture = self.gripper_aperture_since(arm, closed_at, GRIP_STATE_WAIT_SEC)
        reason = grip_failure(aperture, width_mm)
        return reason, (f'gripper at {aperture:.1f} mm' if aperture is not None else '')

    def _resolve_grasp_method(self, goal):
        """Return (GraspMethod, None) for the goal, or (None, reason) for an unknown name."""
        name = method_name(goal.top_down,
                           self.get_parameter('grasp_method').value)
        method = METHODS.get(name)
        if method is None:
            return None, (f'unknown grasp_method {name!r}; expected one of '
                          f'{sorted(METHODS)}')
        return method, None

    def _robot_refusal(self, method, goal):
        """
        Return why this robot cannot run `method` or the goal's options, or None.

        Checked before the arm moves: a GraspGenX method needs a gripper
        GraspGenX has a model of, and goal.visual_servo needs hand cameras.
        """
        name = self.robot.name
        if method.graspgen and self.robot.graspgen_gripper is None:
            return (f'grasp_method {method.name!r} plans with GraspGenX, which has '
                    f'no model of the {name} hand; use one of '
                    f'{sorted(m for m, v in METHODS.items() if not v.graspgen)}')
        if goal.visual_servo and not self.robot.hand_cameras:
            return f'visual_servo needs hand cameras, and the {name} has none'
        return None

    def get_grasp_candidates(self, method, goal, obj, arm, obj_cloud, scene, bottom=None):
        """
        Run `method` on the segmented object; return (Candidates, None) or (None, reason).

        `bottom`: the point under the object's centre on its support (pelvis), or None.
        """
        inp = SynthesisInput(
            obj=obj, arm=arm, cloud=obj_cloud, scene=scene,
            min_pitch_deg=float(goal.min_downward_pitch_deg or 0.0),
            plan_grasp=self.plan_grasp, log=self.get_logger(),
            gripper_name=self.robot.graspgen_gripper,
            bottom_z=None if bottom is None else float(bottom[2]))
        cands, err = method.synthesize(inp)
        if err is None and not cands.grasps:
            err = f'{method.name} produced no grasp for {obj!r}'
        if err:
            return None, err
        if method.graspgen:   # it plans for the gripper, and may hold a wide object by its rim
            return cands, None
        fits, narrowest = within_jaws(cands, obj_cloud)
        if fits is None:
            return None, (f'{obj!r} is too wide for the gripper: {narrowest:.0f} mm across the '
                          f'jaws at best, and they open to {GRIPPER_MAX_WIDTH_MM:.0f} mm. Name '
                          f'a narrower part of it')
        if len(fits.grasps) < len(cands.grasps):
            self.get_logger().info(
                f'grasp[{method.name}]: {len(cands.grasps) - len(fits.grasps)} of '
                f'{len(cands.grasps)} left out, {obj!r} is wider than the open jaws there')
        return fits, None

    def _snapshot_targets(self, cands, centroid_p, planned_from):
        """
        Freeze every candidate's grasp and pre-grasp (and the centroid) into the world frame.

        Done once, from `planned_from`: the pelvis's world pose the candidates were made
        in (_follow_pelvis; None without the world TF: the latest). A new lookup here
        would add the sway of the reach check in between (4 cm in a Blocks grasp that
        closed beside its block).
        The targets stay put in the world as the pelvis drifts, and every waypoint is
        re-resolved into the live pelvis frame before it is commanded. Needs
        self.world_frame in the TF tree (navigation / FAST-LIO running); without it
        `have_world` is False and the raw pelvis poses are driven without drift compensation.
        """
        grasps_p = [approach_pose(g.pose, GRASP_OFFSET) for g in cands.grasps]
        approaches_p = [approach_pose(g, -APPROACH_DIST) for g in grasps_p]

        def in_world(pose):
            """Return a pelvis-frame pose in self.world_frame, or None without the TF."""
            if planned_from is None:
                return self._transform_pose(pose, 'pelvis', self.world_frame)
            return matrix_to_pose(planned_from @ pose_to_matrix(pose))
        grasps_w = [in_world(g) for g in grasps_p]
        approaches_w = [in_world(a) for a in approaches_p]
        have_world = all(p is not None for p in grasps_w + approaches_w)
        if not have_world:
            self.get_logger().warn(
                f'grasp: {self.world_frame} TF unavailable; pelvis-drift servoing OFF, '
                'driving raw pelvis poses (start navigation/FAST-LIO to enable)')
        centroid_w = in_world(pose_at(centroid_p)) if have_world else None
        return _Targets(frame=cands.grasps[0].header.frame_id,
                        grasps_p=grasps_p, approaches_p=approaches_p,
                        grasps_w=grasps_w, approaches_w=approaches_w,
                        have_world=have_world, centroid_w=centroid_w)

    def _reach_candidate(self, run, gh, goal, obj, arm, cands, targets, reset,
                         check_reach=False, obstacles=None, strict_depth=False):
        """
        Bring the gripper to the first candidate it can close on.

        Returns (_Contact, None), or (_Contact or None, reason) on failure.

        Walks the candidates in the method's order, moving the arm for at most
        cands.attempts of them. With `check_reach`, a candidate whose approach
        fails the reach check (grasp_reach.py; `obstacles` the scene points
        near the object) is skipped without moving the arm. Then the pre-grasp
        (_approach_pregrasp), then the visual servo with goal.visual_servo or the
        node's visual_servoing,
        else the move in along the grasp axis (_move_in_along_axis). A
        candidate is dropped when its pre-grasp is not reached or its axis
        move stops too early; the arms then return to the posture `reset`
        ((name, posture), goto_posture) by a PLANNED move to its pinch-frame
        poses. The posture is a pose, not a joint configuration: the IK may
        reach it with the joints elsewhere than the named configuration it was
        derived from (in the H1-2 sim, a wrist yaw left at its limit by a staging
        posture stayed there), and a planned goal the IK cannot solve fails and
        halts the arms for the goal. A visual servo that does not converge
        closes where it stopped (best-effort). On failure the first element
        is a _Contact when the caller should retreat before reporting (a
        cancel or timeout during the servo), else None. Each candidate's
        state (trying, failed, chosen) is republished on 'graspgen_markers'.
        """
        width_mm = cands.gripper_width * 1000.0
        status = {}
        attempts = cands.attempts or len(cands.grasps)
        tried, skipped, failed = 0, 0, ''

        def mark(i, state):
            """Set candidate `i`'s marker state and republish the markers."""
            status[i] = state
            self._publish_grasp_markers(targets.frame, targets.grasps_p,
                                        cands.scores, status)

        for i in range(len(cands.grasps)):
            if tried >= attempts:
                break
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during approach'
            walked = self._pelvis_walked()
            if walked:
                return None, walked
            if check_reach:
                why = self._check_candidate_reach(arm, targets, i, obstacles)
                if why is not None:
                    skipped += 1
                    status[i] = 'failed'
                    self.get_logger().info(
                        f'grasp {i} ({cands.labels[i]}) skipped by the reach check: {why}')
                    continue
            tried += 1
            run.say(f'approach_grasp: candidate {tried} of at most '
                    f'{min(attempts, len(cands.grasps))}{failed}')
            mark(i, 'trying')
            self._publish_target_tf(targets, targets.approaches_w[i],
                                    targets.approaches_p[i])
            self.get_logger().info(
                f'grasp {i} ({cands.labels[i]}) for {obj!r}: tier '
                f'{cands.tiers[i]}, score {cands.scores[i]:.2f}, '
                f'width {width_mm:.1f}mm')
            contact, why = None, 'pre-grasp unreachable'
            reached = self._approach_pregrasp(self.robot.grasp_frames[arm],
                                              targets.approaches_p[i], run, gh,
                                              pregrasp_w=targets.approaches_w[i])
            if not reached and strict_depth:
                live = (self._live_pelvis_pose(targets.approaches_w[i])
                        if targets.have_world else None) or targets.approaches_p[i]
                cur = self._frame_pose_in_pelvis(self.robot.grasp_frames[arm])
                if cur is not None:
                    gap = float(np.linalg.norm(pose_xyz(live) - pose_xyz(cur)))
                    if gap <= SHORTFALL_NEAR_M:
                        # stopped at the reach limit near the pre-grasp: a step helps
                        self._axis_shortfall = gap
                    else:
                        # stopped on the way (a joint pinned early): no step measures that
                        self._route_failed = True
                        why = (f'the arm stopped {gap * 100:.0f} cm from the pre-grasp on the '
                               'way to it')
            if reached:
                if getattr(self, '_servo_on', goal.visual_servo):
                    contact, err = self._servo_contact(run, gh, arm, obj, targets, i)
                    if err:
                        mark(i, 'failed')
                        return contact, err
                else:
                    contact, why = self._move_in_along_axis(gh, arm, targets, i,
                                                            strict_depth)
            if contact is not None:
                mark(i, 'chosen')
                return contact, None
            mark(i, 'failed')
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during approach'
            halt = self.arm_halt_reason()
            if halt is not None:
                return None, f'arm halted during the approach: {halt}'
            failed = f'; the one before failed: {why}'
            self.get_logger().warn(f'grasp {i}: {why}; resetting to {reset[0]!r}')
            # a hand stopped low near the object first rises clear of it: the planned
            # reset from there failed in the Blocks sim (a far block, 2 cm short)
            self._retreat_after_failure(arm, gh)
            why = self._stage_or_stay(reset[0], reset[1], gh)
            if why:
                return None, why
        checked = f', {skipped} failed the reach check' if check_reach else ''
        return None, (f'no reachable grasp for {obj!r} '
                      f'(tried {tried}{checked}, of {cands.total})')

    def _rank_by_margin(self, obj, arm, cands, obstacles, toward=None):
        """
        Check `cands` on the reach model before the arm moves; return (Candidates, note, err).

        The candidates are checked group by group (Candidates.rank_groups, lowest
        first; a later group only when no candidate of the earlier ones passes),
        each in its order (approach, contact and the LIFT_HEIGHT lift;
        ranked_approach_waypoints), with the hand tested against `obstacles`
        (scene points near the object), until one keeps its arm's joints
        MARGIN_ENOUGH_RAD from their limits (pick_by_margin). In a group whose
        candidates carry a misalignment to the object (top_down's fixed yaws), the
        walk stops at MARGIN_FLOOR_RAD instead and the least misaligned of those
        with that margin ranks first. The Candidates returned hold only the
        passing ones of the group that had any, best first;
        `note` is approach_choice_text's for the first; `err` starts 'no
        reachable grasp' when none passed, naming the best one's residual. When
        the check cannot run (no model, no joint state or no hand pose) the
        candidates come back unchecked, in their order.
        """
        from ..grasp_synthesis.top_down import pitch_yaw
        frame = self.robot.grasp_frames[arm]
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            self.get_logger().warn(
                f'grasp: no pose of {frame}; the approaches go unchecked, in their order')
            return cands, '', None
        offset = float(self.get_parameter('contact_offset').value)
        lean_T = lean_transform(self.robot.reach_lean, arm)
        # the scene near the object, as the leaned pelvis sees it
        obstacles_l = (None if obstacles is None else
                       (np.asarray(obstacles, dtype=float) - lean_T[:3, 3]) @ lean_T[:3, :3])

        def assess(i, D=None):
            """
            Return candidate i's ReachResult, or None when the check cannot run.

            With `D`, the 4x4 displacement of a base step (pelvis frame), the target and
            the scene are taken as the stepped pelvis sees them, and nothing is logged.
            """
            g = approach_pose(cands.grasps[i].pose, GRASP_OFFSET)
            obs = obstacles_l
            if D is not None:
                inv = np.linalg.inv(D)
                g = matrix_to_pose(inv @ pose_to_matrix(g))
                if obstacles is not None:
                    o = moved_points(obstacles, inv)
                    obs = (o - lean_T[:3, 3]) @ lean_T[:3, :3]
            wps, margin_at = ranked_approach_waypoints(
                cur, approach_pose(g, -APPROACH_DIST), approach_pose(g, -offset))
            r = self.reach_assess(frame, leaned(wps, lean_T), obs, margin_at)
            if r is not None and D is None:
                self.get_logger().info(
                    f'grasp {i} ({cands.labels[i]}): ' + (
                        f'skipped, {r.why}' if r.why is not None else
                        f'reachable, {r.margin:.2f} rad from the {r.joint} limit'))
            return r

        t0 = time.monotonic()
        groups = cands.rank_groups or [0] * len(cands.grasps)
        misalign = cands.misalign_deg or [None] * len(cands.grasps)
        order, results = [], {}
        prefer = float(self.get_parameter('grasp_prefer_pitch_deg').value)

        def at_pref(i):
            """Return whether candidate i approaches at the preferred pitch."""
            return prefer > 0.0 and abs(pitch_yaw(cands.grasps[i].pose)[0] - prefer) < 0.5
        for g in sorted(set(groups)):
            idx = [i for i in range(len(cands.grasps)) if groups[i] == g]
            fixed = any(misalign[i] for i in idx)
            if prefer > 0.0 and not fixed:
                # the preferred pitch is checked first, so the walk's early stop meets it
                idx = sorted(idx, key=lambda i: not at_pref(i))

            def rank(k, r, idx=idx):
                """Rank by alignment above MARGIN_FLOOR_RAD, then by margin."""
                m = misalign[idx[k]] or 0.0
                return (0, m, -r.margin) if r.margin >= MARGIN_FLOOR_RAD else (1, 0.0, -r.margin)

            def rank_pref(k, r, idx=idx):
                """Rank the preferred pitch first when it has MARGIN_ENOUGH_RAD, then margin."""
                return (0 if at_pref(idx[k]) and r.margin >= MARGIN_ENOUGH_RAD else 1,
                        -r.margin)
            got, res = pick_by_margin(lambda k, idx=idx: assess(idx[k]), len(idx),
                                      MARGIN_FLOOR_RAD if fixed else MARGIN_ENOUGH_RAD,
                                      rank if fixed else (rank_pref if prefer > 0.0 else None),
                                      want=cands.attempts or 1)
            results.update({idx[k]: r for k, r in res.items()})
            if got is None:
                order = None
                break
            if got:
                order = [idx[k] for k in got]
                break
        took = time.monotonic() - t0
        if order is None:
            self.get_logger().warn(
                'grasp: the approaches go unchecked, in their order (reach check unavailable)')
            return cands, '', None
        if not order:
            best = closest_miss(results)
            scene = sum(1 for r in results.values() if r.residual is None)
            miss = ('' if best is None else
                    f'; the closest, {cands.labels[best]}: {results[best].why}')
            verdict = self._search_step(assess, cands, results)
            if verdict.phrase is not None:
                miss += f'; after {verdict.phrase} an approach is reachable'
            elif best is None and scene:
                # no approach fell short: each put the hand in what stands beside the object
                miss += ('; every approach puts the hand in the scene beside it (a neighbouring '
                         'object), and no base step changes that: try the other arm')
            else:
                miss += (f'; no step makes it reachable ({verdict.reason}): try the other arm, '
                         'or a hand-over through the middle')
            if self.robot.reach_lean:
                back, _, turn = self.robot.reach_lean
                miss += (f'; allowing for the pelvis leaning {back * 100:.0f} cm back and '
                         f'{turn:.0f} deg as the arm reaches')
            return cands, '', (
                f'no reachable grasp for {obj!r} (checked {len(results)} approaches in '
                f'{took:.1f}s, {scene} of them hitting the scene{miss})')
        first = order[0]
        pitch, yaw = pitch_yaw(cands.grasps[first].pose)
        r = results[first]
        self._approach_margins = {cands.labels[i]: (results[i].margin, results[i].joint)
                                  for i in order}
        if prefer > 0.0:
            others = [i for i in order if not at_pref(i)]
            best_other = (f'best other {pitch_yaw(cands.grasps[others[0]].pose)[0]:.0f} at '
                          f'{results[others[0]].margin:.2f}' if others else 'no other passed')
            self.get_logger().info(
                f'grasp: preferred pitch {prefer:.0f}: ' + (
                    f'margin {r.margin:.2f}; {best_other}' if at_pref(first) else
                    f'none with {MARGIN_ENOUGH_RAD:.2f} rad; {best_other} goes first'))
        squared = ('' if cands.misalign_deg is None or cands.misalign_deg[first] is None
                   else f', {cands.misalign_deg[first]:.0f} deg off the object\'s sides')
        self.get_logger().info(
            f'grasp: approach {cands.labels[first]} (pitch {pitch:.0f} deg, yaw {yaw:+.0f} '
            f'deg{squared}), {r.margin:.2f} rad from the {r.joint} limit; {len(order)} of '
            f'{len(results)} checked reachable, of {len(cands.grasps)}, in {took:.1f}s')
        return reordered(cands, order), approach_choice_text(pitch, yaw, r.margin, r.joint), None

    def _clear_support(self, cands, bottom_z):
        """Back each candidate off along its approach so the closed pads clear the support."""
        offset = float(self.get_parameter('contact_offset').value)
        shifts = []
        for k, g in enumerate(cands.grasps):
            w = (cands.closing_widths[k] if cands.closing_widths
                 and cands.closing_widths[k] is not None else 0.05)
            s = support_clear_shift(g.pose, bottom_z, offset, w)
            g.pose = approach_pose(g.pose, -s)
            shifts.append(s)
        if shifts and max(shifts) > 0.0:
            self.get_logger().info(
                f'grasp: backed {min(shifts) * 1000:.0f}-{max(shifts) * 1000:.0f} mm off along '
                'the approach so the closing pads stay clear of the support')

    def _pelvis_walked(self):
        """
        Return why the grasp must stop because the pelvis walked off, or None.

        Against the pelvis's world pose when the grasp saw its object (self._seen_from,
        set in _grasp): more than PELVIS_WALK_MAX_M or PELVIS_WALK_MAX_DEG voids every
        plan since. None without the world TF or a sighting pose.
        """
        seen = getattr(self, '_seen_from', None)
        now = self._pelvis_in_world() if seen is not None else None
        if now is None:
            return None
        D = np.linalg.inv(seen) @ now
        moved = float(np.linalg.norm(D[:2, 3]))
        turned = abs(math.degrees(math.atan2(D[1, 0], D[0, 0])))
        if moved <= PELVIS_WALK_MAX_M and turned <= PELVIS_WALK_MAX_DEG:
            return None
        return (f'the pelvis moved {moved * 100:.0f} cm and turned {turned:.0f} deg since the '
                'object was seen (the robot walked): every plan is void, stopped')

    def _stage_or_stay(self, name, posture, gh, must_arrive=False):
        """
        Move the arms to a staging (or reset) posture; return why the grasp must stop, or None.

        The posture is a convenient start, not a requirement: every candidate's approach
        is checked on the reach model from wherever the hand is (its take-off climbs
        clear of the object first), so a posture move that fails without a halt or a
        cancel leaves the grasp going on from where the hand stopped. With `must_arrive`
        (the move also clears the other hand from the object) it stops the grasp instead.
        """
        if self.goto_posture(name, posture, outer_gh=gh):
            return None
        halt = self.arm_halt_reason()
        if halt is None and not gh.is_cancel_requested:
            # once more from prep, where the staging posture is usually planned
            self.get_logger().warn(f'grasp: {name!r} not reached; once more from prep')
            if (self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh)
                    and self.goto_posture(name, posture, outer_gh=gh)):
                return None
            halt = self.arm_halt_reason()
        if halt is not None:
            return f'arm halted during the move to {name!r}: {halt}'
        if gh.is_cancel_requested:
            return f'canceled during the move to {name!r}'
        if must_arrive:
            return f'{name!r} not reached; the hand that looked may still be over the object'
        self.get_logger().warn(
            f'grasp: {name!r} not reached; the candidates are taken from where the hand is')
        return None

    def _search_step(self, assess, cands, results):
        """
        Return step_search's verdict for the candidates that came nearest, the pelvis stepped.

        `assess(i, D)` assesses candidate i with the pelvis displaced by the 4x4 `D`;
        the STEP_SEARCH_CANDIDATES that missed by the least (scene hits last) are
        tried at each displacement step_search tries.
        """
        from ..step_search import search_step, STEP_CANDIDATES_M
        near = sorted(results, key=lambda i: (results[i].residual is None,
                                              (results[i].residual or (0.0,))[0]))
        near = near[:STEP_SEARCH_CANDIDATES]

        def at_step(D):
            """Return (passed, best margin, why) of the shortlist with the pelvis moved by D."""
            best_margin, why = None, None
            for i in near:
                r = assess(i, D)
                if r is None:
                    return False, None, 'the reach check is unavailable'
                if r.why is None:
                    best_margin = r.margin if best_margin is None else max(best_margin, r.margin)
                else:
                    why = why or r.why
            return best_margin is not None, best_margin, why
        t0 = time.monotonic()
        verdict = search_step(at_step, MARGIN_FLOOR_RAD,
                              steps=self.walkable_steps(STEP_CANDIDATES_M))
        self.get_logger().info(
            f'grasp: step search: {verdict.phrase or verdict.reason} '
            f'({verdict.assessed} steps x {len(near)} candidates, {time.monotonic() - t0:.1f}s)')
        return verdict

    def _check_candidate_reach(self, arm, targets, idx, obstacles):
        """Return why candidate `idx`'s approach fails the reach check, or None."""
        frame = self.robot.grasp_frames[arm]
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            return None
        contact = approach_pose(targets.grasps_p[idx],
                                -float(self.get_parameter('contact_offset').value))
        t0 = time.monotonic()
        why = self.reach_check(
            frame, approach_waypoints(cur, targets.approaches_p[idx], contact),
            obstacles)
        self.get_logger().info(
            f'grasp {idx}: reach check {"failed" if why else "passed"} in '
            f'{time.monotonic() - t0:.1f}s')
        return why

    def _servo_contact(self, run, gh, arm, obj, targets, idx):
        """
        Run the visual servo from candidate `idx`'s pre-grasp; return (_Contact, reason or None).

        A servo that does not converge leaves the gripper where it stopped,
        which becomes the contact (best-effort). A cancel or timeout returns
        the reason with that contact, so the caller retreats.
        """
        t0 = self.robot_now()
        pose_p, err = self.servo(run, gh, arm, obj, targets, idx)
        self.get_logger().info(f'grasp: visual servo took {self.robot_now() - t0:.1f} s '
                               f'({"not converged: " + err if err else "converged"})')
        if err:
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return _Contact(idx, None, None), err
            self.get_logger().warn(
                f'grasp: visual servo did not converge ({err}) — closing '
                'anyway at the current pose (best-effort)')
            pose_p = self._frame_pose_in_pelvis(self.robot.grasp_frames[arm])
        pose_w = (self._transform_pose(pose_p, 'pelvis', self.world_frame)
                  if targets.have_world and pose_p is not None else None)
        return _Contact(idx, pose_p, pose_w), None

    def _straight_line_move(self, frame, target, run, gh, step_m, step_rad,
                            seg_sec, lin_tol, ang_tol, label, target_w=None,
                            speed=BLEND_ROW_SPEED, last_m=0.0):
        """
        Move `frame` to `target` (pelvis frame) along a straight line; return reached.

        The hand passes through the line without a stop (move_frame_along), at the
        mean `speed` [m/s] and with `seg_sec` s of time per `step_m` / `step_rad` of
        the way. It stops only before the last `last_m` m, which it goes in
        steps of `step_m`, each reached before the next. The goals are unplanned, the
        orientation slerped. With `target_w` (the same target
        in self.world_frame) the line is laid out in the world frame and each
        goal is re-resolved into the live pelvis frame just before it is
        sent; without a world TF at the start the pelvis-frame line is driven.
        Returns False on the first missed goal, cancel, timeout or halt.
        """
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            return False
        if target_w is not None:
            cur_w = self._transform_pose(cur, 'pelvis', self.world_frame)
            if cur_w is not None:
                cur, target = cur_w, target_w
            else:
                target_w = None
        dist = float(np.linalg.norm(pose_xyz(target) - pose_xyz(cur)))
        angle = quat_geodesic(pose_quat(cur), pose_quat(target))
        waypoints = line_waypoints(cur, target, step_m, step_rad)
        tracking = f', tracking {self.world_frame}' if target_w is not None else ''
        through = passed_through(waypoints, target, last_m)
        steps = waypoints[len(through):]
        self.get_logger().info(
            f'grasp: {label}: {dist * 100:.1f}cm / {math.degrees(angle):.0f}deg '
            f'unplanned{tracking}, {len(steps)} step(s) at its end')
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return False
        if through and not self.move_frame_along(
                frame, cur, through[-1], speed=speed,
                duration_sec=min(seg_sec * len(through), run.remaining()), outer_gh=gh,
                label=label, lin_tol=lin_tol, ang_tol=ang_tol,
                live=None if target_w is None else self._live_pelvis_pose):
            return False
        for k, wp in enumerate(steps, 1):
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return False
            if target_w is not None:
                wp = self._live_pelvis_pose(wp)
                if wp is None:
                    return False
            if not self.move_frame_to(
                    frame, wp, outer_gh=gh, duration_sec=seg_sec,
                    do_plan=False, lin_tol=lin_tol, ang_tol=ang_tol,
                    stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                    label=f'{label} step {k}/{len(steps)}'):
                return False
        return True

    def _approach_pregrasp(self, frame, pregrasp, run, gh, pregrasp_w=None):
        """
        Run approach stages 1-2: take off straight up, then transit to the pre-grasp.

        The take-off holds the orientation and rises (pelvis +Z) to
        APPROACH_CLEARANCE_M above the higher of the hand and the pre-grasp.
        With `pregrasp_w` (world-anchored targets) both legs track the pelvis.
        Returns whether the pre-grasp was reached.
        """
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            return False
        lift_z = max(cur.position.z, pregrasp.position.z) + APPROACH_CLEARANCE_M
        if lift_z - cur.position.z > 1e-3:
            up = copy.deepcopy(cur)
            up.position.z = lift_z
            up_w = (self._transform_pose(up, 'pelvis', self.world_frame)
                    if pregrasp_w is not None else None)
            if not self._straight_line_move(
                    frame, up, run, gh, LINEAR_APPROACH_SEG_M,
                    LINEAR_APPROACH_SEG_RAD, LINEAR_APPROACH_SEG_SEC,
                    APPROACH_LIN_TOL, APPROACH_ANG_TOL, 'take-off (pelvis +Z)',
                    target_w=up_w):
                return False
        return self._straight_line_move(
            frame, pregrasp, run, gh, LINEAR_APPROACH_SEG_M,
            LINEAR_APPROACH_SEG_RAD, LINEAR_APPROACH_SEG_SEC,
            APPROACH_LIN_TOL, APPROACH_ANG_TOL, 'transit to pre-grasp',
            target_w=pregrasp_w)

    def _live_pelvis_pose(self, pose_w):
        """Return a self.world_frame pose re-resolved into the live pelvis frame, or None."""
        return self._transform_pose(pose_w, self.world_frame, 'pelvis')

    def _move_in_along_axis(self, gh, arm, targets, idx, strict_depth=False):
        """
        Run approach stage 3 from candidate `idx`'s pre-grasp; return (_Contact or None, why).

        The contact target is the grasp backed off by the node's
        `contact_offset` parameter, reached in AXIS_APPROACH_STEP_M straight
        steps with the grasp orientation held, unplanned (planning would fight
        the approach into the object). The move stops at the first
        step that misses its tolerance; the gripper closes there when
        axis_approach_closes allows it, else the candidate is missed. With
        `strict_depth` the gripper closes there only when the grasp frame is within
        AXIS_CLOSE_DEPTH_TOL_M of the contact along the axis; farther short the
        candidate is missed and the shortfall kept in self._axis_shortfall. With
        world anchoring each step is laid out along the world-frame grasp axis
        and re-resolved into the live pelvis frame, and a final world-frame
        correction removes the remaining pelvis drift. A cancel or an arm halt
        misses the candidate.
        """
        frame = self.robot.grasp_frames[arm]
        stop_short = float(self.get_parameter('contact_offset').value)
        contact_p = approach_pose(targets.grasps_p[idx], -stop_short)
        contact_w = (approach_pose(targets.grasps_w[idx], -stop_short)
                     if targets.have_world else None)
        self._publish_target_tf(targets, contact_w, contact_p)
        start = targets.approaches_p[idx]
        depth = float(np.linalg.norm(pose_xyz(contact_p) - pose_xyz(start)))
        if depth < 0.01:
            self.get_logger().warn(
                f'grasp: axis approach is only {depth * 100:.1f}cm; the '
                'gripper closes without approaching along the grasp axis')
        n = max(1, int(math.ceil(depth / AXIS_APPROACH_STEP_M)))
        for k in range(1, n + 1):
            if gh.is_cancel_requested:
                return None, 'canceled during the axis approach'
            step = approach_pose(start, depth * k / n)
            if targets.have_world:
                step = self._live_pelvis_pose(approach_pose(
                    targets.approaches_w[idx], depth * k / n)) or step
            if self.move_frame_to(
                    frame, step, outer_gh=gh, duration_sec=AXIS_APPROACH_STEP_SEC,
                    do_plan=False, lin_tol=SERVO_LIN_TOL, ang_tol=SERVO_ANG_TOL,
                    stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                    label=f'in along the grasp axis {k}/{n}'):
                continue
            halt = self.arm_halt_reason()
            if halt is not None:
                return None, f'arm halted during the contact approach: {halt}'
            covered = depth * (k - 1) / n
            where = f'{covered * 100:.1f} of {depth * 100:.1f}cm'
            if strict_depth:
                # against the contact where the world-anchored target lies now: the
                # pelvis leans on during the approach, so the snapshot's pelvis-frame
                # contact would pass a hand still centimetres short
                live = (self._live_pelvis_pose(contact_w) if targets.have_world else None)
                short = self._depth_short(frame, live or contact_p)
                if short is None or short > AXIS_CLOSE_DEPTH_TOL_M:
                    self._axis_shortfall = short
                    return None, (f'axis approach stopped at step {k}/{n} ({where}), '
                                  + ('no pose of the hand' if short is None else
                                     f'{short * 100:.1f}cm short of the contact'))
            elif not axis_approach_closes(covered, depth):
                return None, f'axis approach stopped at step {k}/{n} ({where})'
            self.get_logger().warn(
                f'grasp: axis approach stopped at step {k}/{n} ({where}); closing here')
            return _Contact(idx, contact_p, contact_w), None
        if targets.have_world and self.arm_halt_reason() is None:
            reached = self.servo_frame_to_world(
                frame, contact_w, contact_p, outer_gh=gh,
                duration_sec=SERVO_DURATION_SEC, max_iter=SERVO_MAX_ITER,
                lin_tol=SERVO_LIN_TOL, ang_tol=SERVO_ANG_TOL, do_plan=False,
                stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                label='world-frame contact correction',
                progress_min=CONTACT_PROGRESS_M, max_shift=CONTACT_MAX_SHIFT_M)
            if not reached and self._last_move_tripped:
                return None, 'the balance guard stopped the correction at the contact'
        halt = self.arm_halt_reason()
        if halt is not None:
            return None, f'arm halted during the contact approach: {halt}'
        return _Contact(idx, contact_p, contact_w), None

    def _depth_short(self, frame, contact_p):
        """Return m `frame` lies short of `contact_p` along the grasp axis now, or None."""
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            return None
        T = pose_to_matrix(contact_p)
        return float((T[:3, 3] - pose_xyz(cur)) @ T[:3, 2])

    def _lift_grasped(self, outcome, run, gh):
        """
        Lift `outcome`'s hand LIFT_HEIGHT straight up from its grasp pose; return why not, or None.

        A ladder of LIFT_STEP rungs (the LIFT_* constants), each an absolute
        offset from outcome.pose, in self.world_frame when the grasp had a
        world TF, else in the pelvis frame; up is the pelvis's +Z in that
        frame (lift_up), since the world frame's +Z may point anywhere.
        """
        arm = outcome.arm
        # The rungs are computed for the GraspGenX frame the grasp pose is in,
        # then restated for the pinch-point frame that holds the object
        # (to_pinch); see the LIFT_* constants.
        lift_frame = self.robot.pinch_frames[arm]
        T_off = self._pinch_frame_offset(arm)
        if T_off is None:
            return (f'TF {self.robot.grasp_frames[arm]} -> {lift_frame} unavailable, '
                    'so the post-grasp lift target is unknown')

        def to_pinch(pose_gx):
            """
            Restate a target computed for the GraspGenX frame as the pinch-point frame's target.

            The offset is body-fixed, so this holds in the world and pelvis
            frames alike.
            """
            return matrix_to_pose(pose_to_matrix(pose_gx) @ T_off)

        world_ok = outcome.frame == self.world_frame
        up = lift_up(self._transform_pose, self.world_frame) if world_ok else None
        if world_ok and up is None:
            return f'TF pelvis -> {self.world_frame} unavailable, so up is unknown'
        n_rungs = max(1, int(round(LIFT_HEIGHT / LIFT_STEP)))
        self.get_logger().info(
            f'lift: {lift_frame} {LIFT_HEIGHT * 100:.0f}cm up '
            f'({"pelvis +Z, in " + self.world_frame if world_ok else "pelvis +Z"}) '
            f'in {n_rungs} x '
            f'{LIFT_STEP * 100:.0f}cm rungs from the executed grasp pose'
            + ('' if world_ok else ' — NO world anchor, drift compensation OFF'))
        for k in range(1, n_rungs + 1):
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return 'canceled or timed out during post-grasp lift'
            dz = min(k * LIFT_STEP, LIFT_HEIGHT)
            rung = copy.deepcopy(outcome.pose)
            if up is None:
                rung.position.z += dz
            else:
                rung.position.x += dz * float(up[0])
                rung.position.y += dz * float(up[1])
                rung.position.z += dz * float(up[2])
            if not self._servo_pose(
                    lift_frame, to_pinch(rung), world_ok, gh, do_plan=False,
                    duration_sec=LIFT_STEP_DURATION_SEC,
                    stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                    label=f'lift rung {k}/{n_rungs} (+{dz * 100:.0f}cm Z)'):
                return (f'post-grasp lift failed at {dz * 100:.0f}cm of '
                        f'{LIFT_HEIGHT * 100:.0f}cm')
        return None

    def _pinch_frame_offset(self, arm):
        """
        Return the 4x4 pose of `arm`'s pinch-point frame in its GraspGenX frame, or None.

        Both are fixed URDF children of the wrist yaw link, so the offset is
        constant; it is read from TF once per goal (None until the robot
        description is up). A target T for the GraspGenX frame becomes
        T @ offset for the pinch-point frame.
        """
        try:
            tf = self.tf_buffer.lookup_transform(
                self.robot.grasp_frames[arm], self.robot.pinch_frames[arm], Time(),
                timeout=RclpyDuration(seconds=1.0))
        except TransformException:
            return None
        return transform_to_matrix(tf.transform)

    def _servo_pose(self, frame, pose, world_ok, gh, do_plan,
                    duration_sec=LIFT_STEP_DURATION_SEC,
                    label='', stable_stop_msgs=None):
        """
        Drive `frame` to `pose` with the grasp skill's servo tolerances; return reached.

        With `world_ok`, `pose` is in self.world_frame and servo_frame_to_world
        compensates drift (the target is re-resolved into the live pelvis
        frame every pass and the frame's world pose measured back); otherwise
        `pose` is a pelvis-frame Pose driven directly.
        """
        if world_ok:
            world_pose = pose
            fallback = self._transform_pose(pose, self.world_frame, 'pelvis')
            if fallback is None:
                self.get_logger().warn(
                    f'lift: {self.world_frame} -> pelvis TF unavailable')
                return False
        else:
            world_pose, fallback = None, pose
        return self.servo_frame_to_world(
            frame, world_pose, fallback, outer_gh=gh,
            duration_sec=duration_sec, max_iter=SERVO_MAX_ITER,
            lin_tol=SERVO_LIN_TOL, ang_tol=SERVO_ANG_TOL, do_plan=do_plan, label=label,
            stable_stop_msgs=stable_stop_msgs)

    def _leave_contact(self, arm, gh, obj):
        """
        Open `arm`'s hand and climb it straight up after the goal ended with it at the object.

        A goal that ends (its timeout, a cancel) between the contact and the lift would
        leave the hand closed low beside the object and its neighbours, where only a
        planned move could take it out and the planner refuses (Blocks sim: beside a
        tower). The hand lets go (the memory with it) and climbs unplanned first. A
        Magpie climbs only once SkillsBase.gripper_released reads it open past the
        object; otherwise the hand stays where it is.
        """
        self._last_grasp_outcome = None
        if self.object_memory.held_by(arm) == obj:
            self.object_memory.let_go(obj)
        if self.arm_halt_reason() is None:
            magpie = self.robot.hand == 'magpie'
            held_mm = self.gripper_aperture(arm) if magpie else None
            opened_at = self.robot_now()
            self.open_gripper(arm, OPEN_PERCENT)
            if magpie:
                # SAFETY: a climb with the fingers still on the object drags it and
                # what it stands on; the hand stays until the gripper reads open.
                released, width = self.gripper_released(arm, opened_at, held_mm)
                if not released:
                    self.get_logger().warn(
                        f'gripper {arm} did not read open ('
                        + ('no state' if width is None else f'{width:.1f} mm')
                        + '); the hand stays at the object')
                    return
        self._retreat_after_failure(arm, gh)

    def _retreat_after_failure(self, arm, gh):
        """
        Lift `arm`'s hand FAILURE_RETRACT_M straight up (pelvis +Z), before a failure or a reset.

        Keeps the current orientation (measured):
        re-orienting a stuck arm makes a bad situation worse. Best-effort: the
        skill is already failing and the retreat never replaces its reason.
        Skipped while arm motion is halted.
        """
        if arm is None:
            return
        halt = self.arm_halt_reason()
        if halt is not None:
            self.get_logger().warn(f'retreat: skipped, arm halted: {halt}')
            return
        frame = self.robot.grasp_frames[arm]
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            self.get_logger().warn(
                f'retreat: {frame!r} pose unavailable; leaving the arm in place')
            return
        up = copy.deepcopy(cur)
        up.position.z += FAILURE_RETRACT_M
        self.get_logger().info(
            f'retreat: lifting {frame} {FAILURE_RETRACT_M * 100:.0f}cm (pelvis +Z) '
            'before reporting the failure')
        if not self.move_frame_to(frame, up, outer_gh=gh,
                                  duration_sec=FAILURE_RETRACT_SEC, do_plan=False,
                                  stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                                  label='failure retreat lift'):
            self.get_logger().warn('retreat: lift incomplete')

    def _frame_pose_in_pelvis(self, frame):
        """Return `frame`'s measured pose in the pelvis frame, read fresh, or None."""
        return self.measured_frame_pose(frame)

    def _rotate_into_pelvis(self, vec, src_frame):
        """Rotate the 3-vector `vec` from `src_frame` into the pelvis frame, or return None."""
        o = self._transform_pose(pose_at((0.0, 0.0, 0.0)), src_frame, 'pelvis')
        t = self._transform_pose(pose_at(vec), src_frame, 'pelvis')
        if o is None or t is None:
            return None
        return np.array([t.position.x - o.position.x,
                         t.position.y - o.position.y,
                         t.position.z - o.position.z])

    def _free_near_arm(self, centroid_p, saw):
        """
        Return the arm to grasp the object at `centroid_p` (pelvis xyz) with, or None.

        Only a hand the memory has holding nothing; None when both hold. Of two free ones
        the arm on the object's side of the pelvis, whichever camera saw it: a hand that
        looked is near the object now, not better placed to reach it. Within
        ARM_MIDDLE_BAND_M of the middle `saw`, the arm whose camera saw it, keeps it (None:
        the head or the memory; then the arm whose gripper is closest).
        """
        free = [a for a in ARMS if self.object_memory.held_by(a) is None]
        if len(free) < 2:
            return free[0] if free else None
        y = float(centroid_p[1])
        if abs(y) > ARM_MIDDLE_BAND_M:
            arm = 'left' if y > 0.0 else 'right'
        else:
            arm = saw or self._closest_arm(centroid_p)
        self.get_logger().info(
            f'grasp: {arm} arm for an object at y={y:+.3f} m'
            + (f' (seen by the {saw} hand camera)' if saw else ''))
        return arm

    def _closest_arm(self, centroid_p):
        """
        Return the arm whose gripper is nearest the object centroid (pelvis xyz).

        Uses live TF; without both hand TFs, the side of the pelvis midline the
        object is on (+Y = left).
        """
        dists = {}
        for arm, frame in self.robot.grasp_frames.items():
            p = self._transform_pose(pose_at(centroid_p), 'pelvis', frame)
            if p is not None:
                dists[arm] = math.sqrt(p.position.x ** 2 + p.position.y ** 2
                                       + p.position.z ** 2)
        if len(dists) == len(self.robot.grasp_frames):
            arm = min(dists, key=dists.get)
            self.get_logger().info(
                'grasp: auto-selected %s arm (hand-to-object %s)' % (
                    arm, ', '.join(f'{a} {d:.3f}m' for a, d in sorted(dists.items()))))
        else:
            arm = 'left' if centroid_p[1] > 0.0 else 'right'
            self.get_logger().warn(
                f'grasp: hand TF unavailable for auto arm choice; picked {arm} '
                f'from centroid side (y={centroid_p[1]:+.3f}m)')
        return arm
