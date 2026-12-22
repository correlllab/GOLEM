"""
Execute /skill/place: set the object a hand holds down on a named place target or pointed spot.

prep -> detect the place target (Gemini box, SAM mask; or with `use_pointing=true`
/gemini_point's spots for a bare tabletop or surface, tried in order) -> the carry to
a pre-release pose PRE_RELEASE_CLEARANCE_M above the release pose -> a straight,
unplanned, world-anchored descent to the release pose -> unplanned world-frame
drift fixes onto it within RELEASE_LIN_TOL, as the grasp's contact move does,
cancelling pelvis sway since the detection -> open the hand.

The carry (_carry): a straight take-off up the pelvis's +Z to the pre-release
pose's height when the hand is lower (the pre-release pose already clears the
target by PRE_RELEASE_CLEARANCE_M), then a straight transit to the pre-release
pose, both in short unplanned goals, world-anchored; one that stops short gives
the pose up for the next, from wherever the hand stopped. The planner is not
used near the table: it refuses goals a few centimetres above the blocks (the
OctoMap and the head cloud are padded, it does not model the held object), and
a planned goal it cannot solve halts the arms for the whole goal.

With the goal's `height` 0 (the default) the object is set down: the release
pose puts the held object's bottom (GraspOutcome.bottom_in_hand) SET_DOWN_GAP_M
above the target's top face and its centre over the top face's centre. The arm
has no contact sensing, so the gap is never closed. Without the bottom (no
grasp by this hand, or its support unseen) the finger contact point goes
SET_DOWN_FALLBACK_M above the top face, and the object drops from there. With
`height` > 0 the contact point goes `height` above the top face, then
PLACE_HEIGHT_STEP higher each time, PLACE_HEIGHT_TRIES heights in all.

At each height (release_candidates): with the node's last grasp made by the
releasing hand, first the hand's orientation at that grasp (world-anchored, so
a cube grasped top-down is released level and the fingers open along the axis
they closed on); then top-down (pick_place's release pose); then the hand's
current orientation (its orientation at 'prep'). Only the first carries the
object's geometry: the bottom point is known for the grasp's orientation.

The pre-release and release poses are first solved on golem_upper_ik's IK model
from the measured joints (GraspReach.reach_check), and a candidate the IK does
not reach is skipped without moving the arm. A candidate the arm stops short
of is given up for the next; a descent that had started backs up to the
pre-release pose first, so the hand is not left low over the target. With none
reached the goal aborts saying where the target is (reach_hint).

After the hand opens (_retreat): the skill waits for gripper states that came
after the open command to read the fingers open past the object (SkillsBase.gripper_released),
climbs the hand straight up (the pelvis's +Z, world-anchored, unplanned, until the
open pads clear the released object's top: retreat_climb), looks at what it placed
(_verify_place) and moves the arms to
'prep' (planned), so the hand leaves the stack and the head camera's view. A
retreat that fails, the timeout included, leaves the release a success and is
named in the result's message; a gripper that did not read open is not
climbed, since the climb would lift the object off the target.

The verification look: the open hand moves straight to the pose whose camera
sees the placed object's expected top (the target's top plus the object's
height) at the aim pixel, VERIFY_DEPTH_M away (verify_pose), and the looks'
pipeline runs on one frame. Seen, the object is written to the object memory as
a hand-camera sighting (so a following place onto it finds a fresh target) and
judged by its height (place_verdict): one object height above the target's top
the goal succeeds, the look's horizontal offset reported; beside the tower (its
top too low) or not resting on it (too high), the goal fails once the arms are
at 'prep'. Not seen (no box, or one cut by the image's or the
fingers' edge), or without a hand camera (the G1), the goal succeeds as
"placed, not verified" and the memory keeps the release point.

The hand that releases is the goal's `arm`, else the one hand whose gripper
holds something, else the hand of the node's last grasp, else the hand closest
to the target (holding_arm).

The place point is anchored in self.world_frame at detection and re-resolved into
the live pelvis frame for each release pose, as pick_place's is. Without a world
TF the detect-time pelvis point is used, with one direct move and no drift fixes.
"""

import copy
from dataclasses import replace
import math
import threading
from types import SimpleNamespace

import numpy as np

from geometry_msgs.msg import Point, Pose, Quaternion
from rclpy.duration import Duration as RclpyDuration

from custom_ros_messages.action import SkillPlace

from ..actions.execution import MotionRun
from ..base import ARM_MOVE_STABLE_STOP_MSGS
from ..perception import GEMINI_GRASP_PROMPT, GEMINI_TIMEOUT_SEC
from ..grasp_synthesis.common import extent_midpoint, pose_at
from ..grasp_synthesis.top_down import top_down_pose
from ..hand_camera import mask_array, stamp_tuple
from ..perception_utils import (matrix_to_pose, pose_quat, pose_to_matrix, pose_xyz,
                                quat_geodesic, quat_to_rot)
from ..pair_measure import (PAIR_MIN_TARGET_X_M, pair_correction, side_centre,
                            top_centre)
from ..perception_utils import gemini_boxes
from ..robots import ARMS
from .grasp import (APPROACH_ANG_TOL, APPROACH_LIN_TOL, CONTACT_PROGRESS_M,
                    LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD, LINEAR_APPROACH_SEG_SEC,
                    SERVO_ANG_TOL, SERVO_DURATION_SEC, SERVO_LIN_TOL,
                    SERVO_MAX_ITER, grip_failure, lean_transform, leaned, line_waypoints)
from .grasp_markers import approach_target_tf
from .grasp_reach import MARGIN_ENOUGH_RAD, pick_by_margin
from ..step_search import search_step
from ..look_aim import aimed_poses
from .hand_look import (AIM_REACH_TOL, LOOK_FRAME_WAIT_SEC, LOOK_HALF_SIZE_M, LOOK_MIN_DEPTH_M,
                        LOOK_SETTLE_SEC,
                        posture_pose)
from .place_servo import PlaceServo
from ..goal_pool import GoalPool, load_pool_files
from .pick_place import _top_face_point, PLACE_HEIGHT, PLACE_TARGET_FRAME, TOP_FACE_BAND


# golem_slam's level_odom frame: gravity-aligned, the floor at z = 0; the heights in
# place's log are given in it (_log_level_height)
LEVEL_FRAME = 'odom'
# m: the gap aimed for between the held object's bottom and the target's top face
# at release. The arm has no contact sensing, so the gap keeps the object off the
# tower it would press on. Aimed at 1 cm, the Blocks sim measured -0.1, -0.1 and
# -2.9 mm at the gripper's opening (the bottom 0-3 mm into the target, the
# estimates' error eating the gap; the cubes still stood); 2 cm puts the
# measured gap near +1 cm, and a 5 cm cube dropped 1 cm settles flat.
SET_DOWN_GAP_M = 0.02
# m: a released object's bottom at most this far above the target's top is taken to land on
# it (_landed_bottom): SET_DOWN_GAP_M and the estimates' error, under a 5 cm cube and a bit
LANDING_MAX_DROP_M = 0.06
# m, rad: how near the emptied hand must come to each waypoint toward 'prep', in free space
# above the tower. An arm held 15 mm and 0.12 rad off by the whole-body policy is on its way;
# giving up there leaves it low beside the torso, where the next planned move closes on it.
RETREAT_PREP_LIN_TOL = 0.04
RETREAT_PREP_ANG_TOL = 0.25
# m: the finger contact point above the target's top face when the held object's
# bottom is unknown. Assumes the object reaches at most 9 cm below the contact
# point (a 5 cm cube grasped anywhere on it reaches 5 cm), so the fingers and
# the object stay off the target; the object drops the rest.
SET_DOWN_FALLBACK_M = PLACE_HEIGHT
# deg, the turns about the vertical of the set-down poses, in the order tried: a
# level object stays level and centred on the target in each (a cube looks the
# same every 90 deg), and the grasp's own heading pins the right wrist's yaw at
# its limit over the middle column (Blocks sim: the carry stopped 26-46 mm short).
# Unmeasured beyond that.
# lmg_deploy's stance frame on TF (the pelvis at its standing height, upright), where the
# arm policy's training goals are
STANCE_FRAME = 'stance'
SET_DOWN_YAWS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0)
# With the node's place_reoriented_releases: the set-down poses the hand and the held cube
# turned together about one of the cube's horizontal axes by these (deg; the cube still
# lands flat, another face down), each then turned about the vertical by FLIP_YAWS_DEG
FLIP_ANGLES_DEG = (90.0, -90.0, 180.0)
FLIP_YAWS_DEG = (0.0, 45.0, -45.0)
# px: a place target's box this near its hand image's edge may be cut there,
# its top face out of view; the top-face estimate from such a cloud read 6 cm
# low in the Blocks sim (a 67 px sliver of the orange block at the image's
# bottom row), which would press the held block into the target
EDGE_MARGIN_PX = 2
# how the carry's transit turns the hand from its orientation at the start to the
# release orientation (carry_via), in the order the reach check tries them: with the
# grasp's 50-60 deg approach the slerped turn passes through wrist-pitch limits on
# the way (Blocks sim, pc/l: every set-down pose refused 25-86 mm short of a transit
# step), where turning before or after crossing may not
CARRY_ORDERS = ('turn while moving', 'turn at the end', 'turn first')
# rad: a release candidate whose carry the IK reaches only with an arm joint nearer
# its limit than this is refused like one it does not reach. At 0.00 rad (the right
# wrist pitch or elbow) the carry over the far-middle column at the third level
# stopped 16-33 mm short, the wrist pinned (Blocks sim, comb/back_row_a and _b);
# at 0.01-0.03 rad the carries released (ph, comb back_row first places). Unmeasured
# beyond those runs.
RELEASE_MARGIN_FLOOR_RAD = 0.005
# m: the pre-release pose is this far above the release pose (pelvis +Z), so the
# held object clears the target and its neighbours on the planned carry in.
# Unmeasured in the sim.
PRE_RELEASE_CLEARANCE_M = 0.08
# m per arm goal of the straight descent and back-up (as the grasp's axis steps),
# and s of robot time each may take
DESCENT_STEP_M = 0.02
DESCENT_STEP_SEC = 6.0
# m, pelvis frame: a place target nearer than this in x, or farther, is likely out of
# reach for being too close or too far ahead, and one more than REACH_ACROSS_M past
# the midline on the other arm's side for being across the body (reach_hint).
# Unmeasured on the H1-2.
REACH_NEAR_X = 0.20
REACH_FAR_X = 0.55
REACH_ACROSS_M = 0.10
# m: the least the hand climbs straight up after the release, its orientation kept,
# whatever retreat_climb computes: the computed climbs were 4.6-6.0 cm in the Blocks
# sim (pk), a few cm between the open pads and the block's top for the turn of up to
# about 60 deg after it, and the one tower the retreat knocked over came after a 4 cm
# climb (b3/side_tower-3). Unmeasured on the real H1-2.
RETREAT_MIN_CLIMB_M = 0.08
# m the open Magpie pads' far edges reach past the pinch point along the approach:
# 126 mm ahead of the hand camera fully open (grasp_servo), the camera 44 mm ahead
# of the GraspGenX base (grasp.MAGPIE_CAMERA_AHEAD_M), the pinch point 147 mm.
# Unmeasured on the Dex3-1.
OPEN_TIP_BEYOND_PINCH_M = 0.126 + 0.044 - 0.147
# m: the open fingertips' lowest point clears the released object's top by this
# much before the hand turns or moves sideways (retreat_climb), with room for the
# turn of up to about 60 deg toward 'prep' that follows. In the Blocks sim a
# 4 cm climb left the pads below a 5 cm block's top, and the turn toward 'prep'
# swept them through it and tipped the tower (b3/side_tower-3). Unmeasured.
RETREAT_TIP_CLEARANCE_M = 0.05
# m: the climb when the released object's height or bottom is unknown
RETREAT_UNKNOWN_CLIMB_M = 0.10
# m: with the legs' stance marginal after the climb (SkillsBase.leg_balance), the
# hand goes to its prep pose in goals this long (and LINEAR_APPROACH_SEG_RAD turned,
# the balance guard's 0.35 rad), position and orientation both interpolated, so the
# wrist unwinds toward prep instead of being held against its limit; without, in
# LINEAR_APPROACH_SEG_M goals. A fixed 8 cm move in at the release orientation pinned
# left_wrist_yaw_joint in 4 of 5 left releases (Blocks sim, pf/l) with the legs
# 0.22-0.24 rad from their limits, where it bought nothing.
RETREAT_MARGINAL_STEP_M = 0.03
# m: the most the aim moves off the target's top centre toward the centre of what
# the target stands on (tower_aim_shift). Blocks sim, 76 releases (b6-b8, pk, pn): none
# within 1.8 cm of the block below fell, 3 of 16 at 1.9-2.5 cm did, and the release
# lands about 1.1 cm off its aim, so 1 cm of bias stays inside that limit.
TOWER_AIM_MAX_SHIFT_M = 0.01
# fraction of the target's offset from its support taken back by the aim: the new
# block's centre halfway back toward the support's centre, so the two upper blocks'
# centre of mass moves a quarter of the way back
TOWER_AIM_FRACTION = 0.5
# m: a remembered top within this horizontally of the target's centre, and
# TOWER_SUPPORT_DZ_M below its top, is the block the target stands on; farther, the
# target is not on it (a 5 cm block is off its support past 2.5 cm)
TOWER_SUPPORT_MAX_XY_M = 0.03
# m: (lowest, highest) depth of a support's top below the target's top
TOWER_SUPPORT_DZ_M = (0.02, 0.08)
# s of robot time into the climb after the release that _log_release_trace covers
RELEASE_TRACE_SEC = 1.0
# ---- the verification look after the release (_verify_place) ----
# m: the hand camera's depth to the placed object's top face for the verification
# frame, past hand_look.LOOK_MIN_DEPTH_M (0.16), which drops what is nearer as the
# fingers. In the Blocks sim at 0.25 m the cube's box (its top and the side facing
# the robot) was 59 px wide of the 92 px band the fingers leave (look_aim.VISIBLE_U);
# 0.30 m narrows it to about 49 px, so it fits the band with room for the arm's
# error. From the release the hand climbs (retreat_climb), then moves straight to
# the pose that puts the top there (verify_pose).
VERIFY_DEPTH_M = 0.30
# m: a verification look's pinch position may lie at most this far from the hand's
# after the release's climb (verify_tries); the hand is then over the placed
# object, and a look farther out leans the robot (an aimed look 0.40 m to the side
# tipped the H1-2 onto its estop in the Blocks sim). Unmeasured.
VERIFY_MAX_HAND_SHIFT_M = 0.15
# m: the same bound for the straight look, which keeps the release orientation and
# moves the hand back up over the object: from 3 releases it lay 17-19 cm from the
# hand, -9 to +1 cm out and unturned (Blocks sim, ph), refused at 15 cm. Its lean
# is bounded by VERIFY_MAX_OUTWARD_M, not by its distance.
VERIFY_MAX_STRAIGHT_SHIFT_M = 0.22
# m: a look may end at most this much lower than the hand after the climb
VERIFY_MIN_DROP_M = 0.005
# m: a sighting whose top-face centre lies farther than this (horizontally) from
# the target the release was aimed at, and higher than the object would stand on
# it, is not judged: the hand released there, and an object cannot rest higher
# beside it, so the sighting is the look's error (one beside the tower and low is
# judged off it). In the
# Blocks sim a block resting 9 mm off its target was seen 113 mm away and 39 mm
# high (b3/side_tower-2) and judged not on it; the look's offsets of seated
# blocks read 17-50 mm (ph, pi).
VERIFY_MAX_SIGHT_OFFSET_M = 0.07
# m: a verification look's pinch position may lie at most this much farther from the
# body's vertical axis (horizontally) than the hand after the climb (verify_tries)
VERIFY_MAX_OUTWARD_M = 0.01
# m: with the node's place_look_guard, a verification look's pinch position may lie at
# most this much farther to its side (|y| in the pelvis frame) than the hand after the
# climb (verify_tries). The outward bound above allows a look that trades depth for
# width: in the Blocks sim a straight look that pulled the hand 17 cm in and 6 cm wider
# (y 0.341 -> 0.401 m) ended with the right ankle roll 0.03 rad from its limit and the
# robot fell (rs2 off/left_only-7)
VERIFY_MAX_LATERAL_M = 0.01
# rad: a verification look may turn the hand at most this far from its orientation
# at the release. Every IK solution of a hand-down look near the body lies about 3
# rad of wrist roll and 1.7-2.5 rad of shoulder from a release pose, so a look that
# turns the hand much swings the arm, planned or not (lc/g run 2: 1.6 rad turned,
# the robot tipped); across 60 bringups 77 of 644 moves turning 1 rad or more swung
# wide, 1 of 152 turning under 0.5 rad
VERIFY_MAX_TURN_RAD = 0.5
# looks the verification makes at most (the first straight up from the release)
VERIFY_MAX_LOOKS = 3
# (u, v) image fractions the verification aims the expected top-face centre at.
# The cube's box reaches about 16 px (0.06) toward the fingers' side past its top
# face's centre (the side facing the robot shows): aimed at look_aim.AIM_PIXEL
# (0.68) the box began at u 129 of 256, cut by the finger links' edge (130), in the
# Blocks sim. 0.74 puts the box at about u 151-201, inside the band.
VERIFY_AIM = (0.74, 0.50)
# m: the object height assumed when the grasp did not measure one (a 5 cm cube),
# only to aim the verification camera
VERIFY_DEFAULT_HEIGHT_M = 0.05
# fraction of the object's height the placed top may lie from one object height above
# the target's top; past it, lower is fallen off the target, higher is not resting
# on it. Half a height splits the two cases with the most room for the estimates'
# error: a cube beside a 1-block tower has its top level with the target's (rise
# 0), one on it a height up. In the Blocks sim the estimates erred by -16 to +13 mm
# on cubes standing on their targets (5 verified places), and the release's own top
# (the hand's bottom point plus the grasp's height) by 33 mm (pb/l run 0), so it is
# not a reference.
VERIFY_RISE_TOL_FRACTION = 0.5
# rad: skip the optional verification look when the legs' worst margin is under this,
# so reaching the arm out to look does not topple a leaning stance after a good release.
VERIFY_MIN_LEG_MARGIN_RAD = 0.21
# m: without a measured object height, the placed top must stand at least this far
# above the target's: a block beside the tower on the table stands lower
VERIFY_MIN_RISE_M = 0.02
# m: each further try releases this much higher above the target's top face
PLACE_HEIGHT_STEP = 0.05
# heights tried with a goal's height > 0, from it upward
PLACE_HEIGHT_TRIES = 3
# m: the release pose's world-frame tolerance, met by drift fixes after the carry,
# so the object lands on a 5 cm block's top; the arm holds about 1 mm. Unmeasured
# in the sim and on the real H1-2.
RELEASE_LIN_TOL = 0.005
# m: every drift fix's target stays within this of the first one's (servo_frame_to_world's
# max_shift), more than the pelvis sways between detection and release, so a bad world
# TF cannot walk the hand off over the target. Unmeasured in the sim.
RELEASE_MAX_SHIFT_M = 0.03
# the frames a release pose is for: the arm's pinch-point frame, or its
# GraspGenX-convention frame (robots.RobotProfile.pinch_frames, grasp_frames)
PINCH, GRASP = 'pinch', 'grasp'


def top_face_centre(cloud):
    """
    Return (x, y, z_top) of `cloud`'s top face, its x and y the band's extent midpoint.

    As pick_place._top_face_point, whose z_top and band it uses, but x and y
    are the midpoint of the band's robust extents (EXTENT_PERCENTILE cut at
    each end) instead of its mean: the band takes in the top strip of a box's
    camera-facing side, which pulls the mean toward the camera, while the
    strip lies within the top face's extents.
    """
    x, y, z_top = _top_face_point(cloud)
    top = cloud[cloud[:, 2] > z_top - TOP_FACE_BAND]
    if len(top) == 0:
        return np.array([x, y, z_top])
    xy = extent_midpoint(top)
    return np.array([xy[0], xy[1], z_top])


def release_pose(target, quat, point_in_hand):
    """
    Return the Pose with orientation `quat` that puts `point_in_hand` at `target`.

    `target` (x, y, z) and `quat` (x, y, z, w) share a frame; `point_in_hand`
    is a point fixed in the posed frame (m, in that frame's axes).
    """
    T = pose_to_matrix(Pose(orientation=Quaternion(
        x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3]))))
    T[:3, 3] = np.asarray(target, dtype=float) - T[:3, :3] @ np.asarray(point_in_hand, float)
    return matrix_to_pose(T)


def release_candidates(top, height, hand_quat, grasp_quat=None, contact_in_grasp=None,
                       bottom_in_grasp=None, flip_height=None):
    """
    Return the release poses above `top`, in the order they are tried.

    `top`: (x, y, z) of the place target's top face, m, pelvis frame; `height`:
    m from it up to the finger contact point at the first try, or 0 to set the
    object down (with `bottom_in_grasp` and the grasp's orientation the set-down
    poses alone, SET_DOWN_GAP_M under the object; else one round with the
    contact point SET_DOWN_FALLBACK_M above);
    The set-down poses turn the grasp about the vertical through the object's
    bottom by each of SET_DOWN_YAWS_DEG, the object level in each.
    `hand_quat`: the hand's pinch-frame orientation (x, y, z, w) to keep, or
    None when it is unknown; `grasp_quat`: the GraspGenX frame's orientation at
    the releasing hand's last grasp, pelvis frame, or None; `contact_in_grasp`:
    the finger contact point in the GraspGenX frame (m), needed with
    `grasp_quat`; `bottom_in_grasp`: GraspOutcome.bottom_in_hand, or None. Each
    entry is (PINCH or GRASP, the Pose of that frame, a label): per height, the
    GraspGenX frame as grasped, then top-down, then the pinch frame with
    `hand_quat`. With `flip_height` (m, the held cube's side) the set-down poses
    also include flipped_releases' after the turned ones.
    """
    top = np.asarray(top, dtype=float)
    out = []
    as_grasped = grasp_quat is not None and contact_in_grasp is not None
    if height <= 0.0:
        heights = [SET_DOWN_FALLBACK_M]
        if as_grasped and bottom_in_grasp is not None:
            for yaw in SET_DOWN_YAWS_DEG:
                out.append((GRASP, release_pose(top + [0.0, 0.0, SET_DOWN_GAP_M],
                                                yawed(grasp_quat, yaw), bottom_in_grasp),
                            f'set down as grasped{f" turned {yaw:+.0f}deg" if yaw else ""}, '
                            f'{SET_DOWN_GAP_M * 100:.0f}cm under the object'))
            if flip_height:
                out.extend(flipped_releases(top, grasp_quat, bottom_in_grasp, flip_height))
            # a 10 cm drop cannot stack a 5 cm cube: with the set-down poses known,
            # the fallback heights are not tried, and none reached fails the place
            # still holding the object
            return out
    else:
        heights = [height + k * PLACE_HEIGHT_STEP for k in range(PLACE_HEIGHT_TRIES)]
    for above in heights:
        contact = top + [0.0, 0.0, above]
        where = f'{above * 100:.0f}cm above'
        if as_grasped:
            out.append((GRASP, release_pose(contact, grasp_quat, contact_in_grasp),
                        f'as grasped, {where}'))
        out.append((GRASP, top_down_pose(contact), f'top-down, {where}'))
        if hand_quat is not None:
            out.append((PINCH, release_pose(contact, hand_quat, (0.0, 0.0, 0.0)),
                        f'hand orientation kept, {where}'))
    return out


def flipped_releases(top, grasp_quat, bottom_in_grasp, side):
    """
    Return the set-down poses with the held cube turned onto another face, as release entries.

    The hand and the cube turn together (the grip is rigid) about one of the cube's two
    horizontal axes through its centre by each of FLIP_ANGLES_DEG, then about the vertical
    by each of FLIP_YAWS_DEG; the cube still lands flat, its centre over `top` with its
    bottom SET_DOWN_GAP_M above it. The horizontal axes are the grasp frame's axis nearest
    the horizontal, levelled (the jaws close along a face of the cube in a top-down grasp),
    and the horizontal one across it. `top`: (x, y, z) m, pelvis frame; `grasp_quat`: the
    grasp frame's orientation (x, y, z, w) as grasped, pelvis frame; `bottom_in_grasp`: the
    cube's bottom point in the grasp frame (m); `side`: the cube's side (m). Assumes a cube:
    each face is `side` from the opposite one.
    """
    R = pose_to_matrix(Pose(orientation=Quaternion(
        x=float(grasp_quat[0]), y=float(grasp_quat[1]), z=float(grasp_quat[2]),
        w=float(grasp_quat[3]))))[:3, :3]
    up = np.array([0.0, 0.0, 1.0])
    # the cube's centre in the grasp frame: half a side above its bottom (pelvis up)
    centre = np.asarray(bottom_in_grasp, dtype=float) + R.T @ up * (side / 2.0)
    k = int(np.argmin(np.abs(R[2, :])))
    jaw = R[:, k] - up * R[2, k]
    jaw /= np.linalg.norm(jaw)
    across = np.cross(up, jaw)
    target = np.asarray(top, dtype=float) + [0.0, 0.0, SET_DOWN_GAP_M + side / 2.0]
    out = []
    for name, axis in (('its grasp axis', jaw), ('across it', across)):
        for angle in FLIP_ANGLES_DEG:
            Rf = _axis_rotation(axis, math.radians(angle)) @ R
            for yaw in FLIP_YAWS_DEG:
                Ry = _axis_rotation(up, math.radians(yaw)) @ Rf
                T = np.eye(4)
                T[:3, :3] = Ry
                q = pose_quat(matrix_to_pose(T))
                out.append((GRASP, release_pose(target, q, centre),
                            f'set down flipped {angle:+.0f}deg about {name}'
                            f'{f" turned {yaw:+.0f}deg" if yaw else ""}, '
                            f'{SET_DOWN_GAP_M * 100:.0f}cm under the object'))
    return out


def release_rank(margin, pool_distance):
    """
    Return a reachable release candidate's sort key under place_reoriented_releases.

    Those with at least MARGIN_ENOUGH_RAD of joint margin first; among them the nearest
    the arm policy's training goals (`pool_distance`, None when unknown counts as 0);
    then the most margin.
    """
    m = margin or 0.0
    return (m < MARGIN_ENOUGH_RAD, pool_distance if pool_distance is not None else 0.0, -m)


def _axis_rotation(axis, angle):
    """Return the 3x3 rotation by `angle` rad about the unit vector `axis`."""
    x, y, z = axis
    c, s, C = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def yawed(quat, deg):
    """Return the orientation `quat` (x, y, z, w) turned `deg` about its frame's +Z (pelvis up)."""
    a = math.radians(deg)
    T = pose_to_matrix(Pose(orientation=Quaternion(
        x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3]))))
    Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0],
                   [0.0, 0.0, 1.0]])
    T[:3, :3] = Rz @ T[:3, :3]
    return pose_quat(matrix_to_pose(T))


def raised(pose, dz):
    """
    Return a copy of `pose` `dz` m along its frame's +Z.

    Up only in a z-up frame (pelvis); self.world_frame's +Z may point anywhere.
    """
    out = copy.deepcopy(pose)
    out.position.z += dz
    return out


def carry_height(cur, pre):
    """
    Return the height (m, pelvis frame) the carry's take-off rises to: `cur`'s or `pre`'s, higher.

    The pre-release pose already holds the object PRE_RELEASE_CLEARANCE_M above
    its release, clear of the target and its lower neighbours, so the take-off
    adds no clearance of its own: in the Blocks sim the grasp approach's extra
    APPROACH_CLEARANCE_M put the take-off 48-53 mm beyond the left arm's reach
    for every set-down pose onto a 2-block stack.
    """
    return max(cur.position.z, pre.position.z)


def carry_via(start, pre, order):
    """
    Return the pose the transit passes on its way from `start` to `pre`, or None.

    `order`: one of CARRY_ORDERS. 'turn while moving' (None): one straight line,
    the orientation slerped; 'turn at the end': across with `start`'s
    orientation to `pre`'s position, then the turn there; 'turn first': the turn
    at `start`'s position, then across with `pre`'s orientation.
    """
    if order == 'turn at the end':
        via = copy.deepcopy(start)
        via.position = copy.deepcopy(pre.position)
        return via
    if order == 'turn first':
        via = copy.deepcopy(pre)
        via.position = copy.deepcopy(start.position)
        return via
    return None


def carry_waypoints(cur, pre, release, order='turn while moving'):
    """
    Return the carry and descent as GraspReach.reach_check waypoints, in execution order.

    `cur`, `pre`, `release`: the hand's pose now, the pre-release and the
    release pose, pelvis frame. The take-off and transit are laid out as
    PlaceSkill._carry lays them out (by way of carry_via's pose for `order`), the
    descent in DESCENT_STEP_M steps; the take-off's top and every transit step
    must be reached within the approach tolerances, the release pose within
    RELEASE_LIN_TOL.
    """
    approach_tol = (APPROACH_LIN_TOL, APPROACH_ANG_TOL)
    out = []
    lift_z = carry_height(cur, pre)
    start = cur
    if lift_z - cur.position.z > 1e-3:
        start = raised(cur, lift_z - cur.position.z)
        up = line_waypoints(cur, start, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD)
        for k, wp in enumerate(up, 1):
            out.append((wp, 'take-off', approach_tol if k == len(up) else None, False))
    via = carry_via(start, pre, order)
    transit = ([] if via is None else
               line_waypoints(start, via, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD))
    transit += line_waypoints(via or start, pre, LINEAR_APPROACH_SEG_M,
                              LINEAR_APPROACH_SEG_RAD)
    for k, wp in enumerate(transit, 1):
        last = k == len(transit)
        # each transit step must be reached: a wrist pinned at its limit on the
        # way stops the straight carry there
        out.append((wp, 'pre-release pose' if last else f'transit {k}/{len(transit)}',
                    approach_tol, False))
    descent = line_waypoints(pre, release, DESCENT_STEP_M, LINEAR_APPROACH_SEG_RAD)
    for k, wp in enumerate(descent, 1):
        last = k == len(descent)
        out.append((wp, 'release pose' if last else f'descent {k}/{len(descent)}',
                    (RELEASE_LIN_TOL, SERVO_ANG_TOL) if last else None, False))
    return out


def last_resort_order(at_limit, where, margins):
    """
    Return the candidates reached only at a joint limit in the order they are tried.

    `where`: index -> 'at the release only' or 'on the way there' (_limit_where);
    `margins`: index -> rad. Those at the limit only on the descent come first (the
    route there has margin), then those pinned on the way; each group by margin,
    most first.
    """
    return sorted(at_limit, key=lambda i: (where[i] != 'at the release only', -margins[i]))


def carry_margin_at(waypoints):
    """
    Return the indices of carry_waypoints' waypoints whose joint margin ranks a release.

    Every transit step, the pre-release pose and the descent to the release pose:
    a wrist pinned at its limit on any of them stops the straight carry short.
    The take-off, straight up from where the hand is, is left out.
    """
    return tuple(k for k, wp in enumerate(waypoints) if wp[1] != 'take-off')


def retreat_climb(height, hang, approach_z):
    """
    Return m the hand climbs straight up after the release before it may turn or move sideways.

    `height`: the released object's height, m; `hang`: m from the pinch point down
    to its bottom at the opening; `approach_z`: the pelvis-frame z of the hand's
    approach axis (negative pointing down). The open pads' far edges lie
    OPEN_TIP_BEYOND_PINCH_M along the approach past the pinch point; the climb
    brings them RETREAT_TIP_CLEARANCE_M above the object's top, at least
    RETREAT_MIN_CLIMB_M, and RETREAT_UNKNOWN_CLIMB_M when `height` or `hang` is None.
    """
    if height is None or hang is None:
        return RETREAT_UNKNOWN_CLIMB_M
    tip_drop = OPEN_TIP_BEYOND_PINCH_M * max(0.0, -float(approach_z))
    return max(RETREAT_MIN_CLIMB_M, height - hang + tip_drop + RETREAT_TIP_CLEARANCE_M)


def box_at_edge(box, width, height, margin=EDGE_MARGIN_PX):
    """Return whether pixel box [x1, y1, x2, y2] reaches within `margin` px of the image's edge."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return (min(x1, y1) <= margin or x2 >= width - 1 - margin
            or y2 >= height - 1 - margin)


def reach_hint(top, arm, what='target top'):
    """
    Return where a target point is for `arm`, and which way it is likely out of reach.

    `top`: (x, y, z) of the point (the place target's top face; the grasp passes the
    object's centre and names it in `what`), m, pelvis frame. The direction comes
    from the REACH_* bounds; inside them it is not told.
    """
    x, y, z = (float(v) for v in top)
    where = f'{what} at pelvis ({x:.2f}, {y:.2f}, {z:.2f}) m'
    side = 1.0 if arm == 'left' else -1.0
    if x > REACH_FAR_X:
        return f'{where}: likely too far ahead (x > {REACH_FAR_X:.2f} m), step closer'
    if x < REACH_NEAR_X:
        return f'{where}: likely too close (x < {REACH_NEAR_X:.2f} m), step back'
    if side * y < -REACH_ACROSS_M:
        return (f'{where}: across the body from the {arm} arm, step sideways toward it '
                'or use the other hand')
    return f'{where}: which way it is out of reach is not known'


def verify_pose(cur, top, T_pinch_cam, k, size, aim=VERIFY_AIM, depth=VERIFY_DEPTH_M):
    """
    Return the pinch-frame Pose, `cur`'s orientation kept, whose camera sees `top` at `aim`.

    `cur`: the hand's pinch pose now; `top`: the expected top-face centre, both pelvis
    frame, m; `T_pinch_cam`: the camera's 4x4 pose in the pinch frame; `k`: its 3x3
    intrinsics, row-major; `size`: the image's (width, height), px; `aim`: (u, v)
    as fractions of the image (VERIFY_AIM); `depth`: m along the optical axis. Closed form: the
    camera is placed so that `top` is at that pixel and depth.
    """
    R = quat_to_rot(*pose_quat(cur))
    R_cam = R @ T_pinch_cam[:3, :3]
    w, h = size
    p_cam = np.array([(aim[0] * w - k[2]) * depth / k[0],
                      (aim[1] * h - k[5]) * depth / k[4], depth])
    cam = np.asarray(top, dtype=float) - R_cam @ p_cam
    pinch = cam - R @ T_pinch_cam[:3, 3]
    out = copy.deepcopy(cur)
    out.position.x, out.position.y, out.position.z = (float(v) for v in pinch)
    return out


def place_verdict(placed_top, target_top, height):
    """
    Return (whether the placed object rests on the target, what was measured).

    `placed_top`, `target_top`: (x, y, z) of the two top-face centres, one z-up frame
    (pelvis), m; `height`: the placed object's height (m), or None. On the target:
    its top within VERIFY_RISE_TOL_FRACTION of `height` from `height` above the
    target's (without `height`, at least VERIFY_MIN_RISE_M above). The horizontal
    offset is reported, not judged: the two centres come from different looks, and
    in the Blocks sim the look's offset read 26-46 mm where the ground truth was
    4-21 mm (4 places), while the height told the one block that landed beside its
    target (-74 mm, 50 expected).
    """
    d = np.asarray(placed_top, dtype=float) - np.asarray(target_top, dtype=float)
    off, rise = float(np.hypot(d[0], d[1])), float(d[2])
    text = (f'top {rise * 1000:+.0f} mm above the target\'s; centre {off * 1000:.0f} mm from '
            f'the target\'s as the look measures it (dx {d[0] * 1000:+.0f}, dy '
            f'{d[1] * 1000:+.0f} mm, pelvis)')
    if height is not None:
        if rise < height * 0.25:
            return False, (f'{text}, {height * 1000:.0f} mm expected '
                           '(lower: beside it, at table height)')
        if rise > height * (1.0 + VERIFY_RISE_TOL_FRACTION):
            # A released block cannot levitate above the tower; reading higher than expected
            # comes from head-vs-hand camera Z bias or pelvis tilt between detection and look.
            return None, (f'not verified: {text}, {height * 1000:.0f} mm expected '
                          '(higher: camera/pelvis offset)')
    elif rise < VERIFY_MIN_RISE_M:
        return False, f'{text}, at least {VERIFY_MIN_RISE_M * 1000:.0f} mm expected (beside it)'
    return True, text


def look_offsets(cur, pose):
    """
    Return (shift m, outward m, turn rad) of a look `pose` from the hand at `cur`, pelvis frame.

    `outward`: how much farther from the body's vertical axis the look is than the
    hand (negative: nearer); the quantities verify_tries bounds.
    """
    shift = float(np.linalg.norm(pose_xyz(pose) - pose_xyz(cur)))
    outward = float(np.hypot(pose.position.x, pose.position.y)
                    - np.hypot(cur.position.x, cur.position.y))
    return shift, outward, quat_geodesic(pose_quat(cur), pose_quat(pose))


def verify_tries(cur, straight, planned, aimed, max_shift=VERIFY_MAX_HAND_SHIFT_M,
                 max_tries=VERIFY_MAX_LOOKS, straight_shift=VERIFY_MAX_STRAIGHT_SHIFT_M,
                 max_lateral=None):
    """
    Return the verification looks to try, in order: [(kind, pinch Pose)], pelvis frame.

    `cur`: the hand after the release's climb; `straight`: the release orientation's
    pose over the placed object (verify_pose), first, reached straight from `cur`;
    `planned`: the look posture's orientation's pose; `aimed`: the aimed look's
    posture entries (x, y, z, qx, qy, qz, qw). The straight look first, then the
    others, nearest the body's vertical axis first (the least lean); the straight
    look within `straight_shift` of the hand and every other within `max_shift`,
    each no farther from that axis than the hand is now (VERIFY_MAX_OUTWARD_M) and
    turned at most VERIFY_MAX_TURN_RAD from the hand's orientation, at most
    `max_tries` in all; with `max_lateral` (m, None for no bound) also no more than
    that farther to the hand's side (|y|) than the hand is now. A look farther out
    leans the robot over a tower it has
    just leaned to build: in the Blocks sim a
    straight look 5 cm outward (the hand's distance from the axis 0.447 -> 0.466 m)
    after a second-level release brought the left ankle roll to its guard, and an
    aimed look 0.40 m to the side tipped the H1-2 onto its estop.
    """
    here = np.array([cur.position.x, cur.position.y, cur.position.z])
    reach = float(np.hypot(here[0], here[1])) + VERIFY_MAX_OUTWARD_M

    def ok(p, shift=max_shift):
        """Return whether pose `p` is near the hand, no lower, no farther out, hardly turned."""
        # SAFETY: no look takes the open fingers back down toward the placed object:
        # `cur` is the hand after the climb that cleared its top (retreat_climb)
        return (np.linalg.norm(pose_xyz(p) - here) <= shift
                and p.position.z >= here[2] - VERIFY_MIN_DROP_M
                and float(np.hypot(p.position.x, p.position.y)) <= reach
                and (max_lateral is None or abs(p.position.y) <= abs(here[1]) + max_lateral)
                and quat_geodesic(pose_quat(cur), pose_quat(p)) <= VERIFY_MAX_TURN_RAD)

    out = [('straight', straight)] if ok(straight, straight_shift) else []
    others = [('look posture', planned)] + [('aimed', posture_pose(p)) for p in aimed]
    near = [(k, p) for k, p in others if ok(p)]
    near.sort(key=lambda kp: float(np.hypot(kp[1].position.x, kp[1].position.y)))
    return (out + near)[:max_tries]


def place_result(done, placed, target, verdict):
    """
    Return (whether the goal succeeds, its result message).

    `done`: what the release and retreat did; `placed`: the placed object's name
    (or None); `verdict`: _verify_place's (on, text), or None when no look ran
    and no reason was given. Only an object seen off the target fails the goal;
    one not seen is "placed, not verified".
    """
    on, text = verdict or (None, 'not verified: no look ran')
    if on is False:
        return False, f'{done}; but {placed!r} is not on {target!r}: {text}'
    if on is None:
        return True, f'{done}; placed, {text}'
    return True, f'{done}; verified on {target!r}: {text}'


def tower_aim_shift(target_xy, support_xy):
    """
    Return the (dx, dy) m to move the aim off the target's top centre toward its support.

    `target_xy`, `support_xy`: the target's and its support's top centres (m, one
    frame), or support None. The shift is TOWER_AIM_FRACTION of the support's offset
    from the target, at most TOWER_AIM_MAX_SHIFT_M; zero without a support or with
    one farther than TOWER_SUPPORT_MAX_XY_M (not under the target).
    """
    if support_xy is None:
        return np.zeros(2)
    d = np.asarray(support_xy[:2], dtype=float) - np.asarray(target_xy[:2], dtype=float)
    n = float(np.linalg.norm(d))
    if n > TOWER_SUPPORT_MAX_XY_M:
        return np.zeros(2)
    shift = TOWER_AIM_FRACTION * d
    s = float(np.linalg.norm(shift))
    return shift if s <= TOWER_AIM_MAX_SHIFT_M else shift * (TOWER_AIM_MAX_SHIFT_M / s)


def holding_arm(requested, apertures, last_grasp_arm, closest):
    """
    Return (the arm that releases, why it was chosen).

    `requested`: the goal's arm, or None for auto; `apertures`: arm -> its
    Magpie gripper's opening (mm), None when unknown (a Dex3-1, or no state
    yet); `last_grasp_arm`: the hand of the node's last successful grasp, or
    None; `closest`: the hand closest to the place target.
    """
    if requested is not None:
        return requested, 'the goal names it'
    holding = [arm for arm in ARMS if grip_failure(apertures.get(arm)) is None]
    if len(holding) == 1:
        return holding[0], f'its gripper holds something ({apertures[holding[0]]:.1f} mm)'
    if last_grasp_arm is not None:
        return last_grasp_arm, "the node's last grasp used it"
    return closest, 'it is the closest to the place target'


class PlaceSkill(PlaceServo):
    """Provide /skill/place's execute callback to SkillsNode."""

    def _exec_place(self, gh):
        """
        Release the held object above goal.place_target; return the result.

        Goal fields (SkillPlace.action): arm '' or 'none' lets the skill find
        the holding hand (holding_arm); height 0 sets the object down, > 0
        drops it from the finger contact point that far above the target.
        PLACE_TARGET_FRAME is broadcast while the goal runs and dropped when it
        ends, however it ends.
        """
        try:
            return self._place(gh)
        finally:
            self.drop_tf(PLACE_TARGET_FRAME)

    def _place(self, gh):
        """Run the place goal's body (see _exec_place)."""
        goal = gh.request
        run = MotionRun(self, gh, SkillPlace, 'place')
        requested = self._validated_arm(goal)
        if requested is None and goal.arm.strip().lower() not in ('', 'none'):
            return run.abort(f'invalid arm {goal.arm!r}')
        place = goal.place_target
        if not place.strip():
            return run.abort('empty place_target')
        height = float(goal.height)
        if not math.isfinite(height) or height < 0.0:
            return run.abort(f'invalid height {goal.height!r}: metres above the target, >= 0')
        # built in the background while perception runs
        self._reach_model_start()

        if not run.phase('detect_place_target', 0.0):
            return run.result
        # Arms out of the head camera's view before the detection image, the
        # held object with them, unless the memory places the target outside
        # the head's image (clear_head_view). The skill has not moved the arm
        # yet, so a failure here leaves everything where it was.
        # SAFETY: a full hand goes straight, in short goals: from over the middle column the
        # planned way to 'prep' first swings it 10 cm toward the other hand, at 0.8 m/s
        full = any(self.object_memory.held_by(a) is not None for a in ARMS)
        use_pointing = bool(getattr(goal, 'use_pointing', False))
        # a target seen or placed moments ago is known better than the head sees it past the
        # hand, and the carry starts from here: no detour through 'prep'
        known = full and not use_pointing and self.object_memory.fresh(
            place, self.robot_now(), self.pelvis_in_world())[0] is not None
        if not known and not self.clear_head_view(place, gh, plan=not full):
            return run.abort("move to 'prep' before detection failed")

        def head():
            """Look with the head camera, unless a fresh memory entry stands in for it."""
            if known:
                return None, None, 'not asked, the memory is fresh'
            return self.detect_object_cloud(place, run, gh)
        if use_pointing:
            # /gemini_point's spots on the head image, back-projected, tried in order
            points, labels, err = self.detect_place_points(place, run, gh)
            if err:
                return run.abort(f'place target: {err}')
            seen_by = 'head camera, pointed'
            targets = [(pt, self._transform_pose(pose_at(pt), 'pelvis', self.world_frame), lbl)
                       for pt, lbl in zip(points, labels)]
        else:
            # the head camera, then the FREE hand's camera (aimed where the memory last
            # saw the target, else from its fixed look posture): the holding hand is not
            # re-aimed, which would swing the held object
            found, err = self.find_target(
                place, run, gh, self._free_arms(requested),
                head, fresh_ok=True)
            if err:
                return run.abort(f'place target: {err}')
            seen_by = {'head': 'head camera', 'memory': 'fresh memory'}.get(
                found.camera, f'{found.arm} hand camera')
            # (x, y, z_top), pelvis frame: from the cloud, or the fresh entry's top
            if found.obj_cloud is not None:
                top_p = top_face_centre(found.obj_cloud)
            else:
                top_p = self.memory_point_in_pelvis(replace(found.entry, point=found.entry.top))
                if top_p is None:
                    return run.abort(f'place target: TF {found.entry.frame} -> pelvis unavailable')
            top_w = self.pelvis_point_in_world(top_p, found.seen_from)
            targets = [(top_p, top_w, '')]
        top_p, top_w, _ = targets[0]
        self.publish_tf(approach_target_tf(
            self.world_frame if top_w is not None else 'pelvis',
            top_w if top_w is not None else pose_at(top_p),
            self.get_clock().now().to_msg(), child=PLACE_TARGET_FRAME))
        outcome = getattr(self, '_last_grasp_outcome', None)
        arm, why = holding_arm(
            requested, {a: self.gripper_aperture(a) for a in ARMS}
            if self.robot.hand == 'magpie' else {},
            outcome.arm if outcome is not None else None, self._closest_arm(top_p))
        mode = f'pointed ({len(targets)} spot(s))' if use_pointing else 'top face'
        self.get_logger().info(
            f'place: {place!r} (found by the {seen_by}) {mode} at pelvis '
            f'({top_p[0]:.3f}, {top_p[1]:.3f}, '
            f'{top_p[2]:.3f}), world anchor {"ok" if top_w is not None else "UNAVAILABLE"}; '
            f'releasing the {arm} hand ({why})')
        self._log_level_height(f'target top ({seen_by})', top_p)

        if not run.phase('place', 0.4):
            return run.result
        mine = outcome if outcome is not None and outcome.arm == arm else None
        frame = label = err = None
        for k, (top_p, top_w, spot) in enumerate(targets):
            if k > 0:
                self.get_logger().info(
                    f'place: trying pointed spot {k + 1}/{len(targets)}'
                    + (f' ({spot})' if spot else '')
                    + f' at pelvis ({top_p[0]:.3f}, {top_p[1]:.3f}, {top_p[2]:.3f})')
                self.publish_tf(approach_target_tf(
                    self.world_frame if top_w is not None else 'pelvis',
                    top_w if top_w is not None else pose_at(top_p),
                    self.get_clock().now().to_msg(), child=PLACE_TARGET_FRAME))
            # the target's own top, which the visual servo measures against (the aim may
            # be biased onto a support under it)
            self._servo_top_w = top_w
            aim_p, aim_w = self._tower_aim(place, top_p, top_w)
            frame, label, err = self._carry_to_release(
                run, gh, arm, place, aim_p, aim_w, height, mine)
            if err is None:
                if spot:
                    label = f'{spot}: {label}'
                break
            if (gh.is_cancel_requested or run.remaining() <= 0.0
                    or self.arm_halt_reason() is not None):
                break
        if err:
            return run.abort(err)

        if not run.phase('release', 0.9):
            return run.result
        held_mm = self.gripper_aperture(arm) if self.robot.hand == 'magpie' else None
        opened_at = self.robot_now()
        if not self.open_gripper(arm):
            # the hand still holds the object low over the target: lift it clear
            err = self._retreat(run, gh, arm, frame, None)
            return run.abort('gripper open failed' + (f'; retreat: {err}' if err else ''))
        height_held = mine.height if mine is not None else None
        # where the placed object's bottom centre is, from the hand at the opening
        bottom_w = self._placed_bottom(arm, mine)
        hang, approach_z = None, -1.0
        pinch = self._frame_pose_in_pelvis(self.robot.pinch_frames[arm])
        if pinch is not None:
            approach_z = float(quat_to_rot(*pose_quat(pinch))[2, 2])
        if bottom_w is not None:
            b = self._transform_pose(pose_at(bottom_w[0]), bottom_w[1], 'pelvis')
            if b is not None:
                self._log_level_height('held object bottom at the opening',
                                       (b.position.x, b.position.y, b.position.z))
                if pinch is not None:
                    hang = pinch.position.z - b.position.z
        climb = retreat_climb(height_held, hang, approach_z)
        bottom_w = self._landed_bottom(bottom_w, targets[k][1])
        placed = self._remember_release(arm, bottom_w, height_held)
        # the grasp this hand made is over
        if outcome is not None and outcome.arm == arm:
            self._last_grasp_outcome = None
        # published directly: run.phase would end the goal at the deadline, and the
        # object is already released
        run.feedback.phase, run.feedback.progress = 'retreat', 0.95
        gh.publish_feedback(run.feedback)
        verdict = {}

        self._log_balance('at the release')

        def verify(marginal_text):
            """Look at the placed object from above, between the climb and 'prep'."""
            if marginal_text is not None:
                verdict['result'] = (
                    None, f'not verified: the stance is marginal ({marginal_text})')
                return
            leg_fn = getattr(self, 'leg_balance', None)
            if leg_fn is not None:
                margin, joint, _ = leg_fn()
                if margin is not None and margin < VERIFY_MIN_LEG_MARGIN_RAD:
                    verdict['result'] = (
                        None, f'not verified: {joint} {margin:.3f} rad from its limit '
                              f'(under {VERIFY_MIN_LEG_MARGIN_RAD:.2f} rad)')
                    return
            verdict['result'] = self._verify_place(
                run, gh, arm, placed, place, top_p, top_w, height_held, bottom_w,
                release_top=getattr(self, '_release_top_p', None),
                guard=bool(self.get_parameter('place_look_guard').value))

        err = self._retreat(run, gh, arm, frame, opened_at, after_climb=verify, climb=climb,
                            held_mm=held_mm)
        done = (f'released the {arm} hand on {place!r} (found by the {seen_by}; {label}); '
                + (f'retreat failed: {err}' if err else 'retreated to prep'))
        result = verdict.get('result')
        if result is None and err:
            # the look never ran: say what stopped the retreat before it
            result = (None, f'not verified: {err}')
        ok, message = place_result(done, placed, place, result)
        return run.succeed(message) if ok else run.abort(message)

    def _remember_release(self, arm, bottom, height):
        """
        Write the object `arm` held to the memory where it was released; return its name.

        With `bottom` (_placed_bottom's) and `height`, the entry is its bottom centre
        with its top `height` above (pelvis up), which fresh() accepts as the next
        place's target; without them, the pinch point, a hint only.
        """
        top = None
        if bottom is not None and height is not None:
            point, frame = bottom
            b = (np.asarray(point, dtype=float) if frame == 'pelvis' else
                 self.memory_point_in_pelvis(SimpleNamespace(point=point, frame=frame)))
            if b is not None:
                t, m = b + [0.0, 0.0, height], b + [0.0, 0.0, 0.5 * height]
                ws = [self._transform_pose(pose_at(q), 'pelvis', frame) if frame != 'pelvis'
                      else pose_at(q) for q in (m, t)]
                if all(w is not None for w in ws):
                    mid, top = [(w.position.x, w.position.y, w.position.z) for w in ws]
                    return self.object_memory.release(
                        arm, mid, frame, self.robot_now(), self.pelvis_in_world(),
                        top=top, bottom=point)
        released = self.measured_frame_pose(self.robot.pinch_frames[arm])
        if released is None:
            return None
        w = self._transform_pose(released, 'pelvis', self.world_frame)
        p, f = (w, self.world_frame) if w is not None else (released, 'pelvis')
        return self.object_memory.release(
            arm, (p.position.x, p.position.y, p.position.z), f, self.robot_now(),
            self.pelvis_in_world())

    def _verify_move(self, run, gh, arm, kind, pose, label):
        """
        Move `arm`'s pinch frame to a verification try's `pose` (pelvis); return reached.

        Every try is a short move in free space above the table (within
        VERIFY_MAX_HAND_SHIFT_M), so it goes as short unplanned goals in a straight
        line, the orientation slerped (`kind` is for the log): planned, such a
        move was routed through a wide swing that leaned the robot onto its
        estop (Blocks sim, lc/g run 2: 7 cm asked, the path 25 cm out and 1.6 rad
        turned). The other arm stays where it is.
        """
        return self._straight_line_move(
            self.robot.pinch_frames[arm], pose, run, gh, DESCENT_STEP_M,
            LINEAR_APPROACH_SEG_RAD, DESCENT_STEP_SEC, APPROACH_LIN_TOL, APPROACH_ANG_TOL,
            label, target_w=self._transform_pose(pose, 'pelvis', self.world_frame))

    def _log_balance(self, when):
        """
        Log the legs' least margin now (SkillsBase.leg_balance); return (marginal, its text).

        `when` names the moment in the log ('at the release', 'after the climb'),
        so a run shows how the stance changed between them.
        """
        margin, joint, marginal = self.leg_balance()
        text = ('no fresh leg reading' if margin is None else
                f'{joint} {margin:.3f} rad from its limit')
        self.get_logger().info(f'place: legs {when}: {text}'
                               + (' (marginal)' if marginal else ''))
        return marginal, text

    def _log_level_height(self, what, point_p):
        """
        Log `what`'s height (m) in LEVEL_FRAME, the floor at 0 and +z up, from a pelvis point.

        So a run's log gives the target top's and the held object's believed heights
        on the same scale as the table's (Blocks: 0.85 m) and the blocks' known
        sides, to split the set-down gap's error between them. Nothing is logged
        without the TF (no level_odom).
        """
        p = self._transform_pose(pose_at(point_p), 'pelvis', LEVEL_FRAME)
        if p is not None:
            self.get_logger().info(f'place: {what} at {LEVEL_FRAME} z {p.position.z:.4f} m')

    def _placed_bottom(self, arm, outcome):
        """
        Return (the placed object's bottom-centre point, its frame) from the hand now, or None.

        The measured GraspGenX frame at the opening with the grasp's
        bottom_in_hand: the release's own accuracy (1-9 mm in the Blocks sim),
        better than a look's, anchored in the world frame when TF has it.
        """
        if outcome is None or outcome.bottom_in_hand is None:
            return None
        hand = self.measured_frame_pose(self.robot.grasp_frames[arm])
        if hand is None:
            return None
        p = (pose_to_matrix(hand) @ np.append(outcome.bottom_in_hand, 1.0))[:3]
        w = self._transform_pose(pose_at(p), 'pelvis', self.world_frame)
        if w is None:
            return tuple(float(v) for v in p), 'pelvis'
        return (w.position.x, w.position.y, w.position.z), self.world_frame

    def _landed_bottom(self, bottom, top_w):
        """
        Return `bottom` (_placed_bottom's) lowered onto the target's top face `top_w`.

        The hand opens a little above the target and the object drops onto it; without this
        the memory would keep it that much too high, and so would the next place on it.
        `top_w`: the top-face centre in the world frame (Pose) or None. A bottom below the
        top, or more than LANDING_MAX_DROP_M over it, is returned as it is.
        """
        top_p = None if top_w is None else self._world_point_in_pelvis(top_w)
        if bottom is None or bottom[1] != self.world_frame or top_p is None:
            return bottom
        b = self._transform_pose(pose_at(bottom[0]), self.world_frame, 'pelvis')
        if b is None or not 0.0 < b.position.z - float(top_p[2]) <= LANDING_MAX_DROP_M:
            return bottom
        w = self._transform_pose(pose_at((b.position.x, b.position.y, float(top_p[2]))),
                                 'pelvis', self.world_frame)
        return bottom if w is None else (
            (w.position.x, w.position.y, w.position.z), self.world_frame)

    def _remember_placed(self, name, arm, sight, bottom):
        """
        Write `name` to the memory from a verification sighting; return the Entry.

        Its height from the sighting's top; where it stands horizontally from
        `bottom` (_placed_bottom's), which the release knows better than a look
        from another pose (in the Blocks sim the look's centre erred by 2-3 cm),
        else the sighting's.
        """
        point = None
        if bottom is not None:
            point, frame = bottom
            if frame != 'pelvis':
                b = self._transform_pose(pose_at(point), frame, 'pelvis')
                point = None if b is None else (b.position.x, b.position.y, b.position.z)
        if point is None:
            return self.remember_seen(name, sight.obj_cloud, f'{arm}_hand', sight.scene,
                                      sight.seen_from)
        bottom_p = np.asarray(point, dtype=float)
        top_p = np.array([bottom_p[0], bottom_p[1], float(top_face_centre(sight.obj_cloud)[2])])
        mid_p = 0.5 * (bottom_p + top_p)
        ws = [self._transform_pose(pose_at(q), 'pelvis', self.world_frame)
              for q in (mid_p, top_p, bottom_p)]
        if all(w is not None for w in ws):
            xyz, f = [(w.position.x, w.position.y, w.position.z) for w in ws], self.world_frame
        else:
            xyz, f = [tuple(float(v) for v in q) for q in (mid_p, top_p, bottom_p)], 'pelvis'
        return self.object_memory.remember(name, xyz[0], f, self.robot_now(), f'{arm}_hand',
                                           self.pelvis_in_world(), top=xyz[1], bottom=xyz[2])

    def _verify_place(self, run, gh, arm, name, target, top_p, top_w, height, bottom=None,
                      release_top=None, guard=False):
        """
        Look at `name`, just placed on `target`, with `arm`'s camera; return (on, text).

        `on`: True on the target, False not on it, None not verified (`text` says
        why). Run after the release's climb, the hand open over the tower. The
        looks, in verify_tries' order, until one sees the object: straight up from
        the release, its orientation kept, to the pose that sees the expected top
        at VERIFY_AIM (verify_pose; looking from wherever the move stops); then the
        look posture's orientation and the aimed look's poses (look_aim.aimed_poses)
        within VERIFY_MAX_HAND_SHIFT_M of the hand, nearest the body first, each
        reach-checked and planned. Each look runs the looks' pipeline on one frame
        (hand_look._sight, with its edge refusals); none seeing it, or none within
        reach, leaves the place unverified. A
        sighting replaces the release point in the object memory with a hand-camera
        entry (its top included), which a following place onto it finds fresh; on
        the target, its horizontal position is the release's (`bottom`, from
        _placed_bottom, or None). `top_p`, `top_w`: the target's top face at
        detection, pelvis and world frame (None); `release_top`: the target's top
        in the pelvis frame as the release was aimed at it, or None.

        The verdict and the look's aim use `release_top` when given: the base takes
        no step between the release and the look, and over the climb the world
        anchor carried back into the pelvis frame slid 6-13 cm against the truth
        while the pelvis truly moved 2-3 cm (Blocks sim, pn/right_only-2 and -3:
        odometry under arm motion). Without it, `top_w` re-projected now.

        `guard` (the node's place_look_guard): no look goes more than
        VERIFY_MAX_LATERAL_M wider than the hand (verify_tries), and before each look
        after the first the legs' least margin is read (SkillsBase.leg_balance): under
        VERIFY_MIN_LEG_MARGIN_RAD, or no fresh reading, ends the looks, not verified.
        SAFETY: the balance guard judges only while an arm goal runs; between two looks
        (the frame wait and the pipeline) nothing stops a lean that grows.
        """
        if name is None:
            return None, 'not verified: the memory does not say what the hand held'
        if arm not in self.robot.look_postures:
            return None, f'not verified: the {arm} hand has no camera'
        target_now = top_p
        world_now = None
        if top_w is not None:
            world_now = self._transform_pose(top_w, self.world_frame, 'pelvis')
        fmt = (lambda v: 'none' if v is None else
               '(' + ', '.join(f'{float(x):.3f}' for x in v) + ')')
        self.get_logger().info(
            f'place: verification reference: detection top (pelvis then) {fmt(top_p)}; '
            f'release top (pelvis at the carry) {fmt(release_top)}; world top '
            f'{fmt(None if top_w is None else pose_xyz(top_w))} in {self.world_frame}, '
            f'in the pelvis now (TF latest) '
            f'{fmt(None if world_now is None else pose_xyz(world_now))}')
        if release_top is not None:
            target_now = np.asarray(release_top, dtype=float)
        elif top_w is not None:
            p = world_now
            if p is None:
                return None, f'not verified: {self.world_frame} -> pelvis TF lost'
            target_now = np.array([p.position.x, p.position.y, p.position.z])
        expected = np.asarray(target_now, dtype=float) + [
            0.0, 0.0, height if height is not None else VERIFY_DEFAULT_HEIGHT_M]
        model, why = self._camera_model(arm)
        frame = self.robot.pinch_frames[arm]
        cur = self._frame_pose_in_pelvis(frame)
        if model is None or cur is None:
            return None, f'not verified: {why or f"no pose of {frame}"}'
        cams = {arm: model}
        aimed = [pose for _, pose, _ in aimed_poses(
            expected - [0.0, 0.0, LOOK_HALF_SIZE_M], LOOK_HALF_SIZE_M,
            self.robot.look_aim_ladder, cams, LOOK_MIN_DEPTH_M)] \
            if self.robot.look_aim_ladder else []
        q = self.robot.look_postures[arm][3:]
        look_q = Pose(orientation=Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]),
                                             w=float(q[3])))
        straight = verify_pose(cur, expected, *model)
        tries = verify_tries(cur, straight, verify_pose(look_q, expected, *model), aimed,
                             max_lateral=VERIFY_MAX_LATERAL_M if guard else None)
        sight, why, stopped = None, 'no look within reach of the hand', False
        if not tries or tries[0][0] != 'straight':
            # what verify_tries refused the straight look for, to tell the limits apart
            shift, outward, turn = look_offsets(cur, straight)
            wider = abs(straight.position.y) - abs(cur.position.y)
            why = (f'no look within reach of the hand (the straight look: '
                   f'{shift * 100:.0f} cm from the hand, {outward * 100:+.0f} cm out, '
                   f'{wider * 100:+.0f} cm wider, turned {turn:.2f} rad)') if not tries else why
            self.get_logger().info(
                f'place: the straight verification look is refused: {shift * 100:.0f} cm '
                f'from the hand (at most {VERIFY_MAX_STRAIGHT_SHIFT_M * 100:.0f}), '
                f'{outward * 100:+.0f} cm farther from the body (at most '
                f'{VERIFY_MAX_OUTWARD_M * 100:.0f}), {wider * 100:+.0f} cm wider'
                + (f' (at most {VERIFY_MAX_LATERAL_M * 100:.0f})' if guard else '')
                + f', turned {turn:.2f} rad (at most {VERIFY_MAX_TURN_RAD:.2f})')
        for i, (kind, pose) in enumerate(tries):
            if gh.is_cancel_requested or self.arm_halt_reason() is not None:
                break
            label = f'verification look {i + 1}/{len(tries)} ({kind})'
            if guard and i > 0:
                margin, joint, _ = self.leg_balance()
                if margin is None or margin < VERIFY_MIN_LEG_MARGIN_RAD:
                    legs = ('no fresh leg reading' if margin is None else
                            f'{joint} {margin:.3f} rad from its limit')
                    self.get_logger().warn(f'place: {label} not made: {legs} (under '
                                           f'{VERIFY_MIN_LEG_MARGIN_RAD:.2f} rad)')
                    return None, (f'not verified: looks stopped, {legs} (under '
                                  f'{VERIFY_MIN_LEG_MARGIN_RAD:.2f} rad)')
            if kind != 'straight' and self.reach_check(
                    self.robot.pinch_frames[arm], [(pose, label, AIM_REACH_TOL, False)], None):
                why = f'{label}: the reach model refuses it'
                continue
            if not self._verify_move(run, gh, arm, kind, pose, label):
                halt = self.arm_halt_reason() or self.balance_halt_reason()
                if halt is not None or gh.is_cancel_requested:
                    return None, f'not verified: the move to look failed ({halt or "canceled"})'
                # looking once more from where it stopped, then no further look: a
                # move the balance guard stopped is retracted and returns as one
                # that fell short, and another reach would lean the robot again
                self.get_logger().warn(f'place: {label} stopped short; looking from there, '
                                       'and no further')
                stopped = True
            self.get_clock().sleep_for(RclpyDuration(seconds=LOOK_SETTLE_SEC))
            after = stamp_tuple(self.get_clock().now().to_msg())
            hand_frame = self._wait_frame(arm, after)
            if hand_frame is None:
                why = f'{label}: no hand-camera frame'
                if stopped:
                    break
                continue
            sight, seen = self._sight(name, arm, hand_frame, after, gh, ref=expected)
            if sight is not None:
                break
            why = f'{label}: {seen}'
            if stopped:
                break
        if sight is None:
            return None, f'not verified: the {arm} hand camera did not see {name!r} ({why})'
        seen_top = top_face_centre(sight.obj_cloud)
        off = float(np.hypot(*(np.asarray(seen_top[:2]) - np.asarray(target_now[:2]))))
        expected_top = float(target_now[2]) + (height if height is not None
                                               else VERIFY_DEFAULT_HEIGHT_M)
        if off > VERIFY_MAX_SIGHT_OFFSET_M and float(seen_top[2]) > expected_top:
            self.get_logger().warn(
                f'place: the look saw {name!r} {off * 1000:.0f} mm from where it was released '
                f'(top at pelvis ({seen_top[0]:.3f}, {seen_top[1]:.3f}, {seen_top[2]:.3f})); '
                'not judging it')
            return None, (f'not verified: the look put {name!r} {off * 1000:.0f} mm from '
                          'where it was released, beyond what a look errs by')
        self.get_logger().info(
            f'place: verification sighting top (pelvis) ({seen_top[0]:.3f}, {seen_top[1]:.3f}, '
            f'{seen_top[2]:.3f}) against the reference ({target_now[0]:.3f}, '
            f'{target_now[1]:.3f}, {target_now[2]:.3f})')
        on, text = place_verdict(seen_top, target_now, height)
        self._remember_placed(name, arm, sight, bottom if on else None)
        self.get_logger().info(f'place: verification of {name!r} on {target!r}: '
                               f'{"on it" if on else "NOT on it"}: {text}')
        return on, text

    def _above(self, pose_p, dz, anchored):
        """
        Return (`pose_p` raised `dz` m, the same in self.world_frame or None).

        Up is the pelvis's +Z, and the raised pose is anchored after: the
        world frame's +Z may point anywhere (FAST-LIO's camera_init is upside
        down on the H1-2). Without `anchored`, or the TF, the second is None.
        """
        up_p = raised(pose_p, dz)
        return up_p, (self._transform_pose(up_p, 'pelvis', self.world_frame)
                      if anchored else None)

    def _free_arms(self, requested):
        """
        Return the arms whose hand may look for the place target: every arm but the holding one.

        The holding hand is the requested one, else the one whose gripper holds
        something, else the hand of the node's last grasp (holding_arm); with
        none of those known, neither looks: a looking hand opens, and the
        holding one would drop what it holds. A hand the object memory says
        holds something never looks.
        """
        outcome = getattr(self, '_last_grasp_outcome', None)
        holder, _ = holding_arm(
            requested, {a: self.gripper_aperture(a) for a in ARMS}
            if self.robot.hand == 'magpie' else {},
            outcome.arm if outcome is not None else None, None)
        if holder is None:
            return []
        return [a for a in ARMS
                if a != holder and self.object_memory.held_by(a) is None]

    def _log_release_trace(self, arm, opened_at, climb_at):
        """
        Log `arm`'s gripper states from the open through RELEASE_TRACE_SEC into the climb.

        `opened_at`, `climb_at`: robot time (s) of the open command and the climb's start;
        each state is given as its arrival after the open (s) and its aperture (mm).
        """
        trace = self.gripper_trace(arm, opened_at, climb_at + RELEASE_TRACE_SEC)
        self.get_logger().info(
            f'place: gripper {arm} states from the open (climb at +{climb_at - opened_at:.2f}s): '
            + (', '.join(f'+{t - opened_at:.2f}s {mm:.1f}mm' for t, mm in trace) or 'none'))

    def _retreat(self, run, gh, arm, frame, opened_at, after_climb=None, climb=None,
                 held_mm=None):
        """
        Climb `frame` up, look, then the hand to 'prep'; return why not, or None.

        `opened_at`: robot time the gripper was told to open, or None when it
        did not open (the climb then lifts what it holds). With a Magpie the
        hand does not move until SkillsBase.gripper_released sees states after
        `opened_at` read open past `held_mm` (the released object's width, mm,
        or None), and stays at the release pose when they do not. Skipped while the arms
        are halted. The climb (RETREAT_MIN_CLIMB_M, orientation kept) comes first, then
        the legs' margin is read (SkillsBase.leg_balance). `after_climb(marginal)`:
        called after the climb, before 'prep' (the verification look), with the
        stance's text when it is marginal (the look is then not made) or None.
        Whatever it does, the releasing hand then goes to its prep pose straight
        (unplanned, position and orientation interpolated; in
        RETREAT_MARGINAL_STEP_M goals with a marginal stance), then the arms to
        'prep' (planned, the other arm's move), so the hand is never left over
        the tower.
        """
        halt = self.arm_halt_reason()
        if halt is not None:
            return f'arm halted: {halt}'
        if opened_at is not None and self.robot.hand == 'magpie':
            # SAFETY: the hand does not move after a release until gripper states that
            # arrived after the open command read the fingers open past the released
            # object (and not closing); otherwise it stays at the release pose, since
            # any move with the fingers on the object drags it and the tower under it.
            # The open service's own reply is not a reading: it answers before the
            # fingers move.
            released, width = self.gripper_released(arm, opened_at, held_mm)
            if not released:
                return ('the gripper did not read open ('
                        + ('no state' if width is None else f'{width:.1f} mm')
                        + '); the hand stays at the release pose')
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            return f'no pose of {frame}'
        # SAFETY: while the open fingers are below the released object's top, the
        # hand only climbs straight up, its orientation kept: a turn or a sideways
        # move from there sweeps the pads through the object (Blocks sim,
        # b3/side_tower-3: a 4 cm climb, then the turn toward 'prep' tipped the tower)
        dz = RETREAT_UNKNOWN_CLIMB_M if climb is None else climb
        up_p, up_w = self._above(cur, dz, True)
        climb_at = self.robot_now()
        climbed = self._straight_line_move(
            frame, up_p, run, gh, DESCENT_STEP_M,
            LINEAR_APPROACH_SEG_RAD, DESCENT_STEP_SEC, APPROACH_LIN_TOL,
            APPROACH_ANG_TOL, 'climb after the release', target_w=up_w)
        if opened_at is not None and self.robot.hand == 'magpie':
            self._log_release_trace(arm, opened_at, climb_at)
        if not climbed:
            return f'the climb of {dz * 100:.0f}cm stopped short'
        # SAFETY: with the legs near their limits (or no fresh reading) the look's
        # reach may tip the robot, so none is made; the hand goes in toward prep in
        # short goals the balance guard lets run while it warns
        marginal, text = self._log_balance('after the climb')
        if after_climb is not None:
            after_climb(text if marginal else None)
        # The releasing hand goes to its prep pose straight, in short unplanned goals:
        # from above the tower that is a short move in free space, which the planner
        # routed through wide swings that lean the robot (Blocks sim, lc/g run 2).
        # The planned posture move after it only brings the other arm to prep.
        p = self.robot.prep_posture[arm]
        prep = Pose(position=Point(x=float(p[0]), y=float(p[1]), z=float(p[2])),
                    orientation=Quaternion(x=float(p[3]), y=float(p[4]), z=float(p[5]),
                                           w=float(p[6])))
        if not self._straight_line_move(
                self.robot.pinch_frames[arm], prep, run, gh,
                RETREAT_MARGINAL_STEP_M if marginal else LINEAR_APPROACH_SEG_M,
                LINEAR_APPROACH_SEG_RAD, LINEAR_APPROACH_SEG_SEC, RETREAT_PREP_LIN_TOL,
                RETREAT_PREP_ANG_TOL, f"the {arm} hand to 'prep'"):
            return f"the {arm} hand's move to 'prep' stopped short"
        if not self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh):
            return "the move to 'prep' failed"
        return None

    def _support_top(self, place, top_p):
        """
        Return the pelvis-frame top centre of the remembered block `place` stands on, or None.

        `top_p`: the target's top centre (pelvis). The support is the remembered
        object (not `place`, not held) whose top lies within TOWER_SUPPORT_MAX_XY_M
        horizontally and TOWER_SUPPORT_DZ_M below; the nearest when several do.
        """
        best, best_d = None, None
        key = ' '.join(str(place).lower().split())
        for e in self.object_memory.with_top():
            if ' '.join(e.name.lower().split()) == key:
                continue
            q = self.memory_point_in_pelvis(e, e.top)
            if q is None:
                continue
            dz = float(top_p[2] - q[2])
            dxy = float(np.hypot(q[0] - top_p[0], q[1] - top_p[1]))
            if (TOWER_SUPPORT_DZ_M[0] <= dz <= TOWER_SUPPORT_DZ_M[1]
                    and dxy <= TOWER_SUPPORT_MAX_XY_M and (best_d is None or dxy < best_d)):
                best, best_d = (e.name, q), dxy
        return best

    def _tower_aim(self, place, top_p, top_w):
        """
        Return the release's aim (pelvis, world pose or None): the top biased onto its support.

        With a remembered support under the target (_support_top), the aim moves
        tower_aim_shift toward the support's centre, so the blocks above it keep
        their centre of mass over it; otherwise it is the target's top unchanged.
        """
        self._tower_shift = None
        support = self._support_top(place, top_p)
        if support is None:
            return top_p, top_w
        name, q = support
        shift = tower_aim_shift(top_p, q)
        self._tower_shift = shift
        aim_p = np.asarray(top_p, dtype=float) + [shift[0], shift[1], 0.0]
        aim_w = None
        if top_w is not None:
            aim_w = self._transform_pose(pose_at(aim_p), 'pelvis', self.world_frame)
            if aim_w is None:
                return top_p, top_w
        self.get_logger().info(
            f'place: {place!r} stands {np.hypot(q[0] - top_p[0], q[1] - top_p[1]) * 100:.1f}cm '
            f'off {name!r}; the aim moves ({shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}) cm '
            'toward its centre (pelvis)')
        return aim_p, aim_w

    def _carry_to_release(self, run, gh, arm, place, top_p, top_w, height, outcome):
        """
        Move `arm`'s hand to the first release pose it reaches; return (frame, label, None).

        `frame` is the one moved there; (None, None, reason) when none is
        reached, on a cancel, the timeout or an arm halt. `top_p`: the place
        point in the pelvis frame at detection; `top_w`: the same in
        self.world_frame, or None without a world anchor; `height`: the goal's
        (0: set down); `outcome`: the GraspOutcome of this hand's last grasp,
        or None.
        """
        frames = {PINCH: self.robot.pinch_frames[arm], GRASP: self.robot.grasp_frames[arm]}
        self._release_top_p = None
        hand = self._frame_pose_in_pelvis(frames[PINCH])
        if hand is None:
            self.get_logger().warn(
                f'place: no TF for {frames[PINCH]}; not trying its current orientation')
        hand_quat = None if hand is None else pose_quat(hand)
        contact_in_grasp = None
        if outcome is not None:
            T_off = self._pinch_frame_offset(arm)
            if T_off is None:
                self.get_logger().warn(
                    f'place: no TF {frames[GRASP]} -> {frames[PINCH]}; not trying the '
                    'orientation of the grasp')
            else:
                contact_in_grasp = T_off[:3, 3]
        self._log_carry_start(arm, outcome, contact_in_grasp, frames[GRASP])
        tried = 0
        # the count of candidates depends on which inputs are known, not on their values
        bottom = outcome.bottom_in_hand if outcome is not None else None
        if height <= 0.0 and bottom is None:
            self.get_logger().warn(
                f"place: the held object's bottom is unknown; releasing the contact point "
                f'{SET_DOWN_FALLBACK_M * 100:.0f}cm above {place!r}, the object drops from there')
        # the held cube's side, for the flipped set-down poses (place_reoriented_releases)
        flip = (getattr(outcome, 'height', None)
                if getattr(self, 'reoriented_releases_on', lambda: False)() else None)
        n = len(release_candidates(top_p, height, hand_quat, (0.0, 0.0, 0.0, 1.0),
                                   contact_in_grasp, bottom, flip))

        def poses(i, shift=(0.0, 0.0)):
            """
            Return candidate i's (kind, pose_p, label, pose_w, pre_p, pre_w), or an error.

            `shift`: m (dx, dy) of a base step the pelvis is assumed to have made
            (step_search): the target is seen that much nearer.
            """
            # the world-anchored place point and grasp where the pelvis is now
            top_now = top_p
            if top_w is not None:
                p = self._transform_pose(top_w, self.world_frame, 'pelvis')
                if p is None:
                    return f'{self.world_frame} -> pelvis TF lost before the place'
                top_now = np.array([p.position.x, p.position.y, p.position.z])
            sx, sy = shift[0], shift[1]
            syaw = shift[2] if len(shift) > 2 else 0.0
            top_now = np.asarray(top_now, dtype=float) - [sx, sy, 0.0]
            if syaw:
                c, s = math.cos(-syaw), math.sin(-syaw)
                top_now = np.array([c * top_now[0] - s * top_now[1],
                                    s * top_now[0] + c * top_now[1], top_now[2]])
            if sx == 0.0 and sy == 0.0 and syaw == 0.0:
                # the target as this carry aims at it, for the verification's verdict
                self._release_top_p = top_now
            grasp_quat = None
            if contact_in_grasp is not None:
                g = self._transform_pose(outcome.pose, outcome.frame, 'pelvis')
                if g is None:
                    return f'{outcome.frame} -> pelvis TF lost before the place'
                grasp_quat = pose_quat(g)
            kind, pose_p, label = release_candidates(
                top_now, height, hand_quat, grasp_quat, contact_in_grasp, bottom, flip)[i]
            pose_w = (self._transform_pose(pose_p, 'pelvis', self.world_frame)
                      if top_w is not None else None)
            pre_p, pre_w = self._above(pose_p, PRE_RELEASE_CLEARANCE_M, pose_w is not None)
            return kind, pose_p, label, pose_w, pre_p, pre_w

        def assess(i, shift=(0.0, 0.0), orders=CARRY_ORDERS, log=True):
            """Return (ReachResult or None, carry order) of candidate i's best carry."""
            got = poses(i, shift)
            if isinstance(got, str):
                return SimpleNamespace(why=got, residual=None, margin=None), CARRY_ORDERS[0]
            kind, pose_p, label, _, pre_p, _ = got
            cur = self._frame_pose_in_pelvis(frames[kind])
            best = None
            for order in orders if cur is not None else orders[:1]:
                # as the pelvis sees them once the reach has leaned it (the grasp's
                # allowance, RobotProfile.reach_lean): the carry chases the
                # world-anchored poses while the robot leans back and turns toward the arm
                wps = (carry_waypoints(cur, pre_p, pose_p, order) if cur is not None else
                       [(pre_p, 'pre-release pose', (APPROACH_LIN_TOL, APPROACH_ANG_TOL),
                         False),
                        (pose_p, 'release pose', (RELEASE_LIN_TOL, SERVO_ANG_TOL), False)])
                r = self.reach_assess(frames[kind], leaned(
                    wps, lean_transform(self.robot.reach_lean, arm), start='pre-release pose'),
                    None, carry_margin_at(wps))
                if r is None:
                    return None, order
                if r.why is None and (best is None or best[0].why is not None
                                      or (r.margin or 0.0) > (best[0].margin or 0.0)):
                    best = (r, order)
                elif best is None or (best[0].why is not None and r.residual is not None and (
                        best[0].residual is None or r.residual[0] < best[0].residual[0])):
                    best = (r, order)
                if r.why is None and (r.margin or 0.0) >= MARGIN_ENOUGH_RAD:
                    break
            if not log:
                return best
            if best[0].why is not None:
                self.get_logger().info(f'place: skipping {label}: {best[0].why}')
            else:
                self.get_logger().info(
                    f'place: {label} reachable turning the hand '
                    f'{best[1].replace("turn ", "")}, {best[0].margin or 0.0:.2f} rad from the '
                    f'{best[0].joint} limit')
            return best

        # the candidates on the reach model, most joint margin at the release and
        # along the carry first (a wrist at its limit stops the straight carry short)
        orders = {}

        def assess_i(i):
            """Return candidate i's ReachResult for pick_by_margin, keeping its order."""
            r, orders[i] = assess(i)
            return r

        if flip:
            # every candidate is checked; those with MARGIN_ENOUGH_RAD go first, nearest the
            # arm policy's training goals first (by margin without the pool)
            dist = {}

            def key(i, r):
                """Rank a passing candidate: enough margin, then pool distance, then margin."""
                if i not in dist:
                    dist[i] = self._pool_distance(arm, poses(i))
                return release_rank(r.margin, dist[i])

            ranked, results = pick_by_margin(assess_i, n, enough=float('inf'), want=n, key=key)
            self._log_flips(poses, results, dist, n)
            self._release_dist = dist
        else:
            ranked, results = pick_by_margin(assess_i, n)
        if ranked is None:
            # the check cannot run: the candidates go unchecked, in their order
            ranked = list(range(n))
        at_limit = [i for i in ranked if results.get(i) is not None
                    and results[i].margin is not None
                    and results[i].margin < RELEASE_MARGIN_FLOOR_RAD]
        # the candidates reached only at a joint limit are kept as last resorts: those
        # at the limit only on the descent first (the transit has margin), then those
        # pinned on the way there; each by its margin
        where = {i: self._limit_where(i, poses, frames, orders, arm) for i in at_limit}
        for i in at_limit:
            self.get_logger().info(
                f'place: candidate {i} reaches only at a joint limit: {results[i].joint} '
                f'{results[i].margin:.3f} rad from it, {where[i]}; kept as a last resort')
        at_limit = last_resort_order(at_limit, where, {i: results[i].margin for i in at_limit})
        kinds = {i: 'at a joint limit' if i in at_limit else 'with margin' for i in ranked}
        servo = None
        if getattr(self, 'visual_servoing_on', lambda: False)() and height <= 0.0:
            def servo(frame_, release_):
                """Return the release corrected on the free hand's camera, or None."""
                return self._place_servo(run, gh, arm, place, frame_, release_,
                                         getattr(self, '_servo_top_w', None))
        pair = None
        if bool(self.get_parameter('place_pair_correction').value) and height <= 0.0:
            def pair():
                """Return the pair correction (dx, dy) m, pelvis frame, or None."""
                return self._pair_correction(arm, place, run, gh)
        ranked = [i for i in ranked if i not in at_limit] + at_limit
        planned_fallback = False
        if not ranked and results and hasattr(self, 'move_frame_to'):
            # Every straight-line carry from 'prep' failed IK (typically wrist pitch pinned
            # along transit 2/8 from 'prep' to a steep top-down orientation). Check whether
            # [pre-release, descent] itself is reachable so a 7-DOF OMPL plan to pre-release
            # can unwind the arm before the straight unplanned descent.
            fb = []
            for i in range(n):
                got = poses(i)
                if isinstance(got, str):
                    continue
                kind, pose_p, label, _, pre_p, _ = got
                wps = carry_waypoints(pre_p, pre_p, pose_p, CARRY_ORDERS[0])
                r = self.reach_assess(
                    frames[kind],
                    leaned(wps, lean_transform(self.robot.reach_lean, arm),
                           start='pre-release pose'),
                    None, carry_margin_at(wps))
                if (r is not None and r.why is None
                        and (r.margin or 0.0) >= RELEASE_MARGIN_FLOOR_RAD):
                    fb.append((-(r.margin or 0.0), i, r.margin or 0.0, r.joint))
            if fb:
                fb.sort()
                ranked = [i for _, i, _, _ in fb]
                planned_fallback = True
                for _, i, m, j in fb:
                    kinds[i] = 'planned carry'
                    self.get_logger().info(
                        f'place: candidate {i} reachable via planned carry to pre-release '
                        f'({m:.2f} rad from the {j} limit)')
        skipped = sum(1 for r in results.values() if r.why is not None)
        for i in ranked:
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, None, 'canceled or timed out during the place'
            halt = self.arm_halt_reason()
            if halt is not None:
                return None, None, f'arm halted during the place: {halt}'
            got = poses(i)
            if isinstance(got, str):
                return None, None, got
            kind, pose_p, label, pose_w, pre_p, pre_w = got
            frame, order = frames[kind], orders.get(i, CARRY_ORDERS[0])
            self.publish_tf(approach_target_tf(
                self.world_frame if pose_w is not None else 'pelvis',
                pose_w if pose_w is not None else pose_p,
                self.get_clock().now().to_msg(), child=PLACE_TARGET_FRAME))
            r_i = results.get(i)
            d_i = getattr(self, '_release_dist', {}).get(i) if flip else None
            self.get_logger().info(
                f'place: the IK reaches the release pose ({label}, the carry turning the '
                f'hand {order.replace("turn ", "")}); moving {frame} there'
                + (f'; chosen with {r_i.margin:.3f} rad of margin ({r_i.joint})'
                   if flip and r_i is not None and r_i.margin is not None else '')
                + (f', {d_i:.3f} from the nearest training goal' if d_i is not None else ''))
            tried += 1
            reached = self._reach_release(
                run, gh, frame, (pre_p, pre_w), (pose_p, pose_w), label, order,
                **({'correct': pair} if pair else {}),
                **({'servo': servo} if servo else {}),
                **({'planned_carry': True} if planned_fallback else {}))
            if reached:
                return frame, f'{label}, {kinds.get(i, "unchecked")}', None
            if reached is None and kinds.get(i) == 'at a joint limit' \
                    and self.arm_halt_reason() is None and self.balance_halt_reason() is None:
                # a carry pinned at the limit the reach model foresaw: back along the
                # route it came, the object still held, then the next last resort
                self.get_logger().warn(f'place: the carry ({label}) stopped short at its '
                                       'joint limit; backing along its route')
                if self._retrace(frame, run, gh):
                    continue
            if reached is None:
                halt = self.arm_halt_reason()
                return None, None, (
                    f'the carry to the release pose ({label}) stopped short'
                    + (f' ({halt})' if halt else ' (the arm, or the balance guard, stopped it)')
                    + f'; the {arm} hand still holds the object')
        halt = self.arm_halt_reason()
        if halt is not None:
            return None, None, f'arm halted during the place: {halt}'
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, None, 'canceled or timed out during the place'
        # the base step that would make one reachable (step_search), from the two
        # candidates nearest to passing: those reached at a joint limit by margin, then
        # the IK's refusals by shortfall, each with its best carry order
        near = sorted(results, key=lambda i: (
            results[i].why is not None,
            -(results[i].margin or 0.0) if results[i].why is None else
            (results[i].residual[0] if results[i].residual is not None else 1.0)))[:2]

        def step_assess(D):
            """Return (passed, margin, why) of the nearest candidates with the pelvis at D."""
            best = (False, None, 'not reachable')
            for i in near:
                dyaw = math.atan2(D[1, 0], D[0, 0])
                got = assess(i, (D[0, 3], D[1, 3], dyaw),
                             (orders.get(i, CARRY_ORDERS[0]),), False)
                r = got[0] if got is not None else None
                if r is None:
                    continue
                if r.why is None and (r.margin or 0.0) >= RELEASE_MARGIN_FLOOR_RAD:
                    return True, r.margin, None
                why = (r.why if r.why is not None else
                       f'{r.joint} {r.margin or 0.0:.3f} rad from its limit')
                if best[1] is None and r.why is None:
                    best = (False, r.margin, why)
                elif best[2] == 'not reachable':
                    best = (False, best[1], why)
            return best

        verdict = search_step(step_assess, RELEASE_MARGIN_FLOOR_RAD) if near else None
        if verdict is not None and verdict.phrase:
            step = f'; {verdict.phrase}'
        else:
            step = ('; no step toward it is known to help: the IK stops short on the '
                    "carry's way there or only reaches at a joint limit, not at the release"
                    + (f' (from every step tried: {verdict.reason})'
                       if verdict is not None and verdict.reason else ''))
        if verdict is not None:
            self.get_logger().info(
                f'place: step search: {verdict.phrase or "no step"} after '
                f'{verdict.assessed} assessment(s)')
        return None, None, (
            f'no release pose above {place!r} is reachable for the {arm} hand, which still '
            f'holds the object ({skipped} the IK does not reach or reaches only at a joint '
            f'limit, {tried} the arm stopped short of); ' + reach_hint(top_p, arm) + step)

    def _log_carry_start(self, arm, outcome, contact_in_grasp, grasp_frame):
        """
        Log, at INFO, the grasp in use and the arm's joints at the carry's start.

        So a place's reach can be re-assessed offline from its log: the grasp
        frame's pose in the pelvis frame (now and as grasped), bottom_in_hand,
        the pinch point in the grasp frame, the object's height, and the arm's
        joint positions (rad).
        """
        def xyzq(p):
            """Return a Pose as 'x y z | qx qy qz qw' text."""
            return ('none' if p is None else
                    ' '.join(f'{v:.4f}' for v in pose_xyz(p)) + ' | '
                    + ' '.join(f'{v:.4f}' for v in pose_quat(p)))
        g = (None if outcome is None else
             self._transform_pose(outcome.pose, outcome.frame, 'pelvis'))
        vec = (lambda v: 'none' if v is None else
               '(' + ', '.join(f'{float(x):.4f}' for x in v) + ')')
        self.get_logger().info(
            f'place: carry start ({arm}): grasp as grasped (pelvis) {xyzq(g)}; '
            f'{grasp_frame} now {xyzq(self._frame_pose_in_pelvis(grasp_frame))}; '
            f'bottom_in_hand {vec(None if outcome is None else outcome.bottom_in_hand)}; '
            f'pinch in grasp {vec(contact_in_grasp)}; height '
            + ('none' if outcome is None or outcome.height is None else
               f'{outcome.height:.4f}'))
        js = self.latest_joint_state()
        if js is not None:
            joints = [(n, q) for n, q in zip(js.name, js.position)
                      if n.startswith(arm)
                      and any(k in n for k in ('shoulder', 'elbow', 'wrist'))]
            self.get_logger().info(f'place: carry start ({arm}) joints: ' + ', '.join(
                f'{n} {q:+.4f}' for n, q in joints))

    def _pool_distance(self, arm, got):
        """
        Return a candidate's distance from the arm policy's training goals, or None.

        `got`: poses()'s entry (kind, pose_p, ...). The candidate's pinch pose in the
        stance frame against goal_pool.GoalPool.distance; None without the pool, the
        stance frame on TF or the hand's grasp -> pinch offset.
        """
        if isinstance(got, str):
            return None
        pool = self._goal_pool()
        if pool is None:
            return None
        kind, pose_p = got[0], got[1]
        T = pose_to_matrix(pose_p)
        if kind == GRASP:
            T_off = self._pinch_frame_offset(arm)
            if T_off is None:
                return None
            T = T @ T_off
        stance = self._transform_pose(matrix_to_pose(T), 'pelvis', STANCE_FRAME)
        if stance is None:
            return None
        return pool.distance(arm, pose_xyz(stance), pose_quat(stance))

    def _goal_pool(self):
        """
        Return lmg_deploy's GoalPool for this robot, read once; None when it is unavailable.

        Read from lmg_deploy's installed policy folder (goal_pool.load_pool_files) with the
        wrist -> pinch transforms from TF; a failure is logged once and gives None.
        """
        if getattr(self, '_goal_pool_cache', None) is None:
            try:
                from ament_index_python.packages import get_package_share_directory
                wrists, rows, standing = load_pool_files(
                    get_package_share_directory('lmg_deploy'), self.robot.name)
                offsets = {}
                for a in ARMS:
                    o = self._transform_pose(Pose(orientation=Quaternion(w=1.0)),
                                             self.robot.pinch_frames[a], wrists[a])
                    if o is None:
                        raise LookupError(f'TF {self.robot.pinch_frames[a]} -> {wrists[a]}')
                    offsets[a] = pose_to_matrix(o)
                self._goal_pool_cache = GoalPool(rows, standing, offsets)
            except Exception as e:  # noqa: BLE001 - without the pool the margin ranks alone
                self.get_logger().warn(
                    f"place: the arm policy's goal pool is unavailable ({type(e).__name__}: "
                    f'{e}); ranking the release poses by margin alone')
                self._goal_pool_cache = False
        return self._goal_pool_cache or None

    def _log_flips(self, poses, results, dist, n):
        """
        Log how many flipped set-down poses passed the reach check.

        Also every passing pose's margin (rad, its joint) and distance from the training goals.
        """
        got = {i: poses(i) for i in range(n)}
        flips = [i for i, g in got.items() if not isinstance(g, str) and 'flipped' in g[2]]
        passing = [i for i in range(n) if results.get(i) is not None and results[i].why is None]
        self.get_logger().info(
            f'place: {sum(i in passing for i in flips)} of {len(flips)} flipped set-down poses '
            f'pass the reach check; {len(passing)} of {n} in all'
            + ''.join(f'; {got[i][2]}: {results[i].margin or 0.0:.3f} rad ({results[i].joint})'
                      + (f', pool {dist[i]:.3f}' if dist.get(i) is not None else '')
                      for i in passing))

    def _limit_where(self, i, poses, frames, orders, arm):
        """
        Return where candidate i meets its joint limit: at the release only, or on the way.

        Re-assesses its carry with the margin taken over the transit alone: with
        margin there, the limit is on the descent to the release pose.
        """
        got = poses(i)
        if isinstance(got, str):
            return 'on the way there'
        kind, pose_p, _, _, pre_p, _ = got
        cur = self._frame_pose_in_pelvis(frames[kind])
        if cur is None:
            return 'on the way there'
        wps = carry_waypoints(cur, pre_p, pose_p, orders.get(i, CARRY_ORDERS[0]))
        transit = tuple(k for k, wp in enumerate(wps)
                        if wp[1].startswith('transit') or wp[1] == 'pre-release pose')
        r = self.reach_assess(frames[kind], leaned(
            wps, lean_transform(self.robot.reach_lean, arm), start='pre-release pose'),
            None, transit)
        if r is not None and r.why is None and (r.margin or 0.0) >= RELEASE_MARGIN_FLOOR_RAD:
            return 'at the release only'
        return 'on the way there'

    def _retrace(self, frame, run, gh):
        """
        Move `frame` back through the carry's trail (_carry), last point first; return done.

        The trail holds the hand's pose at the carry's start and at each leg it
        reached, pelvis frame; every move is straight and unplanned.
        """
        trail = list(getattr(self, '_carry_trail', []))
        for k, pose in enumerate(reversed(trail)):
            if not self._straight_line_move(
                    frame, pose, run, gh, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD,
                    LINEAR_APPROACH_SEG_SEC, APPROACH_LIN_TOL, APPROACH_ANG_TOL,
                    f'back along the carry {k + 1}/{len(trail)}'):
                self.get_logger().warn('place: the move back along the carry stopped short')
                return False
        return True

    def _carry(self, frame, pre_p, run, gh, pre_w=None, order=CARRY_ORDERS[0]):
        """
        Carry `frame` up to carry_height, then straight to the pre-release pose; return reached.

        `pre_p`: the pose in the live pelvis frame; `pre_w`: the same in
        self.world_frame, or None; `order`: how the transit turns the hand
        (carry_via). Every leg is short unplanned goals (_straight_line_move),
        world-anchored with `pre_w`.
        """
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            return False
        self._carry_trail = [cur]
        lift_z = carry_height(cur, pre_p)
        if lift_z - cur.position.z > 1e-3:
            up_p, up_w = self._above(cur, lift_z - cur.position.z, pre_w is not None)
            if not self._straight_line_move(
                    frame, up_p, run, gh, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD,
                    LINEAR_APPROACH_SEG_SEC, APPROACH_LIN_TOL, APPROACH_ANG_TOL,
                    'take-off (pelvis +Z)', target_w=up_w):
                bal_halt = getattr(self, 'balance_halt_reason', lambda: None)
                if (gh.is_cancel_requested or self.arm_halt_reason() is not None
                        or bal_halt() is not None):
                    return False
                now = self._frame_pose_in_pelvis(frame)
                if now is None or pre_p.position.z - now.position.z > 0.04:
                    return False
                self.get_logger().warn(
                    f'place: take-off stopped {(pre_p.position.z - now.position.z) * 1000:.0f} mm '
                    'below pre-release height; continuing diagonal transit from current pose')
                cur = now
                self._carry_trail.append(now)
            else:
                cur = up_p
                self._carry_trail.append(up_p)
        via = carry_via(cur, pre_p, order)
        if via is not None and not self._straight_line_move(
                frame, via, run, gh, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD,
                LINEAR_APPROACH_SEG_SEC, APPROACH_LIN_TOL, APPROACH_ANG_TOL,
                f'transit, {order}',
                target_w=(self._transform_pose(via, 'pelvis', self.world_frame)
                          if pre_w is not None else None)):
            return False
        if via is not None:
            self._carry_trail.append(via)
        return self._straight_line_move(
            frame, pre_p, run, gh, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD,
            LINEAR_APPROACH_SEG_SEC, APPROACH_LIN_TOL, APPROACH_ANG_TOL,
            'transit to the pre-release pose', target_w=pre_w)

    def _reach_release(self, run, gh, frame, pre, release, label, order=CARRY_ORDERS[0],
                       correct=None, planned_carry=False, servo=None):
        """
        Carry `frame` above the release pose, descend onto it and servo it on.

        Returns True when the release pose is reached, False when the descent or
        the drift fixes failed (backed up to `pre`; the next pose may be tried),
        None when the carry stopped short: the place ends there, the object still
        held, since a carry the balance guard stopped (and retracted) cannot be
        told from one the arm stopped, and trying the next pose would lean the
        robot again. `pre`, `release`: (pose in the live pelvis frame, the same in
        self.world_frame or None) of the pre-release and release poses. The
        carry to `pre` is straight and unplanned (_carry: take-off, then
        transit); the descent is
        straight and unplanned, re-resolved into the live pelvis frame per
        step; the drift fixes after it are unplanned and bounded
        (RELEASE_MAX_SHIFT_M), and skipped without a world anchor. A descent
        or drift fix that fails backs up to `pre` (_back_up). `correct`: called at
        `pre` before the descent, returns (dx, dy) m (pelvis) to move the release
        pose by, or None to keep it (the pair correction). `servo`: called at `pre`
        with (frame, release), returns the release corrected on the free hand's camera
        after descending part of the way (place_servo.py), or None when the arms halted
        or the goal ended.
        """
        pre_p, pre_w = pre
        pose_p, pose_w = release
        if planned_carry:
            if not self.move_frame_to(
                    frame, pre_p, outer_gh=gh, duration_sec=min(15.0, run.remaining()),
                    do_plan=True, label=f'planned carry to pre-release ({label})',
                    lin_tol=APPROACH_LIN_TOL, ang_tol=APPROACH_ANG_TOL):
                self.get_logger().warn(f'place: the planned carry ({label}) failed')
                return None
        elif not self._carry(frame, pre_p, run, gh, pre_w, order):
            self.get_logger().warn(f'place: the straight carry ({label}) stopped short')
            return None
        if servo is not None:
            got = servo(frame, (pose_p, pose_w))
            if got is None:
                self._back_up(frame, pre_p, pre_w, label)
                return False
            pose_p, pose_w = got
        shift = correct() if correct is not None else None
        if shift is not None:
            pose_p = copy.deepcopy(pose_p)
            pose_p.position.x += float(shift[0])
            pose_p.position.y += float(shift[1])
            if pose_w is not None:
                pose_w = self._transform_pose(pose_p, 'pelvis', self.world_frame)
        if self._straight_line_move(
                frame, pose_p, run, gh, DESCENT_STEP_M, LINEAR_APPROACH_SEG_RAD,
                DESCENT_STEP_SEC, SERVO_LIN_TOL, SERVO_ANG_TOL,
                f'descent to the release pose ({label})', target_w=pose_w):
            if pose_w is None:
                return True
            if self.arm_halt_reason() is None and self.servo_frame_to_world(
                    frame, pose_w, pose_p, outer_gh=gh,
                    duration_sec=min(SERVO_DURATION_SEC, run.remaining()),
                    max_iter=SERVO_MAX_ITER, lin_tol=RELEASE_LIN_TOL,
                    ang_tol=SERVO_ANG_TOL, do_plan=False,
                    stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                    label=f'onto the release pose ({label})',
                    progress_min=CONTACT_PROGRESS_M, max_shift=RELEASE_MAX_SHIFT_M):
                return True
        self._back_up(frame, pre_p, pre_w, label)
        return False

    def _pair_correction(self, arm, place, run, gh):
        """
        Measure the held block against `place` in one head frame; return (dx, dy) m or None.

        Run with the hand at rest at the pre-release pose. Only when the aim stands at
        least PAIR_MIN_TARGET_X_M ahead of the pelvis (nearer, the head does not see the
        target's top whole past the hand); both objects are boxed and masked in the
        same frame, stamped after the call; the target's centre comes from its whole top
        face, the held block's from its side faces (pair_measure). Every outcome is logged
        with the estimates; None keeps the planned release.
        """
        aim = getattr(self, '_release_top_p', None)
        held = self.object_memory.held_by(arm)
        if aim is None or held is None:
            self.get_logger().info('place: pair: not measured (no aim or no held object known)')
            return None
        if aim[0] < PAIR_MIN_TARGET_X_M:
            self.get_logger().info(
                f'place: pair: not measured, the target is {aim[0]:.3f} m ahead, under '
                f'{PAIR_MIN_TARGET_X_M:.2f} m (the head does not see it whole)')
            return None
        t0 = self.robot_now()
        after = stamp_tuple(self.get_clock().now().to_msg())
        frame = None
        while self.robot_now() - t0 < LOOK_FRAME_WAIT_SEC:
            f = self.head_frame()
            if f is not None and f.stamp > after:
                frame = f
                break
            self._sleep_robot(0.05, threading.Event())
        if frame is None:
            self.get_logger().info('place: pair: not measured, no head frame after the rest')
            return None
        clouds = {}
        for name in (place, held):
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None
            txt = self.query_gemini(GEMINI_GRASP_PROMPT.format(obj=name), image=frame.color,
                                    timeout_sec=min(GEMINI_TIMEOUT_SEC, run.remaining()),
                                    outer_gh=gh)
            boxes = gemini_boxes(txt, frame.info.width, frame.info.height) if txt else []
            if not boxes:
                self.get_logger().info(f'place: pair: not measured, no box for {name!r}')
                return None
            if box_at_edge(boxes[0], frame.info.width, frame.info.height):
                self.get_logger().info(f'place: pair: not measured, {name!r} cut by the edge')
                return None
            mask = self.segment(text=name, positive_boxes=boxes[0], image=frame.color,
                                outer_gh=gh)
            if mask is None:
                self.get_logger().info(f'place: pair: not measured, no mask for {name!r}')
                return None
            clouds[name] = self.frame_to_cloud(frame, mask_array(mask), 'pelvis',
                                               latest_ok=False)
        cam = self._transform_pose(pose_at((0.0, 0.0, 0.0)), frame.frame_id, 'pelvis')
        if cam is None:
            self.get_logger().info('place: pair: not measured, no head camera TF')
            return None
        t_xy, why_t = top_centre(clouds[place])
        h_xy, why_h = side_centre(clouds[held], (cam.position.x, cam.position.y))
        took = self.robot_now() - t0
        if t_xy is None or h_xy is None:
            self.get_logger().info(
                f'place: pair: not measured ({why_t or why_h}) after {took:.1f}s')
            return None
        # the aim includes the tower bias: hold the block's centre at the aim's offset
        # from the target's centre
        bias = np.asarray(aim[:2], dtype=float) - self._target_top_xy()
        c, why = pair_correction(t_xy, h_xy, bias)
        self.get_logger().info(
            f'place: pair: target top centre ({t_xy[0]:.3f}, {t_xy[1]:.3f}), held block '
            f'centre ({h_xy[0]:.3f}, {h_xy[1]:.3f}), aim ({aim[0]:.3f}, {aim[1]:.3f}) '
            f'(pelvis, m); '
            + (f'correction ({c[0] * 100:+.1f}, {c[1] * 100:+.1f}) cm' if c is not None
               else f'not applied: {why}') + f'; {took:.1f}s')
        return c

    def _target_top_xy(self):
        """Return the target's own top centre (pelvis xy, m) the aim was biased from."""
        aim = np.asarray(self._release_top_p[:2], dtype=float)
        shift = getattr(self, '_tower_shift', None)
        return aim if shift is None else aim - np.asarray(shift, dtype=float)

    def _back_up(self, frame, pre_p, pre_w, label):
        """
        Climb `frame` straight back to the pre-release pose, best-effort.

        Runs after a cancel or the timeout too (its own goal stand-ins), so the
        hand is not left low over the target; skipped while the arms are halted.
        """
        halt = self.arm_halt_reason()
        if halt is not None:
            self.get_logger().warn(f'place: not backing up, arm halted: {halt}')
            return
        if not self._straight_line_move(
                frame, pre_p, SimpleNamespace(remaining=lambda: float('inf')),
                SimpleNamespace(is_cancel_requested=False), DESCENT_STEP_M,
                LINEAR_APPROACH_SEG_RAD, DESCENT_STEP_SEC, APPROACH_LIN_TOL,
                APPROACH_ANG_TOL, f'back up to the pre-release pose ({label})',
                target_w=pre_w):
            self.get_logger().warn('place: back-up to the pre-release pose incomplete')
