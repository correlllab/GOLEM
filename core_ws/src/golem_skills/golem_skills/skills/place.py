"""
Execute /skill/place: set the object a hand holds down on a named place target.

prep -> detect the place target (Gemini box, SAM mask) -> the carry to a
pre-release pose PRE_RELEASE_CLEARANCE_M above the release pose -> a straight,
unplanned, world-anchored descent to the release pose -> unplanned world-frame
drift fixes onto it within RELEASE_LIN_TOL, as the grasp's contact move does,
cancelling pelvis sway since the detection -> open the hand.

The carry is the grasp's approach (GraspSkill._approach_pregrasp): a straight
take-off up the pelvis's +Z to APPROACH_CLEARANCE_M above the higher of the
hand and the pre-release pose, then a straight transit to the pre-release
pose, both in short unplanned goals, world-anchored. Near the table the
planner refuses goals a few centimetres above the blocks (the OctoMap and the
head cloud are padded, and it does not model the held object), so it is used
only when the straight carry stops short, from wherever the hand stopped.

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

After the hand opens (_retreat): the skill waits for the gripper to be open,
climbs the hand RETREAT_HEIGHT_M straight up (the pelvis's +Z, world-anchored,
unplanned) and moves
the arms to 'prep' (planned), so the hand leaves the stack and the head
camera's view. A retreat that fails, the timeout included, leaves the release
a success and is named in the result's message; a gripper that did not read
open is not climbed, since the climb would lift the object off the target.

The hand that releases is the goal's `arm`, else the one hand whose gripper
holds something, else the hand of the node's last grasp, else the hand closest
to the target (holding_arm).

The place point is anchored in self.world_frame at detection and re-resolved into
the live pelvis frame for each release pose, as pick_place's is. Without a world
TF the detect-time pelvis point is used, with one direct move and no drift fixes.
"""

import copy
import math
from types import SimpleNamespace

import numpy as np

from geometry_msgs.msg import Pose, Quaternion
from rclpy.duration import Duration as RclpyDuration

from custom_ros_messages.action import SkillPlace

from ..base import _Run, ARM_MOVE_STABLE_STOP_MSGS
from ..grasp_synthesis.common import pose_at
from ..grasp_synthesis.top_down import top_down_pose
from ..hand_camera import stamp_tuple
from ..perception_utils import matrix_to_pose, pose_quat, pose_to_matrix
from ..robots import ARMS
from .grasp import (APPROACH_ANG_TOL, APPROACH_CLEARANCE_M, APPROACH_LIN_TOL,
                    CONTACT_PROGRESS_M, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD,
                    OPEN_GRIP_MIN_MM, SERVO_ANG_TOL, SERVO_DURATION_SEC, SERVO_LIN_TOL,
                    SERVO_MAX_ITER, grip_failure, line_waypoints)
from .grasp_markers import approach_target_tf
from .hand_look import LOOK_SETTLE_SEC
from .grasp import EXTENT_PERCENTILE
from .pick_place import _top_face_point, PLACE_HEIGHT, PLACE_TARGET_FRAME, TOP_FACE_BAND


# m: the gap left between the held object's bottom and the target's top face at
# release. The arm has no contact sensing and holds its pose within about 1 mm
# (RELEASE_LIN_TOL is the servo's), and the bottom and top estimates each err by
# millimetres, so the gap keeps the object off the tower it would press on; a
# 5 cm cube dropped 1 cm settles flat. Unmeasured in the sim.
SET_DOWN_GAP_M = 0.01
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
SET_DOWN_YAWS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0)
# px: a place target's box this near its hand image's edge may be cut there,
# its top face out of view; the top-face estimate from such a cloud read 6 cm
# low in the Blocks sim (a 67 px sliver of the orange block at the image's
# bottom row), which would press the held block into the target
EDGE_MARGIN_PX = 2
# m the free hand climbs for a second look when the first saw nothing whole:
# from higher its camera sees a wider patch. Unmeasured in the sim.
FREE_LOOK_RAISE_M = 0.15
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
# m the hand climbs straight up after the release, clear of a 5 cm block's top
# with the open fingers before the planned move to 'prep' sweeps sideways
RETREAT_HEIGHT_M = 0.10
# s of robot time to wait for the Magpie's state to read open after the open
# command's own settle; the climb waits for it
RELEASE_OPEN_WAIT_SEC = 2.0
# m: each further try releases this much higher above the target's top face
PLACE_HEIGHT_STEP = 0.05
# heights tried with a goal's height > 0, from it upward
PLACE_HEIGHT_TRIES = 3
# s of robot time one move to a release pose may take, planning included (a
# planned carry across the workspace, as a posture move)
PLACE_MOVE_SEC = 60.0
# arm goals of the planned carry (when the straight one stops short): one
PLACE_CARRY_ITER = 1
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
    lo = np.percentile(top[:, :2], EXTENT_PERCENTILE, axis=0)
    hi = np.percentile(top[:, :2], 100.0 - EXTENT_PERCENTILE, axis=0)
    return np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), z_top])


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
                       bottom_in_grasp=None):
    """
    Return the release poses above `top`, in the order they are tried.

    `top`: (x, y, z) of the place target's top face, m, pelvis frame; `height`:
    m from it up to the finger contact point at the first try, or 0 to set the
    object down (one round: SET_DOWN_GAP_M under the object with
    `bottom_in_grasp`, else the contact point SET_DOWN_FALLBACK_M above);
    The set-down poses turn the grasp about the vertical through the object's
    bottom by each of SET_DOWN_YAWS_DEG, the object level in each.
    `hand_quat`: the hand's pinch-frame orientation (x, y, z, w) to keep, or
    None when it is unknown; `grasp_quat`: the GraspGenX frame's orientation at
    the releasing hand's last grasp, pelvis frame, or None; `contact_in_grasp`:
    the finger contact point in the GraspGenX frame (m), needed with
    `grasp_quat`; `bottom_in_grasp`: GraspOutcome.bottom_in_hand, or None. Each
    entry is (PINCH or GRASP, the Pose of that frame, a label): per height, the
    GraspGenX frame as grasped, then top-down, then the pinch frame with
    `hand_quat`.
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
            as_grasped = False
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


def carry_waypoints(cur, pre, release):
    """
    Return the carry and descent as GraspReach.reach_check waypoints, in execution order.

    `cur`, `pre`, `release`: the hand's pose now, the pre-release and the
    release pose, pelvis frame. The take-off and transit are laid out as
    GraspSkill._approach_pregrasp lays them out, the descent in DESCENT_STEP_M
    steps; the take-off's top and every transit step must be reached within
    the approach tolerances, the release pose within RELEASE_LIN_TOL.
    """
    approach_tol = (APPROACH_LIN_TOL, APPROACH_ANG_TOL)
    out = []
    lift_z = max(cur.position.z, pre.position.z) + APPROACH_CLEARANCE_M
    start = cur
    if lift_z - cur.position.z > 1e-3:
        start = raised(cur, lift_z - cur.position.z)
        up = line_waypoints(cur, start, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD)
        for k, wp in enumerate(up, 1):
            out.append((wp, 'take-off', approach_tol if k == len(up) else None, False))
    transit = line_waypoints(start, pre, LINEAR_APPROACH_SEG_M, LINEAR_APPROACH_SEG_RAD)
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


def box_at_edge(box, width, height, margin=EDGE_MARGIN_PX):
    """Return whether pixel box [x1, y1, x2, y2] reaches within `margin` px of the image's edge."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return (min(x1, y1) <= margin or x2 >= width - 1 - margin
            or y2 >= height - 1 - margin)


def reach_hint(top, arm):
    """
    Return where the place target is for `arm`, and which way it is likely out of reach.

    `top`: (x, y, z) of the target's top face, m, pelvis frame. The direction
    comes from the REACH_* bounds; inside them it is not told.
    """
    x, y, z = (float(v) for v in top)
    where = f'target top at pelvis ({x:.2f}, {y:.2f}, {z:.2f}) m'
    side = 1.0 if arm == 'left' else -1.0
    if x > REACH_FAR_X:
        return f'{where}: likely too far ahead (x > {REACH_FAR_X:.2f} m), step closer'
    if x < REACH_NEAR_X:
        return f'{where}: likely too close (x < {REACH_NEAR_X:.2f} m), step back'
    if side * y < -REACH_ACROSS_M:
        return (f'{where}: across the body from the {arm} arm, step sideways toward it '
                'or use the other hand')
    return f'{where}: which way it is out of reach is not known'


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


class PlaceSkill:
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
        run = _Run(self, gh, SkillPlace, 'place')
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
        # held object with them. The skill has not moved the arm yet, so a
        # failure here leaves everything where it was.
        if not self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh):
            return run.abort("move to 'prep' before detection failed")
        cloud, _, err = self.detect_object_cloud(place, run, gh)
        seen_by = 'head camera'
        if err:
            # the free hand's camera looks for what the head camera cannot see
            if not self.robot.look_postures:
                return run.abort(f'place target: {err}')
            free = self._free_arms(requested)
            sight, why = self.hand_look(place, free, run, gh)
            if sight is not None and self._cut_by_edge(sight):
                sight, why = None, (f'the {sight.arm} hand camera sees {place!r} cut by its '
                                    f'image edge (box {[round(v) for v in sight.box]})')
            if sight is None and len(free) == 1:
                sight, higher = self._look_higher(place, free[0], run, gh)
                why = f'{why}; {higher}' if sight is None else why
            if sight is None:
                return run.abort(f'place target: head camera: {err}; {why}')
            cloud, seen_by = sight.obj_cloud, f'{sight.arm} hand camera'
        # (x, y, z_top), pelvis frame
        top_p = top_face_centre(cloud)
        top_w = self._transform_pose(pose_at(top_p), 'pelvis', self.world_frame)
        self.publish_tf(approach_target_tf(
            self.world_frame if top_w is not None else 'pelvis',
            top_w if top_w is not None else pose_at(top_p),
            self.get_clock().now().to_msg(), child=PLACE_TARGET_FRAME))
        outcome = getattr(self, '_last_grasp_outcome', None)
        arm, why = holding_arm(
            requested, {a: self.gripper_aperture(a) for a in ARMS}
            if self.robot.hand == 'magpie' else {},
            outcome.arm if outcome is not None else None, self._closest_arm(top_p))
        self.get_logger().info(
            f'place: {place!r} (found by the {seen_by}) top face at pelvis '
            f'({top_p[0]:.3f}, {top_p[1]:.3f}, '
            f'{top_p[2]:.3f}), world anchor {"ok" if top_w is not None else "UNAVAILABLE"}; '
            f'releasing the {arm} hand ({why})')

        if not run.phase('place', 0.4):
            return run.result
        mine = outcome if outcome is not None and outcome.arm == arm else None
        frame, label, err = self._carry_to_release(
            run, gh, arm, place, top_p, top_w, height, mine)
        if err:
            return run.abort(err)

        if not run.phase('release', 0.9):
            return run.result
        opened_at = self.robot_now()
        if not self.open_gripper(arm):
            # the hand still holds the object low over the target: lift it clear
            err = self._retreat(run, gh, arm, frame, None)
            return run.abort('gripper open failed' + (f'; retreat: {err}' if err else ''))
        # the grasp this hand made is over
        if outcome is not None and outcome.arm == arm:
            self._last_grasp_outcome = None
        # published directly: run.phase would end the goal at the deadline, and the
        # object is already released
        run.feedback.phase, run.feedback.progress = 'retreat', 0.95
        gh.publish_feedback(run.feedback)
        err = self._retreat(run, gh, arm, frame, opened_at)
        return run.succeed(f'released the {arm} hand on {place!r} (found by the {seen_by}; '
                           f'{label}); '
                           + (f'retreat failed: {err}' if err else 'retreated to prep'))

    def _cut_by_edge(self, sight):
        """Return whether `sight`'s box touches its hand image's edge (its latest frame's size)."""
        frame = self.hand_frame(sight.arm)
        if frame is None:
            return False
        return box_at_edge(sight.box, frame.info.width, frame.info.height)

    def _look_higher(self, obj, arm, run, gh):
        """
        Look for `obj` with the free hand FREE_LOOK_RAISE_M up; (Sighting, None) or (None, why).

        The hand is where hand_look left it, open, at its look posture; it
        climbs straight up (unplanned, as far as it gets) so its camera sees a
        wider patch of the table, and a sighting cut by the image edge is
        refused again.
        """
        frame = self.robot.pinch_frames[arm]
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            return None, f'no pose of {frame} to look higher from'
        if not self._straight_line_move(
                frame, raised(cur, FREE_LOOK_RAISE_M), run, gh, DESCENT_STEP_M,
                LINEAR_APPROACH_SEG_RAD, DESCENT_STEP_SEC, APPROACH_LIN_TOL,
                APPROACH_ANG_TOL, 'raised look'):
            halt = self.arm_halt_reason()
            if halt is not None or gh.is_cancel_requested:
                return None, f'the {arm} hand\'s climb for a higher look failed'
        self.get_clock().sleep_for(RclpyDuration(seconds=LOOK_SETTLE_SEC))
        sight, why = self._sight(obj, arm, stamp_tuple(self.get_clock().now().to_msg()), gh)
        if sight is None:
            return None, f'raised {arm}: {why}'
        if self._cut_by_edge(sight):
            return None, f'raised {arm}: {obj!r} cut by the image edge'
        return sight, None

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
        none of those known, both look.
        """
        outcome = getattr(self, '_last_grasp_outcome', None)
        holder, _ = holding_arm(
            requested, {a: self.gripper_aperture(a) for a in ARMS}
            if self.robot.hand == 'magpie' else {},
            outcome.arm if outcome is not None else None, None)
        return [a for a in ARMS if a != holder]

    def _retreat(self, run, gh, arm, frame, opened_at):
        """
        Climb `frame` RETREAT_HEIGHT_M up, then the arms to 'prep'; return why not, or None.

        `opened_at`: robot time the gripper was told to open, or None when it
        did not open (the climb then lifts what it holds). With a Magpie the
        climb waits until its state reads at least OPEN_GRIP_MIN_MM after
        `opened_at`, and is not made when it does not. Skipped while the arms
        are halted.
        """
        halt = self.arm_halt_reason()
        if halt is not None:
            return f'arm halted: {halt}'
        if opened_at is not None and self.robot.hand == 'magpie':
            width = self.gripper_aperture_since(arm, opened_at, RELEASE_OPEN_WAIT_SEC)
            if width is None or width < OPEN_GRIP_MIN_MM:
                return ('the gripper did not read open ('
                        + ('no state' if width is None else f'{width:.1f} mm')
                        + '); the hand stays at the release pose')
        cur = self._frame_pose_in_pelvis(frame)
        if cur is None:
            return f'no pose of {frame}'
        up_p, up_w = self._above(cur, RETREAT_HEIGHT_M, True)
        if not self._straight_line_move(
                frame, up_p, run, gh, DESCENT_STEP_M,
                LINEAR_APPROACH_SEG_RAD, DESCENT_STEP_SEC, APPROACH_LIN_TOL,
                APPROACH_ANG_TOL, 'climb after the release', target_w=up_w):
            return f'the climb of {RETREAT_HEIGHT_M * 100:.0f}cm stopped short'
        if not self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh):
            return "the move to 'prep' failed"
        return None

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
        tried = skipped = 0
        # the count of candidates depends on which inputs are known, not on their values
        bottom = outcome.bottom_in_hand if outcome is not None else None
        if height <= 0.0 and bottom is None:
            self.get_logger().warn(
                f"place: the held object's bottom is unknown; releasing the contact point "
                f'{SET_DOWN_FALLBACK_M * 100:.0f}cm above {place!r}, the object drops from there')
        n = len(release_candidates(top_p, height, hand_quat, (0.0, 0.0, 0.0, 1.0),
                                   contact_in_grasp, bottom))
        for i in range(n):
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, None, 'canceled or timed out during the place'
            halt = self.arm_halt_reason()
            if halt is not None:
                return None, None, f'arm halted during the place: {halt}'
            # the world-anchored place point and grasp where the pelvis is now
            top_now = top_p
            if top_w is not None:
                p = self._transform_pose(top_w, self.world_frame, 'pelvis')
                if p is None:
                    return None, None, f'{self.world_frame} -> pelvis TF lost before the place'
                top_now = np.array([p.position.x, p.position.y, p.position.z])
            grasp_quat = None
            if contact_in_grasp is not None:
                g = self._transform_pose(outcome.pose, outcome.frame, 'pelvis')
                if g is None:
                    return None, None, f'{outcome.frame} -> pelvis TF lost before the place'
                grasp_quat = pose_quat(g)
            kind, pose_p, label = release_candidates(
                top_now, height, hand_quat, grasp_quat, contact_in_grasp, bottom)[i]
            frame = frames[kind]
            pose_w = (self._transform_pose(pose_p, 'pelvis', self.world_frame)
                      if top_w is not None else None)
            pre_p, pre_w = self._above(pose_p, PRE_RELEASE_CLEARANCE_M, pose_w is not None)
            cur = self._frame_pose_in_pelvis(frame)
            why = self.reach_check(
                frame, carry_waypoints(cur, pre_p, pose_p) if cur is not None else
                [(pre_p, 'pre-release pose', (APPROACH_LIN_TOL, APPROACH_ANG_TOL), False),
                 (pose_p, 'release pose', (RELEASE_LIN_TOL, SERVO_ANG_TOL), False)],
                None)
            if why:
                self.get_logger().info(f'place: skipping {label}: {why}')
                skipped += 1
                continue
            self.publish_tf(approach_target_tf(
                self.world_frame if pose_w is not None else 'pelvis',
                pose_w if pose_w is not None else pose_p,
                self.get_clock().now().to_msg(), child=PLACE_TARGET_FRAME))
            self.get_logger().info(
                f'place: the IK reaches the release pose ({label}); moving {frame} there')
            tried += 1
            if self._reach_release(run, gh, frame, (pre_p, pre_w), (pose_p, pose_w), label):
                return frame, label, None
        halt = self.arm_halt_reason()
        if halt is not None:
            return None, None, f'arm halted during the place: {halt}'
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, None, 'canceled or timed out during the place'
        return None, None, (
            f'no release pose above {place!r} is reachable for the {arm} hand '
            f'({skipped} the IK does not reach, {tried} the arm stopped short of); '
            + reach_hint(top_p, arm))

    def _reach_release(self, run, gh, frame, pre, release, label):
        """
        Carry `frame` above the release pose, descend onto it and servo it on; return reached.

        `pre`, `release`: (pose in the live pelvis frame, the same in
        self.world_frame or None) of the pre-release and release poses. The
        carry to `pre` is straight and unplanned (_approach_pregrasp: take-off,
        then transit), and planned only when that stops short; the descent is
        straight and unplanned, re-resolved into the live pelvis frame per
        step; the drift fixes after it are unplanned and bounded
        (RELEASE_MAX_SHIFT_M), and skipped without a world anchor. A descent
        or drift fix that fails backs up to `pre` (_back_up).
        """
        pre_p, pre_w = pre
        pose_p, pose_w = release
        if not self._approach_pregrasp(frame, pre_p, run, gh, pregrasp_w=pre_w):
            if gh.is_cancel_requested or run.remaining() <= 0.0 or self.arm_halt_reason():
                return False
            self.get_logger().warn(
                f'place: the straight carry ({label}) stopped short; planning the rest')
            if not self.servo_frame_to_world(
                    frame, pre_w, pre_p, outer_gh=gh,
                    duration_sec=min(PLACE_MOVE_SEC, run.remaining()),
                    max_iter=PLACE_CARRY_ITER, lin_tol=APPROACH_LIN_TOL,
                    ang_tol=APPROACH_ANG_TOL, do_plan=True,
                    stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                    label=f'planned carry above the release pose ({label})'):
                return False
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
