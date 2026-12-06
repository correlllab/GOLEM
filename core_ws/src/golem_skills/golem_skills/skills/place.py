"""
Execute /skill/place: release the object a hand holds above a named place target.

prep -> detect the place target (Gemini box, SAM mask) -> the holding hand to a
reachable release pose above the target's top face -> open the hand.

The skill does not grasp, lower the object onto the target or retreat: the
object is dropped from the release pose and the arm stays there.

The release poses are tried in order until the arm reaches one. Each puts the
finger contact point over the top face: `height` above it, then
PLACE_HEIGHT_STEP higher each time, PLACE_HEIGHT_TRIES heights in all.

At each height (release_candidates): with the node's last grasp made by the
releasing hand, first the hand's orientation at that grasp (world-anchored,
so a cube grasped top-down is released level and the fingers open along the
axis they closed on); then top-down (pick_place's release pose); then the
hand's current orientation (its orientation at 'prep').

Every pose is first solved on golem_upper_ik's IK model from the measured
joints (GraspReach.reach_check), and one the IK does not reach is skipped
without moving the arm. The hand is carried to the pose by a planned move, then
servoed onto it within RELEASE_LIN_TOL by unplanned world-frame drift fixes, as
the grasp's contact move is, so pelvis sway since the detection is cancelled. A
pose the arm stops short of is given up for the next.

The hand that releases is the goal's `arm`, else the one hand whose gripper
holds something, else the hand of the node's last grasp, else the hand closest
to the target (holding_arm).

The place point is anchored in self.world_frame at detection and re-resolved into
the live pelvis frame for each release pose, as pick_place's is. Without a world
TF the detect-time pelvis point is used, with one direct move and no drift fixes.
"""

import math

import numpy as np

from geometry_msgs.msg import Pose, Quaternion

from custom_ros_messages.action import SkillPlace

from ..base import _Run, ARM_MOVE_STABLE_STOP_MSGS
from ..grasp_synthesis.common import pose_at
from ..grasp_synthesis.top_down import top_down_pose
from ..perception_utils import matrix_to_pose, pose_quat, pose_to_matrix
from ..robots import ARMS
from .grasp import (APPROACH_ANG_TOL, APPROACH_LIN_TOL, CONTACT_PROGRESS_M, SERVO_ANG_TOL,
                    SERVO_DURATION_SEC, SERVO_MAX_ITER, grip_failure)
from .grasp_markers import approach_target_tf
from .pick_place import _top_face_point, PLACE_HEIGHT, PLACE_TARGET_FRAME


# m: each further try releases this much higher above the target's top face
PLACE_HEIGHT_STEP = 0.05
# heights tried, from the goal's (or PLACE_HEIGHT) upward
PLACE_HEIGHT_TRIES = 3
# s of robot time one move to a release pose may take, planning included (a
# planned carry across the workspace, as a posture move)
PLACE_MOVE_SEC = 60.0
# arm goals of the planned carry: one, the drift fixes come after it, unplanned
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


def release_candidates(top, height, hand_quat, grasp_quat=None, contact_in_grasp=None):
    """
    Return the release poses above `top`, in the order they are tried.

    `top`: (x, y, z) of the place target's top face, m, pelvis frame; `height`:
    m from it up to the finger contact point at the first try; `hand_quat`:
    the hand's pinch-frame orientation (x, y, z, w) to keep, or None when it is
    unknown; `grasp_quat`: the GraspGenX frame's orientation at the releasing
    hand's last grasp, pelvis frame, or None; `contact_in_grasp`: the finger
    contact point in the GraspGenX frame (m), needed with `grasp_quat`. Each
    entry is (PINCH or GRASP, the Pose of that frame, a label): per height, the
    GraspGenX frame as grasped, then top-down, then the pinch frame with
    `hand_quat`, the contact point at the same place in each.
    """
    out = []
    for k in range(PLACE_HEIGHT_TRIES):
        above = height + k * PLACE_HEIGHT_STEP
        contact = np.asarray(top, dtype=float) + [0.0, 0.0, above]
        where = f'{above * 100:.0f}cm above'
        if grasp_quat is not None and contact_in_grasp is not None:
            out.append((GRASP, release_pose(contact, grasp_quat, contact_in_grasp),
                        f'as grasped, {where}'))
        out.append((GRASP, top_down_pose(contact), f'top-down, {where}'))
        if hand_quat is not None:
            out.append((PINCH, release_pose(contact, hand_quat, (0.0, 0.0, 0.0)),
                        f'hand orientation kept, {where}'))
    return out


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
        the holding hand (holding_arm); height 0 is PLACE_HEIGHT.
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
        height = height or PLACE_HEIGHT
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
        if err:
            return run.abort(f'place target: {err}')
        # (x, y, z_top), pelvis frame
        top_p = _top_face_point(cloud)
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
            f'place: {place!r} top face at pelvis ({top_p[0]:.3f}, {top_p[1]:.3f}, '
            f'{top_p[2]:.3f}), world anchor {"ok" if top_w is not None else "UNAVAILABLE"}; '
            f'releasing the {arm} hand ({why})')

        if not run.phase('place', 0.4):
            return run.result
        label, err = self._carry_to_release(run, gh, arm, place, top_p, top_w, height,
                                            outcome if outcome is not None
                                            and outcome.arm == arm else None)
        if err:
            return run.abort(err)

        if not run.phase('release', 0.9):
            return run.result
        if not self.open_gripper(arm):
            return run.abort('gripper open failed')
        # the grasp this hand made is over
        if outcome is not None and outcome.arm == arm:
            self._last_grasp_outcome = None
        return run.succeed(f'released the {arm} hand above {place!r} ({label})')

    def _carry_to_release(self, run, gh, arm, place, top_p, top_w, height, outcome):
        """
        Move `arm`'s hand to the first release pose it reaches; return (its label, None).

        (None, reason) when none is reached, on a cancel, the timeout or an arm
        halt. `top_p`: the place point in the pelvis frame at detection;
        `top_w`: the same in self.world_frame, or None without a world anchor;
        `height`: m above it for the first try; `outcome`: the GraspOutcome of
        this hand's last grasp, or None.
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
        n = len(release_candidates(top_p, height, hand_quat, (0.0, 0.0, 0.0, 1.0),
                                   contact_in_grasp))
        for i in range(n):
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during the place'
            halt = self.arm_halt_reason()
            if halt is not None:
                return None, f'arm halted during the place: {halt}'
            # the world-anchored place point and grasp where the pelvis is now
            top_now = top_p
            if top_w is not None:
                p = self._transform_pose(top_w, self.world_frame, 'pelvis')
                if p is None:
                    return None, f'{self.world_frame} -> pelvis TF lost before the place'
                top_now = np.array([p.position.x, p.position.y, p.position.z])
            grasp_quat = None
            if contact_in_grasp is not None:
                g = self._transform_pose(outcome.pose, outcome.frame, 'pelvis')
                if g is None:
                    return None, f'{outcome.frame} -> pelvis TF lost before the place'
                grasp_quat = pose_quat(g)
            kind, pose_p, label = release_candidates(
                top_now, height, hand_quat, grasp_quat, contact_in_grasp)[i]
            frame = frames[kind]
            pose_w = (self._transform_pose(pose_p, 'pelvis', self.world_frame)
                      if top_w is not None else None)
            why = self.reach_check(
                frame, [(pose_p, 'release pose', (RELEASE_LIN_TOL, SERVO_ANG_TOL), False)],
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
            if self._reach_release(run, gh, frame, pose_p, pose_w, label):
                return label, None
        halt = self.arm_halt_reason()
        if halt is not None:
            return None, f'arm halted during the place: {halt}'
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, 'canceled or timed out during the place'
        return None, (f'no release pose above {place!r} is reachable for the {arm} hand '
                      f'({skipped} the IK does not reach, {tried} the arm stopped short of)')

    def _reach_release(self, run, gh, frame, pose_p, pose_w, label):
        """
        Carry `frame` to the release pose, then servo it on within RELEASE_LIN_TOL; return reached.

        `pose_p`: the pose in the live pelvis frame; `pose_w`: the same in
        self.world_frame, or None (one direct move, no drift fixes). The carry
        is planned (the hand crosses the workspace with the object); the drift
        fixes after it are unplanned and bounded (RELEASE_MAX_SHIFT_M).
        """
        if not self.servo_frame_to_world(
                frame, pose_w, pose_p, outer_gh=gh,
                duration_sec=min(PLACE_MOVE_SEC, run.remaining()),
                max_iter=PLACE_CARRY_ITER, lin_tol=APPROACH_LIN_TOL,
                ang_tol=APPROACH_ANG_TOL, do_plan=True,
                stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                label=f'carry to the release pose ({label})'):
            return False
        if pose_w is None or self.arm_halt_reason() is not None:
            return pose_w is None
        return self.servo_frame_to_world(
            frame, pose_w, pose_p, outer_gh=gh,
            duration_sec=min(SERVO_DURATION_SEC, run.remaining()),
            max_iter=SERVO_MAX_ITER, lin_tol=RELEASE_LIN_TOL, ang_tol=SERVO_ANG_TOL,
            do_plan=False, stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
            label=f'onto the release pose ({label})',
            progress_min=CONTACT_PROGRESS_M, max_shift=RELEASE_MAX_SHIFT_M)
