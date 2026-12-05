"""
Execute /skill/place: release the object a hand holds above a named place target.

prep -> detect the place target (Gemini box, SAM mask) -> the holding hand to a
reachable release pose above the target's top face -> open the hand.

The skill does not grasp, lower the object onto the target or retreat: the
object is dropped from the release pose and the arm stays there.

The release poses (release_candidates) are tried in order until the arm reaches
one: the finger contact point `height` above the top face, then
PLACE_HEIGHT_STEP higher each time, PLACE_HEIGHT_TRIES heights in all; at each
height first with the hand's orientation kept (its orientation at 'prep', a
posture the arm controller reaches), then top-down (pick_place's release
pose). A pose golem_upper_ik's IK model cannot reach from the measured joints
is skipped without moving the arm (GraspReach.reach_check); under lmg_deploy,
whose policy does not reach every pose that IK does, a pose the arm stops short
of is given up for the next as soon as the arm stops moving.

The hand that releases is the goal's `arm`, else the one hand whose gripper
holds something, else the hand of the node's last grasp, else the hand closest
to the target (holding_arm).

The place point is anchored in self.world_frame at detection and re-resolved into
the live pelvis frame for each release pose, as pick_place's is; the move is
one arm goal, without the grasp's drift fixes (a release needs no millimetres).
Without a world TF the detect-time pelvis point is used.
"""

import math

import numpy as np

from geometry_msgs.msg import Point, Pose, Quaternion

from custom_ros_messages.action import SkillPlace

from ..base import _Run, ARM_MOVE_STABLE_STOP_MSGS
from ..grasp_synthesis.common import pose_at
from ..grasp_synthesis.top_down import top_down_pose
from ..robots import ARMS
from .grasp import APPROACH_ANG_TOL, APPROACH_LIN_TOL, grip_failure
from .grasp_markers import approach_target_tf
from .pick_place import _top_face_point, PLACE_HEIGHT, PLACE_TARGET_FRAME


# m: each further try releases this much higher above the target's top face
PLACE_HEIGHT_STEP = 0.05
# heights tried, from the goal's (or PLACE_HEIGHT) upward
PLACE_HEIGHT_TRIES = 3
# s of robot time one move to a release pose may take, planning included (a
# planned carry across the workspace, as a posture move)
PLACE_MOVE_SEC = 60.0
# arm goals per release pose: the one carry, no drift fixes after it
PLACE_SERVO_ITER = 1
# the frames a release pose is for: the arm's pinch-point frame, or its
# GraspGenX-convention frame (robots.RobotProfile.pinch_frames, grasp_frames)
PINCH, GRASP = 'pinch', 'grasp'


def release_candidates(top, height, hand_quat):
    """
    Return the release poses above `top`, in the order they are tried.

    `top`: (x, y, z) of the place target's top face, m, pelvis frame; `height`:
    m from it up to the finger contact point at the first try; `hand_quat`:
    the hand's pinch-frame orientation (x, y, z, w) to keep, or None when it is
    unknown. Each entry is (PINCH or GRASP, the Pose of that frame, a label):
    per height, the pinch frame at the contact point with `hand_quat`, then the
    GraspGenX frame top-down over it.
    """
    out = []
    for k in range(PLACE_HEIGHT_TRIES):
        above = height + k * PLACE_HEIGHT_STEP
        contact = np.asarray(top, dtype=float) + [0.0, 0.0, above]
        where = f'{above * 100:.0f}cm above'
        if hand_quat is not None:
            qx, qy, qz, qw = (float(v) for v in hand_quat)
            out.append((PINCH, Pose(
                position=Point(x=float(contact[0]), y=float(contact[1]), z=float(contact[2])),
                orientation=Quaternion(x=qx, y=qy, z=qz, w=qw)),
                f'hand orientation kept, {where}'))
        out.append((GRASP, top_down_pose(contact), f'top-down, {where}'))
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
        if not self.goto_posture('prep', self.postures.prep, outer_gh=gh):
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
        label, err = self._carry_to_release(run, gh, arm, place, top_p, top_w, height)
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

    def _carry_to_release(self, run, gh, arm, place, top_p, top_w, height):
        """
        Move `arm`'s hand to the first release pose it reaches; return (its label, None).

        (None, reason) when none is reached, on a cancel, the timeout or an arm
        halt. `top_p`: the place point in the pelvis frame at detection;
        `top_w`: the same in self.world_frame, or None without a world anchor;
        `height`: m above it for the first try.
        """
        frames = {PINCH: self.robot.pinch_frames[arm], GRASP: self.robot.grasp_frames[arm]}
        hand = self._frame_pose_in_pelvis(frames[PINCH])
        if hand is None:
            self.get_logger().warn(
                f'place: no TF for {frames[PINCH]}; trying the top-down release poses only')
        hand_quat = None if hand is None else (
            hand.orientation.x, hand.orientation.y, hand.orientation.z, hand.orientation.w)
        tried = 0
        for i in range(len(release_candidates(top_p, height, hand_quat))):
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during the place'
            halt = self.arm_halt_reason()
            if halt is not None:
                return None, f'arm halted during the place: {halt}'
            # the world-anchored place point where the pelvis is now
            top_now = top_p
            if top_w is not None:
                p = self._transform_pose(top_w, self.world_frame, 'pelvis')
                if p is None:
                    return None, f'{self.world_frame} -> pelvis TF lost before the place'
                top_now = np.array([p.position.x, p.position.y, p.position.z])
            kind, pose_p, label = release_candidates(top_now, height, hand_quat)[i]
            frame = frames[kind]
            why = self.reach_check(
                frame, [(pose_p, 'release pose', (APPROACH_LIN_TOL, APPROACH_ANG_TOL), False)],
                None)
            if why:
                self.get_logger().info(f'place: skipping {label}: {why}')
                continue
            pose_w = (self._transform_pose(pose_p, 'pelvis', self.world_frame)
                      if top_w is not None else None)
            self.publish_tf(approach_target_tf(
                self.world_frame if pose_w is not None else 'pelvis',
                pose_w if pose_w is not None else pose_p,
                self.get_clock().now().to_msg(), child=PLACE_TARGET_FRAME))
            self.get_logger().info(f'place: {frame} to the release pose ({label})')
            tried += 1
            # Planned where the controller plans: the hand carries the object
            # across the workspace. Unplanned otherwise, so a hand that stops
            # short ends the move at once (the stable stop) and not at its
            # timeout.
            if self.servo_frame_to_world(
                    frame, pose_w, pose_p, outer_gh=gh,
                    duration_sec=min(PLACE_MOVE_SEC, run.remaining()),
                    max_iter=PLACE_SERVO_ITER, lin_tol=APPROACH_LIN_TOL,
                    ang_tol=APPROACH_ANG_TOL, do_plan=self.arm_plans,
                    stable_stop_msgs=ARM_MOVE_STABLE_STOP_MSGS,
                    label=f'carry to the release pose ({label})'):
                return label, None
        halt = self.arm_halt_reason()
        if halt is not None:
            return None, f'arm halted during the place: {halt}'
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, 'canceled or timed out during the place'
        return None, (f'no reachable release pose above {place!r} '
                      f'({tried} tried, the others failed the reach check)')
