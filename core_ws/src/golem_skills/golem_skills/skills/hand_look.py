"""
Find a grasp or place target with a hand camera when the head camera cannot see it.

HandLook is a mixin of GraspSkill, which /skill/place reaches through SkillsNode
too. hand_look() moves the looking arms to the profile's look_postures in one
planned move (an arm that does not look goes to 'prep'), takes each looking
hand camera's first frame captured after the arms settled, and runs the head
camera's pipeline on it: the node's box source (box_sources.py, boxes(): one
box per instance, the instance nearest the looking hand kept), SAM's mask of
that box on that frame, and the mask lifted with the frame's aligned depth into
the object cloud; the whole frame is the scene cloud. Both are in the pelvis
frame at the frame's stamp (SkillsBase.frame_to_cloud).

What a hand-camera cloud holds, looking down from 0.2-0.4 m: the target's top
face and, of its sides, only the ones turned toward the camera, at a grazing
angle; the support around it, except where the target and the fingers shade
it. The head camera, further and lower, sees the sides facing the robot and
not much of the top. The scene is narrower (the camera's 58 deg field, half of
it hidden by the finger links) and nearer, so it holds the table near the
target, which the support and reach checks read, and little else. Points
nearer than LOOK_MIN_DEPTH_M are the hand's own fingers and are dropped.
"""

from dataclasses import dataclass

import numpy as np

from rclpy.duration import Duration as RclpyDuration

from ..base import MIN_GRASP_POINTS
from ..grasp_synthesis.common import pose_at
from ..hand_camera import box_quarter_mask, mask_array, stamp_tuple
from ..robots import ARMS


# m, nearest depth a look keeps: beyond the Magpie pads' deepest reach ahead of
# the hand camera (150 mm, grasp_servo.FINGERTIP_REACH_M), so the fingers are
# never object or scene; the targets lie 0.2-0.4 m away
LOOK_MIN_DEPTH_M = 0.16
# s of robot time after the look posture is reached before a frame counts, so
# the hand (and the pelvis swaying under the arm move) has stopped
LOOK_SETTLE_SEC = 0.5
# s of robot time to wait for a hand frame captured after the settle
LOOK_FRAME_WAIT_SEC = 3.0


@dataclass
class Sighting:
    """Hold what one hand camera found of a target."""

    arm: str
    # (N, 3) pelvis frame, m: the target's masked points
    obj_cloud: np.ndarray
    # (M, 3) pelvis frame, m: every point of the frame
    scene: np.ndarray
    # px [x1, y1, x2, y2] on the hand image
    box: list
    # instances the box source returned
    instances: int


def look_arms(requested, camera_arms):
    """
    Return the arms that look for a target: the requested one, else every arm with a camera.

    `requested`: 'left', 'right' or None; `camera_arms`: the arms whose hand has
    a camera and a look posture. A requested arm without one looks with none.
    """
    if requested is not None:
        return [requested] if requested in camera_arms else []
    return [a for a in ARMS if a in camera_arms]


def look_posture(robot, arms):
    """Return a look's posture (arm -> pinch-frame pose): `arms` looking, the others at prep."""
    return {a: robot.look_postures[a] if a in arms else robot.prep_posture[a] for a in ARMS}


def pick_sighting(sightings, hands):
    """
    Return the arm whose sighting is used: the only one, else the one whose hand is nearest.

    `sightings`: arm -> Sighting; `hands`: arm -> its grasp frame's (x, y, z),
    pelvis frame. Nearest is to the target's centroid. None without a sighting.
    """
    if not sightings:
        return None
    if len(sightings) == 1:
        return next(iter(sightings))

    def dist(arm):
        """Return the arm's hand distance [m] to its target's centroid (inf when unknown)."""
        hand = hands.get(arm)
        if hand is None:
            return float('inf')
        return float(np.linalg.norm(sightings[arm].obj_cloud.mean(axis=0) - np.asarray(hand)))

    return min(sightings, key=dist)


def nearest_index(points, ref):
    """Return the index of the point of `points` (None allowed) nearest `ref`, or None."""
    best, best_d = None, None
    for i, p in enumerate(points):
        if p is None:
            continue
        d = float(np.linalg.norm(np.asarray(p) - np.asarray(ref)))
        if best_d is None or d < best_d:
            best, best_d = i, d
    return best


class HandLook:
    """Look for a target with the hand cameras."""

    def hand_look(self, obj, arms, run, gh):
        """
        Look for `obj` with the hand cameras of `arms`; return (Sighting, None) or (None, reason).

        Opens the looking hands and moves the arms (look_posture), so a caller
        that holds something passes only its free arm. With both arms looking and both cameras
        finding `obj`, the sighting of the hand nearest it is returned.
        """
        arms = [a for a in arms if a in self.robot.look_postures]
        if not arms:
            return None, 'no hand camera to look with'
        names = ' and '.join(arms)
        # Closed fingers swing into the hand camera's image and hide the near
        # half of what it sees, so a looking hand opens first; the caller looks
        # only with hands that hold nothing.
        for arm in arms:
            if not self.open_gripper(arm):
                return None, f'the {arm} gripper did not open for the look'
        if not self.goto_posture(f'look {names}', look_posture(self.robot, arms), outer_gh=gh):
            # The look needs the camera above the workspace, not the exact
            # posture: the wrist yaw can pin at its limit a few cm short, and
            # the frame's own TF places what it sees. Only a halt stops it.
            halt = self.arm_halt_reason()
            if halt is not None or gh.is_cancel_requested:
                return None, f'the move to the {names} look posture failed: {halt or "canceled"}'
            self.get_logger().warn(
                f'look: the {names} look posture was not reached; looking from where the '
                'hand stopped')
        self.get_clock().sleep_for(RclpyDuration(seconds=LOOK_SETTLE_SEC))
        after = stamp_tuple(self.get_clock().now().to_msg())
        sightings, why = {}, []
        for arm in arms:
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during the hand-camera look'
            sight, reason = self._sight(obj, arm, after, gh)
            if sight is None:
                why.append(f'{arm}: {reason}')
            else:
                sightings[arm] = sight
        if not sightings:
            where = ', '.join(f'{a} hand at {tuple(self.robot.look_postures[a][:3])}'
                              for a in arms)
            return None, (f'the {names} hand camera(s) did not find {obj!r} from the look '
                          f'posture (pelvis frame: {where}): {"; ".join(why)}')
        hands = {}
        for arm in sightings:
            pose = self.measured_frame_pose(self.robot.grasp_frames[arm])
            if pose is not None:
                hands[arm] = (pose.position.x, pose.position.y, pose.position.z)
        arm = pick_sighting(sightings, hands)
        if len(sightings) > 1:
            self.get_logger().info(
                f'look: both hand cameras see {obj!r}; the {arm} hand is nearer')
        return sightings[arm], None

    def _sight(self, obj, arm, after, gh):
        """Find `obj` in `arm`'s hand frame after `after`; (Sighting, None) or (None, why)."""
        deadline = self.robot_now() + LOOK_FRAME_WAIT_SEC
        frame = self.hand_frame(arm, after=after)
        while frame is None and self.robot_now() < deadline:
            self.get_clock().sleep_for(RclpyDuration(seconds=0.1))
            frame = self.hand_frame(arm, after=after)
        if frame is None:
            return None, f'no hand-camera frame within {LOOK_FRAME_WAIT_SEC:.0f} s'
        readings = self.servo_box_source.boxes(arm, obj, frame.color, frame.info, after, gh)
        if not readings:
            return None, 'no box'
        if readings[0].stamp != frame.stamp:
            frame = self.hand_frame(arm, stamp=readings[0].stamp)
            if frame is None:
                return None, 'the box is for a frame no longer cached'
        hand = self._transform_pose(pose_at((0.0, 0.0, 0.0)), self.robot.grasp_frames[arm],
                                    'pelvis')
        ref = (np.zeros(3) if hand is None
               else np.array([hand.position.x, hand.position.y, hand.position.z]))
        centres = [self._box_centre_pelvis(frame, r.box) for r in readings]
        idx = nearest_index(centres, ref)
        if idx is None:
            return None, f'{len(readings)} box(es), none with depth beyond {LOOK_MIN_DEPTH_M} m'
        box = readings[idx].box
        mask = self.segment(text=obj, positive_boxes=box, image=frame.color, outer_gh=gh)
        if mask is None:
            return None, 'no mask'
        mask_px = mask_array(mask)
        obj_cloud = self.frame_to_cloud(frame, mask_px, 'pelvis', LOOK_MIN_DEPTH_M)
        if obj_cloud is None or len(obj_cloud) < MIN_GRASP_POINTS:
            return None, (f'the mask gave {0 if obj_cloud is None else len(obj_cloud)} points, '
                          f'fewer than {MIN_GRASP_POINTS}')
        scene = self.frame_to_cloud(frame, None, 'pelvis', LOOK_MIN_DEPTH_M)
        c = obj_cloud.mean(axis=0)
        self.get_logger().info(
            f'look: the {arm} hand camera found {obj!r} ({len(readings)} instance(s), box '
            f'{[round(v) for v in box]}, mask {int(mask_px.sum())} px): {len(obj_cloud)} '
            f'object points around pelvis ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}), z '
            f'{obj_cloud[:, 2].min():.3f} to {obj_cloud[:, 2].max():.3f}, '
            f'{0 if scene is None else len(scene)} scene points')
        return Sighting(arm, obj_cloud, scene, list(box), len(readings)), None

    def _box_centre_pelvis(self, frame, box):
        """Return the median pelvis-frame point of a box's central quarter on a frame, or None."""
        mask = box_quarter_mask(frame.depth.shape, box)
        if mask is None:
            return None
        pts = self.frame_to_cloud(frame, mask, 'pelvis', LOOK_MIN_DEPTH_M)
        return None if pts is None or len(pts) == 0 else np.median(pts, axis=0)
