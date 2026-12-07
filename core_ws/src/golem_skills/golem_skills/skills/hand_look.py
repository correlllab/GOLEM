"""
Find a grasp or place target with a hand camera when the head camera cannot see it.

HandLook is a mixin of GraspSkill, which /skill/place and /skill/locate reach
through SkillsNode too. find_target() is the detection order they share: the head
camera, then a hand camera aimed at where the object memory last saw the target
(aimed_look(): the profile's look pose that puts that point best in the hand
image, look_aim.py), then the fixed look postures (hand_look()), writing what it
finds to the memory (target_memory.py). Each look moves the looking arms in one
planned move (an arm that does not look goes to 'prep'), takes each looking hand
camera's first frame captured after the arms settled, and runs the head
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
from typing import Optional

import numpy as np

from geometry_msgs.msg import Point, Pose, Quaternion
from rclpy.duration import Duration as RclpyDuration

from ..base import DEPTH_MIN_M, MIN_GRASP_POINTS
from ..grasp_synthesis.common import pose_at
from ..hand_camera import box_quarter_mask, mask_array, stamp_tuple
from ..look_aim import VISIBLE_U, aim_error, aimed_candidates
from ..perception_utils import pose_to_matrix
from ..robots import ARMS
from ..target_memory import memory_key


# m, nearest depth a look keeps: beyond the Magpie pads' deepest reach ahead of
# the hand camera (150 mm, grasp_servo.FINGERTIP_REACH_M), so the fingers are
# never object or scene; the targets lie 0.2-0.4 m away
LOOK_MIN_DEPTH_M = 0.16
# s of robot time after the look posture is reached before a frame counts, so
# the hand (and the pelvis swaying under the arm move) has stopped
LOOK_SETTLE_SEC = 0.5
# s of robot time to wait for a hand frame captured after the settle
LOOK_FRAME_WAIT_SEC = 3.0
# other known objects a look frame refreshes in the memory at most (one box query and
# one mask each), so a long-running node does not make every look slow
MEMORY_REFRESH_MAX = 8
# (m, rad) the reach check must bring an aimed look's pinch pose within: looser than a
# posture's, since the camera only needs to be near the pose (the frame's TF places
# what it sees), and the planned move often pins the wrist yaw 10-25 mm short
AIM_REACH_TOL = (0.03, 0.15)

# fraction of the image width and height a remembered point may lie outside the head
# image and still count as in view: half a 5 cm cube at 0.5 m is about 0.1 of the image
HEAD_VIEW_MARGIN = 0.10


def in_head_view(p_cam, k, width, height, margin=HEAD_VIEW_MARGIN, min_depth=DEPTH_MIN_M):
    """
    Return whether a point (x, y, z) in the camera's optical frame projects into its image.

    `k`: the 3x3 intrinsics as 9 numbers (CameraInfo.k); `width`, `height` in px.
    The image is widened by `margin` of its size on each side; a point nearer than
    `min_depth` (m, along the optical axis) or behind the camera is not in view.
    """
    x, y, z = (float(v) for v in p_cam)
    if z < min_depth:
        return False
    u = k[0] * x / z + k[2]
    v = k[4] * y / z + k[5]
    return (-margin * width <= u <= (1.0 + margin) * width
            and -margin * height <= v <= (1.0 + margin) * height)


@dataclass
class Found:
    """Hold a found target: its clouds, the camera that saw it and the memory entry."""

    # (N, 3) pelvis frame, m
    obj_cloud: np.ndarray
    # (M, 3) pelvis frame, m, or None
    scene: Optional[np.ndarray]
    # 'head', 'left_hand' or 'right_hand'
    camera: str
    # the arm whose camera saw it, None for the head
    arm: Optional[str]
    # target_memory.Entry written for it
    entry: object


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


def posture_pose(p):
    """Return a posture entry (x, y, z, qx, qy, qz, qw) as a geometry_msgs Pose."""
    return Pose(position=Point(x=float(p[0]), y=float(p[1]), z=float(p[2])),
                orientation=Quaternion(x=float(p[3]), y=float(p[4]), z=float(p[5]),
                                       w=float(p[6])))


class HandLook:
    """Look for a target with the hand cameras."""

    def find_target(self, obj, run, gh, arms, head, fresh_ok=False, fresh_last=False):
        """
        Find `obj` by the detection order; return (Found, None) or (None, why).

        `arms`: the arms whose hand cameras may look (hands that hold nothing);
        `head`: a callable returning the head camera's (obj_cloud, scene, error).
        The order: an object the memory says is held is refused at once; the head
        camera; with `fresh_ok`, a fresh memory entry (target_memory's fresh(): a
        Found whose obj_cloud is None and whose entry carries the top); when the
        memory hints where it is, a hand camera aimed there (aimed_look); then the
        fixed look postures (hand_look). What is found is written to the memory
        (remember_seen). With `fresh_last`, when every camera failed, a fresh
        entry is the answer after all (the grasp's coarse target). Found.camera
        says which rule found it ('memory' for a fresh entry).
        """
        self.object_memory.note(obj)
        entry = self.object_memory.recall(obj)
        if entry is not None and entry.held_by is not None:
            if not self._hand_empty(entry.held_by):
                return None, (f'{obj!r} is held in the {entry.held_by} hand; release it '
                              'first (the memory says so)')
            self.get_logger().info(
                f'look: the {entry.held_by} gripper holds nothing now; {obj!r} is no '
                'longer held')
            self.object_memory.let_go(obj)
        obj_cloud, scene, err = head()
        if err is None:
            return Found(obj_cloud, scene, 'head', None, self.remember_seen(
                obj, obj_cloud, 'head', scene)), None
        why = [f'head camera: {err}']
        if gh.is_cancel_requested or run.remaining() <= 0.0 or not self.robot.look_postures:
            return None, why[0]
        if fresh_ok:
            fresh, stale = self.object_memory.fresh(obj, self.robot_now(),
                                                    self.pelvis_in_world())
            if fresh is not None:
                self.get_logger().info(
                    f'look: {obj!r} from a fresh memory entry ({fresh.source}, '
                    f'{self.robot_now() - fresh.stamp:.0f} s ago); no look needed')
                return Found(None, None, 'memory', None, fresh), None
            why.append(f'memory not fresh: {stale}')
        hint, no_hint = self.object_memory.hint(obj, self.robot_now(), self.pelvis_in_world())
        sight = None
        if hint is not None:
            point_p = self.memory_point_in_pelvis(hint)
            if point_p is None:
                why.append(f'memory: TF {hint.frame} -> pelvis unavailable')
            else:
                self.get_logger().info(
                    f'look: {obj!r} is remembered at pelvis ({point_p[0]:.3f}, '
                    f'{point_p[1]:.3f}, {point_p[2]:.3f}) ({hint.source}, '
                    f'{self.robot_now() - hint.stamp:.0f} s ago); aiming a hand camera there')
                sight, reason = self.aimed_look(obj, point_p, arms, run, gh)
                if sight is None:
                    # where the memory places it and which way it is likely out of
                    # reach, so the caller can step (the memory keeps it)
                    from .place import reach_hint
                    side = 'left' if point_p[1] >= 0.0 else 'right'
                    why.append(f'aimed look: {reason} '
                               f'({reach_hint(point_p, side, what="remembered point")})')
        else:
            why.append(f'memory: {no_hint}')
        if sight is None:
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, '; '.join(why)
            sight, reason = self.hand_look(obj, arms, run, gh)
            if sight is None:
                why.append(reason)
                if fresh_last:
                    fresh, _ = self.object_memory.fresh(obj, self.robot_now(),
                                                        self.pelvis_in_world())
                    if fresh is not None:
                        self.get_logger().warn(
                            f'look: no camera sees {obj!r} now ({"; ".join(why)}); '
                            f'using a fresh memory entry ({fresh.source}, '
                            f'{self.robot_now() - fresh.stamp:.0f} s ago) as its coarse '
                            'position')
                        return Found(None, None, 'memory', None, fresh), None
                return None, '; '.join(why)
        camera = f'{sight.arm}_hand'
        return Found(sight.obj_cloud, sight.scene, camera, sight.arm,
                     self.remember_seen(obj, sight.obj_cloud, camera, sight.scene)), None

    def _hand_empty(self, arm):
        """Return whether `arm`'s Magpie gripper reads empty or open (False when unknown)."""
        from .grasp import grip_failure
        if self.robot.hand != 'magpie':
            return False
        aperture = self.gripper_aperture(arm)
        return aperture is not None and grip_failure(aperture) is not None

    def remember_seen(self, obj, obj_cloud, source, scene=None):
        """
        Write `obj`'s cloud centroid and top-face centre to the memory, anchored; return the Entry.

        The top-face centre is place's (place.top_face_centre), so a fresh entry can
        stand in for the place target's detection. With the frame's `scene` cloud,
        the bottom found under the object (grasp.held_object_bottom) too, so a
        grasp from a fresh entry knows how tall what it holds is.
        """
        from .grasp import held_object_bottom
        from .place import top_face_centre
        cloud = np.asarray(obj_cloud, dtype=float)
        c, top = cloud.mean(axis=0), top_face_centre(cloud)
        bottom = held_object_bottom(cloud, scene) if scene is not None else None
        pts = [c, top] + ([bottom] if bottom is not None else [])
        ws = [self._transform_pose(pose_at(p), 'pelvis', self.world_frame) for p in pts]
        if all(w is not None for w in ws):
            anchored, frame = [_xyz(w) for w in ws], self.world_frame
        else:
            anchored, frame = [tuple(p) for p in pts], 'pelvis'
        return self.object_memory.remember(
            obj, anchored[0], frame, self.robot_now(), source, self.pelvis_in_world(),
            top=anchored[1], bottom=anchored[2] if bottom is not None else None)

    def pelvis_in_world(self):
        """Return the pelvis origin's (x, y, z) in the world frame, or None."""
        w = self._transform_pose(pose_at((0.0, 0.0, 0.0)), 'pelvis', self.world_frame)
        return None if w is None else (w.position.x, w.position.y, w.position.z)

    def head_may_see(self, obj):
        """
        Return (may_see, why): whether the head camera can plausibly see `obj` now.

        False only when the memory has a usable entry for it (hint()) and that point
        does not project into the head image (in_head_view): at a table the head
        sees over the blocks. Without an entry, the head's intrinsics or a TF, True.
        """
        entry, no_hint = self.object_memory.hint(obj, self.robot_now(), self.pelvis_in_world())
        if entry is None:
            return True, no_hint
        info = self.latest_caminfo()
        point_p = self.memory_point_in_pelvis(entry)
        if info is None or point_p is None or not info.header.frame_id:
            return True, 'no head intrinsics or TF to project the remembered point'
        cam = self._transform_pose(pose_at(point_p), 'pelvis', info.header.frame_id)
        if cam is None:
            return True, f'TF pelvis -> {info.header.frame_id} unavailable'
        p_cam = (cam.position.x, cam.position.y, cam.position.z)
        if in_head_view(p_cam, list(info.k), info.width, info.height):
            return True, 'the remembered point is in the head image'
        return False, (f'the remembered point (pelvis {point_p[0]:.2f}, {point_p[1]:.2f}, '
                       f'{point_p[2]:.2f}) lies outside the head image')

    def clear_head_view(self, obj, gh):
        """
        Move the arms to 'prep' (out of the head camera's view) when the head may see `obj`.

        Returns whether the arms may go on to the detection: True also when the
        prep is skipped because the head cannot see `obj` (head_may_see), so the
        hand look starts from where the arms are.
        """
        may_see, why = self.head_may_see(obj)
        if not may_see:
            self.get_logger().info(f"look: no 'prep' before detecting {obj!r}: {why}")
            return True
        return self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh)

    def memory_point_in_pelvis(self, entry):
        """Return a memory Entry's point in the pelvis frame now, or None without the TF."""
        if entry.frame == 'pelvis':
            return np.asarray(entry.point, dtype=float)
        p = self._transform_pose(pose_at(entry.point), entry.frame, 'pelvis')
        return None if p is None else np.array([p.position.x, p.position.y, p.position.z])

    def hand_look(self, obj, arms, run, gh):
        """
        Look for `obj` from the fixed look postures of `arms`: (Sighting, None) or (None, why).

        Opens the looking hands and moves the arms (look_posture), so a caller
        that holds something passes only its free arm. With both arms looking and
        both cameras finding `obj`, the sighting of the hand nearest it is returned.
        """
        arms = [a for a in arms if a in self.robot.look_postures]
        if not arms:
            return None, 'no hand camera to look with'
        where = ', '.join(f'{a} hand at {tuple(self.robot.look_postures[a][:3])}' for a in arms)
        return self._look_from(obj, arms, f'look {" and ".join(arms)}',
                               look_posture(self.robot, arms),
                               f'the look posture (pelvis frame: {where})', run, gh)

    def aimed_look(self, obj, point_p, arms, run, gh):
        """
        Look for `obj` with a hand camera aimed at `point_p`: (Sighting, None) or (None, why).

        `point_p`: where the memory places `obj`, (x, y, z) pelvis frame, m. The tries
        are the profile's look_poses that put the point in the camera's visible band,
        best first (look_aim.aimed_candidates), the ones the reach check passes before
        the ones it refuses; the first that sees `obj` is returned.
        """
        arms = [a for a in arms if a in self.robot.look_poses]
        if not arms:
            return None, 'no hand camera to look with'
        cams = {a: self._camera_model(a) for a in arms}
        why = [f'{a}: {cams[a][1]}' for a in arms if cams[a][0] is None]
        usable = {a: self.robot.look_poses[a] for a in arms if cams[a][0] is not None}
        tries = aimed_candidates(
            point_p, usable, lambda a, p: aim_error(point_p, p, *cams[a][0]))
        if not tries and usable:
            why.append('no look pose puts the remembered point in a hand image')
        # The reach model (golem_upper_ik's IK stepped from the measured arm) refuses
        # some of these poses that the planned move reaches (in the Blocks sim it
        # stopped 240 mm short of the staging orientation's poses, each reached
        # there), so a refused pose is tried after the ones it passes, not dropped.
        checked = []
        for arm, pose in tries:
            label = f'aimed look {arm} ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})'
            refused = self.reach_check(
                self.robot.pinch_frames[arm],
                [(posture_pose(pose), label, AIM_REACH_TOL, False)], None)
            if refused:
                self.get_logger().info(f'look: the reach model refuses {label}: {refused}')
            checked.append((bool(refused), arm, pose, label))
        for _, arm, pose, label in sorted(checked, key=lambda c: c[0]):
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during the aimed look'
            posture = {a: pose if a == arm else self.robot.prep_posture[a] for a in ARMS}
            sight, reason = self._look_from(
                obj, [arm], label, posture,
                f'the {arm} hand aimed at pelvis ({point_p[0]:.2f}, {point_p[1]:.2f}, '
                f'{point_p[2]:.2f})', run, gh)
            if sight is not None:
                return sight, None
            why.append(reason)
            if self.arm_halt_reason() is not None:
                break
        return None, '; '.join(why)

    def _camera_model(self, arm):
        """Return ((T_pinch_cam, k, (w, h)), None) of `arm`'s hand camera, or (None, why)."""
        frame = self.hand_frame(arm)
        if frame is None:
            return None, 'no hand-camera frame for its intrinsics'
        T = self._frame_transform(frame.frame_id, self.robot.pinch_frames[arm])
        if T is None:
            return None, f'TF {frame.frame_id} -> {self.robot.pinch_frames[arm]} unavailable'
        return (T, list(frame.info.k), (frame.info.width, frame.info.height)), None

    def _frame_transform(self, child, parent):
        """Return the 4x4 pose of TF frame `child` in `parent` (latest), or None."""
        o = self._transform_pose(Pose(orientation=Quaternion(w=1.0)), child, parent)
        return None if o is None else pose_to_matrix(o)

    def _look_from(self, obj, arms, name, posture, where, run, gh):
        """
        Move to `posture` (`name` in the log) and look for `obj` with `arms`' cameras.

        Returns (Sighting, None) or (None, why naming `where` the hands looked from).
        """
        # Closed fingers swing into the hand camera's image and hide the near
        # half of what it sees, so a looking hand opens first; the caller looks
        # only with hands that hold nothing.
        for arm in arms:
            if not self.open_gripper(arm):
                return None, f'the {arm} gripper did not open for the look'
        if not self.goto_posture(name, posture, outer_gh=gh):
            # The look needs the camera above the workspace, not the exact
            # posture: the wrist yaw can pin at its limit a few cm short, and
            # the frame's own TF places what it sees. Only a halt stops it.
            halt = self.arm_halt_reason()
            if halt is not None or gh.is_cancel_requested:
                return None, f'the move to {name!r} failed: {halt or "canceled"}'
            self.get_logger().warn(
                f'look: {name!r} was not reached; looking from where the hand stopped')
        self.get_clock().sleep_for(RclpyDuration(seconds=LOOK_SETTLE_SEC))
        after = stamp_tuple(self.get_clock().now().to_msg())
        sightings, why = {}, []
        for arm in arms:
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during the hand-camera look'
            frame = self._wait_frame(arm, after)
            if frame is None:
                why.append(f'{arm}: no hand-camera frame within {LOOK_FRAME_WAIT_SEC:.0f} s')
                continue
            sight, reason = self._sight(obj, arm, frame, after, gh)
            if sight is None:
                why.append(f'{arm}: {reason}')
            else:
                sightings[arm] = sight
            self._refresh_others(obj, arm, frame, after, gh)
        if not sightings:
            return None, (f'the {" and ".join(arms)} hand camera(s) did not find {obj!r} '
                          f'from {where}: {"; ".join(why)}')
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

    def _wait_frame(self, arm, after):
        """Return `arm`'s first hand frame stamped after `after`, waiting LOOK_FRAME_WAIT_SEC."""
        deadline = self.robot_now() + LOOK_FRAME_WAIT_SEC
        frame = self.hand_frame(arm, after=after)
        while frame is None and self.robot_now() < deadline:
            self.get_clock().sleep_for(RclpyDuration(seconds=0.1))
            frame = self.hand_frame(arm, after=after)
        return frame

    def _sight(self, obj, arm, frame, after, gh, ref=None):
        """
        Find `obj` in `arm`'s hand `frame`: (Sighting, None) or (None, why).

        Of several instances, the one nearest `ref` (pelvis frame; the hand when
        None). A box within EDGE_MARGIN_PX of the image's edge, or of either finger
        link's edge (look_aim.VISIBLE_U of the width), is left out: the object may
        be cut there, and its top face with it (in the Blocks sim a cube cut by the
        fingers to a 13 px strip put its top-face centre 4 cm off; one cut by the
        far link to a 10 px strip gave a 0-3 mm wide cloud that the grasp closed
        beside).
        """
        from .place import box_at_edge, EDGE_MARGIN_PX
        readings = self.servo_box_source.boxes(arm, obj, frame.color, frame.info, after, gh)
        if not readings:
            return None, 'no box'
        if readings[0].stamp != frame.stamp:
            frame = self.hand_frame(arm, stamp=readings[0].stamp)
            if frame is None:
                return None, 'the box is for a frame no longer cached'
        finger_edges = (VISIBLE_U[0] * frame.info.width + EDGE_MARGIN_PX,
                        VISIBLE_U[1] * frame.info.width - EDGE_MARGIN_PX)
        whole = [r for r in readings
                 if not box_at_edge(r.box, frame.info.width, frame.info.height)
                 and min(r.box[0], r.box[2]) > finger_edges[0]
                 and max(r.box[0], r.box[2]) < finger_edges[1]]
        if not whole:
            return None, (f'{len(readings)} box(es), each cut by the image edge '
                          f'or the fingers ({[[round(v) for v in r.box] for r in readings]})')
        if ref is None:
            hand = self._transform_pose(pose_at((0.0, 0.0, 0.0)),
                                        self.robot.grasp_frames[arm], 'pelvis')
            ref = (np.zeros(3) if hand is None
                   else np.array([hand.position.x, hand.position.y, hand.position.z]))
        centres = [self._box_centre_pelvis(frame, r.box) for r in whole]
        idx = nearest_index(centres, ref)
        if idx is None:
            return None, f'{len(whole)} box(es), none with depth beyond {LOOK_MIN_DEPTH_M} m'
        box = whole[idx].box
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

    def _refresh_others(self, obj, arm, frame, after, gh):
        """
        Write to the memory every other known object `arm`'s hand `frame` shows whole.

        With the `memory_refresh` parameter, for the object names the memory knows
        (at most MEMORY_REFRESH_MAX, held ones left out), the same box source,
        mask and lift as the target's; each costs one box query and one mask.
        """
        if not bool(self.get_parameter('memory_refresh').value):
            return
        names = [n for n in self.object_memory.names()
                 if memory_key(n) != memory_key(obj)
                 and (self.object_memory.recall(n) is None
                      or self.object_memory.recall(n).held_by is None)]
        seen = []
        for name in names[:MEMORY_REFRESH_MAX]:
            if gh.is_cancel_requested:
                return
            e = self.object_memory.recall(name)
            ref = None if e is None else self.memory_point_in_pelvis(e)
            sight, _ = self._sight(name, arm, frame, after, gh, ref)
            if sight is not None:
                self.remember_seen(name, sight.obj_cloud, f'{arm}_hand', sight.scene)
                seen.append(name)
        if seen:
            self.get_logger().info(f'look: the {arm} hand camera also saw {seen}; remembered')

    def _box_centre_pelvis(self, frame, box):
        """Return the median pelvis-frame point of a box's central quarter on a frame, or None."""
        mask = box_quarter_mask(frame.depth.shape, box)
        if mask is None:
            return None
        pts = self.frame_to_cloud(frame, mask, 'pelvis', LOOK_MIN_DEPTH_M)
        return None if pts is None or len(pts) == 0 else np.median(pts, axis=0)


def _xyz(pose):
    """Return a Pose's position as (x, y, z)."""
    return (pose.position.x, pose.position.y, pose.position.z)
