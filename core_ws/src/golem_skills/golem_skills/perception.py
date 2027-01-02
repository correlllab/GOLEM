"""Read camera frames, call vision models and project detections into robot frames."""

from dataclasses import dataclass
import math
import threading

from custom_ros_messages.srv import GraspGen, SamSegment
import numpy as np
from rclpy.duration import Duration as RclpyDuration
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformException

from .hand_camera import cut_sides, lift, mask_array, mask_box, own_pixels
from .perception_utils import transform_to_matrix
from .target_memory import SEEN_SOURCES
from .target_view import project_box, same_object_place, where_outside


# m, the depth range back-projected into clouds
DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 3.0
# Fewest object points worth planning on. Keep equal to
# graspgen_server.MIN_OBJECT_POINTS so a cloud the server would refuse is
# dropped here with an accurate message.
MIN_GRASP_POINTS = 30
# s of robot time between two looks for a late head picture
HEAD_POLL_SEC = 0.02
# Fewest valid depth pixels that place a free spot (skills/point_object.py)
MIN_POINT_PATCH_SAMPLES = 5


@dataclass(frozen=True)
class Boxed:
    """Hold where one picture shows an object, and how it was told from others."""

    # px, [x1, y1, x2, y2] on the colour grid
    box: list
    # whether the name alone picked it; else the box is where the memory places the object
    by_name: bool = False
    # whether the name fitted several objects, of which this is the best
    several: bool = False


class Perception:
    """Use the skill node's camera caches, TF buffer and ROS service clients."""

    def _on_color_image(self, msg: CompressedImage):
        """Cache the latest head-camera color frame and when it came (s of robot time)."""
        self._latest_image = msg
        self._latest_image_at = self.robot_now()
        self._head_cam.add_color(msg)

    def _on_depth_image(self, msg: CompressedImage):
        """Cache the latest head-camera aligned-depth frame."""
        self._head_cam.add_depth(msg)

    def _on_caminfo(self, msg: CameraInfo):
        """Cache the latest head-camera color CameraInfo."""
        self._latest_caminfo = msg
        self._head_cam.set_info(msg)

    def latest_image(self):
        """Return the latest head-camera color frame (CompressedImage), or None (_head_silent)."""
        return None if self._head_silent() else self._latest_image

    def _head_silent(self):
        """
        Return whether the head camera has been silent for head_frame_max_age, and log it.

        SAFETY: a silent camera's last picture shows the scene from where the robot stood
        then, and TF's latest pose would place it from where it stands now. The age counts from
        the picture's arrival, since its stamp may run ahead of TF. A late picture is waited
        for as long again.
        """
        limit = float(self.get_parameter('head_frame_max_age').value)
        if self._latest_image is None or limit <= 0.0:
            return False
        end = self.robot_now() + limit
        while self.robot_now() - self._latest_image_at > limit:
            if self.robot_now() >= end:
                age = self.robot_now() - self._latest_image_at
                self.get_logger().error(f'head camera: the last picture came {age:.1f} s ago '
                                        f'(head_frame_max_age {limit:.1f} s); not used')
                return True
            self._sleep_robot(HEAD_POLL_SEC, threading.Event())
        return False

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

    def segment_one(self, name, box, image, outer_gh=None):
        """
        Return (mono8 mask, None) of the one object called `name`, or (None, why).

        `box`: pixel-xyxy around it, or None for the name alone, which must then fit only one
        object in the picture. SAM's count of what fits as well (SamSegment.alike) decides.
        """
        mask, alike, why = self._segment_best(name, box, image, outer_gh)
        if alike > 1:
            return None, (f'{alike} objects fit {name!r} ' + ('and the box ' if box else '')
                          + 'alike; point at the one that is meant (~/point_object)')
        return mask, why

    def _segment_best(self, name, box, image, outer_gh):
        """Return (mask of the best fit, how many fit as well, None), or (None, 0, why)."""
        req = SamSegment.Request(image=image, text=name)
        req.positive_boxes = [float(v) for v in (box or [])]
        resp = self._call_service(self.sam_cli, req, 'SamSegment', outer_gh=outer_gh)
        if resp is None:
            return None, 0, 'SAM did not answer'
        if not resp.success:
            return None, 0, (f'SAM found no {name!r} ' + (
                'where it was last seen' if box else 'in the picture'))
        return resp.mask, resp.alike, None

    def known_object(self, obj):
        """Return the memory's Entry of `obj` when it says which object is meant, else None."""
        entry = self.object_memory.known(obj, self.robot_now(), self.pelvis_in_world())
        # after a jump of the odometry the entry's place is somewhere else
        return entry if entry is not None and self._step_look_at_odom() is None else None

    def find_box(self, obj, frame, gh, held_at=None, any_one=False, or_by_name=False):
        """
        Return (Boxed, None): where a camera's HandFrame shows `obj`, or (None, why not).

        An object the memory knows is only looked for where it was last seen: the projection
        of its corners (target_view.project_box). One nobody pointed at or saw yet is found
        by its name, if that fits one object in the picture, or, with `any_one`, the best of
        several. `held_at`: the pelvis-frame point where a hand holds it, in place of where
        it was seen. With `any_one` or `or_by_name` (an object that may have fallen or been
        moved) the name alone also stands in for one that is not where it was last seen.
        """
        known = self.known_object(obj) if held_at is None else self.object_memory.recall(obj)
        if known is not None and known.corners is not None:
            corners = self._corners_in_camera(known, frame, held_at)
            box = None if corners is None else project_box(
                corners, frame.info.k, frame.info.width, frame.info.height)
            if box is not None and (or_by_name or any_one):
                mask, _ = self.segment_one(obj, box, frame.color, gh)
                box = box if mask is not None else None
            if box is not None:
                return Boxed(box), None
            if not (any_one or or_by_name):
                return None, self._why_no_box(known, corners, frame, held_at is not None)
        mask, alike, why = self._segment_best(obj, None, frame.color, gh)
        if mask is not None and alike > 1 and not any_one:
            return None, (f'{alike} objects in the picture are called {obj!r}; point at the '
                          'one that is meant (~/point_object)')
        box = None if mask is None else mask_box(mask_array(mask))
        return (None, why or 'SAM\'s mask is empty') if box is None else (
            Boxed(box, True, alike > 1), None)

    def _why_no_box(self, entry, corners, frame, held):
        """
        Return why a memory Entry has no box on `frame`: the side its place lies on, how far.

        `corners`: _corners_in_camera's. The distances are horizontal, pelvis to object. When
        and from where it was seen is told only of an entry a camera wrote.
        """
        if corners is None:
            return ('whether its place is in the picture is not known: no transform to '
                    f'{frame.frame_id}')
        side = where_outside(corners, frame.info.k, frame.info.width, frame.info.height)
        told = []
        now = None if held or entry.frame == 'pelvis' else self.pelvis_in_world()
        if now is not None:
            told.append(f'{math.dist(now[:2], entry.point[:2]):.2f} m away now')
        if not held and entry.source in SEEN_SOURCES:
            ago = f'{self.robot_now() - entry.stamp:.0f} s ago'
            told.append(f'last seen {ago}' if now is None or entry.pelvis is None else
                        f'last seen from {math.dist(entry.pelvis[:2], entry.point[:2]):.2f} m, '
                        f'{ago}')
        return f'its place is {side}' + (f': {", ".join(told)}' if told else '')

    def _corners_in_camera(self, entry, frame, held_at=None):
        """Return a memory Entry's (8, 3) corners in `frame`'s optical frame, or None (no TF)."""
        corners, source = np.asarray(entry.corners), entry.frame
        if held_at is not None:
            # its size, as it stood, around the point in the hand
            now = self._pelvis_in_world() if source != 'pelvis' else np.eye(4)
            if now is None:
                return None
            corners = (corners - corners.mean(axis=0)) @ now[:3, :3] + np.asarray(held_at)
            source = 'pelvis'
        for when in (Time.from_msg(frame.color.header.stamp), Time()):
            try:
                T = transform_to_matrix(self.tf_buffer.lookup_transform(
                    frame.frame_id, source, when, timeout=RclpyDuration(seconds=0.5)).transform)
            except TransformException:
                continue
            return corners @ T[:3, :3].T + T[:3, 3]
        return None

    def misplaced(self, obj, cloud, now):
        """
        Return why a pelvis-frame `cloud` cannot be the object the memory knows, or None.

        `now`: the pelvis's world pose the cloud is in. None too for an object not known.
        """
        known = self.known_object(obj)
        if known is None or (known.frame != 'pelvis' and now is None):
            return None
        corners = np.asarray(known.corners)
        if known.frame != 'pelvis':
            corners = (corners - now[:3, 3]) @ now[:3, :3]
        return same_object_place(cloud, corners)

    def detect_object_cloud(self, obj, run, gh):
        """
        Locate `obj` in the head camera; return (obj_cloud, scene_cloud, None, seen_from, cut).

        find_box -> SAM mask -> pelvis-frame object cloud, plus the whole-frame scene cloud
        as obstacle context and the pelvis pose they belong to (head_sighting);
        (None, None, reason, None, []) on failure. The box, the mask and both clouds are of one
        frame.
        """
        frame = self.head_frame()
        if frame is None:
            return None, None, 'no head-camera frame', None, []
        boxed, why = self.find_box(obj, frame, gh)
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, None, 'detection canceled or timed out', None, []
        if boxed is None:
            return None, None, why, None, []
        return self.head_sighting(obj, frame, boxed, gh)

    def detect_whole(self, obj, run, gh):
        """
        Return detect_object_cloud's tuple, but a failure for an object the picture's edge cuts.

        The middle and the size of the part in view are not the object's, so a grasp leaves
        such an object to a hand camera.
        """
        sighting = self.detect_object_cloud(obj, run, gh)
        if sighting[-1]:
            why = f'{obj!r} is cut off at the {" and ".join(sighting[-1])} edge of the picture'
            return None, None, why, None, sighting[-1]
        return sighting

    def head_sighting(self, obj, frame, boxed, gh, held=False):
        """
        Segment `obj` on a head_frame; return (obj_cloud, scene_cloud, why not, seen_from, cut).

        `boxed`: find_box's answer on `frame`; what SAM finds there must be the object the
        memory knows (misplaced), unless its name alone picked it. Both clouds are in the pelvis
        frame of one moment, `seen_from`: the pelvis's world pose then (_pelvis_in_world, None
        without the world TF). Anchor or move the points with it, not with a later lookup: a
        standing robot sways 1 to 2 cm in between. With `held` the object moves with the robot,
        so both stay in the pelvis frame at the frame's stamp and `seen_from` is None.
        `cut`: the picture's sides that cut the object (hand_camera.cut_sides); its cloud is
        then only the part in view, with another middle, size and perhaps top.
        """
        mask, why = self.segment_one(obj, boxed.box, frame.color, gh)
        if mask is None:
            return None, None, why, None, []
        px, why = own_pixels(frame, mask_array(mask), DEPTH_MIN_M, DEPTH_MAX_M,
                             MIN_GRASP_POINTS)
        if px is None:
            return None, None, f'{obj!r}: {why}', None, []
        now = None if held else self._pelvis_in_world()
        obj_cloud = self.frame_to_cloud(frame, px, 'pelvis', now=now)
        if obj_cloud is None or len(obj_cloud) < MIN_GRASP_POINTS:
            return None, None, f'{obj!r} mask produced no usable cloud', None, []
        why = None if held or boxed.by_name else self.misplaced(obj, obj_cloud, now)
        if why is not None:
            return None, None, why, None, []
        scene = self.scene_to_cloud(target_frame='pelvis', frame=frame, now=now)
        around = mask_box(mask_array(mask))
        cut = cut_sides(around, mask.width, mask.height) if around else []
        return obj_cloud, scene, None, now, cut

    def head_frame(self):
        """
        Return the newest head-camera HandFrame (color, aligned depth, intrinsics), or None.

        Its depth is the one stamped nearest the color frame, within
        hand_camera.HAND_PAIR_MAX_SKEW_SEC: the two arrive apart, and while the robot
        sways the previous depth puts the object where it was a frame ago. None too while
        the camera is silent (_head_silent).
        """
        if self._head_silent():
            return None
        frame, why = self._head_cam.frame()
        if frame is None:
            self.get_logger().error(f'head_frame: {why or "missing color, depth or caminfo"}')
        return frame

    def frame_to_cloud(self, frame, mask, target_frame, min_depth=DEPTH_MIN_M, latest_ok=True,
                       now=None):
        """
        Back-project `mask` of a HandFrame into (N, 3) points in `target_frame`, or None.

        `mask` is bool HxW on the color grid, or None for every pixel with
        depth in (`min_depth`, DEPTH_MAX_M) [m]. The camera's pose is TF's at
        the frame's color stamp, so a camera that moved since is placed where
        it took the frame; with `latest_ok`, TF's latest when the stamp is not
        (yet) in the buffer. `now`: a _pelvis_in_world pose; points in the pelvis frame
        are then carried from the pelvis at the frame's stamp to it, as a standing base
        sways while the masks are made. Clouds that belong together share one `now`. None
        leaves them in the pelvis at the stamp, which is right for what the robot holds.
        None when TF has neither or the mask is off the depth grid.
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
        T = transform_to_matrix(tf.transform)
        if target_frame == 'pelvis' and now is not None:
            seen_from = self._pelvis_in_world(when) if when.nanoseconds else None
            if seen_from is None:
                self.get_logger().warn(
                    'frame_to_cloud: no pelvis pose in the world at the frame stamp; the '
                    'points are off by what the base swayed since')
            T = self._pelvis_moved_since(seen_from, now) @ T
        pts = lift(frame, mask, T, min_depth, DEPTH_MAX_M)
        if pts is None:
            self.get_logger().error(
                f'frame_to_cloud: mask {mask.shape} != depth {frame.depth.shape}')
        return pts

    def _pelvis_in_world(self, when=None, wait_sec=0.5):
        """
        Return the pelvis's 4x4 pose in self.world_frame at Time `when` (None: now), or None.

        `wait_sec`: s it waits at most for the TF.
        """
        try:
            tf = self.tf_buffer.lookup_transform(self.world_frame, 'pelvis', when or Time(),
                                                 timeout=RclpyDuration(seconds=wait_sec))
        except TransformException:
            return None
        return transform_to_matrix(tf.transform)

    def _pelvis_moved_since(self, seen_from, now=None):
        """
        Return the 4x4 that carries a pelvis-frame point seen from `seen_from` to the pelvis now.

        `seen_from`: a _pelvis_in_world pose, and so is `now` (None: the latest). The
        identity without `seen_from` or the world TF.
        """
        now = self._pelvis_in_world() if now is None else now
        if seen_from is None or now is None:
            return np.eye(4)
        return np.linalg.inv(now) @ seen_from

    def _depth_to_cloud(self, mask, target_frame, frame=None, now=None):
        """
        Back-project `mask` with a head depth frame into (N, 3) points in `target_frame`.

        `mask` is bool HxW on the color grid, or None for every valid pixel. `frame`: the
        head_frame the mask was made on, None for the latest. Returns None when depth,
        intrinsics or TF are unavailable.
        """
        frame = self.head_frame() if frame is None else frame
        return None if frame is None else self.frame_to_cloud(frame, mask, target_frame, now=now)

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

    def scene_to_cloud(self, target_frame='pelvis', frame=None, now=None):
        """
        Back-project a whole head_frame (None: the latest) into an (N, 3) cloud, or None.

        `now`: the pelvis pose a pelvis-frame cloud is carried to (frame_to_cloud).
        """
        return self._depth_to_cloud(None, target_frame, frame, now)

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
