"""Read camera frames, call vision models and project detections into robot frames."""

import threading

from custom_ros_messages.srv import GeminiPoint, GeminiQuery, GraspGen, SamSegment
import numpy as np
from rclpy.duration import Duration as RclpyDuration
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformException

from .hand_camera import cut_sides, lift, mask_array, mask_box
from .perception_utils import gemini_boxes, transform_to_matrix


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
# s of robot time between two looks for a late head picture
HEAD_POLL_SEC = 0.02
# Fewest valid depth pixels required in that patch to accept a 3-D place point
MIN_POINT_PATCH_SAMPLES = 5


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
        resp = self._ask_sam(text, positive_boxes, negative_boxes, image, outer_gh)
        return None if resp is None or not resp.success else resp.mask

    def segment_one(self, name, box, image, outer_gh=None):
        """
        Return (mono8 mask, None) of the one object called `name`, or (None, why).

        `box`: pixel-xyxy around it, or None for the name alone, which must then fit only one
        object in the picture. SAM's count of what fits as well (SamSegment.alike) decides.
        """
        resp = self._ask_sam(name, box, None, image, outer_gh)
        if resp is None:
            return None, 'SAM did not answer'
        if not resp.success:
            return None, f'SAM found no {name!r} ' + ('in the box' if box else 'in the picture')
        if resp.alike > 1:
            return None, (f'{resp.alike} objects fit {name!r} '
                          + ('and the box ' if box else '')
                          + 'alike; point at the one that is meant (~/point_object)')
        return resp.mask, None

    def _ask_sam(self, text, positive_boxes, negative_boxes, image, outer_gh):
        """Call sam_segment (segment's arguments); return its response, or None."""
        img = image if image is not None else self.latest_image()
        if img is None:
            self.get_logger().error('segment: no head-camera image yet')
            return None
        req = SamSegment.Request()
        req.image = img
        req.text = text or ''
        req.positive_boxes = [float(v) for v in (positive_boxes or [])]
        req.negative_boxes = [float(v) for v in (negative_boxes or [])]
        return self._call_service(self.sam_cli, req, 'SamSegment', outer_gh=outer_gh)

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
        Locate `obj` in the head camera; return (obj_cloud, scene_cloud, None, seen_from, cut).

        Gemini box -> SAM mask -> pelvis-frame object cloud, plus the
        whole-frame scene cloud as obstacle context and the pelvis pose they
        belong to (head_sighting); (None, None, reason, None, []) on failure.
        The place skill uses it for the place target (the grasp skill has its own
        detect_object / segment_object). SAM always gets the object name, and
        Gemini's box too when there is one, so text and box together pick the
        right instance. The mask and both clouds are of one frame.
        """
        box = self._gemini_box(obj, run, gh)
        # None from Gemini is also a legitimate "no box", so tell a cancel or
        # timeout apart here before spending the SAM call
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, None, 'detection canceled or timed out', None, []
        frame = self.head_frame()
        if frame is None:
            return None, None, 'no head-camera frame', None, []
        return self.head_sighting(obj, frame, box, gh)

    def head_sighting(self, obj, frame, box, gh, held=False):
        """
        Segment `obj` on a head_frame; return (obj_cloud, scene_cloud, why not, seen_from, cut).

        `box`: the pixel box SAM gets beside the name, or None. Both clouds are in the pelvis
        frame of one moment, `seen_from`: the pelvis's world pose then (_pelvis_in_world, None
        without the world TF). Anchor or move the points with it, not with a later lookup: a
        standing robot sways 1 to 2 cm in between. With `held` the object moves with the robot,
        so both stay in the pelvis frame at the frame's stamp and `seen_from` is None.
        `cut`: the picture's sides that cut the object (hand_camera.cut_sides); its cloud is
        then only the part in view, with another middle, size and perhaps top.
        """
        mask = self.segment(text=obj, positive_boxes=box, image=frame.color, outer_gh=gh)
        if mask is None:
            return None, None, f'no mask for {obj!r}', None, []
        now = None if held else self._pelvis_in_world()
        obj_cloud = self.mask_to_cloud(mask, target_frame='pelvis', frame=frame, now=now)
        if obj_cloud is None:
            return None, None, f'{obj!r} mask produced no usable cloud', None, []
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

    def _pelvis_in_world(self, when=None):
        """Return the pelvis's 4x4 pose in self.world_frame at Time `when` (None: now), or None."""
        try:
            tf = self.tf_buffer.lookup_transform(self.world_frame, 'pelvis', when or Time(),
                                                 timeout=RclpyDuration(seconds=0.5))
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

    def mask_to_cloud(self, mask_msg, target_frame='pelvis', frame=None, now=None):
        """
        Back-project a mono8 mask with a head depth frame into an (N, 3) object cloud.

        `frame`: the head_frame the mask was made on, None for the latest. Pass it: a
        standing robot sways while the mask is made, and a later depth image puts the
        mask beside the object. `now`: the pelvis pose a pelvis-frame cloud is carried to
        (frame_to_cloud).

        The cloud is in `target_frame`; None when fewer than MIN_GRASP_POINTS
        are valid. The mask must be on the color grid, which the aligned depth
        shares.
        """
        if mask_msg is None:
            self.get_logger().error('mask_to_cloud: missing mask')
            return None
        mask = (np.frombuffer(bytes(mask_msg.data), dtype=np.uint8)
                .reshape(mask_msg.height, mask_msg.width) > 127)
        pts = self._depth_to_cloud(mask, target_frame, frame, now)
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

    def scene_to_cloud(self, target_frame='pelvis', frame=None, now=None):
        """
        Back-project a whole head_frame (None: the latest) into an (N, 3) cloud, or None.

        `now`: the pelvis pose a pelvis-frame cloud is carried to (frame_to_cloud).
        """
        return self._depth_to_cloud(None, target_frame, frame, now)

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
