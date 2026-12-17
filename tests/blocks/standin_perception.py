"""Serve gemini_query and sam_segment for the Blocks task from the sim's ground truth (ros container).

    python3 standin_perception.py [--ros-args -p jitter_px:=2.0 -p mask_grow_px:=-1 -p latency_s:=1.0]

A test-side stand-in for model_server's gemini_server and sam_server, so golem_skills'
motion can be developed without Gemini and SAM noise; golem_skills is unchanged and
calls these services as it calls the real ones. It reads /sim/ground_truth, which the
sim publishes only with the opt-in GOLEM_SIM_EXPERIMENT=1 (test_blocks_stack.sh sets it);
nothing in core_ws runs or imports this file.

Each request's mask is the cube's visible pixels in the request's colour image, from the
camera its header.frame_id names (the head's or either hand's colour optical frame, as
golem_skills sends them; any other frame is refused): the cubes' ground-truth poses
projected through camera-from-world = TF(<optical frame> <- pelvis) at the image's stamp
x inverse(ground-truth pelvis) nearest that stamp, with that camera's camera_info and
every cube occluding (projection.visible_mask), then gated by the cube's own colour in
the request's JPEG, which drops the pixels the grey or black gripper, its fingers or the
arm cover. The gate is hue and saturation only, so it holds from the head's ~0.8 m to a
hand camera's 0.1-0.4 m; min_pixels (30) is far below a cube's area in either (a hand
camera at its default 256x256 sees a cube at 0.4 m as about 30x30 px), so it only drops
slivers.

  gemini_query  the three golem_skills locate prompts (base.GEMINI_GRASP_PROMPT, one box;
                grasp_detection.GEMINI_MULTI_GRASP_PROMPT, a box per instance;
                grasp_servo.GEMINI_SERVO_PROMPT on a hand image, one bare object); the reply
                is perception_utils.gemini_boxes' format, [] (the servo's {}) when no cube
                of the name shows at least min_pixels.
  sam_segment   `text` picks the cube(s); with a positive box the mask is the candidate
                lying in it (at least box_inside of its pixels), so "block" plus a box
                resolves to one cube. mono8 0/255, the image's size, step == width.

Start-up self-check, on the head camera: it serves nothing until, in one live frame, of the cubes with at
least min_pixels projected, at least two (or all, if fewer are in view) have check_fraction
of their pixels in their own colour and none has its mask on another cube's colour
(projection.self_check_verdict); a cube whose mask is mostly no cube's colour is occluded
(the robot's hands at start-up), logged and not held against it. A wrong frame convention
or a stale TF puts no mask on its colour, so it fails; each failed check logs an error,
retried every 2 s. The colour gate (projection.colour_gate) takes a saturation floor of
min_saturation (0.3: a lit top face from above reads about 0.5), but table_saturation
(0.6) for a cube whose hue band holds the table's tan (the orange one; the table reads
about 0.45), and no near-black pixel.
When no cube projects into the image the check cannot be made: it logs a warning with
each cube's centre pixel and serves (every cube then answers as not visible). Each hand
camera's first frame logs its size and each cube's centre pixel in it.
Readiness is latched on /blocks_standin/ready (std_msgs/Bool, transient local).

Parameters (all off by default): jitter_px (px, uniform box jitter on Gemini boxes),
mask_grow_px (px, >0 dilates, <0 erodes the SAM mask), latency_s (s of wall time added
before each reply), overlay_dir (each answer's image with its masks and boxes drawn,
saved as NNN_<camera>_<kind>_<object>.png); min_pixels, hue_tol_deg, min_saturation, check_fraction, box_inside.
"""
import json
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import projection as P  # noqa: E402

# The Blocks task's cubes, copied from golem_robocasa/blocks_env.py (TABLE_NEAR_X, BLOCK_SIDE,
# BLOCKS' names and RGBA), which the ros container does not mount; keep them in step.
TABLE_NEAR_X = 0.20  # m, world
BLOCK_SIDE = 0.05  # m
BLOCK_RGB = {
    "block_red": (0.85, 0.10, 0.10),
    "block_green": (0.10, 0.65, 0.20),
    "block_blue": (0.10, 0.25, 0.85),
    "block_yellow": (0.95, 0.85, 0.10),
    "block_orange": (0.95, 0.50, 0.05),
    "block_purple": (0.55, 0.15, 0.70),
}
# camera -> its colour optical frame (golem_robocasa/realsense_profile.yaml) and topic
# namespace (h12_sensors.py); a request image's header.frame_id picks the camera.
CAMERAS = {
    "head": "head_color_optical_frame",
    "left_hand": "left_hand_color_optical_frame",
    "right_hand": "right_hand_color_optical_frame",
}
FRAME_CAMERA = {frame: cam for cam, frame in CAMERAS.items()}
BASE_FRAME = "pelvis"
COLOR_TOPIC = "/realsense/{}/color/image_raw/compressed"
INFO_TOPIC = "/realsense/{}/color/camera_info"
READY_TOPIC = "/blocks_standin/ready"
GT_KEEP_S = 5.0  # s of sim time of ground truth kept for stamp matching
GT_MAX_SKEW_S = 0.1  # s of sim time: a farther ground-truth sample does not match an image


class StandinPerception(Node):
    """Serve gemini_query and sam_segment from the cubes' ground-truth poses."""

    def __init__(self):
        """Declare the knobs, subscribe to ground truth, the camera and TF, and offer both services."""
        # Sim time: image stamps and /sim/ground_truth's "t" are both on the sim's /clock.
        super().__init__("standin_perception",
                         parameter_overrides=[Parameter("use_sim_time", value=True)])
        p = {"jitter_px": 0.0, "mask_grow_px": 0, "latency_s": 0.0, "min_pixels": 30,
             "hue_tol_deg": 15.0, "min_saturation": 0.3, "table_saturation": 0.6, "check_fraction": 0.5, "box_inside": 0.8,
             "overlay_dir": ""}
        for k, v in p.items():
            self.declare_parameter(k, v)
        self.rng = np.random.default_rng()
        self.lock = threading.Lock()
        self.gt = deque()  # (sim t, pelvis 4x4, {body: 4x4})
        self.info = {}  # camera -> CameraInfo
        self.last_image = {}  # camera -> the latest CompressedImage
        self.hand_logged = set()  # hand cameras whose block projections were logged
        self.ready = False
        self.checks = 0  # self-check attempts with a scene
        self.answers = 0
        self.last_stamp = None  # (image stamp, ground-truth sample time) of the latest scene, s of sim time  # answers so far, numbering the overlays
        # Latched readiness: true once the self-check has passed (stack_harness waits on it).
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.ready_pub = self.create_publisher(Bool, READY_TOPIC, latched)
        self.ready_pub.publish(Bool(data=False))
        group = ReentrantCallbackGroup()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self, spin_thread=False)
        self.create_subscription(String, "/sim/ground_truth", self._on_gt, 50, callback_group=group)
        for cam in CAMERAS:
            self.create_subscription(CameraInfo, INFO_TOPIC.format(cam),
                                     lambda m, c=cam: self.info.__setitem__(c, m),
                                     qos_profile_sensor_data, callback_group=group)
            self.create_subscription(CompressedImage, COLOR_TOPIC.format(cam),
                                     lambda m, c=cam: self.last_image.__setitem__(c, m),
                                     qos_profile_sensor_data, callback_group=group)
        from custom_ros_messages.srv import GeminiPoint, GeminiQuery, SamSegment
        self.create_service(GeminiQuery, "gemini_query", self._on_gemini, callback_group=group)
        self.create_service(GeminiPoint, "gemini_point", self._on_gemini_point, callback_group=group)
        self.create_service(SamSegment, "sam_segment", self._on_sam, callback_group=group)
        self.create_timer(2.0, self._self_check, callback_group=group)
        self.get_logger().info("stand-in perception up; serving once the self-check passes")

    def _param(self, name):
        """Return parameter `name`'s value."""
        return self.get_parameter(name).value

    def _on_gt(self, msg):
        """Keep a ground-truth sample: the pelvis and every block, world frame."""
        d = json.loads(msg.data)
        if "pelvis" not in d:
            return
        cubes = {n: P.pose_to_matrix(pose) for n, pose in d["objects"].items() if n in BLOCK_RGB}
        with self.lock:
            self.gt.append((float(d["t"]), P.pose_to_matrix(d["pelvis"]), cubes))
            while self.gt and self.gt[-1][0] - self.gt[0][0] > GT_KEEP_S:
                self.gt.popleft()

    def _gt_at(self, t):
        """Return the ground-truth sample nearest sim time t (s), or None when none is within GT_MAX_SKEW_S."""
        with self.lock:
            samples = list(self.gt)
        return P.sample_near(samples, t, GT_MAX_SKEW_S)

    def _scene(self, image_msg):
        """Return (camera, camera <- world, cubes, rgb image, camera name) for an image, or (None, reason).

        The camera is the one whose colour optical frame the image's header.frame_id names.
        """
        name = FRAME_CAMERA.get(image_msg.header.frame_id)
        if name is None:
            return None, (f"image frame {image_msg.header.frame_id!r} is none of the stand-in's cameras "
                          f"{sorted(FRAME_CAMERA)}")
        info = self.info.get(name)
        if info is None:
            return None, f"no {name} camera_info yet"
        frame = CAMERAS[name]
        stamp = image_msg.header.stamp
        t = stamp.sec + stamp.nanosec * 1e-9
        # The image's own moment: the blocks and the pelvis from the ground truth at its stamp,
        # the camera from TF at its stamp (the hand may have moved since).
        gt = self._gt_at(t)
        if gt is None:
            with self.lock:
                span = (self.gt[0][0], self.gt[-1][0]) if self.gt else None
            return None, (f"no ground truth within {GT_MAX_SKEW_S} s of the image stamp {t:.3f} "
                          f"(buffer {span}); refusing")
        self.last_stamp = (t, gt[0])
        try:
            tf = self.tf.lookup_transform(frame, BASE_FRAME, Time(seconds=t),
                                          timeout=Duration(seconds=0.2))
        except TransformException as e:
            return None, f"no TF {frame} <- {BASE_FRAME} at {t:.3f}: {e}"
        tr, q = tf.transform.translation, tf.transform.rotation
        T_cam_pelvis = P.pose_to_matrix([tr.x, tr.y, tr.z, q.w, q.x, q.y, q.z])
        T_cam_world = T_cam_pelvis @ P.invert(gt[1])
        bgr = cv2.imdecode(np.frombuffer(bytes(image_msg.data), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return None, "the request image does not decode"
        h, w = bgr.shape[:2]
        k = info.k
        sx, sy = w / float(info.width), h / float(info.height)
        cam = P.Camera(k[0] * sx, k[4] * sy, k[2] * sx, k[5] * sy, w, h)
        return (cam, T_cam_world, gt[2], cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), name), None

    def _colour_gate(self, rgb, body):
        """Return a bool image of the pixels in `body`'s colour (projection.colour_gate)."""
        return P.colour_gate(rgb, BLOCK_RGB[body], self._param("hue_tol_deg"), self._param("min_saturation"),
                             self._param("table_saturation"))

    def _masks(self, scene, bodies):
        """Return {body: (gated mask, projected pixel count)} for the bodies in view."""
        cam, T_cam_world, cubes, rgb, _ = scene
        out = {}
        for b in bodies:
            if b not in cubes:
                continue
            mask, _ = P.visible_mask(cam, T_cam_world, cubes, b, BLOCK_SIDE)
            if mask is None:
                continue
            out[b] = (mask & self._colour_gate(rgb, b), int(mask.sum()))
        return out

    def _self_check(self):
        """Check every in-view block's projection against its colour in the live head image; serve once one passes.

        Also logs, once per hand camera, where each block's centre projects in it.
        """
        self._log_hand_projections()
        if self.ready or "head" not in self.last_image:
            return
        scene, why = self._scene(self.last_image["head"])
        if scene is None:
            self.get_logger().warn(f"self-check waiting: {why}")
            return
        cam, T_cam_world, cubes, rgb, _ = scene
        masks, fractions = {}, {}
        for b in cubes:
            if b not in BLOCK_RGB:
                continue
            mask, _ = P.visible_mask(cam, T_cam_world, cubes, b, BLOCK_SIDE)
            if mask is None or mask.sum() < self._param("min_pixels"):
                continue
            n = float(mask.sum())
            own = (mask & self._colour_gate(rgb, b)).sum() / n
            other = max((mask & self._colour_gate(rgb, o)).sum() / n for o in BLOCK_RGB if o != b)
            masks[b], fractions[b] = (mask, int(n)), (float(own), float(other))
        passed, matched, occluded, misplaced = P.self_check_verdict(fractions, self._param("check_fraction"))
        checked = [f"{b} own {own:.2f} other {other:.2f}" for b, (own, other) in fractions.items()]
        bad = [] if passed else (misplaced or sorted(set(fractions) - set(matched)))
        if self.checks < 3 or not bad:
            label = "ok" if checked and not bad else ("failed" if bad else "unverified")
            self._overlay(scene[3], "head", "selfcheck", label,
                          [(m, P.mask_box(m)) for m, _ in masks.values()])
        self.checks += 1
        if not checked:
            # Nothing to check the frames against: serve (the skills then see no block), and say
            # where each block projects, so a layout outside the camera's view is plain.
            cam = scene[0]
            self.get_logger().warn(
                f"self-check unverified: no block projects into the {cam.width}x{cam.height} head image "
                f"({self._where(scene)}); serving, every block answers as not visible")
            self.ready = True
            self.ready_pub.publish(Bool(data=True))
            return
        if not passed:
            self.get_logger().error(
                f"self-check failed: matched {matched}, on another block's colour {misplaced}, occluded "
                f"{occluded} ({', '.join(checked)}); refusing to serve: wrong frame convention or TF?")
            return
        if occluded:
            self.get_logger().info(f"self-check: {occluded} occluded in the head image (mask mostly not a block's "
                                   "colour: the robot's hands or arms)")
        self.ready = True
        self.ready_pub.publish(Bool(data=True))
        self.get_logger().info(f"self-check passed ({', '.join(checked)}); serving gemini_query and sam_segment")

    def _where(self, scene):
        """Return where each block's centre projects in a scene's camera, as log text."""
        cam, T_cam_world, cubes = scene[:3]
        out = []
        for blk, T in cubes.items():
            px = P.centre_pixel(cam, T_cam_world, T)
            out.append(f"{blk} " + ("behind the camera" if px is None else f"px ({px[0]:.0f}, {px[1]:.0f})"))
        return ", ".join(out)

    def _log_hand_projections(self):
        """Log once per hand camera its image size and where each block's centre projects in it."""
        for name in ("left_hand", "right_hand"):
            if name in self.hand_logged or name not in self.last_image:
                continue
            scene, why = self._scene(self.last_image[name])
            if scene is None:
                continue
            self.hand_logged.add(name)
            cam = scene[0]
            self.get_logger().info(f"{name} camera {cam.width}x{cam.height}: {self._where(scene)}")

    def _overlay(self, rgb, camera, kind, obj, masks):
        """Save rgb with each (mask, box) drawn into overlay_dir as NNN_<camera>_<kind>_<obj>.png, when set."""
        d = self._param("overlay_dir")
        if not d:
            return
        os.makedirs(d, exist_ok=True)
        img = rgb.copy()
        for mask, box in masks:
            img[mask] = (0.5 * img[mask] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
            if box is not None:
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 255), 1)
        with self.lock:
            self.answers += 1
            n = self.answers
        name = f"{n:03d}_{camera}_{kind}_{obj.replace(' ', '_')[:40]}.png"
        cv2.imwrite(os.path.join(d, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def _age(self):
        """Return the latest scene's image stamp, ground-truth sample and age at the answer, as log text."""
        if self.last_stamp is None:
            return "no stamp"
        now = self.get_clock().now().nanoseconds * 1e-9
        stamp, gt_t = self.last_stamp
        return f"image stamp {stamp:.3f}, ground truth {gt_t:.3f}, answered {now - stamp:.2f} s after the image"

    def _delay(self):
        """Sleep latency_s of wall time, the knob that mimics model latency."""
        if self._param("latency_s") > 0:
            time.sleep(self._param("latency_s"))

    def _on_gemini(self, req, resp):
        """Answer a locate prompt with the named cubes' boxes in Gemini's reply format."""
        self._delay()
        resp.success = True
        parsed = P.parse_prompt(req.prompt)
        if not self.ready:
            resp.success, resp.message, resp.response = False, "stand-in self-check has not passed", ""
            self.get_logger().error("gemini_query refused: the self-check has not passed")
            return resp
        if parsed is None:
            resp.response, resp.message = "[]", "unrecognised prompt"
            self.get_logger().warn(f"gemini_query: unrecognised prompt {req.prompt[:60]!r} -> []")
            return resp
        kind, obj = parsed
        bodies = P.bodies_for(obj) or []
        scene, why = self._scene(req.image)
        if scene is None:
            resp.response, resp.message = ("{}" if kind == "servo" else "[]"), why
            self.get_logger().warn(f"gemini_query {kind} {obj!r}: {why} -> {resp.response}")
            return resp
        cam = scene[0]
        found = []
        for b, (gated, _) in self._masks(scene, bodies).items():
            n = int(gated.sum())
            if n >= self._param("min_pixels"):
                box = np.array(P.mask_box(gated), float)
                j = self._param("jitter_px")
                if j > 0:
                    box += self.rng.uniform(-j, j, 4)
                found.append((n, b, [float(v) for v in box]))
        found.sort(key=lambda f: -f[0])
        if kind != "multi":
            found = found[:1]
        masks = self._masks(scene, [f[1] for f in found])
        self._overlay(scene[3], scene[4], "gemini", obj, [(masks[b][0], box) for _, b, box in found])
        if kind == "servo":
            resp.response = P.servo_reply(found[0][2] if found else None, cam.width, cam.height)
        else:
            resp.response = P.gemini_reply([f[2] for f in found], cam.width, cam.height, obj)
        resp.message = "stand-in"
        self.get_logger().info(
            f"gemini_query {kind} {obj!r} ({scene[4]}, {self._age()}): " + (", ".join(
                f"{b} {n} px box {[round(v) for v in box]}" for n, b, box in found) or "none visible -> []"))
        return resp

    def _overlay_points(self, rgb, camera, obj, points):
        """Save rgb with each pointed (u, v, label) marked with a crosshair into overlay_dir."""
        d = self._param("overlay_dir")
        if not d:
            return
        os.makedirs(d, exist_ok=True)
        img = rgb.copy()
        for idx, (u, v, _lbl) in enumerate(points):
            cx, cy = int(round(u)), int(round(v))
            colour = (0, 255, 0) if idx == 0 else (255, 255, 0)
            cv2.drawMarker(img, (cx, cy), colour, cv2.MARKER_CROSS, 14, 2)
        with self.lock:
            self.answers += 1
            n = self.answers
        name = f"{n:03d}_{camera}_point_{obj.replace(' ', '_')[:40]}.png"
        cv2.imwrite(os.path.join(d, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def _on_gemini_point(self, req, resp):
        """Answer a pointing prompt from ground truth: empty table spots or block top centres."""
        from geometry_msgs.msg import Point
        self._delay()
        resp.success = False
        if not self.ready:
            resp.message = "stand-in self-check has not passed"
            self.get_logger().error("gemini_point refused: the self-check has not passed")
            return resp
        prompt = (req.prompt or "").strip()
        if not prompt:
            resp.message = "empty pointing prompt"
            return resp
        scene, why = self._scene(req.image)
        if scene is None:
            resp.message = why
            self.get_logger().warn(f"gemini_point {prompt!r}: {why}")
            return resp
        cam, T_cam_world, cubes, rgb, cam_name = scene
        pts = []
        if P.is_table_spot_prompt(prompt):
            if cubes:
                table_z = min(float(T[2, 3]) for T in cubes.values()) - BLOCK_SIDE / 2.0
                pts = P.empty_table_spots(
                    cam, T_cam_world, cubes, TABLE_NEAR_X, table_z, BLOCK_SIDE, prompt)
        else:
            bodies = P.bodies_for(prompt) or []
            found = []
            for b, (gated, _) in self._masks(scene, bodies).items():
                n = int(gated.sum())
                if n < self._param("min_pixels"):
                    continue
                px = P.top_face_pixel(cam, T_cam_world, cubes[b], BLOCK_SIDE)
                if px is None:
                    continue
                u, v = px
                if not (4.0 <= u <= cam.width - 5.0 and 4.0 <= v <= cam.height - 5.0):
                    continue
                iu, iv = int(round(u)), int(round(v))
                patch = gated[max(0, iv - 3):min(cam.height, iv + 4),
                              max(0, iu - 3):min(cam.width, iu + 4)]
                if not patch.any():
                    continue
                found.append((n, u, v, b))
            found.sort(key=lambda item: -item[0])
            pts = [(u, v, b) for _, u, v, b in found[:1]]
        j = float(self._param("jitter_px"))
        out_pts = []
        for u, v, lbl in pts:
            if j > 0:
                u = float(np.clip(u + self.rng.uniform(-j, j), 0.0, cam.width - 1.0))
                v = float(np.clip(v + self.rng.uniform(-j, j), 0.0, cam.height - 1.0))
            out_pts.append((u, v, lbl))
            resp.points.append(Point(x=float(u), y=float(v), z=0.0))
            resp.labels.append(lbl)
        self._overlay_points(rgb, cam_name, prompt, out_pts)
        resp.success = True
        resp.raw_response = json.dumps([
            {"point": [round(v / cam.height * 1000.0, 1), round(u / cam.width * 1000.0, 1)],
             "label": lbl}
            for u, v, lbl in out_pts
        ])
        resp.message = "stand-in"
        self.get_logger().info(
            f"gemini_point {prompt!r} ({cam_name}, {self._age()}): "
            + (", ".join(f"{lbl} ({u:.1f}, {v:.1f})" for u, v, lbl in out_pts) or "none visible -> []"))
        return resp

    def _on_sam(self, req, resp):
        """Return the visible mask of the cube `text` names, the one inside the positive box when given."""
        self._delay()
        resp.success, resp.score = False, 0.0
        if not self.ready:
            resp.message = "stand-in self-check has not passed"
            self.get_logger().error("sam_segment refused: the self-check has not passed")
            return resp
        box = list(req.positive_boxes[:4]) if len(req.positive_boxes) >= 4 else None
        bodies = P.bodies_for(req.text) or (list(BLOCK_RGB) if box else [])
        scene, why = self._scene(req.image)
        if scene is None:
            resp.message = why
            self.get_logger().warn(f"sam_segment {req.text!r}: {why}")
            return resp
        cam = scene[0]
        best = None
        for b, (gated, _) in self._masks(scene, bodies).items():
            n = int(gated.sum())
            if n < self._param("min_pixels"):
                continue
            if box is not None:
                x1, y1, x2, y2 = box
                inside = int(gated[max(int(y1), 0):int(np.ceil(y2)), max(int(x1), 0):int(np.ceil(x2))].sum())
                if inside < self._param("box_inside") * n:
                    continue
                key = inside
            else:
                key = n
            if best is None or key > best[0]:
                best = (key, b, gated)
        if best is None:
            self._overlay(scene[3], scene[4], "sam_none", req.text or "none", [])
            resp.message = f"no visible block for {req.text!r}" + (f" inside box {[round(v) for v in box]}" if box else "")
            self.get_logger().info(f"sam_segment {req.text!r} box {box}: {resp.message}")
            return resp
        _, body, mask = best
        grow = int(self._param("mask_grow_px"))
        m8 = mask.astype(np.uint8) * 255
        if grow:
            kernel = np.ones((2 * abs(grow) + 1, 2 * abs(grow) + 1), np.uint8)
            m8 = cv2.dilate(m8, kernel) if grow > 0 else cv2.erode(m8, kernel)
        out = Image()
        out.header = req.image.header
        out.height, out.width = cam.height, cam.width
        out.encoding, out.is_bigendian, out.step = "mono8", 0, cam.width
        out.data = m8.tobytes()
        resp.mask, resp.success, resp.score = out, True, 1.0
        self._overlay(scene[3], scene[4], "sam", req.text or body, [(m8 > 0, box)])
        resp.message = f"stand-in: {body}"
        self.get_logger().info(f"sam_segment {req.text!r} ({scene[4]}, {self._age()}) box {box}: {body} {int((m8 > 0).sum())} px "
                               f"box {P.mask_box(m8 > 0)}")
        return resp


def main():
    """Spin the stand-in on a multi-threaded executor until interrupted."""
    rclpy.init()
    node = StandinPerception()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
