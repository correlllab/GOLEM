"""
Find a grasp target with YOLO on the head camera and segment it with SAM.

GraspDetection is a mixin used by the grasp skills:

  1. detect_object_yolo(): ensures `target_object` is in yolo_server's live
     `queries` parameter, waits for a head-camera DetectionBundle matching it,
     and picks the instance closest to the grasping arm;
  2. segment_object(): calls the sam_segment service on sam_server with the
     YOLO box (and text prompt) on that frame, then back-projects the mask into
     the pelvis frame with the aligned head depth.
"""

import threading

import numpy as np

from geometry_msgs.msg import Point
from custom_ros_messages.msg import Detection

from ..base import ROBOT_WAIT_POLL_SEC
from ..grasp_synthesis.common import pose_at


# s of robot time to wait for a head-camera YOLO DetectionBundle matching the target
YOLO_DETECT_WAIT_SEC = 3.0

# Friendly phrases for the battery-workcell YOLO class labels (yolo_server's
# DEFAULT_QUERIES, including its 'OrageCover' spelling), so either the YOLO
# class label or its plain phrase matches detections and prompts SAM cleanly.
GEMINI_NAMES = {'bolt': 'bolt', 'busbar': 'bus bar', 'interiorscrew': 'interior screw',
                'nut': 'nut', 'oragecover': 'orange cover', 'screw': 'screw',
                'screwhole': 'screw hole'}

_CANONICAL_ALIASES = {
    **{k: v.replace(' ', '') for k, v in GEMINI_NAMES.items()},
    **{v.replace(' ', ''): v.replace(' ', '') for v in GEMINI_NAMES.values()},
}


def perception_name(obj):
    """Return the phrase perception queries use for `obj`: a class label's alias or `obj`."""
    return GEMINI_NAMES.get(obj.strip().lower(), obj.strip())


def _canonical_label(text):
    """Normalize `text` for label matching (lowercase, no spaces/underscores/hyphens)."""
    key = ''.join(ch for ch in (text or '').lower() if ch.isalnum())
    return _CANONICAL_ALIASES.get(key, key)


def yolo_label_matches(det_cls, target):
    """Return True when YOLO detection class `det_cls` refers to `target`."""
    a, b = _canonical_label(det_cls), _canonical_label(target)
    return bool(a) and a == b


def _det_box(det):
    """Return [x1, y1, x2, y2] pixel coordinates of a custom_ros_messages Detection."""
    return [float(det.bbox_min.x), float(det.bbox_min.y),
            float(det.bbox_max.x), float(det.bbox_max.y)]


def select_closest_yolo_box(detections, target, box_to_point, ref_point):
    """
    Pick the YOLO box matching `target` closest to `ref_point`, or None if none match.

    When one box matches, returns it directly. When several match, back-projects
    each with `box_to_point(box)` and picks the nearest to `ref_point`; if none
    has usable depth, falls back to the highest-confidence detection.
    """
    matches = [d for d in (detections or []) if yolo_label_matches(d.cls, target)]
    if not matches:
        return None
    if len(matches) == 1:
        return _det_box(matches[0])

    ref = np.asarray(ref_point, dtype=float)
    best_box, best_d = None, None
    for det in matches:
        box = _det_box(det)
        pt = box_to_point(box)
        if pt is None:
            continue
        d = float(np.linalg.norm(np.asarray(pt, dtype=float) - ref))
        if best_d is None or d < best_d:
            best_box, best_d = box, d
    if best_box is not None:
        return best_box
    best = max(matches, key=lambda d: float(getattr(d, 'prob', 0.0)))
    return _det_box(best)


class GraspDetection:
    """Detect a grasp target via yolo_server and segment it via sam_server."""

    def detect_object_yolo(self, obj, run, gh, arm=None):
        """
        Return (pixel-xyxy box, CompressedImage) for `obj` from head-camera YOLO, or (None, None).

        Ensures `obj` is included in yolo_server's `queries` parameter, waits up
        to YOLO_DETECT_WAIT_SEC for a matching DetectionBundle on the head
        camera, and picks the instance closest to `arm` (or the pelvis origin).
        Returns (None, None) on cancel, timeout or when YOLO sees no match.
        """
        updated_at = self.ensure_yolo_query(obj, outer_gh=gh)
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, None

        ref = self._arm_reference_point(arm)
        wait_s = min(YOLO_DETECT_WAIT_SEC, max(0.0, run.remaining()))
        deadline = self.robot_now() + wait_s
        stop = threading.Event()

        while True:
            bundle, arrived = self.latest_head_detections()
            if bundle is not None and arrived >= updated_at:
                box = select_closest_yolo_box(
                    bundle.detections, obj, self._box_point_pelvis, ref)
                if box is not None:
                    image = bundle.rgb_image if bundle.rgb_image.data else None
                    self.get_logger().info(
                        f'grasp[yolo]: matched {obj!r} at box '
                        f'[{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}]')
                    return box, image
            if gh.is_cancel_requested or self.robot_now() >= deadline:
                break
            self._sleep_robot(ROBOT_WAIT_POLL_SEC, stop)

        self.get_logger().warn(
            f'grasp[yolo]: no head-camera YOLO detection for {obj!r} within '
            f'{wait_s:.1f}s; calling SAM with text prompt only')
        return None, None

    def _arm_reference_point(self, arm):
        """Return `arm`'s grasp-frame origin in pelvis coordinates, or pelvis origin."""
        if arm in self.robot.grasp_frames:
            origin = self._transform_pose(
                pose_at((0.0, 0.0, 0.0)), self.robot.grasp_frames[arm], 'pelvis')
            if origin is not None:
                return np.array([origin.position.x, origin.position.y, origin.position.z])
        return np.zeros(3)

    def _box_point_pelvis(self, box):
        """
        Back-project a pixel-xyxy head-camera `box` with the head depth to one pelvis-frame point.

        The median over the box's central quarter avoids background depth at the
        edges; returns None without usable depth.
        """
        info = self.latest_caminfo()
        if info is None or not info.width or not info.height:
            return None
        w, h = int(info.width), int(info.height)
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        half_w = max(1.0, abs(box[2] - box[0]) * 0.25)
        half_h = max(1.0, abs(box[3] - box[1]) * 0.25)
        u0, u1 = max(0, int(round(cx - half_w))), min(w, int(round(cx + half_w)))
        v0, v1 = max(0, int(round(cy - half_h))), min(h, int(round(cy + half_h)))
        if u1 <= u0 or v1 <= v0:
            return None
        mask = np.zeros((h, w), dtype=bool)
        mask[v0:v1, u0:u1] = True
        pts = self._depth_to_cloud(mask, 'pelvis')
        if pts is None or len(pts) == 0:
            return None
        return np.median(pts, axis=0)

    def segment_object(self, obj, box, gh, image=None):
        """
        Segment `obj` via sam_server's sam_segment service and lift it to pelvis clouds.

        SAM gets the text prompt plus the YOLO `box` when available, on the same
        `image` frame. Returns (obj_cloud, scene_cloud, reason or None).
        """
        mask = self.segment(text=obj, positive_boxes=box, image=image, outer_gh=gh)
        if mask is None:
            return None, None, f'no mask for {obj!r}'
        obj_cloud = self.mask_to_cloud(mask, target_frame='pelvis')
        if obj_cloud is None:
            return None, None, f'{obj!r} mask produced no usable cloud'
        return obj_cloud, self.scene_to_cloud(target_frame='pelvis'), None


def box_detection(obj, box):
    """Wrap a pixel-xyxy `box` as a custom_ros_messages Detection of class `obj`."""
    det = Detection()
    det.cls = obj
    det.bbox_min = Point(x=float(box[0]), y=float(box[1]), z=0.0)
    det.bbox_max = Point(x=float(box[2]), y=float(box[3]), z=0.0)
    return det
