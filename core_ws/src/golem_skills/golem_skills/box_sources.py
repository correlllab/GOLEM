"""
Locate the visual servo's target in a hand-camera frame: the pluggable box sources.

A BoxSource answers one question: given the object's name and a hand
camera's HandFrame, where is the object, as a pixel box [x1, y1, x2, y2] on
that camera's colour grid, and on which frame (its stamp)? box() gives the one
box the servo (skills/grasp_servo.py) steers by; boxes() gives one per visible
instance, for the hand-camera look that finds a grasp or place target
(skills/hand_look.py). Both know only this interface; the node's
`servo_box_source` parameter picks the implementation once, at start-up
(make_box_source):

  * `memory` (default): where the object memory places the object a caller
    pointed at or a camera saw before, else SAM by its name alone
    (Perception.find_box).
  * `detections`: take the boxes any detector publishes per hand camera as
    custom_ros_messages/DetectionBundle (yolo_server's topics by default).

A new vision system is one more BoxSource subclass and one BOX_SOURCES entry.
"""

from dataclasses import dataclass
import threading

import numpy as np

from rclpy.qos import qos_profile_sensor_data

from custom_ros_messages.msg import DetectionBundle

from .hand_camera import stamp_tuple


# Suffix yolo_server appends to a colour topic for its DetectionBundle topic,
# the `detections` source's default per hand camera
DETECTIONS_SUFFIX = 'detections'


@dataclass(frozen=True)
class BoxReading:
    """Hold one box of the target and the colour frame it was measured on."""

    # px, [x1, y1, x2, y2] on the hand camera's colour grid
    box: list
    # (sec, nanosec), the colour frame's header stamp
    stamp: tuple
    # whether the box was measured on that frame, not predicted from where the object was
    measured: bool = True
    # whether the object's name alone picked it (perception.Boxed)
    by_name: bool = False


class BoxSource:
    """Find the servo's target as a pixel box in a hand-camera frame; one subclass per system."""

    def reset(self, arm):
        """Forget what earlier measurements on `arm`'s camera chose (a servo run starts)."""

    def box(self, arm, obj, frame, after, gh):
        """
        Return the BoxReading of `obj` in `arm`'s hand camera, or None.

        `frame` is the newest HandFrame. The reading may be for another frame of the same camera,
        named by its stamp, but never for one stamped at or before `after`
        ((sec, nanosec)): those predate the arm's last move. `gh` is the skill
        goal handle; a cancel ends a long wait.
        """
        raise NotImplementedError

    def boxes(self, arm, obj, frame, after, gh, or_by_name=False):
        """
        Return a BoxReading per visible instance of `obj` in `arm`'s hand camera ([] for none).

        The arguments are box()'s; every reading is for one frame. By default
        box()'s one reading; a source that can tell instances apart returns
        them all. `or_by_name`: as in Perception.find_box.
        """
        reading = self.box(arm, obj, frame, after, gh)
        return [] if reading is None else [reading]


class MemoryBoxSource(BoxSource):
    """Look where the object memory places the object, else for its name."""

    def __init__(self, node):
        """Use `node`'s find_box (Perception)."""
        self._node = node

    def box(self, arm, obj, frame, after, gh, or_by_name=False):
        """Return find_box's box of `obj` on `frame`, or None."""
        boxed, why = self._node.find_box(obj, frame, gh, or_by_name=or_by_name)
        if boxed is None:
            self._node.get_logger().info(f'{arm} hand camera: no box of {obj!r}: {why}')
            return None
        return BoxReading(boxed.box, frame.stamp, boxed.by_name, boxed.by_name)

    def boxes(self, arm, obj, frame, after, gh, or_by_name=False):
        """Return box()'s reading in a list: a name that fits several objects gives none."""
        reading = self.box(arm, obj, frame, after, gh, or_by_name)
        return [] if reading is None else [reading]


class DetectionsBoxSource(BoxSource):
    """
    Take the target's box from a detector's DetectionBundle topic per hand camera.

    A bundle's rgb_image.header must carry the stamp of the colour frame its
    boxes were measured on (the image data itself is not read), and its
    boxes must be on that camera's colour grid. A detection matches the
    target when its class names it (same_object). Of several matches, the
    one whose centre is nearest the last box chosen on that camera in this
    servo run is taken, else the one nearest the image centre.
    """

    def __init__(self, node, topics, callback_group=None):
        """Subscribe `node` to `topics` (arm -> DetectionBundle topic)."""
        self._lock = threading.Lock()
        self._latest = {arm: None for arm in topics}
        # arm -> (u, v) px, centre of the last box chosen
        self._last_centre = {}
        for arm, topic in topics.items():
            node.create_subscription(
                DetectionBundle, topic, lambda msg, a=arm: self.on_bundle(a, msg),
                qos_profile_sensor_data, callback_group=callback_group)

    def on_bundle(self, arm, msg):
        """Store `arm`'s newest DetectionBundle (subscription callback)."""
        with self._lock:
            self._latest[arm] = msg

    def reset(self, arm):
        """Forget the last box chosen on `arm`'s camera."""
        with self._lock:
            self._last_centre.pop(arm, None)

    def _matches(self, arm, obj, after):
        """Return (the matching pixel boxes of `arm`'s newest bundle after `after`, its stamp)."""
        with self._lock:
            bundle = self._latest.get(arm)
        if bundle is None:
            return [], None
        stamp = stamp_tuple(bundle.rgb_image.header.stamp)
        if stamp == (0, 0) or (after is not None and stamp <= after):
            return [], None
        return ([[d.bbox_min.x, d.bbox_min.y, d.bbox_max.x, d.bbox_max.y]
                 for d in bundle.detections if same_object(d.cls, obj)], bundle)

    def boxes(self, arm, obj, frame, after, gh, or_by_name=False):
        """Return every matching detection of the newest bundle stamped after `after`."""
        boxes, bundle = self._matches(arm, obj, after)
        if not boxes:
            return []
        stamp = stamp_tuple(bundle.rgb_image.header.stamp)
        return [BoxReading([float(v) for v in b], stamp) for b in boxes]

    def box(self, arm, obj, frame, after, gh):
        """Return the matching detection of the newest bundle stamped after `after`, or None."""
        boxes, bundle = self._matches(arm, obj, after)
        if not boxes:
            return None
        stamp = stamp_tuple(bundle.rgb_image.header.stamp)
        with self._lock:
            ref = self._last_centre.get(arm)
        if ref is None:
            size = frame.info if frame.info.width else bundle.camera_info
            ref = (size.width / 2.0, size.height / 2.0)
        chosen = nearest_box(boxes, ref)
        with self._lock:
            self._last_centre[arm] = box_centre(chosen)
        return BoxReading([float(v) for v in chosen], stamp)


def same_object(cls, obj):
    """
    Return whether detector class `cls` names the target `obj`.

    Both go through grasp_detection.perception_name (a battery-workcell class
    label and its phrase match) and compare case- and space-insensitively.
    """
    from .skills.grasp_detection import perception_name

    def norm(s):
        """Return `s` lower-case with spaces and underscores dropped."""
        return perception_name(s).lower().replace(' ', '').replace('_', '')

    return bool(cls) and norm(cls) == norm(obj)


def box_centre(box):
    """Return the (u, v) px centre of a pixel box [x1, y1, x2, y2]."""
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def nearest_box(boxes, ref):
    """Return the box of `boxes` whose centre is nearest the (u, v) px point `ref`."""
    return min(boxes, key=lambda b: float(np.hypot(*np.subtract(box_centre(b), ref))))


# `servo_box_source` value -> builder (node, detection topics, callback group)
BOX_SOURCES = {
    'memory': lambda node, topics, group: MemoryBoxSource(node),
    'detections': lambda node, topics, group: DetectionsBoxSource(node, topics, group),
}


def make_box_source(name, node, detection_topics, callback_group=None):
    """
    Build the BoxSource named `name` (a BOX_SOURCES key) for `node`.

    `detection_topics` (arm -> DetectionBundle topic) is read by the
    `detections` source only. Raises ValueError on an unknown name.
    """
    if name not in BOX_SOURCES:
        raise ValueError(f'servo_box_source {name!r} is not one of {sorted(BOX_SOURCES)}')
    return BOX_SOURCES[name](node, detection_topics, callback_group)
