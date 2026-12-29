"""
Test the servo's box sources and the box-only depth floor, with stand-in nodes.

The node parameter that picks a source is tested in test_servo_box_param.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point
from sensor_msgs.msg import CameraInfo, CompressedImage

from custom_ros_messages.msg import Detection, DetectionBundle

from golem_skills.box_sources import (
    BoxSource, DetectionsBoxSource, make_box_source, MemoryBoxSource, same_object)
from golem_skills.hand_camera import HandFrame
from golem_skills.perception import Boxed
from golem_skills.skills.grasp_servo import (
    BOX_ONLY_FLOOR_M, FINGERTIP_REACH_M, box_floor, servo_depth_floor)

W, H = 640, 360


class FakeNode:
    """Stand in for SkillsBase: a canned find_box and no-op subscriptions."""

    def __init__(self, found=None):
        """Answer every find_box with `found`."""
        self.found = found
        self.subscriptions = []

    def find_box(self, obj, frame, gh, or_by_name=False):
        """Return the canned answer, recording how it was asked."""
        self.asked = (obj, frame, or_by_name)
        return self.found, None if self.found else 'not there'

    def get_logger(self):
        """Return a logger that drops everything."""
        return SimpleNamespace(info=lambda _text: None)

    def create_subscription(self, typ, topic, cb, qos, callback_group=None):
        """Record the subscription's type and topic."""
        self.subscriptions.append((typ, topic))


def info():
    """Return a W x H CameraInfo."""
    msg = CameraInfo()
    msg.width, msg.height = W, H
    return msg


def image(sec):
    """Return an empty colour CompressedImage stamped `sec`."""
    msg = CompressedImage()
    msg.header.stamp = Time(sec=sec)
    return msg


def frame(sec):
    """Return a HandFrame of the image stamped `sec`."""
    return HandFrame(image(sec), np.ones((H, W), np.float32), info())


def bundle(sec, dets):
    """Return a DetectionBundle for the frame stamped `sec` with (cls, box) detections."""
    msg = DetectionBundle()
    msg.rgb_image.header.stamp = Time(sec=sec)
    msg.camera_info = info()
    for cls, (x1, y1, x2, y2) in dets:
        d = Detection(cls=cls, prob=0.9)
        d.bbox_min, d.bbox_max = Point(x=float(x1), y=float(y1)), Point(x=float(x2), y=float(y2))
        msg.detections.append(d)
    return msg


def test_the_memory_source_tells_a_predicted_box_from_a_measured_one():
    """Where the memory places the object is no measurement; SAM's mask by its name is."""
    seen = frame(7)
    for by_name in (False, True):
        node = FakeNode(Boxed([1.0, 2.0, 3.0, 4.0], by_name))
        reading = MemoryBoxSource(node).box('right', 'screw', seen, (6, 0), None)
        assert reading.box == [1.0, 2.0, 3.0, 4.0] and reading.stamp == (7, 0)
        assert reading.measured is by_name and reading.by_name is by_name
        assert node.asked == ('screw', seen, False)


def test_the_memory_source_without_a_box_reads_nothing():
    """No answer is no box, and no list of boxes."""
    src = MemoryBoxSource(FakeNode())
    assert src.box('right', 'x', frame(1), None, None) is None
    assert src.boxes('right', 'x', frame(1), None, None, or_by_name=True) == []
    assert src._node.asked[2] is True


def test_the_detections_source_matches_classes_through_the_perception_names():
    """A detector's class label matches the target by its phrase, case and spacing aside."""
    assert same_object('busbar', 'bus bar') and same_object('BusBar', 'busbar')
    assert same_object('red cup', 'Red_Cup')
    assert not same_object('nut', 'bolt') and not same_object('', 'bolt')


def test_the_detections_source_subscribes_to_each_arms_topic():
    """One DetectionBundle subscription per configured topic."""
    node = FakeNode()
    DetectionsBoxSource(node, {'left': '/l/det', 'right': '/r/det'})
    assert node.subscriptions == [(DetectionBundle, '/l/det'), (DetectionBundle, '/r/det')]


def test_of_several_matches_the_centre_one_then_the_followed_one_wins():
    """The first pick is nearest the image centre; later picks follow the last box."""
    src = DetectionsBoxSource(FakeNode(), {'right': '/r/det'})
    centre = (300, 160, 340, 200)
    left = (10, 160, 50, 200)
    src.on_bundle('right', bundle(2, [('screw', left), ('nut', (0, 0, 5, 5)),
                                      ('screw', centre)]))
    reading = src.box('right', 'screw', frame(2), (1, 0), None)
    assert reading.box == list(map(float, centre)) and reading.stamp == (2, 0)
    near_last = (330, 170, 370, 210)
    src.on_bundle('right', bundle(3, [('screw', left), ('screw', near_last)]))
    assert src.box('right', 'screw', frame(3), (2, 0), None).box == \
        list(map(float, near_last))
    src.reset('right')
    src.on_bundle('right', bundle(4, [('screw', (100, 160, 140, 200)), ('screw', left)]))
    assert src.box('right', 'screw', frame(4), (3, 0), None).box == \
        [100.0, 160.0, 140.0, 200.0]


def test_the_detections_source_ignores_stale_unstamped_and_unmatched_bundles():
    """A bundle from before the arm settled, without a stamp or without the target is no box."""
    src = DetectionsBoxSource(FakeNode(), {'right': '/r/det'})
    assert src.box('right', 'screw', frame(5), (4, 0), None) is None
    src.on_bundle('right', bundle(4, [('screw', (0, 0, 10, 10))]))
    assert src.box('right', 'screw', frame(5), (4, 0), None) is None
    src.on_bundle('right', bundle(0, [('screw', (0, 0, 10, 10))]))
    assert src.box('right', 'screw', frame(5), None, None) is None
    src.on_bundle('right', bundle(5, [('nut', (0, 0, 10, 10))]))
    assert src.box('right', 'screw', frame(5), (4, 0), None) is None


def test_the_name_selects_the_source_and_an_unknown_one_is_refused():
    """make_box_source builds each named source; any other name raises."""
    assert isinstance(make_box_source('memory', FakeNode(), {}), MemoryBoxSource)
    assert isinstance(make_box_source('detections', FakeNode(), {'left': '/d'}),
                      DetectionsBoxSource)
    with pytest.raises(ValueError):
        make_box_source('yolo', FakeNode(), {})
    with pytest.raises(NotImplementedError):
        BoxSource().box('left', 'x', frame(1), None, None)


def _frame(depth):
    """Return a HandFrame of `depth` [m] with a 100 px focal length at the image centre."""
    h, w = depth.shape
    cam = CameraInfo()
    cam.width, cam.height = w, h
    cam.k = [100.0, 0.0, w / 2.0, 0.0, 100.0, h / 2.0, 0.0, 0.0, 1.0]
    return HandFrame(CompressedImage(), depth.astype(np.float32), cam)


def test_the_box_only_floor_reads_the_table_beside_the_box():
    """A part 10 mm above a table: the floor is the deepest close's, 10 mm up from the table."""
    depth = np.full((120, 160), 0.130, dtype=np.float32)
    # the part's face at 120 mm, inside the box; the table at 130 mm around it
    depth[50:70, 70:110] = 0.120
    p_obj = np.array([0.0, 0.0, 0.120])
    floor, height, _ = box_floor(_frame(depth), [68, 48, 112, 72], p_obj)
    assert height == pytest.approx(0.010, abs=1e-3)
    assert floor == pytest.approx(servo_depth_floor(0.010, 0.0))


def test_the_box_only_floor_without_a_surface_keeps_the_pads_off_the_part():
    """No surface beside the box: the closing pads stop short of the part's measured face."""
    depth = np.full((120, 160), 0.120, dtype=np.float32)
    floor, height, width = box_floor(_frame(depth), [0, 0, 160, 120], np.array([0, 0, 0.12]))
    assert (floor, height, width) == (BOX_ONLY_FLOOR_M, 0.0, 0.0)
    assert BOX_ONLY_FLOOR_M > max(r for _, r in FINGERTIP_REACH_M)
