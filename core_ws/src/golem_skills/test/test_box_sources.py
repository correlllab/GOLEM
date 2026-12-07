"""
Test the servo's box sources and the box-only depth floor, with stand-in nodes.

The node parameter that picks a source is tested in test_servo_box_param.py.
"""

import numpy as np
import pytest

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point
from sensor_msgs.msg import CameraInfo, CompressedImage

from custom_ros_messages.msg import Detection, DetectionBundle

from golem_skills.box_sources import (
    BoxSource, DetectionsBoxSource, GeminiBoxSource, make_box_source, same_object)
from golem_skills.hand_camera import HandFrame
from golem_skills.skills.grasp_servo import (
    BOX_ONLY_FLOOR_M, FINGERTIP_REACH_M, box_floor, servo_depth_floor)

W, H = 640, 360


class FakeNode:
    """Stand in for SkillsBase: a canned Gemini reply and no-op subscriptions."""

    def __init__(self, reply=None):
        """Answer every query_gemini with `reply`."""
        self.reply = reply
        self.subscriptions = []

    def query_gemini(self, prompt, image=None, timeout_sec=None, outer_gh=None):
        """Return the canned reply, recording the prompt."""
        self.prompt = prompt
        return self.reply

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


def test_the_gemini_source_scales_the_reply_onto_the_frame():
    """A box_2d reply (0-1000, y first) becomes a pixel box on the frame it was asked about."""
    node = FakeNode('{"box_2d": [100, 250, 500, 750]}')
    reading = GeminiBoxSource(node).box('right', 'screw', image(7), info(), (6, 0), None)
    assert reading.box == pytest.approx([160.0, 36.0, 480.0, 180.0])
    assert reading.stamp == (7, 0)
    assert 'screw' in node.prompt


def test_the_gemini_source_without_a_box_reads_nothing():
    """An empty or missing reply is no box."""
    for reply in ('{}', None):
        assert GeminiBoxSource(FakeNode(reply)).box('right', 'x', image(1), info(), None,
                                                    None) is None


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
    reading = src.box('right', 'screw', image(2), info(), (1, 0), None)
    assert reading.box == list(map(float, centre)) and reading.stamp == (2, 0)
    near_last = (330, 170, 370, 210)
    src.on_bundle('right', bundle(3, [('screw', left), ('screw', near_last)]))
    assert src.box('right', 'screw', image(3), info(), (2, 0), None).box == \
        list(map(float, near_last))
    src.reset('right')
    src.on_bundle('right', bundle(4, [('screw', (100, 160, 140, 200)), ('screw', left)]))
    assert src.box('right', 'screw', image(4), info(), (3, 0), None).box == \
        [100.0, 160.0, 140.0, 200.0]


def test_the_detections_source_ignores_stale_unstamped_and_unmatched_bundles():
    """A bundle from before the arm settled, without a stamp or without the target is no box."""
    src = DetectionsBoxSource(FakeNode(), {'right': '/r/det'})
    assert src.box('right', 'screw', image(5), info(), (4, 0), None) is None
    src.on_bundle('right', bundle(4, [('screw', (0, 0, 10, 10))]))
    assert src.box('right', 'screw', image(5), info(), (4, 0), None) is None
    src.on_bundle('right', bundle(0, [('screw', (0, 0, 10, 10))]))
    assert src.box('right', 'screw', image(5), info(), None, None) is None
    src.on_bundle('right', bundle(5, [('nut', (0, 0, 10, 10))]))
    assert src.box('right', 'screw', image(5), info(), (4, 0), None) is None


def test_the_name_selects_the_source_and_an_unknown_one_is_refused():
    """make_box_source builds each named source; any other name raises."""
    assert isinstance(make_box_source('gemini', FakeNode(), {}), GeminiBoxSource)
    assert isinstance(make_box_source('detections', FakeNode(), {'left': '/d'}),
                      DetectionsBoxSource)
    with pytest.raises(ValueError):
        make_box_source('yolo', FakeNode(), {})
    with pytest.raises(NotImplementedError):
        BoxSource().box('left', 'x', image(1), info(), None, None)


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
