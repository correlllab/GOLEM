"""
Test the hand-camera frame source: colour/depth pairing by stamp and the point lifts.

No ROS graph is needed; the messages are built in memory.
"""

import ast
import pathlib

import cv2
import numpy as np
import pytest

from builtin_interfaces.msg import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from golem_skills.hand_camera import (
    box_point, cut_sides, HAND_PAIR_MAX_SKEW_SEC, HandCameraCache, make_hand_frame, mask_box,
    mask_point)

W, H = 64, 48
# px, the synthetic camera's focal length and principal point
F, CX, CY = 50.0, 32.0, 24.0


def stamp(t):
    """Return a builtin_interfaces/Time `t` seconds after zero."""
    sec = int(t)
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)))


def color_msg(t, frame='right_hand_color_optical_frame'):
    """Return a JPEG colour CompressedImage stamped `t` [s]."""
    msg = CompressedImage()
    msg.header.stamp = stamp(t)
    msg.header.frame_id = frame
    msg.format = 'jpeg'
    msg.data = cv2.imencode('.jpg', np.zeros((H, W, 3), np.uint8))[1].tobytes()
    return msg


def depth_msg(t, depth_m):
    """Return an aligned-depth compressedDepth CompressedImage of `depth_m` [m] stamped `t` [s]."""
    msg = CompressedImage()
    msg.header.stamp = stamp(t)
    msg.format = '16UC1; compressedDepth'
    png = cv2.imencode('.png', (np.asarray(depth_m) * 1000.0).astype(np.uint16))[1]
    msg.data = bytes(12) + png.tobytes()
    return msg


def info_msg():
    """Return the synthetic camera's colour CameraInfo."""
    info = CameraInfo()
    info.width, info.height = W, H
    info.k = [F, 0.0, CX, 0.0, F, CY, 0.0, 0.0, 1.0]
    return info


def flat(z):
    """Return an HxW depth image [m] at `z` everywhere."""
    return np.full((H, W), z, dtype=np.float32)


def cache_with(colors, depths):
    """Return a HandCameraCache fed colour stamps `colors` and (stamp, depth image) `depths`."""
    cam = HandCameraCache()
    cam.set_info(info_msg())
    for t in colors:
        cam.add_color(color_msg(t))
    for t, d in depths:
        cam.add_depth(depth_msg(t, d))
    return cam


def test_a_colour_frame_takes_the_depth_of_its_own_stamp():
    """The sim stamps colour and depth alike: each colour frame gets its own depth."""
    cam = cache_with([1.0, 2.0], [(1.0, flat(0.2)), (2.0, flat(0.3))])
    frame, why = cam.frame()
    assert why is None
    assert frame.stamp == (2, 0)
    assert frame.depth[0, 0] == pytest.approx(0.3)
    assert frame.frame_id == 'right_hand_color_optical_frame'


def test_the_nearest_depth_within_the_skew_is_paired():
    """The real driver's unsynced streams pair with the nearest depth inside the bound."""
    cam = cache_with([2.0], [(1.98, flat(0.2)), (2.02 + 0.001, flat(0.3))])
    frame, _ = cam.frame()
    assert frame.depth[0, 0] == pytest.approx(0.2)


def test_a_stale_depth_is_not_paired():
    """A depth further than the skew from the colour frame (an older vantage) gives no frame."""
    cam = cache_with([2.0], [(2.0 - HAND_PAIR_MAX_SKEW_SEC - 0.01, flat(0.2))])
    frame, why = cam.frame()
    assert frame is None and 'depth' in why


def test_only_frames_after_the_settle_stamp_count():
    """`after` excludes the frame last used and older; a frame at a given stamp is found again."""
    cam = cache_with([1.0, 2.0], [(1.0, flat(0.2)), (2.0, flat(0.3))])
    assert cam.frame(after=(2, 0)) == (None, None)
    frame, _ = cam.frame(after=(1, 0))
    assert frame.stamp == (2, 0)
    frame, _ = cam.frame(stamp=(1, 0))
    assert frame.depth[0, 0] == pytest.approx(0.2)


def test_the_newest_frame_with_depth_wins_over_a_newer_one_without():
    """A colour frame whose depth has not arrived yet yields to the previous paired frame."""
    cam = cache_with([1.0, 2.0], [(1.0, flat(0.2))])
    frame, _ = cam.frame()
    assert frame.stamp == (1, 0)


def test_no_intrinsics_no_frame():
    """Without camera_info nothing is paired."""
    cam = HandCameraCache()
    cam.add_color(color_msg(1.0))
    cam.add_depth(depth_msg(1.0, flat(0.2)))
    assert cam.frame() == (None, None)


def test_box_point_reads_the_part_not_the_table_at_the_box_edge():
    """The central quarter of a box over a raised part reads the part's depth."""
    d = flat(0.20)
    d[16:32, 24:40] = 0.12
    cam = cache_with([1.0], [(1.0, d)])
    frame, _ = cam.frame()
    p = box_point(frame, [22, 14, 42, 34], 0.04, 3.0)
    assert p[2] == pytest.approx(0.12, abs=1e-3)
    assert p[0] == pytest.approx((32 - CX) * 0.12 / F, abs=2e-3)


def test_mask_point_lifts_the_masked_pixels():
    """A mono8 mask over the part lifts to a point on it."""
    d = flat(0.20)
    d[16:32, 24:40] = 0.12
    cam = cache_with([1.0], [(1.0, d)])
    frame, _ = cam.frame()
    m = np.zeros((H, W), np.uint8)
    m[16:32, 24:40] = 255
    mask = Image(height=H, width=W, encoding='mono8', step=W, data=m.tobytes())
    assert mask_point(frame, mask, 0.04, 3.0)[2] == pytest.approx(0.12, abs=1e-3)


def test_the_skills_no_longer_need_a_detection_bundle_for_frames():
    """Neither the servo nor the base imports DetectionBundle: yolo_server supplies no frame."""
    pkg = pathlib.Path(__file__).resolve().parents[1] / 'golem_skills'
    for rel in ('skills/grasp_servo.py', 'base.py', 'hand_camera.py'):
        names = {a.name for n in ast.walk(ast.parse((pkg / rel).read_text()))
                 if isinstance(n, ast.ImportFrom) for a in n.names}
        assert 'DetectionBundle' not in names, rel


def test_a_pair_from_before_the_hand_came_to_rest_is_never_returned():
    """
    Colour and depth both come from after `after`, or nothing does.

    The cache holds a pair captured while the hand moved (stamp 1.00 s) and one after
    it came to rest (2.00 s); the rest stamp is 1.50 s. The newest frame is the rested
    pair; refetched by the moving pair's stamp it is refused; and a rested colour
    frame whose only depth within the skew predates the rest (1.48 s against 1.52 s)
    has no pair.
    """
    rest = (1, 500000000)
    cam = cache_with([1.0, 2.0], [(1.0, flat(0.20)), (2.0, flat(0.33))])
    frame, why = cam.frame(after=rest)
    assert why is None and frame.stamp == (2, 0) and frame.depth[0, 0] == pytest.approx(0.33)
    assert cam.frame(stamp=(1, 0), after=rest) == (None, None)
    frame, _ = cam.frame(stamp=(2, 0), after=rest)
    assert frame.depth[0, 0] == pytest.approx(0.33)
    cam = cache_with([1.52], [(1.48, flat(0.20))])
    frame, why = cam.frame(after=rest)
    assert frame is None and 'depth' in why


@pytest.mark.parametrize('zero', [0, 4])
def test_a_camera_info_without_a_focal_length_gives_no_frame(zero):
    """Without fx or fy no look can be aimed or judged, so there is no frame to look with."""
    info = info_msg()
    info.k[zero] = 0.0
    frame, why = make_hand_frame(color_msg(1.0), depth_msg(1.0, flat(0.3)), info)
    assert frame is None and 'without intrinsics' in why


@pytest.mark.parametrize('box, sides', [
    ([178, 253, 204, 256], ['bottom']),     # the orange block's sliver on the bottom row
    ([163, 120, 200, 150], []),
    ([230, 100, 255, 140], ['right']),
    ([0, 100, 30, 140], ['left']),
    ([100, 0, 130, 40], ['top']),
    ([0, 100, 256, 140], ['left', 'right']),
    ([3, 3, 252, 252], []),
    ([2, 3, 253, 252], ['left', 'right']),
])
def test_a_box_at_the_image_edge_is_cut(box, sides):
    """A box within EDGE_MARGIN_PX of a 256x256 image's edge is cut there, on the side named."""
    assert cut_sides(box, 256, 256) == sides


def test_the_box_around_a_mask_ends_after_its_last_pixel():
    """The box spans the masked pixels; an empty mask has none."""
    mask = np.zeros((H, W), bool)
    assert mask_box(mask) is None
    mask[10:20, 5:9] = True
    assert mask_box(mask) == [5.0, 10.0, 9.0, 20.0]
