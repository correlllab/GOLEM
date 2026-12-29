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
    box_point, cut_sides, HAND_PAIR_MAX_SKEW_SEC, HandCameraCache, HandFrame, make_hand_frame,
    mask_box, mask_point, MASK_RIM_PX, own_pixels, trim_rim)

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


# the camera of the rim tests: px, the D405's focal length at 848x480
RIM_F, RIM_SHAPE = 433.0, (240, 424)
# points an object needs (perception.MIN_GRASP_POINTS)
LEAST = 30


def block_view(pitch_deg, distance=0.36, half=0.025, high=0.0):
    """
    Return (depth image [m], the block's true mask, points) of a block on a table.

    The camera looks down by `pitch_deg` at the centre of a cube of side 2 * `half` from
    `distance` [m]; `high` moves the block's centre up in the picture [m]. points(mask)
    gives the mask's pixels as (N, 2) ground positions [m] from the block's centre.
    """
    a = np.radians(pitch_deg)
    # columns: the camera's right, down and forward axes in a frame x ahead, y left, z up
    turn = np.array([[0.0, -np.sin(a), np.cos(a)], [-1.0, 0.0, 0.0],
                     [0.0, -np.cos(a), -np.sin(a)]])
    cam = turn @ np.array([0.0, high, -distance])
    vs, us = np.mgrid[:RIM_SHAPE[0], :RIM_SHAPE[1]]
    rays = np.stack([(us - RIM_SHAPE[1] / 2.0) / RIM_F, (vs - RIM_SHAPE[0] / 2.0) / RIM_F,
                     np.ones(RIM_SHAPE)], axis=-1) @ turn.T
    with np.errstate(divide='ignore', invalid='ignore'):
        near, far = (-half - cam) / rays, (half - cam) / rays
        table = np.where(rays[..., 2] < 0.0, (-half - cam[2]) / rays[..., 2], np.inf)
    enter, leave = np.fmin(near, far).max(axis=-1), np.fmax(near, far).min(axis=-1)
    mask = (enter <= leave) & (enter > 0.0)
    depth = np.where(mask, enter, table)
    depth = np.where(depth < 3.0, depth, 0.0).astype(np.float32)
    return depth, mask, lambda m: (cam + rays[m] * depth[m][:, None])[:, :2]


def judged(mask, depth):
    """Return own_pixels of `mask` on a frame of the rim tests' camera."""
    k = [RIM_F, 0.0, RIM_SHAPE[1] / 2.0, 0.0, RIM_F, RIM_SHAPE[0] / 2.0, 0.0, 0.0, 1.0]
    return own_pixels(HandFrame(None, depth, CameraInfo(k=k)), mask, 0.16, 3.0, LEAST)


def grown(mask, px):
    """Return `mask` with `px` pixels more all round."""
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * px + 1,) * 2, np.uint8)) > 0


@pytest.mark.parametrize('pitch', [30, 45, 75])
def test_a_mask_that_fits_the_object_loses_nothing(pitch):
    """Every pixel of the object's own faces stays, also across the edge between two faces."""
    depth, mask, _ = block_view(pitch)
    assert mask.sum() > 2000
    assert (trim_rim(mask, depth) == mask).all()


@pytest.mark.parametrize('pitch', [30, 45])
@pytest.mark.parametrize('px', [1, 2, 3])
def test_the_table_behind_the_object_is_left_out_of_its_mask(px, pitch):
    """A mask 1 to 3 px too large gives the block's own extent, not one far behind it."""
    depth, mask, points = block_view(pitch)
    wide = grown(mask, px)
    own, plain, trimmed = (points(m)[:, 0].max() for m in (mask, wide, trim_rim(wide, depth)))
    assert plain > own + 0.04
    assert trimmed < own + 0.004
    assert (trim_rim(wide, depth) & mask).sum() == mask.sum()


def test_what_stands_in_front_of_the_object_is_left_out_of_its_mask():
    """Rim pixels on something nearer than the object, a finger or another block, go."""
    depth, mask, _ = block_view(45)
    left = np.flatnonzero(mask.any(axis=0))[0]
    depth[:, :left] = 0.20
    out = trim_rim(grown(mask, 2), depth)
    assert not out[:, :left].any()
    assert (out & mask).sum() == mask.sum()


def test_a_thin_object_keeps_its_whole_mask():
    """A mask without an inside (a pen seen from above) is not judged by its rim."""
    depth = np.full(RIM_SHAPE, 0.40, np.float32)
    mask = np.zeros(RIM_SHAPE, bool)
    mask[100:100 + 2 * MASK_RIM_PX, 50:300] = True
    depth[100, 50:300] = 0.60
    assert (trim_rim(mask, depth) == mask).all()


def test_the_edge_of_the_image_is_no_outline():
    """Where the picture cuts the object its mask has no rim."""
    depth = np.full(RIM_SHAPE, 0.40, np.float32)
    mask = np.zeros(RIM_SHAPE, bool)
    mask[RIM_SHAPE[0] - 40:, 100:160] = True
    depth[-1] = 0.60
    assert (trim_rim(mask, depth) == mask).all()


@pytest.mark.parametrize('step, kept', [(0.024, True), (0.036, False)])
def test_the_step_between_two_pixels_decides(step, kept):
    """A rim whose depth changes by under 3 % a pixel is a steep face, by more another surface."""
    mask = np.zeros(RIM_SHAPE, bool)
    mask[50:100, 100:160] = True
    depth = np.full(RIM_SHAPE, 0.40, np.float32)
    for i in range(1, MASK_RIM_PX + 1):
        depth[:, 160 - MASK_RIM_PX - 1 + i] = 0.40 * (1.0 + step) ** i
    out = trim_rim(mask, depth)
    assert out[53:97, 160 - MASK_RIM_PX:160].all() == kept
    assert out[53:97, 160 - MASK_RIM_PX:160].any() == kept
    assert out[53:97, 103:160 - MASK_RIM_PX].all()


def test_the_given_mask_is_not_changed_and_an_empty_one_stays_empty():
    """The caller goes on using its mask; one without a pixel gives one without a pixel."""
    depth, mask, _ = block_view(30)
    wide = grown(mask, 2)
    before = wide.copy()
    trim_rim(wide, depth)
    assert (wide == before).all()
    assert not trim_rim(np.zeros(RIM_SHAPE, bool), depth).any()


def finger(depth, mask, cols, deep=0.20):
    """Put a finger, `deep` [m] from the camera, over columns `cols` of the block, to its top."""
    left = np.flatnonzero(mask.any(axis=0))[0]
    over = np.zeros_like(mask)
    over[:, left + cols[0]:left + cols[1]] = True
    depth[over] = deep
    return mask & ~over


@pytest.mark.parametrize('px', [0, 1, 2])
def test_a_finger_that_splits_the_object_leaves_no_points_in_it(px):
    """Also the strip beside the finger that is too thin to have an inside loses its rim."""
    depth, mask, _ = block_view(45)
    wide = mask.any(axis=0).sum()
    seen = finger(depth, mask, (wide - 20, wide - 5))
    kept, why = judged(grown(seen, px), depth)
    assert why is None and depth[kept].min() > 0.30
    assert (kept & seen).sum() == seen.sum()


@pytest.mark.parametrize('cols', [(20, 32), (-5, 12), (0, 40)])
def test_a_finger_wider_than_the_rim_is_named(cols):
    """A mask that takes in the finger itself is refused, also where the finger is most of it."""
    depth, mask, _ = block_view(45)
    finger(depth, mask, cols)
    kept, why = judged(mask, depth)
    assert kept is None and 'on something else' in why


def test_the_table_seen_past_the_object_is_named():
    """A mask of the block and a wide strip of what lies far behind it is refused."""
    depth, mask, _ = block_view(30)
    depth[:np.flatnonzero(mask.any(axis=1))[0]] = 1.5
    kept, why = judged(grown(mask, 12), depth)
    assert kept is None and 'behind the rest' in why


def test_a_hollow_or_long_object_is_whole():
    """A cup's far wall, and a stick lying away from the camera, are parts of the object."""
    depth = np.full(RIM_SHAPE, 0.60, np.float32)
    mask = np.zeros(RIM_SHAPE, bool)
    mask[80:140, 100:160] = True
    depth[80:100, 110:150] = 0.68
    assert judged(mask, depth)[1] is None
    # a 40 cm stick on a table, 1 m away, seen from 20 deg above
    stick = np.zeros(RIM_SHAPE, bool)
    away = np.linspace(-0.2, 0.2, 60)
    stick[90:150, 200:209] = True
    depth[90:150, 200:209] = (1.0 - away * np.cos(np.radians(20)))[:, None]
    kept, why = judged(stick, depth)
    assert why is None and (kept == stick).all()


def test_a_finger_that_fills_the_inside_is_not_taken_for_the_object():
    """On a mask 10 px wide a finger 5 px wide leaves only the object's rim beside it."""
    depth = np.full(RIM_SHAPE, 0.80, np.float32)
    mask = np.zeros(RIM_SHAPE, bool)
    mask[100:110, 100:110] = True
    depth[:, 102:107] = 0.20
    kept, why = judged(mask, depth)
    assert kept is None and 'at another depth' in why


@pytest.mark.parametrize('rows, cols', [(6, 10), (5, 40), (8, 8), (3, 60)])
def test_a_small_object_keeps_its_points(rows, cols):
    """A block far away, a few rows high, or a handle loses nothing but the table."""
    depth = np.full(RIM_SHAPE, 2.4, np.float32)
    mask = np.zeros(RIM_SHAPE, bool)
    mask[100:100 + rows, 100:100 + cols] = True
    depth[mask] = 2.0
    kept, why = judged(mask, depth)
    assert why is None and (kept == mask).all()
    kept, why = judged(grown(mask, 1), depth)
    assert why is None and (kept & mask).sum() == mask.sum()


def test_noisy_depth_does_not_eat_the_object():
    """Where no pixel continues its neighbour, the points stay rather than fall under the least."""
    depth = np.full(RIM_SHAPE, 2.0, np.float32)
    mask = np.zeros(RIM_SHAPE, bool)
    mask[100:108, 100:108] = True
    depth[101:108:2] = 2.1
    depth[103:105, 103:105] = 0.0
    kept, why = judged(mask, depth)
    assert why is None and (depth[kept] > 0).sum() == 60


def test_a_mask_without_depth_or_pixels_is_not_refused():
    """The caller counts the points; there is nothing to judge here."""
    mask = np.zeros(RIM_SHAPE, bool)
    assert not judged(mask, np.ones(RIM_SHAPE))[0].any()
    mask[10:30, 10:30] = True
    assert judged(mask, np.zeros(RIM_SHAPE))[1] is None


def test_what_is_nearer_than_the_camera_ranges_is_not_judged():
    """A finger under the least depth gives no points, so it does not refuse the object."""
    depth, mask, _ = block_view(45)
    seen = finger(depth, mask, (20, 32), deep=0.10)
    kept, why = judged(mask, depth)
    assert why is None and (kept & seen).sum() == seen.sum()


def test_a_mask_of_another_size_is_refused():
    """A mask off the depth grid cannot be lifted."""
    assert 'depth image of' in judged(np.ones((10, 10), bool), np.ones(RIM_SHAPE))[1]
