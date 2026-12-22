"""Tests of the observed cells: range, occlusion, height, camera motion and indexing."""

import math

import cv2
import numpy as np
import pytest

from golem_object_memory.coverage import (
    Coverage, CoverageSettings, camera_motion, decode_depth, observed_cells,
)

WIDTH, HEIGHT = 160, 120
INTRINSICS = (120.0, 120.0, 80.0, 60.0)
SETTINGS = CoverageSettings(pixel_stride=1)


def camera(height=1.5, pitch=math.radians(35.0)):
    """Return the optical frame's 4x4 pose at (0, 0, height), facing +x, pitched down."""
    c, s = math.cos(pitch), math.sin(pitch)
    pose = np.eye(4)
    # columns: image right (-y), image down, the optical axis
    pose[:3, :3] = np.array([[0.0, -s, c], [-1.0, 0.0, 0.0], [0.0, -c, -s]])
    pose[2, 3] = height
    return pose


def render(pose, wall_x=None, wall_top=math.inf):
    """Return the depth image of a floor at z = 0 and a wall at x = wall_x up to wall_top."""
    fx, fy, cx, cy = INTRINSICS
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    rays = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones(u.shape)), axis=-1) @ pose[:3, :3].T
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = np.where(rays[..., 2] < 0, -pose[2, 3] / rays[..., 2], np.inf)
        if wall_x is not None:
            wall = np.where(rays[..., 0] > 0, wall_x / rays[..., 0], np.inf)
            on_wall = (pose[2, 3] + wall * rays[..., 2]) <= wall_top
            depth = np.where(on_wall, np.minimum(depth, wall), depth)
    return np.where(np.isfinite(depth), depth, 0.0)


def ahead(cells):
    """Return the x (m) of the observed cells straight ahead of the camera."""
    return cells[np.abs(cells[:, 1]) <= 1][:, 0] * SETTINGS.resolution


def test_the_floor_in_range_is_observed_and_beyond_it_is_not():
    """The seen floor counts out to max_range from the camera, and no farther."""
    pose = camera()
    x = ahead(observed_cells(render(pose), INTRINSICS, pose, SETTINGS))
    farthest = math.sqrt(SETTINGS.max_range ** 2 - 1.5 ** 2)
    assert farthest - 0.2 < x.max() <= farthest


def test_what_a_wall_hides_is_not_observed():
    """Cells behind a wall stay unobserved although they are within range."""
    pose = camera()
    x = ahead(observed_cells(render(pose, wall_x=1.55), INTRINSICS, pose, SETTINGS))
    assert 1.45 <= x.max() < 1.65


def test_a_surface_above_max_height_does_not_count():
    """A wall seen only above max_height leaves its cell unobserved."""
    pose = camera(height=1.8, pitch=0.0)
    depth = render(pose, wall_x=1.55)
    depth[HEIGHT // 2:] = 0.0
    assert len(observed_cells(depth, INTRINSICS, pose, SETTINGS)) == 0


def test_few_pixels_and_missing_depth_do_not_count():
    """An image without depth observes nothing, nor do fewer than min_pixels pixels."""
    pose = camera()
    depth = np.zeros((HEIGHT, WIDTH))
    assert len(observed_cells(depth, INTRINSICS, pose, SETTINGS)) == 0
    depth[80, 80] = 2.0
    assert len(observed_cells(depth, INTRINSICS, pose, SETTINGS)) == 0


def test_camera_motion_gives_speed_and_turn_rate():
    """0.1 m and 0.1 rad in 0.2 s are 0.5 m/s and 0.5 rad/s."""
    after = np.eye(4)
    c, s = math.cos(0.1), math.sin(0.1)
    after[:2, :2] = [[c, -s], [s, c]]
    after[0, 3] = 0.1
    assert camera_motion(np.eye(4), after, 0.2) == pytest.approx((0.5, 0.5))


def test_depth_messages_decode_to_metres_and_others_are_refused():
    """A 12-byte header and a 16-bit PNG decode; an 8-bit PNG or an empty message does not."""
    png = cv2.imencode('.png', np.full((4, 6), 1500, np.uint16))[1].tobytes()
    assert decode_depth(bytes(12) + png) == pytest.approx(np.full((4, 6), 1.5))
    for bad in (b'', bytes(12) + cv2.imencode('.png', np.zeros((4, 6), np.uint8))[1].tobytes()):
        with pytest.raises(ValueError):
            decode_depth(bad)


def test_cells_count_only_once_their_frame_is_indexed():
    """Cells wait for the index; a failed embedding never counts; the stamp is the newest's."""
    coverage = Coverage()
    coverage.expect('a', [(0, 0)], 5)
    coverage.expect('b', [(9, 9)], 9)
    assert coverage.grid()[3].size == 0
    coverage.indexed('a', True)
    coverage.indexed('b', False)
    coverage.indexed('never expected', True)
    version, stamp_ns, low, data = coverage.grid()
    assert (version, stamp_ns, low, data.tolist()) == (1, 5, (0, 0), [[100]])


def test_the_grid_places_cells_by_row_y_and_column_x():
    """The grid spans the observed cells, rows y and columns x from the lowest cell."""
    coverage = Coverage()
    coverage.expect('a', np.array([(-2, 1), (0, 2)]), 1)
    coverage.indexed('a', True)
    _, _, low, data = coverage.grid()
    assert low == (-2, 1)
    assert data.tolist() == [[100, 0, 0], [0, 0, 100]]


@pytest.mark.parametrize('bad', [
    {'max_range': 0.2}, {'max_speed': 0.0}, {'max_turn_rate': math.nan},
    {'max_height': math.inf}, {'min_pixels': 0}])
def test_settings_that_cannot_be_used_are_refused(bad):
    """A range below min_range, a zero or NaN limit and an infinite height raise."""
    with pytest.raises(ValueError):
        CoverageSettings(**bad).check()
