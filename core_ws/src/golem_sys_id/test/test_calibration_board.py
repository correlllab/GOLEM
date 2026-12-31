"""
Test the checkerboard detector on images rendered through ideal and real hand cameras.

The renderer samples the board per pixel through the lens, averages 5x5 samples a pixel, and
adds blur, noise and JPEG artefacts over a cluttered background.
"""

import math

import cv2
from golem_sys_id.hand_calibration.board import BoardSpec, camera_matrices, detect, project
import numpy as np
import pytest

SPEC = BoardSpec(8, 5, 0.01)
SAMPLES = 5


def ideal(width, height):
    """Return (K, D, size) of the sim's hand camera: 58 deg high, no distortion."""
    f = height / 2.0 / math.tan(math.radians(29.0))
    return (np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]]),
            np.zeros(5), (width, height))


# the robot's left and right hand cameras, from their camera_info
CAMERAS = {
    'sim 256': ideal(256, 256),
    'sim 848': ideal(848, 480),
    'left': (np.array([[434.18, 0.0, 421.07], [0.0, 433.71, 241.46], [0.0, 0.0, 1.0]]),
             np.array([-0.05109, 0.06165, -0.00035, 0.00094, -0.02098]), (848, 480)),
    'right': (np.array([[427.59, 0.0, 420.75], [0.0, 427.01, 237.54], [0.0, 0.0, 1.0]]),
              np.array([-0.05388, 0.06001, -0.00001, 0.00063, -0.01887]), (848, 480)),
}


def look(distance, tilt_deg, azimuth_deg, roll_deg, ray=(0.2, 0.0)):
    """Return T_cam_board of a board centred on `ray`, `distance` m off, tilted then rolled."""
    tilt, azimuth, roll = np.radians([tilt_deg, azimuth_deg, roll_deg])
    axis = tilt * np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, roll]))[0] @ cv2.Rodrigues(axis)[0]
    line = np.array([ray[0], ray[1], 1.0])
    T[:3, 3] = distance * line / np.linalg.norm(line)
    return T


def render(T, camera, spec=SPEC, blur=0.8, noise=3.0, quality=90, seed=0, dark=40.0,
           light=205.0):
    """Return the uint8 image of the board at `T` (T_cam_board) in `camera`."""
    K, D, (width, height) = camera
    rng = np.random.default_rng(seed)
    image = cv2.resize(rng.integers(60, 190, (12, 20)).astype(float), (width, height),
                       interpolation=cv2.INTER_NEAREST)
    # only the pixels around the paper are sampled
    edge = project(spec.outline(2.0 * spec.square_m), T, K, D)
    u0, v0 = np.maximum(np.floor(edge.min(axis=0)), 0).astype(int)
    u1, v1 = np.minimum(np.ceil(edge.max(axis=0)) + 1, [width, height]).astype(int)
    step = (np.arange(SAMPLES) + 0.5) / SAMPLES - 0.5
    u = (np.arange(u0, u1)[:, None] + step).ravel()
    v = (np.arange(v0, v1)[:, None] + step).ravel()
    px = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(px, *camera_matrices(K, D)).reshape(-1, 2)
    H = np.linalg.inv(T[:3, [0, 1, 3]])
    on = np.column_stack([rays, np.ones(len(rays))]) @ H.T
    square = on[:, :2] / on[:, 2:] / spec.square_m + [(spec.cols + 1) / 2, (spec.rows + 1) / 2]
    cell = np.floor(square).astype(int)
    printed = ((cell >= 0) & (cell < [spec.cols + 1, spec.rows + 1])).all(axis=1)
    paper = ((square > -1.0) & (square < [spec.cols + 2, spec.rows + 2])).all(axis=1)
    behind = np.repeat(np.repeat(image[v0:v1, u0:u1], SAMPLES, axis=0), SAMPLES, axis=1).ravel()
    fine = np.where(paper, light, behind)
    fine[printed & (cell.sum(axis=1) % 2 == 0)] = dark
    image[v0:v1, u0:u1] = fine.reshape(v1 - v0, SAMPLES, u1 - u0, SAMPLES).mean(axis=(1, 3))
    image = cv2.GaussianBlur(image, (0, 0), blur) + rng.normal(0.0, noise, (height, width))
    image = np.clip(image, 0, 255).astype(np.uint8)
    coded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(coded, cv2.IMREAD_GRAYSCALE)


def turn(A, B):
    """Return the angle (deg) between the rotations of two poses."""
    return math.degrees(np.linalg.norm(cv2.Rodrigues(A[:3, :3].T @ B[:3, :3])[0]))


@pytest.mark.parametrize('cols, rows, square', [
    (8, 6, 0.01), (7, 5, 0.01), (2, 5, 0.01), (8, 5, 0.0), (8, 5, math.nan), (8.0, 5, 0.01)])
def test_unusable_boards_are_refused(cols, rows, square):
    """An even, too small or sizeless board raises ValueError."""
    with pytest.raises(ValueError):
        BoardSpec(cols, rows, square)


def test_object_points_run_along_the_columns_first():
    """The points are centred and row-major from the corner at -X, -Y."""
    points = SPEC.object_points()
    assert points.shape == (40, 3)
    assert np.allclose(points[0], [-0.035, -0.02, 0.0])
    assert np.allclose(points[1] - points[0], [0.01, 0.0, 0.0])
    assert np.allclose(points[8] - points[0], [0.0, 0.01, 0.0])
    assert np.allclose(points.mean(axis=0), 0.0)


@pytest.mark.parametrize('name', CAMERAS)
@pytest.mark.parametrize('blur, noise', [(0.6, 2.0), (1.1, 6.0)])
def test_the_order_never_flips_with_roll(name, blur, noise):
    """At every roll the first corner stays the same printed one, to a fraction of a pixel."""
    K, D, _ = CAMERAS[name]
    for i, roll in enumerate(range(0, 360, 30)):
        T = look(0.28, 25.0, 47.0 * i, roll)
        found, reason = detect(render(T, CAMERAS[name], blur=blur, noise=noise, seed=i), K, D,
                               SPEC)
        assert found is not None, f'{name}, roll {roll}: {reason}'
        error = np.linalg.norm(found.corners - project(SPEC.object_points(), T, K, D), axis=1)
        assert error.max() < 1.0, f'{name}, roll {roll}'
        assert turn(found.T_cam_board, T) < 4.0
        assert np.linalg.norm(found.T_cam_board[:3, 3] - T[:3, 3]) < 0.004


@pytest.mark.parametrize('spec', [BoardSpec(5, 8, 0.01), BoardSpec(6, 5, 0.012)])
def test_other_board_shapes_keep_their_order(spec):
    """A tall board and one with an odd number of rows keep their first corner too."""
    K, D, _ = CAMERAS['left']
    for roll in range(0, 360, 45):
        T = look(0.3, 30.0, 70.0, roll)
        found, reason = detect(render(T, CAMERAS['left'], spec=spec), K, D, spec)
        assert found is not None, reason
        assert np.abs(found.corners - project(spec.object_points(), T, K, D)).max() < 1.0


def test_unsettled_shades_are_refused():
    """A half-hidden end square and a washed-out board give no detection, never a guess."""
    K, D, _ = CAMERAS['left']
    T = look(0.28, 20.0, 30.0, 10.0)
    image = render(T, CAMERAS['left'])
    centre = project([[-0.04, -0.025, 0.0]], T, K, D)[0]
    corner = project([[-0.035, -0.02, 0.0]], T, K, D)[0]
    # light over the dark outer square, away from the corner the detector needs
    cv2.circle(image, tuple(int(c) for c in np.round(centre + 0.15 * (centre - corner))), 6,
               205, -1)
    found, reason = detect(image, K, D, SPEC)
    assert found is None and reason
    found, reason = detect(render(T, CAMERAS['left'], dark=118.0, light=128.0, noise=1.0), K, D,
                           SPEC)
    assert found is None and reason


def test_no_board_is_a_reason_not_an_error():
    """An empty image gives None and a reason."""
    K, D, (width, height) = CAMERAS['sim 256']
    assert detect(np.full((height, width), 128, np.uint8), K, D, SPEC) == (None, 'no board found')


@pytest.mark.parametrize('name', ['sim 256', 'left'])
def test_no_accepted_pose_is_the_mirrored_one(name):
    """Small boards near face on are either refused or posed on the right side."""
    K, D, _ = CAMERAS[name]
    distance = 0.4 if name == 'sim 256' else 0.7
    accepted = 0
    for i in range(24):
        T = look(distance, 4.0 + i % 4 * 5.0, 77.0 * i, 31.0 * i)
        found, _ = detect(render(T, CAMERAS[name], blur=1.0, noise=5.0, seed=i), K, D, SPEC)
        if found is not None:
            accepted += 1
            assert turn(found.T_cam_board, T) < 6.0, (i, found.ambiguity)
    assert accepted >= 12


def test_detection_numbers_describe_the_view():
    """The pixel sizes, margins and fit are those of the rendered view."""
    K, D, (width, height) = CAMERAS['sim 256']
    T = look(0.3, 0.0, 0.0, 0.0)
    found, _ = detect(render(T, CAMERAS['sim 256']), K, D, SPEC)
    z = T[2, 3]
    assert found.square_px == pytest.approx(K[0, 0] * 0.01 / z, rel=0.05)
    right = width - 1 - (K[0, 0] * (T[0, 3] + 0.045) / z + K[0, 2])
    assert found.edge_margin_px == pytest.approx(right, abs=1.0)
    assert found.rms_px < 0.3
    assert found.ambiguity >= 1.0
