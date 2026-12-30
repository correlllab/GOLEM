"""Test where frames are drawn into a camera picture, without a robot."""

from golem_agent.annotate import find_mark, Mark, place_labels, project
import numpy as np
import pytest
from sensor_msgs.msg import CameraInfo

INFO = CameraInfo(width=640, height=480, k=[600., 0., 320., 0., 600., 240., 0., 0., 1.])


def _at(x, y, z):
    """Return the pose of a level frame at (x, y, z) m in the camera's optical frame."""
    pose = np.eye(4)
    pose[:3, 3] = x, y, z
    return pose


def test_a_known_point_lands_on_its_pixel():
    """Pixel = focal length * (x, y) / z + the picture's centre."""
    assert project([[0.1, -0.05, 2.0]], INFO)[0] == pytest.approx((350.0, 225.0))


def test_the_lens_moves_a_point():
    """k1 moves a point by the factor 1 + k1 r^2 from the centre."""
    bent = CameraInfo(width=640, height=480, k=INFO.k, d=[0.5, 0.0, 0.0, 0.0, 0.0],
                      distortion_model='plumb_bob')
    x = 0.2
    assert project([[x, 0.0, 1.0]], bent)[0][0] == pytest.approx(
        320 + 600 * x * (1 + 0.5 * x * x))


def test_a_point_far_outside_is_never_folded_back():
    """A strong lens model would put a point far to the right back into the picture."""
    bent = CameraInfo(width=640, height=480, k=INFO.k, d=[-0.5, 0.0, 0.0, 0.0, 0.0],
                      distortion_model='plumb_bob')
    assert project([[1.4, 0.0, 1.0]], bent) == [None]


@pytest.mark.parametrize('pose, why', [
    (_at(0.0, 0.0, -1.0), 'behind the camera'), (_at(2.0, 0.0, 1.0), 'outside the picture'),
    (_at(0.0, 0.0, np.nan), 'behind the camera')])
def test_says_why_a_frame_is_not_drawn(pose, why):
    """A frame that is not in the picture gives its reason instead of a mark."""
    assert find_mark('map', pose, INFO) == (None, why)


def test_the_axes_end_where_the_frame_points():
    """The x axis goes to +x of the frame, and one that points at the camera keeps its end."""
    mark, why = find_mark('hand', _at(0.0, 0.0, 1.0), INFO)
    assert why is None and mark.ahead_m == pytest.approx(1.0)
    assert mark.ends[0] == pytest.approx((380.0, 240.0))
    assert mark.ends[1] == pytest.approx((320.0, 300.0))
    assert mark.ends[2] == pytest.approx((320.0, 240.0))


def test_labels_do_not_cover_each_other():
    """Frames on one spot, also at a corner, get labels side by side inside the picture."""
    for spot in ((320.0, 240.0), (639.0, 0.0)):
        marks = [Mark(str(k), spot, (None,) * 3, 1.0) for k in range(8)]
        corners = place_labels(marks, (640, 480), [(150, 18)] * 8)
        for k, (x, y) in enumerate(corners):
            assert 0 <= x <= 490 and 0 <= y <= 462
            assert all(abs(x - a) >= 150 or abs(y - b) >= 18 for a, b in corners[:k])
