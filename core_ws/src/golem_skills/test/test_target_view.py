"""Test where a remembered object is looked for in a picture, and what is taken for it."""

from golem_skills.target_view import (
    cloud_corners, corners_size, project_box, same_object_place, where_outside)
import numpy as np
import pytest

K, W, H = [400.0, 0.0, 320.0, 0.0, 400.0, 180.0, 0.0, 0.0, 1.0], 640, 360


def cube(centre, size=0.05, faces='all'):
    """Return points of a cube: all through it, its 'top' face, or the 'side' toward -x."""
    g = np.linspace(-0.5, 0.5, 11)
    pts = np.array([[x, y, z] for x in g for y in g for z in g])
    if faces == 'top':
        pts = pts[pts[:, 2] == 0.5]
    elif faces == 'side':
        pts = pts[pts[:, 0] == -0.5]
    return pts * size + np.asarray(centre)


def test_the_corners_box_the_cloud_down_to_its_support():
    """A top face alone gives a flat box; the support seen around it gives its height."""
    top = cube((0.4, 0.1, -0.2), faces='top')
    assert corners_size(cloud_corners(top)) == pytest.approx([0.05, 0.05, 0.0], abs=2e-3)
    c = cloud_corners(top, bottom_z=-0.225)
    assert corners_size(c) == pytest.approx([0.05, 0.05, 0.05], abs=2e-3)
    assert c.mean(axis=0) == pytest.approx([0.4, 0.1, -0.2], abs=1e-3)


def test_the_corners_project_to_the_pixels_around_the_object():
    """An object of 5 cm at 0.5 m on the axis spans f * 0.05 / z of its near face."""
    box = project_box(cloud_corners(cube((0, 0, 0.5))), K, W, H)
    half = 400.0 * 0.025 / 0.475
    assert box == pytest.approx([320 - half, 180 - half, 320 + half, 180 + half], abs=0.7)


@pytest.mark.parametrize('centre', [(0, 0, -0.5), (0, 0, 0.02), (0.6, 0, 0.5), (0.43, 0, 0.5)])
def test_an_object_outside_the_picture_has_no_box(centre):
    """Behind the camera, at its lens, beside the picture, or mostly cut by its edge."""
    assert project_box(cloud_corners(cube(centre)), K, W, H) is None


@pytest.mark.parametrize('centre, where', [
    ((0, 0, -0.5), 'behind the camera or too near it'),
    ((0, 0, 0.02), 'behind the camera or too near it'),
    ((0.6, 0, 0.5), 'right of the picture'), ((-0.6, 0, 0.5), 'left of the picture'),
    ((0, 0.6, 0.5), 'below the picture'), ((0, -0.6, 0.5), 'above the picture'),
    ((-0.6, 0.6, 0.5), 'below and left of the picture')])
def test_where_an_object_outside_the_picture_lies(centre, where):
    """In the picture's own directions: x to its right, y down."""
    assert where_outside(cloud_corners(cube(centre)), K, W, H) == where


def test_a_box_a_little_over_the_edge_is_cut_to_the_picture():
    """The picture's own edge ends the box."""
    box = project_box(cloud_corners(cube((0.39, 0, 0.5))), K, W, H)
    assert box[2] == W and 0.0 < box[0] < W


def test_another_side_of_the_object_is_still_the_object():
    """The head sees the side, a hand the top; each may lie off by the world's drift."""
    side, top = (cube((0.4, 0, -0.2), faces=f) for f in ('side', 'top'))
    assert same_object_place(top + [0.03, 0.02, 0.0], cloud_corners(side)) is None
    assert same_object_place(side + [0.03, 0.02, 0.0], cloud_corners(top)) is None


def test_what_lies_elsewhere_or_is_much_larger_is_not_the_object():
    """A like object 10 cm away and a mask that took in the table are refused."""
    there = cloud_corners(cube((0.4, 0, -0.2)))
    assert '10 cm from there' in same_object_place(cube((0.4, 0.1, -0.2)), there)
    assert '30 cm long' in same_object_place(cube((0.4, 0, -0.2), size=0.3), there)
