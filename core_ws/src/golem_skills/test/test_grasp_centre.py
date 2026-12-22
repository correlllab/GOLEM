"""
Test where top_down puts the contact: the cloud's extents' midpoint against its mean.

Synthetic 5 cm cubes at a known centre, sampled on the faces a camera sees: from straight
above (the top face), obliquely from the robot's side (the top and the near side face), and
with part of the mask missing. Each test states the mean's error and the midpoint's.
"""

import numpy as np
import pytest

from golem_skills.grasp_synthesis.common import extent_midpoint
from golem_skills.grasp_synthesis.top_down import grasp_centre

# m, the cube's centre (pelvis frame) and half its side
CENTRE = np.array([0.36, -0.20, -0.18])
H = 0.025


def face(axis, sign, n, rng, keep=None):
    """Return `n` points on the cube face normal to `axis` on side `sign`, optionally cropped."""
    p = (rng.random((n, 3)) * 2 - 1) * H
    p[:, axis] = sign * H
    if keep is not None:
        p = p[keep(p)]
    return p + CENTRE


def xy_err(p):
    """Return the horizontal distance (m) of `p` from the cube's centre."""
    return float(np.hypot(p[0] - CENTRE[0], p[1] - CENTRE[1]))


def test_from_straight_above_the_mean_and_the_midpoint_agree_but_the_mean_is_2_5cm_high():
    """Top face only: both are on the centre horizontally; only a bottom fixes the height."""
    cloud = face(2, 1, 4000, np.random.default_rng(0))
    assert xy_err(cloud.mean(axis=0)) < 0.001
    c, _ = grasp_centre(cloud)
    assert xy_err(c) < 0.001 and c[2] - CENTRE[2] == pytest.approx(H, abs=0.001)
    c, how = grasp_centre(cloud, bottom_z=CENTRE[2] - H)
    assert abs(c[2] - CENTRE[2]) < 0.002 and 'midway' in how


def test_seen_obliquely_the_mean_leans_1_3cm_toward_the_robot_and_the_midpoint_under_1mm():
    """Top plus the near (-x) side face, equal areas: the mean is 12.5 mm toward the camera."""
    rng = np.random.default_rng(1)
    cloud = np.vstack([face(2, 1, 3000, rng), face(0, -1, 3000, rng)])
    mean_err = xy_err(cloud.mean(axis=0))
    mid_err = xy_err(np.append(extent_midpoint(cloud), 0.0))
    assert mean_err == pytest.approx(0.0125, abs=0.001)
    assert mid_err < 0.001
    c, _ = grasp_centre(cloud, bottom_z=CENTRE[2] - H)
    assert xy_err(c) < 0.001 and abs(c[2] - CENTRE[2]) < 0.002


def test_a_side_face_with_most_of_the_points_does_not_pull_the_midpoint():
    """From low most pixels are on the near side: the far edge's few still count."""
    rng = np.random.default_rng(3)
    cloud = np.vstack([face(2, 1, 600, rng), face(0, -1, 3000, rng)])
    assert xy_err(np.append(extent_midpoint(cloud), 0.0)) < 0.002


def test_with_the_far_third_of_the_mask_missing_the_midpoint_errs_8mm_and_the_mean_18mm():
    """A mask missing the top face's far third moves the midpoint 8 mm; the mean 18 mm."""
    rng = np.random.default_rng(2)
    near = lambda p: p[:, 0] < H / 3  # noqa: E731 - a crop predicate
    cloud = np.vstack([face(2, 1, 3000, rng, near), face(0, -1, 3000, rng)])
    mean_err = xy_err(cloud.mean(axis=0))
    mid_err = xy_err(np.append(extent_midpoint(cloud), 0.0))
    assert mid_err == pytest.approx(H / 3, abs=0.001)
    assert mean_err == pytest.approx(0.0183, abs=0.0015)
    assert mid_err < mean_err
