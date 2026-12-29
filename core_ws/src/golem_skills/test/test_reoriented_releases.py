"""Test place's re-oriented releases (place_reoriented_releases)."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from golem_skills.perception_utils import pose_quat, pose_to_matrix
from golem_skills.skills.grasp_reach import MARGIN_ENOUGH_RAD
from golem_skills.skills.place import (FLIP_ANGLES_DEG, FLIP_YAWS_DEG, SET_DOWN_GAP_M,
                                       SET_DOWN_YAWS_DEG, flipped_releases, release_candidates,
                                       release_rank)

SIDE = 0.05
TOP = np.array([0.40, 0.25, -0.12])
# a top-down grasp pitched 60 deg, jaws along pelvis y: the grasp frame's z the approach
GRASP_R = Rotation.from_euler('y', math.radians(150)) * Rotation.identity()
GRASP_Q = GRASP_R.as_quat()
# the cube's bottom 2 cm below the grasp point along pelvis down, in the grasp frame
BOTTOM = GRASP_R.inv().apply([0.0, 0.0, -0.045])


def _cube_axes():
    """Return the held cube's face normals (pelvis) at the grasp: pelvis x, y and z."""
    return np.eye(3)


def test_without_flip_height_the_set_down_poses_are_the_yaws_alone():
    """Off (no flip height), place keeps its turned set-down poses only."""
    c = release_candidates(TOP, 0.0, None, GRASP_Q, (0.0, 0.0, 0.1), BOTTOM)
    assert len(c) == len(SET_DOWN_YAWS_DEG)


def test_with_flip_height_the_flipped_poses_follow_the_turned_ones():
    """On, the flipped poses come after the turned ones: 2 axes x angles x yaws more."""
    c = release_candidates(TOP, 0.0, None, GRASP_Q, (0.0, 0.0, 0.1), BOTTOM, SIDE)
    extra = 2 * len(FLIP_ANGLES_DEG) * len(FLIP_YAWS_DEG)
    assert len(c) == len(SET_DOWN_YAWS_DEG) + extra
    assert all('flipped' in label for _, _, label in c[len(SET_DOWN_YAWS_DEG):])


def test_every_flip_lands_the_cube_flat_with_its_centre_over_the_target():
    """Each flipped pose keeps a cube face vertical-up and puts its centre above the target."""
    centre_g = BOTTOM + GRASP_R.inv().apply([0.0, 0.0, SIDE / 2])
    for _, pose, label in flipped_releases(TOP, GRASP_Q, BOTTOM, SIDE):
        T = pose_to_matrix(pose)
        centre = T[:3, :3] @ centre_g + T[:3, 3]
        np.testing.assert_allclose(
            centre, TOP + [0.0, 0.0, SET_DOWN_GAP_M + SIDE / 2], atol=1e-9, err_msg=label)
        # the cube turned as the hand did: some face normal of it points straight up
        turn = T[:3, :3] @ GRASP_R.as_matrix().T
        normals = turn @ _cube_axes()
        assert np.max(np.abs(normals[2, :])) == pytest.approx(1.0, abs=1e-9), label


def test_the_flips_are_distinct_from_the_turned_poses():
    """No flipped orientation equals one of the plain turned set-down orientations."""
    plain = [Rotation.from_quat(pose_quat(p)) for _, p, _ in
             release_candidates(TOP, 0.0, None, GRASP_Q, (0.0, 0.0, 0.1), BOTTOM)]
    for _, p, label in flipped_releases(TOP, GRASP_Q, BOTTOM, SIDE):
        r = Rotation.from_quat(pose_quat(p))
        assert min((q.inv() * r).magnitude() for q in plain) > 0.1, label


def test_the_rank_puts_enough_margin_first_then_most_margin():
    """Candidates with MARGIN_ENOUGH_RAD outrank thinner margins, ordered by margin."""
    big = release_rank(MARGIN_ENOUGH_RAD + 0.2)
    ok = release_rank(MARGIN_ENOUGH_RAD + 0.01)
    thin = release_rank(MARGIN_ENOUGH_RAD - 0.05)
    assert sorted([thin, ok, big]) == [big, ok, thin]
