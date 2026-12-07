"""Tests for pair_measure: the target's top-face centre, the held block's side-face centre."""

import math

import numpy as np
import pytest

from golem_skills.pair_measure import (PAIR_MAX_CORRECTION_M, pair_correction, side_centre,
                                       top_centre)

HALF = 0.025


def _cube_faces(centre, yaw, camera, top=True, n=12):
    """Return points on a cube's faces that face `camera` (and its top when `top`)."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    g = np.linspace(-HALF, HALF, n)
    pts = []
    for ax in range(3):
        for sgn in (-1, 1):
            if ax == 2 and (sgn < 0 or not top):
                continue
            nrm = R[:, ax] * sgn
            for a in g:
                for b in g:
                    loc = np.zeros(3)
                    loc[ax] = sgn * HALF
                    o = [i for i in range(3) if i != ax]
                    loc[o[0]], loc[o[1]] = a, b
                    p = np.asarray(centre) + R @ loc
                    if ax == 2 or np.dot(np.asarray(camera) - p, nrm) > 0:
                        pts.append(p)
    return np.array(pts)


CAM = (0.09, 0.03, 0.69)


@pytest.mark.parametrize('yaw', [0.0, 0.3, math.pi / 4])
def test_a_whole_top_face_gives_the_block_centre(yaw):
    """The target's top seen with its near faces: the top's extents put the centre within 2 mm."""
    c = (0.46, 0.18, -0.08)
    xy, why = top_centre(_cube_faces(c, yaw, CAM))
    assert why is None and np.linalg.norm(xy - c[:2]) < 0.002


def test_a_top_face_cut_in_half_is_refused():
    """Half the top hidden (by the held block): not whole, no estimate."""
    pts = _cube_faces((0.46, 0.0, -0.08), 0.0, CAM)
    xy, why = top_centre(pts[pts[:, 0] > 0.46])
    assert xy is None and 'not whole' in why


@pytest.mark.parametrize('yaw', [0.0, 0.25, math.pi / 4])
@pytest.mark.parametrize('y', [0.2, 0.0, -0.2])
def test_the_held_block_centre_comes_from_its_side_faces(yaw, y):
    """Only the camera-facing sides seen (the palm hides the top): the centre within 4 mm."""
    c = (0.46, y, 0.02)
    xy, why = side_centre(_cube_faces(c, yaw, CAM, top=False), CAM[:2])
    assert why is None and np.linalg.norm(xy - c[:2]) < 0.004


def test_a_cut_held_block_is_refused():
    """A silhouette narrower than a block's face is a cut mask: no estimate."""
    pts = _cube_faces((0.46, 0.0, 0.02), 0.0, CAM, top=False)
    xy, why = side_centre(pts[pts[:, 1] > 0.0], CAM[:2])
    assert xy is None and 'cut' in why


def test_the_correction_moves_the_held_block_to_the_aim():
    """Held 1.2 cm ahead of the target plus a 0.5 cm tower bias: the release moves (-0.7, 0)."""
    c, why = pair_correction((0.46, 0.0), (0.472, 0.0), (0.005, 0.0))
    assert why is None and c == pytest.approx((-0.007, 0.0))


def test_an_implausible_correction_is_refused():
    """More than PAIR_MAX_CORRECTION_M apart: a misdetection, not applied."""
    c, why = pair_correction((0.46, 0.0), (0.46 + PAIR_MAX_CORRECTION_M + 0.005, 0.0))
    assert c is None and 'past' in why
