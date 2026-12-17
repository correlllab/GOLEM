"""Test the top face's footprint and the top_down yaws it squares the jaws with."""

import math

import numpy as np
import pytest

from golem_skills.grasp_synthesis.common import Footprint, top_footprint
from golem_skills.grasp_synthesis.top_down import (TOP_DOWN_MAX_SPAN_M, TOP_DOWN_YAWS_DEG,
                                                   aligned_yaws, approach_family)

CENTRE = np.array([0.36, -0.20, -0.18])


def block(size_x, size_y, yaw_deg, n=3000, height=0.05, seed=0):
    """Return a block's top face and near side, `size_x` by `size_y` m, turned `yaw_deg`."""
    rng = np.random.default_rng(seed)
    top = (rng.random((n, 3)) - 0.5) * [size_x, size_y, 0.0]
    top[:, 2] = height / 2
    side = (rng.random((n // 2, 3)) - 0.5) * [0.0, size_y, height]
    side[:, 0] = -size_x / 2
    pts = np.vstack([top, side])
    t = math.radians(yaw_deg)
    R = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    return pts @ R.T + CENTRE


def closing_heading(yaw_deg):
    """Return the heading (deg, mod 180) of the closing axis at a top_down yaw."""
    return (yaw_deg + 90.0) % 180.0


@pytest.mark.parametrize('turn', [0.0, 14.0, 30.0, 44.0, -20.0, -40.0])
def test_a_turned_cube_gives_yaws_that_close_along_its_sides(turn):
    """A 5 cm cube turned `turn` deg is found within 2 deg; every aligned yaw squares the jaws."""
    fp, why = top_footprint(block(0.05, 0.05, turn))
    assert why is None and fp.confidence > 0.3
    assert min(abs((fp.yaw_deg - turn + 45) % 90 - 45), 90) < 2.0
    yaws = aligned_yaws(fp)
    assert yaws and all(g == 0 for _, _, g in yaws)
    for a, span, _ in yaws:
        assert abs(a) <= max(TOP_DOWN_YAWS_DEG)
        off = (closing_heading(a) - turn) % 90.0
        assert min(off, 90.0 - off) < 2.0
        assert span == pytest.approx(0.05, abs=0.004)


def test_a_cube_turned_14_deg_gives_yaw_14_only():
    """Turned 14 deg the aligned yaws are 14 and -76; only 14 is within +-45."""
    fp, _ = top_footprint(block(0.05, 0.05, 14.0))
    assert [round(a) for a, _, _ in aligned_yaws(fp)] in ([14], [13], [15])


def test_an_elongated_block_closes_across_its_short_side_first():
    """30 x 70 mm, both sides within +-45 deg: group 0 spans 30 mm, group 1 70 mm."""
    yaws = aligned_yaws(Footprint(45.0, 0.03, 0.07, 0.5))
    assert [(round(a), g) for a, _, g in yaws] == [(-45, 0), (45, 1)]
    assert [span for _, span, _ in yaws] == [0.03, 0.07]


def test_a_block_turned_10_deg_closes_across_its_30mm_side():
    """A 70 x 30 mm block turned 10 deg: the first candidates close across the 30 mm."""
    fp, _ = top_footprint(block(0.07, 0.03, 10.0))
    fam = approach_family(CENTRE, fp)
    assert fam[0][2] == 0 and abs(fam[0][1] - 10.0) < 2.0
    assert fam[0][4] == pytest.approx(0.03, abs=0.004)


def test_the_jaws_never_close_along_a_side_longer_than_they_open():
    """A 120 x 30 mm block: no candidate spans more than the jaws, fixed yaws included."""
    fp, _ = top_footprint(block(0.12, 0.03, 5.0))
    fam = approach_family(CENTRE, fp)
    assert fam and all(w <= TOP_DOWN_MAX_SPAN_M for _, _, _, _, w in fam)
    assert {g for _, _, g, _, _ in fam} == {0, 2}


def test_the_fixed_yaws_follow_least_misaligned_first():
    """Group 2 holds the fixed yaws not already aligned, in order of misalignment."""
    fp, _ = top_footprint(block(0.05, 0.05, 10.0))
    fam = approach_family(CENTRE, fp)
    rest = [(a, m) for p, a, g, m, _ in fam if g == 2 and p == fam[0][0]]
    assert [m for _, m in rest] == sorted(m for _, m in rest)
    assert rest[0][0] == 15.0 and rest[0][1] == pytest.approx(5.0, abs=2.0)


def test_a_round_top_or_too_few_points_gives_no_axis_and_the_fixed_yaws():
    """A disc's top has no preferred axis; 20 points are too few; both keep today's order."""
    rng = np.random.default_rng(3)
    r = 0.03 * np.sqrt(rng.random(4000))
    t = rng.random(4000) * 2 * math.pi
    disc = np.c_[r * np.cos(t), r * np.sin(t), np.zeros(4000)] + CENTRE
    fp, why = top_footprint(disc)
    assert fp is None and 'no preferred axis' in why
    fp, why = top_footprint(block(0.05, 0.05, 0.0, n=20))
    assert fp is None and 'points' in why
    fam = approach_family(CENTRE, None)
    assert [a for p, a, _, _, _ in fam if p == fam[0][0]] == list(TOP_DOWN_YAWS_DEG)
    assert {g for _, _, g, _, _ in fam} == {0}


def test_a_strip_of_a_top_gives_no_axis_whatever_its_axis_preference():
    """The sim's 42 x 0 mm cloud (preference 0.98): a 3 mm wide strip is not a top."""
    rng = np.random.default_rng(4)
    strip = (rng.random((150, 3)) - 0.5) * [0.003, 0.042, 0.025] + CENTRE
    fp, why = top_footprint(strip)
    assert fp is None and 'strip' in why


def test_a_band_on_one_edge_of_the_cloud_gives_no_axis():
    """A band that holds only a 2 cm edge of a 5 cm wide cloud covers too little of it."""
    rng = np.random.default_rng(5)
    body = (rng.random((3000, 3)) - 0.5) * [0.05, 0.05, 0.0] + CENTRE
    edge = (rng.random((600, 3)) - 0.5) * [0.02, 0.05, 0.0] + CENTRE + [0.015, 0.0, 0.03]
    fp, why = top_footprint(np.vstack([body, edge]))
    assert fp is None and 'covers' in why
