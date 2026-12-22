"""Tests of the workspace polygon: validity, margins, moves, the masks and the state text."""
import math

import numpy as np
import pytest

from golem_slam.workspace import (
    BUFFER, contains, edge_distance, FORBIDDEN, NO_SAY, polygon_error, Workspace, WorkspaceState,
)

FOOTPRINT = [[0.45, 0.275], [0.45, -0.275], [-0.2, -0.275], [-0.2, 0.275]]
SQUARE = [[0, 0], [6, 0], [6, 6], [0, 6]]
# an L: the square less its upper right quarter
ELL = [[0, 0], [6, 0], [6, 3], [3, 3], [3, 6], [0, 6]]


def workspace(polygon=SQUARE, margin=0.5):
    """Return a Workspace of the H1-2's footprint."""
    return Workspace(np.array(polygon, dtype=float), np.array(FOOTPRINT), margin)


@pytest.mark.parametrize('points, why', [
    ([], 'at least 3'), ([[0, 0], [1, 0]], 'at least 3'),
    ([[0, 0], [2, 2], [2, 0], [0, 2]], 'cross'),
    ([[0, 0], [1, 0], [2, 0]], 'one line'),
    ([[0, 0], [1, 0], [1, 0], [0, 1]], 'same'),
    ([[0, 0], [1, 0], [math.nan, 1]], 'finite'), ([[0, 0], [1, 0], ['a', 1]], 'numbers')])
def test_a_bad_polygon_is_refused_with_its_reason(points, why):
    """Too few points, crossing edges, a line, repeats and bad numbers are each named."""
    assert why in polygon_error(points)
    with pytest.raises(ValueError):
        Workspace(points, FOOTPRINT, 0.5)


@pytest.mark.parametrize('points', [SQUARE, SQUARE[::-1], ELL])
def test_a_good_polygon_is_taken_in_either_direction(points):
    """Clockwise, counter-clockwise and concave polygons are valid."""
    assert polygon_error(points) == ''


def test_contains_and_edge_distance():
    """Points are placed by the even-odd rule and measured to the nearest edge."""
    ell = np.array(ELL, dtype=float)
    assert contains(ell, [1, 5, 4, -1], [1, 1, 4, 1]).tolist() == [True, True, False, False]
    assert edge_distance(ell, [1, 4], [1.5, 4]) == pytest.approx([1.0, 1.0])


def test_clearance_is_the_footprints_not_the_centres():
    """The front edge, 0.45 m ahead, sets the clearance facing the wall; outside is negative."""
    w = workspace()
    assert w.clearance(5, 3, 0.0) == pytest.approx(0.55)
    assert w.clearance(5, 3, math.pi) == pytest.approx(0.8)
    assert w.clearance(5.8, 3, 0.0) == pytest.approx(-0.25)


def test_a_notch_through_the_footprint_is_not_clear():
    """A spike of the outside that reaches into the footprint leaves no clearance."""
    spike = [[0, 0], [6, 0], [6, 6], [3.02, 6], [3, 2.9], [2.98, 6], [0, 6]]
    assert workspace(spike).clearance(3, 3, 0.0) <= 0.0


def test_a_pose_inside_the_margin_does_not_fit():
    """A footprint nearer the edge than the stop margin is refused and says how near."""
    assert workspace().fits(5, 3, 0.0) == (True, '')
    ok, why = workspace().fits(5.2, 3, 0.0)
    assert not ok and '0.35 m from its edge' in why
    ok, why = workspace().fits(7, 3, 0.0)
    assert not ok and 'outside' in why


def test_a_move_across_a_concave_corner_does_not_fit():
    """A straight move between two good poses that cuts the corner is refused."""
    w = workspace(ELL, margin=0.1)
    start, end = (1.5, 4.5, 0.0), (4.5, 1.5, 0.0)
    assert w.fits(*start)[0] and w.fits(*end)[0]
    assert not w.fits(*end, start=start)[0]


def test_a_robot_past_the_margin_may_only_move_in():
    """From past the margin, a move inwards fits; staying level or going out does not worsen."""
    w = workspace()
    start = (5.4, 3.0, 0.0)
    assert w.fits(4.8, 3.0, 0.0, start=start)[0]
    assert not w.fits(5.5, 3.0, 0.0, start=start)[0]
    assert w.fits(5.5, 3.0, 0.0, start=(6.5, 3.0, 0.0))[0]


@pytest.mark.parametrize('polygon', [SQUARE, ELL])
def test_the_planners_mask_leaves_only_places_the_robot_fits(polygon):
    """At any centre the mask leaves, the footprint fits facing at least one way."""
    w = workspace(polygon)
    (x0, y0), mask = w.mask(w.centre_margin, 0.1)
    rows, cols = np.nonzero(mask == NO_SAY)
    assert len(rows)
    for row, col in list(zip(rows, cols))[::7]:
        x, y = x0 + (col + 0.5) * 0.1, y0 + (row + 0.5) * 0.1
        best = max(w.clearance(x, y, yaw) for yaw in np.arange(8) * math.pi / 4)
        assert best >= w.stop_margin + BUFFER - 1e-6


def test_the_mask_surrounds_the_polygon():
    """The mask's border is forbidden all round, 2 m wide, so no path leads out."""
    (x0, y0), mask = workspace().mask(0.6, 0.1)
    assert (x0, y0) == pytest.approx((-2.0, -2.0))
    assert mask.shape == (100, 100)
    border = np.concatenate([mask[:20].ravel(), mask[-20:].ravel(),
                             mask[:, :20].ravel(), mask[:, -20:].ravel()])
    assert (border == FORBIDDEN).all()
    assert set(np.unique(mask)) == {FORBIDDEN, NO_SAY}


def test_the_state_survives_its_text_and_bad_text_is_not_ready():
    """A state reads back as it was; text that is not a state is never ready."""
    state = WorkspaceState.from_json(WorkspaceState(True, '', workspace()).to_json())
    assert state.ready and state.workspace.fits(3, 3, 0.0)[0]
    for text in ('', '{}', '{"ready": true, "reason": "", "workspace": null}',
                 '{"ready": true, "reason": "", "workspace": {"polygon": [[0, 0]], '
                 '"footprint": [[0, 0]], "stop_margin": 0.5}}'):
        assert not WorkspaceState.from_json(text).ready
