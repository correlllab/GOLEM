"""Test which of SAM3's masks sam_server answers with."""

from model_server.mask_choice import box_iou, choose_mask, count_alike, mask_box
import numpy as np
import pytest


def block(x1, y1, x2, y2):
    """Return a 100x200 mask filled inside the box."""
    mask = np.zeros((100, 200), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


LEFT, RIGHT = block(20, 40, 40, 60), block(120, 40, 140, 60)


def test_the_mask_in_the_box_wins_over_a_better_score():
    """Of two alike objects, the one the box is drawn around is returned."""
    masks, scores = np.stack([LEFT, RIGHT]), np.array([0.95, 0.6])
    assert choose_mask(masks, scores, [[118, 38, 142, 62]]) == 1
    assert choose_mask(masks, scores, [[18, 38, 42, 62]]) == 0


def test_without_a_box_the_best_score_wins():
    """A name alone returns the most certain mask."""
    assert choose_mask(np.stack([LEFT, RIGHT]), np.array([0.6, 0.95]), []) == 1


def test_a_mask_elsewhere_is_no_answer():
    """Nothing is returned when what SAM3 found lies outside the box, or fills it by a sliver."""
    masks, scores = np.stack([LEFT]), np.array([0.99])
    assert choose_mask(masks, scores, [[118, 38, 142, 62]]) is None
    assert choose_mask(masks, scores, [[0, 0, 200, 100]]) is None


def test_a_box_with_a_margin_still_fits():
    """A box half the object's size too wide on every side finds it."""
    assert choose_mask(np.stack([RIGHT, LEFT]), np.array([0.9, 0.5]), [[10, 30, 50, 70]]) == 1


def test_no_masks():
    """No mask, or only an empty one, gives none."""
    assert choose_mask(np.zeros((0, 100, 200), dtype=bool), np.zeros(0), []) is None
    assert choose_mask(np.zeros((1, 100, 200), dtype=bool), np.ones(1), [[0, 0, 9, 9]]) is None


def test_boxes():
    """A mask's box ends past its last pixel; boxes that only touch do not overlap."""
    assert mask_box(LEFT) == [20.0, 40.0, 40.0, 60.0]
    assert box_iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0.0
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


@pytest.mark.parametrize('scores, alike', [((0.9, 0.85), 2), ((0.85, 0.9), 2), ((0.9, 0.6), 1)])
def test_two_objects_that_score_alike_are_counted(scores, alike):
    """A name that fits two objects about as well does not say which is meant."""
    masks, scores = np.stack([LEFT, RIGHT]), np.array(scores)
    assert count_alike(masks, scores, choose_mask(masks, scores, []), []) == alike


def test_one_object_found_twice_counts_once():
    """A second mask of the same object, or of a part of it, is no second object."""
    masks = np.stack([LEFT, block(22, 40, 42, 60), block(25, 45, 35, 55)])
    assert count_alike(masks, np.array([0.9, 0.9, 0.9]), 0, []) == 1


def test_a_box_most_of_a_width_beside_the_object_finds_it():
    """A place remembered over a walk is off by up to 4 cm on a 5 cm cube."""
    assert choose_mask(np.stack([LEFT]), np.ones(1), [[36, 40, 56, 60]]) == 0


def test_a_box_between_two_objects_fits_both():
    """The nearer one is not taken for the one meant; a box on one of them is clear."""
    masks, scores = np.stack([LEFT, block(42, 40, 62, 60)]), np.array([0.9, 0.3])
    for box, alike in (([32, 40, 52, 60], 2), ([20, 40, 40, 60], 1)):
        assert count_alike(masks, scores, choose_mask(masks, scores, [box]), [box]) == alike
