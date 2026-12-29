"""Choose one of the masks SAM3 finds: the one that fits the given box, else the best score."""

import numpy as np

# least overlap (intersection over union) of a mask's bounding box with a positive box: a box
# that lies 80 % of a cube's width beside it, as a remembered place does after a walk, still
# fits, and the next cube of a row does not
MIN_BOX_IOU = 0.1
# scores this close do not tell two objects apart. Not measured yet
ALIKE_SCORE = 0.15
# overlap (intersection over the smaller mask) from which two masks show one object
SAME_OBJECT_OVERLAP = 0.5


def mask_box(mask):
    """Return the pixel [x1, y1, x2, y2] around an HxW bool mask, or None for an empty one."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    return [float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)]


def box_iou(a, b):
    """Return the intersection over union of two pixel boxes [x1, y1, x2, y2]."""
    wide = min(a[2], b[2]) - max(a[0], b[0])
    high = min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0.0 or high <= 0.0:
        return 0.0
    both = wide * high
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def box_fits(masks, positive_boxes):
    """Return each mask's overlap with the positive box it fits best (0 for an empty mask)."""
    fits = []
    for mask in masks:
        found = mask_box(np.asarray(mask))
        fits.append(0.0 if found is None else max(box_iou(found, b) for b in positive_boxes))
    return fits


def choose_mask(masks, scores, positive_boxes):
    """
    Return the index of the mask to answer with, or None when none fits.

    `masks` (N, H, W) bool, `scores` (N,). To SAM3 a box is an example of what to find: it
    also returns every other object like it, with any score. So with `positive_boxes` the
    mask that overlaps one of them most is taken, and none under MIN_BOX_IOU; without a box,
    the best score.
    """
    if len(masks) == 0:
        return None
    if not positive_boxes:
        return int(np.argmax(scores))
    fits = box_fits(masks, positive_boxes)
    best = int(np.argmax(fits))
    return best if fits[best] >= MIN_BOX_IOU else None


def count_alike(masks, scores, chosen, positive_boxes):
    """
    Return how many separate objects fit about as well as mask `chosen`, itself included.

    With `positive_boxes`, those that overlap one by MIN_BOX_IOU: a box between two objects
    does not say which is meant. Without a box, those that score within ALIKE_SCORE of it.
    SAM3 can return one object twice, or a part of it: masks that overlap by
    SAME_OBJECT_OVERLAP count once.
    """
    if positive_boxes:
        close = np.asarray(box_fits(masks, positive_boxes)) >= MIN_BOX_IOU
    else:
        close = np.asarray(scores) >= scores[chosen] - ALIKE_SCORE
    kept = [np.asarray(masks[chosen])]
    for i in np.argsort(scores)[::-1]:
        mask = np.asarray(masks[i])
        size = int(mask.sum())
        if close[i] and size and all(
                (mask & k).sum() < SAME_OBJECT_OVERLAP * min(size, int(k.sum())) for k in kept):
            kept.append(mask)
    return len(kept)
