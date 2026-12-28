"""Test that an object's centre from above survives a mask too large or partly covered."""

import math

from golem_skills.grasp_synthesis.common import above_support
from golem_skills.grasp_synthesis.top_down import grasp_centre
from golem_skills.perception_utils import quat_to_rot
from golem_skills.skills.grasp import held_object_bottom
import numpy as np
import pytest
from scipy import ndimage

SIDE = 0.05
VIEWS = [(d, a, y) for d in (35, 45, 60, 75) for a in (0.2, 0.3, 0.5) for y in (0, 20, 45)]


def seen_block(down_deg, away, grow_px=0, yaw_deg=0.0, hide=None, f=256.0, px=256):
    """
    Return the cloud (z up, the support at 0) of a 5 cm block at the origin through its mask.

    The camera looks at the block from `away` m, `down_deg` below horizontal, along +X. The mask
    is the block's pixels grown by `grow_px`; `hide`: (first, last) image column, as shares of
    the block's width, that something in front covers.
    """
    a = math.radians(down_deg)
    forward = np.array([math.cos(a), 0.0, -math.sin(a)])
    right, down = np.array([0.0, -1.0, 0.0]), np.array([-math.sin(a), 0.0, -math.cos(a)])
    eye = np.array([0.0, 0.0, SIDE / 2]) - away * forward
    v, u = np.mgrid[:px, :px]
    rays = (forward + ((u - px / 2) / f)[..., None] * right + ((v - px / 2) / f)[..., None] * down)
    turn = quat_to_rot(0.0, 0.0, math.sin(math.radians(yaw_deg) / 2),
                       math.cos(math.radians(yaw_deg) / 2))
    o, d = (eye - [0.0, 0.0, SIDE / 2]) @ turn, rays @ turn
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.stack([(-SIDE / 2 - o) / d, (SIDE / 2 - o) / d])
        near, far = t.min(axis=0).max(axis=-1), t.max(axis=0).min(axis=-1)
        table = np.where(rays[..., 2] < 0.0, -eye[2] / rays[..., 2], np.inf)
    block = near < far
    mask = ndimage.binary_dilation(block, iterations=grow_px) if grow_px else block.copy()
    if hide is not None:
        cols = np.nonzero(block.any(axis=0))[0]
        first, last = (int(cols[0] + s * (cols[-1] - cols[0] + 1)) for s in hide)
        mask[:, first:last] = False
    depth = np.where(block, near, table)
    return (eye + rays * depth[..., None])[mask & np.isfinite(depth)]


def off(point):
    """Return m between `point` and the block's true centre, seen from above."""
    return float(np.hypot(point[0], point[1]))


@pytest.mark.parametrize('down, away, yaw', VIEWS)
@pytest.mark.parametrize('grow_px', [0, 1, 3])
def test_a_mask_too_large_does_not_move_the_centre(down, away, yaw, grow_px):
    """The support behind the far edge leaves the centre within 8 mm."""
    cloud = seen_block(down, away, grow_px, yaw)
    assert off(grasp_centre(cloud)[0]) < 0.008


@pytest.mark.parametrize('down, away, yaw', VIEWS)
@pytest.mark.parametrize('hide', [(0.3, 0.6), (0.6, 0.9), (0.0, 0.3), (0.5, 1.0)])
def test_a_partly_covered_block_keeps_its_extents(down, away, yaw, hide):
    """What is cut near the support pulls the centre no further to the block's visible part."""
    cloud = seen_block(down, away, 0, yaw, hide)
    lo, hi = np.percentile(cloud[:, :2], (2.0, 98.0), axis=0)
    assert off(grasp_centre(cloud)[0]) < off(0.5 * (lo + hi)) + 0.001


def test_the_bottom_lies_under_the_centre_of_the_block():
    """held_object_bottom's point is under the block too, at the support's height."""
    cloud = seen_block(45, 0.3, 2)
    xy = np.stack(np.meshgrid(*[np.arange(-0.15, 0.15, 0.004)] * 2), -1).reshape(-1, 2)
    scene = np.column_stack([xy, np.zeros(len(xy))])
    bottom = held_object_bottom(cloud, scene[np.abs(xy).max(axis=1) > SIDE / 2])
    assert off(bottom) < 0.008 and bottom[2] == pytest.approx(0.0, abs=0.002)


def test_a_flat_object_stays_whole():
    """Something 1 cm high has no part clear of the support to cut to."""
    cloud = np.random.default_rng(0).uniform((-0.05, -0.02, 0.0), (0.05, 0.02, 0.01), (500, 3))
    assert len(above_support(cloud)) == 500 and len(above_support(cloud[:0])) == 0
