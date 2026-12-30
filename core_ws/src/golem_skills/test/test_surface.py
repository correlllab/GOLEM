"""Test which way a surface is said to face, on synthetic depth points."""

import math

from golem_skills.surface import MAX_ERROR_RAD, surface_axes
import numpy as np
import pytest


def _patch(normal, width=0.1, height=0.1, noise=0.0, curve=None):
    """Return points of a patch at (0.6, 0, 0) facing `normal`, bent to radius `curve` (m)."""
    rng = np.random.default_rng(0)
    u, v = rng.uniform(-width / 2, width / 2, 3000), rng.uniform(-height / 2, height / 2, 3000)
    out = rng.normal(0.0, noise, 3000) if noise else np.zeros(3000)
    if curve is not None:
        out = out - (curve - np.sqrt(curve**2 - u**2))
    n = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    a = np.cross([0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0], n)
    a /= np.linalg.norm(a)
    return np.array([0.6, 0.0, 0.0]) + np.outer(u, a) + np.outer(v, np.cross(n, a)) \
        + np.outer(out, n)


@pytest.mark.parametrize('normal', [(-1, 0, 0), (-1, 0.5, 0), (-1, 0, 1), (0, 0, 1)])
def test_x_points_out_of_the_surface_toward_the_camera(normal):
    """A flat front with 2 mm of depth noise is measured to 3 degrees, x toward the camera."""
    points = _patch(normal, noise=0.002)
    (axes, error), why = surface_axes(points, points.mean(axis=0), (0.0, 0.0, 0.7))
    n = np.asarray(normal) / np.linalg.norm(normal)
    assert why is None and math.acos(min(1.0, axes[:, 0] @ n)) < math.radians(3.0)
    assert 0.0 < error < MAX_ERROR_RAD
    assert np.allclose(axes.T @ axes, np.eye(3)) and np.linalg.det(axes) > 0.0


def test_z_is_up_on_a_front_and_ahead_on_a_level_top():
    """A table top has no up in its plane, so its z goes straight ahead."""
    for normal, z in (((-1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0))):
        points = _patch(normal)
        (axes, _), _ = surface_axes(points, points.mean(axis=0), (0.0, 0.0, 0.7))
        assert np.allclose(axes[:, 2], z, atol=1e-6)


@pytest.mark.parametrize('points, why', [
    (_patch((-1, 0, 0), width=0.01), 'too narrow'),
    (_patch((-1, 0, 0), width=0.036, curve=0.018), 'not flat'),
    (np.concatenate([_patch((-1, 0, 0), noise=0.002), _patch((0, 0, 1), noise=0.002)]),
     'not flat'),
    (_patch((-1, 0, 0))[:20], 'only')])
def test_a_narrow_curved_or_folded_surface_gets_no_direction(points, why):
    """A 1 cm strip, a can, an edge between two faces and a few points are refused."""
    axes, said = surface_axes(points, points.mean(axis=0), (0.0, 0.0, 0.7))
    assert axes is None and why in said
