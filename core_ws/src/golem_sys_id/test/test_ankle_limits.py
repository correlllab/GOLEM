"""Test ankle_limits' push detection, ranges and report on synthetic ankle traces."""

import math

from golem_sys_id.ankle_limits import ANKLE_JOINTS, ankle_slots, find_pushes, pitch_envelope
from golem_sys_id.ankle_limits import range_where, report
import numpy as np


def test_ankle_slots_are_the_h12_profile():
    """The H1-2's ankle slots are 4, 5, 10 and 11, from golem_safety's profile."""
    assert ankle_slots('h12') == dict(zip(ANKLE_JOINTS, (4, 5, 10, 11)))


def test_pushes_apart_are_counted_once_each():
    """Two approaches 2 s apart are two pushes, each at its own peak and other-axis value."""
    t = np.arange(0.0, 6.0, 0.002)
    x = np.where((t > 1) & (t < 1.5), 0.50, 0.0) + np.where((t > 3.5) & (t < 4), 0.52, 0.0)
    other = np.where(t < 2.5, -0.1, 0.2)
    pushes = find_pushes(t, x, other, upper=True, window=0.03)
    assert len(pushes) == 2
    assert pushes[0][1:] == (0.5, -0.1)
    assert math.isclose(pushes[1][1], 0.52) and math.isclose(pushes[1][2], 0.2)


def test_a_push_that_dips_briefly_is_one_push():
    """A dip shorter than the gap inside one approach does not split it."""
    t = np.arange(0.0, 3.0, 0.002)
    x = np.where((t > 1) & (t < 2), -0.9, 0.0)
    x[(t > 1.4) & (t < 1.5)] = -0.85
    assert len(find_pushes(t, x, np.zeros_like(t), upper=False, window=0.03)) == 1


def test_range_needs_enough_samples():
    """A range over fewer than min_samples samples is nan."""
    x = np.arange(10.0)
    assert range_where(x, x > 5, 4) == (6.0, 9.0)
    assert all(math.isnan(v) for v in range_where(x, x > 5, 5))


def test_envelope_bins_by_roll():
    """Each roll bin reports the pitch range of its own samples."""
    roll = np.repeat([-0.2, 0.0, 0.2], 100)
    pitch = np.concatenate([np.linspace(-0.8, 0.4, 100), np.linspace(-0.9, 0.5, 100),
                            np.linspace(-0.7, 0.6, 100)])
    env = pitch_envelope(pitch, roll, np.array([-0.25, -0.15, 0.05, 0.25]), 50)
    assert np.allclose(env, [(-0.8, 0.4), (-0.9, 0.5), (-0.7, 0.6)])


def test_report_shows_the_right_ankle_offset():
    """A right ankle reading 0.02 rad higher shows as +0.020 at both pitch stops."""
    t = np.arange(0.0, 10.0, 0.002)
    pitch = 0.7 * np.sin(2 * np.pi * t) - 0.18
    roll = 0.02 * np.sin(2 * np.pi * 7 * t)
    q = {'left_ankle_pitch_joint': pitch, 'left_ankle_roll_joint': roll,
         'right_ankle_pitch_joint': pitch + 0.02, 'right_ankle_roll_joint': roll}
    text = report(t, q, 0.03, 0.05, 50)
    assert 'right - left  pitch +0.020 / +0.020' in text
