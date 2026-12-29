"""Tests of the odometry watch: jumps and runaways against good walks."""
import math

import pytest

from golem_slam.odometry_watch import OdometryWatch

DT = 0.1


def _run(pose, seconds=6.0):
    """Feed pose(t) -> (x, y, yaw, height) for a while; return (t, why) or None."""
    watch = OdometryWatch()
    for i in range(int(seconds / DT)):
        t = i * DT
        *base, height = pose(t)
        why = watch.update(100.0 + t, base, height)
        if why:
            return t, why
    return None


def _walk(t):
    """Return a walk ahead at 0.38 m/s with a gait's sway of 4 cm and bob of 3 cm."""
    return 0.38 * t, 0.04 * math.sin(6.0 * t), 0.0, 1.0 + 0.03 * math.sin(12.0 * t)


@pytest.mark.parametrize('speed', [(0.0, 0.0), (0.3, 0.0), (0.0, 0.2)])
def test_the_real_robots_standing_sway_is_no_fault(speed):
    """
    A swing of 12 cm end to end at 0.8 Hz, any direction, over standing and over a drive.

    The real H1-2 stood swinging so for minutes; the largest swing is the one ahead.
    """
    for turn in (0.0, 0.7, math.pi / 2):
        def pose(t):
            """Return the walk with the swing laid over it."""
            swing, (vx, vy) = 0.06 * math.sin(2 * math.pi * 0.8 * t), speed
            return vx * t + swing * math.cos(turn), vy * t + swing * math.sin(turn), 0.0, 1.0
        assert _run(pose, 30.0) is None


def test_a_walk_is_no_fault():
    """A gait's sway and bob over a walk faster than any order pass."""
    assert _run(_walk) is None


def test_a_jump_is_a_fault_at_once_and_reported_once():
    """1 m between two poses is seen on the second; the new place is then the start."""
    watch = OdometryWatch()
    assert not watch.update(1.0, (0.0, 0.0, 0.0), 1.0)
    assert '1.00 m in 0.10 s' in watch.update(1.1, (0.0, 1.0, 0.0), 1.0)
    assert not watch.update(1.2, (0.0, 1.0, 0.0), 1.0)


def test_a_fast_runaway_is_seen_without_a_drive():
    """1 m/s is faster than the robot walks, whoever sends it."""
    fault = _run(lambda t: (max(0.0, t - 2.0), 0.0, 0.0, 1.0))
    assert fault and 2.0 < fault[0] <= 2.5


def test_a_fall_of_the_pelvis_is_a_fault_and_a_crouch_is_not():
    """0.4 m/s down is no walk; 0.15 m in a second is one, and an unknown height is nothing."""
    assert _run(lambda t: (0.0, 0.0, 0.0, 1.0 - 0.4 * min(t, 2.0)))
    assert _run(lambda t: (0.0, 0.0, 0.0, 1.0 - 0.15 * min(t, 1.0))) is None
    assert _run(lambda t: (0.0, 0.0, 0.0, None)) is None


def test_a_slow_drift_and_a_clock_set_back_are_nothing():
    """0.3 m/s could be a walk; poses before the clock's jump count no more."""
    assert _run(lambda t: (0.0, 0.3 * t, 0.0, 1.0)) is None
    watch = OdometryWatch()
    assert not watch.update(100.0, (0.0, 0.0, 0.0))
    assert not watch.update(1.0, (5.0, 5.0, 0.0))
    assert not watch.update(1.0, (9.0, 9.0, 0.0)), 'one pose looked at twice'


def test_a_pose_that_is_no_number_is_a_fault():
    """A NaN passes no limit."""
    assert _run(lambda t: (math.nan if t > 1.0 else 0.0, 0.0, 0.0, 1.0))
