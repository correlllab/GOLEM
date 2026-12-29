"""Tests of the odometry watch: jumps, runaways and drifts against good walks and turns."""
import math

import pytest

from golem_slam.odometry_watch import OdometryWatch, stray

DT = 0.1


def _run(pose, order=None, seconds=6.0):
    """Feed pose(t) -> (x, y, yaw, height), order(t) for a while; return (t, why) or None."""
    watch = OdometryWatch()
    for i in range(int(seconds / DT)):
        t = i * DT
        *base, height = pose(t)
        why = watch.update(100.0 + t, base, height, order(t) if order else None)
        if why:
            return t, why
    return None


def _walk(t, speed=0.3):
    """Return a walk ahead with a gait's sway of 4 cm and bob of 3 cm."""
    return speed * t, 0.04 * math.sin(6.0 * t), 0.0, 1.0 + 0.03 * math.sin(12.0 * t)


@pytest.mark.parametrize('speed', [0.0, 0.14, 0.3, 0.38])
def test_a_walk_that_falls_short_or_a_little_over_is_no_fault(speed):
    """A policy that walks at half the ordered speed, or a quarter faster, passes."""
    assert _run(lambda t: _walk(t, speed), lambda t: (0.3, 0.0)) is None


def test_a_turning_walk_is_no_fault():
    """The orders are ahead of the robot, so a walk in a circle follows them."""
    def pose(t):
        """Return the place on the circle at 0.3 m/s and 0.5 rad/s."""
        return 0.6 * math.sin(0.5 * t), 0.6 * (1.0 - math.cos(0.5 * t)), 0.5 * t, 1.0
    assert _run(pose, lambda t: (0.3, 0.0), 12.0) is None


def test_starting_stopping_and_turning_back_late_are_no_fault():
    """The legs follow an order 0.4 s late, also when it changes its sign."""
    def order(t):
        """Return the order: ahead for 2 s, back for 2 s, then stand."""
        return (0.3 if t < 2.0 else -0.2 if t < 4.0 else 0.0), 0.0

    def pose(t):
        """Return where those orders lead 0.4 s later."""
        t = max(0.0, t - 0.4)
        return 0.3 * min(t, 2.0) - 0.2 * min(max(t - 2.0, 0.0), 2.0), 0.0, 0.0, 1.0
    assert _run(pose, order, 8.0) is None


@pytest.mark.parametrize('order', [None, (0.0, 0.0), (0.3, 0.0), (0.0, 0.2)])
def test_the_real_robots_standing_sway_is_no_fault(order):
    """
    A swing of 12 cm end to end at 0.8 Hz, any direction, over standing and over a drive.

    The real H1-2 stood swinging so for minutes; the largest swing is the one ahead.
    """
    for turn in (0.0, 0.7, math.pi / 2):
        def pose(t):
            """Return the ordered way with the swing laid over it."""
            swing, (vx, vy) = 0.06 * math.sin(2 * math.pi * 0.8 * t), order or (0.0, 0.0)
            return vx * t + swing * math.cos(turn), vy * t + swing * math.sin(turn), 0.0, 1.0
        assert _run(pose, order and (lambda t: order), 30.0) is None


def test_a_turn_in_place_that_moves_ahead_is_no_fault():
    """A policy that goes 0.25 m ahead over a turn of 90 degrees in 3 s passes."""
    def pose(t):
        """Return the place on the quarter circle whose chord is 0.25 m."""
        a, r = min(t, 3.0) * math.pi / 6.0, 0.25 / math.sqrt(2.0)
        return r * math.sin(a), r * (1.0 - math.cos(a)), a, 1.0
    assert _run(pose, lambda t: (0.0, 0.0), 8.0) is None


def test_a_jump_is_a_fault_at_once_and_reported_once():
    """1 m between two poses is seen on the second; the new place is then the start."""
    watch = OdometryWatch()
    assert not watch.update(1.0, (0.0, 0.0, 0.0), 1.0)
    assert '1.00 m in 0.10 s' in watch.update(1.1, (0.0, 1.0, 0.0), 1.0)
    assert not watch.update(1.2, (0.0, 1.0, 0.0), 1.0)


@pytest.mark.parametrize('ahead', [0.14, 0.26])
def test_a_sideways_runaway_during_a_drive_is_seen_within_two_seconds(ahead):
    """The base slides 0.3 m/s to the left, slower than the robot can walk, while sent ahead."""
    fault = _run(lambda t: (ahead * t, 0.3 * max(0.0, t - 2.0), 0.0, 1.0), lambda t: (0.3, 0.0))
    assert fault and 2.0 < fault[0] <= 4.0


def test_a_fast_runaway_is_seen_without_a_drive():
    """1 m/s is faster than the robot walks, whoever sends it."""
    fault = _run(lambda t: (max(0.0, t - 2.0), 0.0, 0.0, 1.0))
    assert fault and 2.0 < fault[0] <= 2.5


def test_a_fall_of_the_pelvis_is_a_fault_and_a_crouch_is_not():
    """0.4 m/s down is no walk; 0.15 m in a second is one, and an unknown height is nothing."""
    assert _run(lambda t: (0.0, 0.0, 0.0, 1.0 - 0.4 * min(t, 2.0)))
    assert _run(lambda t: (0.0, 0.0, 0.0, 1.0 - 0.15 * min(t, 1.0))) is None
    assert _run(lambda t: (0.0, 0.0, 0.0, None)) is None


def test_a_drift_outside_a_drive_and_a_clock_set_back_are_nothing():
    """Nobody's order is known without a drive; poses before the clock's jump count no more."""
    assert _run(lambda t: (0.0, 0.3 * t, 0.0, 1.0)) is None
    watch = OdometryWatch()
    assert not watch.update(100.0, (0.0, 0.0, 0.0))
    assert not watch.update(1.0, (5.0, 5.0, 0.0))
    assert not watch.update(1.0, (9.0, 9.0, 0.0)), 'one pose looked at twice'


def test_a_pose_that_is_no_number_is_a_fault():
    """A NaN passes no limit."""
    assert _run(lambda t: (math.nan if t > 1.0 else 0.0, 0.0, 0.0, 1.0))


def test_stray_measures_from_the_way_ordered():
    """Short of the way nothing, beside it the distance, behind the start all of it."""
    assert stray((0.1, 0.0), (0.3, 0.0)) == pytest.approx(0.0)
    assert stray((0.1, 0.2), (0.3, 0.0)) == pytest.approx(0.2)
    assert stray((-0.2, 0.0), (0.3, 0.0)) == pytest.approx(0.2)
    assert stray((0.0, 0.2), (0.0, 0.0)) == pytest.approx(0.2)
