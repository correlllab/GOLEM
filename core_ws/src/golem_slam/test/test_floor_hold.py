"""Test that floor_hold corrects a drift of the frame, and nothing else."""
from golem_slam.floor_hold import (
    CLOUDS, correction, FloorHold, MAX_OFF, RATE, see_floor, TILT_RATE)
from golem_slam.odometry_watch import OdometryWatch, RISE_M
import numpy as np
import pytest

RNG = np.random.default_rng(0)
DT = 0.1   # s between two clouds
PELVIS = np.array([2.0, -1.0, 1.0])


def ring(n=900, z=0.0, inner=1.0, outer=3.5, sides=(-np.pi, np.pi)):
    """Return n points (m) of a level floor round the robot, between two radii and two angles."""
    r, a = RNG.uniform(inner, outer, n), RNG.uniform(*sides, n)
    return np.column_stack([r * np.cos(a), r * np.sin(a), z + RNG.normal(0.0, 0.012, n)])


def tilted(points, height, slope):
    """Return level points as a frame shows them whose floor is height (m) and slope (rad) off."""
    return points + np.outer(height + np.tan(slope) * points[:, 0], [0.0, 0.0, 1.0])


def run(hold, seconds, height, slope=0.0, start=0.0):
    """
    Feed level floor through a frame that is height(t) (m) and slope(t) (rad) off, corrected.

    Return what was still open in height (m) and tilt (rad) after each cloud.
    """
    rot, trans, left = np.eye(3), np.zeros(3), []
    for k in range(int(seconds / DT)):
        t = start + k * DT
        h, s = (v(t) if callable(v) else v for v in (height, slope))
        points = tilted(ring(), h, s) + [PELVIS[0], PELVIS[1], 0.0]
        points = points @ rot.T + trans
        pelvis = rot @ (PELVIS + [0.0, 0.0, h]) + trans
        step, _ = hold.add(t, points - [pelvis[0], pelvis[1], 0.0])
        if step is not None:
            assert abs(step[0]) <= RATE * DT + 1e-9
            assert np.hypot(*step[1:]) <= TILT_RATE * DT + 1e-9
            more, by = correction(step, pelvis)
            assert np.allclose((more @ pelvis + by)[:2], pelvis[:2], atol=1e-12)
            rot, trans = more @ rot, more @ trans + by
        up = rot @ np.array([-np.sin(s), 0.0, np.cos(s)])
        floor = rot @ [PELVIS[0], PELVIS[1], h] + trans
        left.append((floor[2], np.arccos(min(1.0, up[2]))))
    return np.array(left)


def test_a_drift_is_taken_up_and_the_robot_keeps_its_place():
    """5 cm and 1 degree go away at the slow rate; run() checks each step and x and y."""
    left = run(FloorHold(), 20.0, 0.05, np.radians(1.0))
    assert abs(left[20, 0]) > 0.03   # not at once
    assert np.abs(left[-20:, 0]).max() < 0.01 and left[-20:, 1].max() < np.radians(0.15)


def test_a_drift_beyond_the_limit_of_one_look_is_followed():
    """A frame that rises 15 cm in a minute never gets 3 cm off."""
    left = run(FloorHold(), 80.0, lambda t: 0.15 * min(1.0, t / 60.0))
    assert np.abs(left[:, 0]).max() < 0.03


def test_a_jump_is_told_and_not_taken_up():
    """SAFETY: a floor farther off than a drift can bring it stays, with a warning."""
    hold = FloorHold()
    assert np.allclose(run(hold, 5.0, MAX_OFF + 0.03)[:, 0], MAX_OFF + 0.03)
    assert hold.lost
    hold = FloorHold()
    run(hold, 5.0, 0.0, np.radians(3.0))
    assert hold.lost and not hold.total.any()
    run(hold, 5.0, 0.03, start=5.0)   # within the limits again: it goes on by itself
    assert not hold.lost and hold.total[0] > 0.02


def test_the_time_without_a_floor_is_known():
    """The node logs a spell without a floor by it."""
    hold = FloorHold()
    run(hold, 1.0, 0.0)
    for k in range(10, 80):
        hold.add(k * DT, ring(z=0.75))
    hold.add(8.0, ring())
    assert np.isclose(hold.away, 7.1)
    hold.add(8.1, ring())
    assert np.isclose(hold.away, DT)


def test_all_corrections_together_have_a_limit():
    """SAFETY: a height that goes on and on is no drift."""
    hold = FloorHold()
    left = run(hold, 90.0, lambda t: 0.008 * t)
    assert hold.lost and hold.total[0] <= 0.3 and left[-1, 0] > 0.3


def test_it_waits_for_clouds_that_agree():
    """One look is not enough, nor are looks with a pause between them."""
    hold = FloorHold()
    for k in range(CLOUDS - 1):
        assert hold.add(k * DT, tilted(ring(), 0.03, 0.0))[0] is None
    assert hold.add(100.0, tilted(ring(), 0.03, 0.0))[0] is None
    assert hold.add(1.0, tilted(ring(), 0.03, 0.0))[0] is None   # the clock was set back
    assert not hold.total.any()


@pytest.mark.parametrize('name, points', [
    ('a wall and nothing else', np.column_stack([np.full(900, 2.0), RNG.uniform(-2, 2, 900),
                                                 RNG.uniform(0.0, 1.5, 900)])),
    ('a table', ring(z=0.75)),
    ('floor on one side only', ring(sides=(0.0, 1.0))),
    ('no floor near the robot', ring(inner=2.0)),
    ('a step down on one side', np.vstack([ring(sides=(-2.0, 2.0)),
                                           ring(300, z=-0.12, sides=(2.0, 4.0))])),
    ('a stair well on one side', np.vstack([ring(sides=(-2.0, 2.0)),
                                            ring(100, z=-1.0, sides=(2.0, 4.0))])),
    ('a low platform on most sides', np.vstack([ring(300, sides=(-1.5, 1.5)),
                                                ring(900, z=0.12, sides=(1.5, 4.7))])),
])
def test_no_sure_floor_no_correction(name, points):
    """SAFETY: none of these is taken for the floor, whatever its height."""
    assert see_floor(points)[0] is None, name


def test_the_floor_beside_a_platform_is_the_floor():
    """A platform with fewer points does not lift the floor beside it."""
    points = np.vstack([ring(sides=(-2.0, 2.0)), ring(200, z=0.1, sides=(2.0, 4.0))])
    plane, _ = see_floor(points)
    assert abs(plane[0]) < 0.01 and np.hypot(*plane[1:]) < np.radians(0.2)


@pytest.mark.parametrize('rise', [RISE_M + 0.011, 0.4, 2.0])
@pytest.mark.parametrize('seconds', [0.0, 0.5, 0.95])
def test_a_runaway_height_still_trips_the_odometry_watch(rise, seconds):
    """SAFETY: a height that jumps or runs away ends a drive although the floor is held."""
    def height(t):
        """Return the frame's error: nothing for 5 s, then the rise."""
        return rise * np.clip((t - 5.0) / seconds, 0.0, 1.0) if seconds else rise * (t >= 5.0)
    left = run(FloorHold(), 8.0, height)
    watch = OdometryWatch()
    said = [watch.update(k * DT, (0.0, 0.0, 0.0), 1.0 + h) for k, h in enumerate(left[:, 0])]
    assert any('height' in s for s in said)
