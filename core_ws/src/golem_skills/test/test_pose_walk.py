"""Verify when the way left to a target is sent, and that whatever ends a walk ends it for good."""

import math

from golem_control.inputs.way import WAY_MAX_AGE, WayInput
from golem_skills.pose_walk import CHECK_TIMEOUT, POSE_MAX_AGE, POSE_PAUSE_SEC, PoseWalk
import numpy as np
import pytest


class Walk:
    """Feed a PoseWalk a pose every 30 ms, 40 ms late; the stamps' clock is 1000 s ahead."""

    def __init__(self, target=(0.5, 0.0, 0.0), at=(0.0, 0.0, 0.0)):
        """Stand at `at` for a while, then start to walk to target."""
        self.walk, self.now, self.at, self.target = PoseWalk(), 50.0, np.array(at), target
        self.posing = self.watching = True
        self.run(0.3)
        self.why = self.start()

    def start(self):
        """Start the walk; return why not."""
        return self.walk.start(self.target, self.now + 1000.0, self.now)

    def measure(self, late=0.04):
        """Hand in one pose; return the way to send."""
        clock = self.now + 1000.0
        return self.walk.receive(self.at, clock - late, clock, self.now)

    def run(self, seconds):
        """Run for seconds in ticks of 10 ms; return the ways that were sent."""
        ways = []
        for _ in range(round(seconds * 100)):
            self.now += 0.01
            tick = round(self.now * 100)
            if self.posing and tick % 3 == 0:
                ways.append(self.measure())
            if self.watching and tick % 5 == 0:
                self.walk.check(self.now + 1000.0, self.now)
        return [way for way in ways if way is not None]

    def stays_ended(self, why):
        """Assert that the walk ended because of why and isn't taken up when all is well again."""
        assert why in self.walk.check(self.now + 1000.0, self.now)
        self.posing = self.watching = True
        assert not self.run(2.0)
        assert why in self.walk.why
        assert self.start() is None, 'no new walk can be started'
        assert self.run(0.3)


def test_the_way_left_shrinks_as_the_robot_walks():
    """One way goes out per measured pose, and what was walked is gone from it."""
    walk = Walk((1.0, 0.0, 0.0))
    ways = walk.run(0.3)
    assert len(ways) == 10
    np.testing.assert_allclose(ways[-1], [1.0, 0.0, 0.0])
    walk.at = np.array([0.1, 0.0, 0.0])
    np.testing.assert_allclose(walk.run(0.03)[-1], [0.9, 0.0, 0.0])


def test_the_way_is_in_the_robots_own_frame():
    """A target ahead in odom lies to the right of a robot that looks left."""
    walk = Walk((1.0, 0.0, 0.0), at=(0.0, 0.0, math.pi / 2))
    np.testing.assert_allclose(walk.run(0.03)[-1], [0.0, -1.0, -math.pi / 2], atol=1e-12)


def test_at_the_target_nothing_is_left():
    """A robot on its target is told 0, 0, 0."""
    assert not Walk((0.0, 0.0, 0.0)).run(0.03)[-1].any()


def test_an_overtaken_pose_sends_nothing():
    """A pose older than the newest one gives no way, and the walk goes on."""
    walk = Walk()
    walk.run(0.1)
    walk.posing = False
    walk.run(0.01)
    assert walk.measure(late=0.15) is None
    walk.posing = True
    assert walk.run(0.1)


def test_a_silent_odometry_ends_the_walk():
    """SAFETY: with the poses gone for 0.2 s the walk ends; their return doesn't restart it."""
    walk = Walk()
    walk.posing = False
    walk.run(POSE_MAX_AGE + 0.05)
    walk.stays_ended('s old')


def test_poses_that_come_late_end_the_walk():
    """SAFETY: a pose that arrives now but was measured 0.3 s ago is old."""
    walk = Walk()
    walk.walk.base._stamp = walk.now + 1000.0 - 0.3
    walk.stays_ended('s old')


def test_a_clock_that_differs_starts_no_walk():
    """SAFETY: a pose stamped in the future could be any age."""
    walk = Walk()
    walk.walk.base._stamp = walk.now + 1000.3
    assert 'clocks differ' in walk.start()
    assert walk.walk.target is None


@pytest.mark.parametrize('jump', [(0.4, 0, 0), (0, -1.9, 0), (0, 0, 0.6), (np.nan, 0, 0)])
def test_a_pose_that_jumps_ends_the_walk(jump):
    """SAFETY: a pose farther than the robot can walk or turn, or no number, ends the walk."""
    walk, finite = Walk(), np.isfinite(jump).all()
    walk.run(0.1)
    walk.at = np.array(jump, dtype=float)
    assert not walk.run(0.05)[1:]
    walk.at = walk.at if finite else np.zeros(3)
    walk.target = walk.at + (0.5, 0.0, 0.0)
    walk.stays_ended('jumped' if finite else 'not finite')


def test_a_target_from_before_a_jump_is_not_walked_to():
    """SAFETY: no walk starts on the pose that jumped itself: its target may be from before."""
    walk = Walk()
    walk.at = np.array([0.6, 0.0, 0.0])
    walk.now += 0.03
    assert walk.measure() is None
    assert 'since the one that jumped' in walk.start()


def test_a_walk_and_a_turn_through_pi_are_no_jump():
    """The policy's top speed, with the pelvis's sway on it, and a turn past pi go on."""
    walk = Walk((0.9, 0.0, -2.9), at=(0.0, 0.0, 2.9))
    for i in range(60):
        walk.at = np.array([0.015 * i, 0.03 * (-1) ** (i // 6), 2.9 + 0.008 * i])
        walk.at[2] = np.arctan2(np.sin(walk.at[2]), np.cos(walk.at[2]))
        ways = walk.run(0.03)
        assert ways, walk.walk.why
    assert ways[-1][2] == pytest.approx(2 * np.pi - 5.8 - 0.008 * 59, abs=1e-6)


def test_a_walk_nobody_watches_over_ends():
    """SAFETY: the poses go on coming, but the step's checks hang: the ways end."""
    walk = Walk()
    walk.watching = False
    ways = walk.run(2.0)
    assert len(ways) <= CHECK_TIMEOUT / 0.03 + 1
    walk.stays_ended('watched over')


def test_a_pose_too_old_to_walk_on_ends_the_walk_though_a_fresh_one_follows():
    """SAFETY: 0.18 s without a pose, 40 ms late: the robot stood and doesn't walk on."""
    walk = Walk()
    walk.run(0.1)
    walk.posing = walk.watching = False
    walk.now = walk.walk.base._at + 0.18
    assert walk.measure() is None
    walk.stays_ended('the measured pose is 0.22 s old')


def test_a_stop_ends_the_walk():
    """SAFETY: after the exit's stop no pose sends a way any more."""
    walk = Walk()
    assert walk.run(0.1)
    walk.walk.stop('the step is over')
    walk.stays_ended('the step is over')


def test_no_walk_starts_without_a_pose_or_to_no_number():
    """SAFETY: a walk needs a measured pose and a finite target."""
    assert 'no measured pose' in PoseWalk().start((0.1, 0, 0), 10.0, 5.0)
    assert 'not finite' in Walk((0.0, np.inf, 0.0)).why


class Joined(Walk):
    """Hand what a PoseWalk sends to golem_control's own input, 10 ms later, and walk on it."""

    def __init__(self, **start):
        """Join both; the robot closes a tenth of the way it is given at each tick."""
        self.input, self.on_the_way, self.walked = WayInput(1.0), [], []
        super().__init__(**start)

    def run(self, seconds):
        """Run for seconds in ticks of 10 ms; return whether the controller walked at each."""
        walked = []
        for _ in range(round(seconds * 100)):
            clock = self.now + 1000.0
            for stamp, way in self.on_the_way:
                self.input.receive(way, stamp, clock, self.now)
            self.on_the_way = [(clock - 0.03, way) for way in super().run(0.01)]
            way = self.input.update(self.now + 1000.0, self.now)
            walked.append(way is not None)
            if way is not None:
                self.at = self.at + 0.02 * way
        return walked

    def stop(self):
        """End the walk as the step does: no more ways, then a zero velocity."""
        self.walk.stop()
        self.input.close(self.now + 1000.0)


def test_sender_and_controller_walk_to_the_target_stop_and_walk_again():
    """What one sends the other takes: without a gap, to the target, and again after a pause."""
    both = Joined(target=(0.5, 0.1, 0.0))
    walked = both.run(3.0)
    assert all(walked[10:])
    np.testing.assert_allclose(both.at, both.target, atol=0.01)
    both.stop()
    assert not any(both.run(POSE_PAUSE_SEC))
    both.target = (0.0, 0.0, 0.0)
    assert both.start() is None
    assert all(both.run(3.0)[10:])
    np.testing.assert_allclose(both.at, both.target, atol=0.01)


def test_the_controller_ignores_a_sender_that_does_not_pause_after_a_stop():
    """SAFETY: a walk begun right after the zeros isn't walked: the pause is no formality."""
    both = Joined()
    both.run(0.5)
    both.stop()
    assert both.start() is None
    assert not any(both.run(1.0))


def test_neither_side_walks_on_after_a_gap_in_the_poses():
    """SAFETY: whichever side sees it first, a walk that stood for want of a pose stays ended."""
    for gap in (0.15, 0.17, 0.2, 0.3):
        both = Joined(target=(0.9, 0.0, 0.0))
        both.run(0.3)
        both.posing = False
        stood = not all(both.run(gap))
        both.posing = True
        walked = both.run(1.0)
        assert not (stood and any(walked[5:])), gap
    assert POSE_MAX_AGE <= WAY_MAX_AGE
