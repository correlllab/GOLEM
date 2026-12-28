"""Test the watch on the odometry: which moves are a walk, which a jump, and when it ends."""

import pytest

from golem_skills.odom_watch import JUMP_M, OdomWatch


def _walk(watch, start, end, speed, x=0.0):
    """Feed poses at 10 Hz from `start` to `end` s, moving at `speed` m/s; return the last x."""
    for k in range(round((end - start) * 10)):
        x += speed * 0.1
        assert watch.update(start + 0.1 * (k + 1), x, 0.0) is None
    return x


def test_a_fast_walk_with_sway_and_a_gap_is_no_jump():
    """0.42 m/s with 5 cm of sway, and what it walks on during a 1 s gap, stay good."""
    watch, x = OdomWatch(), 0.0
    for k in range(60):
        x += 0.042
        assert watch.update(0.1 * k, x + 0.05 * (-1) ** k, 0.05 * (-1) ** (k // 2)) is None
    assert watch.update(6.9, x + 0.42, 0.0) is None


# (stamp s, x, y) of the odometry around the Blocks sim's jumps, and the stamp of the first
# wrong pose; `back`: whether the odometry found the robot again
JUMPS = {
    'short, comes back': (56.8, True, [
        (56.2, .314, -.028), (56.3, .301, -.023), (56.7, .283, -.028), (56.8, .401, .262),
        (56.9, .424, .413), (57.4, .289, .376), (58.0, .294, .261), (60.0, .223, .106),
        (62.0, .056, .286)]),
    'runs away': (248.3, False, [
        (247.3, -.124, .013), (247.4, -.127, .008), (247.8, -.109, -.001), (248.2, -.109, -.003),
        (248.3, -1.326, 1.478), (248.4, -2.284, 2.506), (248.5, -3.268, 3.452),
        (250.0, -18.623, 17.828), (256.0, -73.420, 65.850)]),
    'runs away, calm in between': (71.2, False, [
        (70.5, -.099, .087), (70.6, -.119, .090), (71.1, -.103, .091), (71.2, -1.299, -.642),
        (71.3, -1.810, -.959), (71.5, -2.779, -1.535), (72.0, -5.286, -2.899),
        (76.0, -25.250, -6.149), (80.0, -20.040, -6.505)]),
    'calm 1.07 m off': (76.5, False, [
        (75.7, -.157, -.024), (75.8, -.159, -.022), (76.4, -.171, -.014), (76.5, .603, .081),
        (76.6, .840, .043), (76.7, .998, .011), (78.0, .892, .007), (84.0, .895, .011)]),
    'calm 0.5 m off, a stall too short to be stale': (81.7, False, [
        (81.3, -.164, .008), (81.4, -.159, .009), (81.6, -.190, .015), (81.7, .145, .045),
        (81.8, .394, .049), (82.1, .500, .049), (84.0, .265, .046)]),
}


@pytest.mark.parametrize('name', JUMPS)
def test_the_jumps_of_the_simulator_are_noticed_at_their_first_wrong_pose(name):
    """Good until then, a fault from there on, and good again only where the robot was found."""
    first, back, poses = JUMPS[name]
    watch = OdomWatch()
    for stamp, x, y in poses:
        why = watch.update(stamp, x, y)
        assert (why is None) == (stamp < first or (back and stamp >= 60.0)), (stamp, why)


def test_the_poses_of_a_burst_are_asked_for_one_by_one():
    """Every 0.1 s between the last pose and the newest; none without a gap or a first pose."""
    watch = OdomWatch()
    assert watch.unseen(5.0) == []
    watch.update(5.0, 0.0, 0.0)
    assert watch.unseen(5.1) == [] and watch.unseen(5.0) == [] and watch.unseen(4.0) == []
    assert watch.unseen(5.5) == pytest.approx([5.1, 5.2, 5.3, 5.4])


def test_a_run_away_in_small_moves_is_noticed_within_a_second():
    """1 m/s for a second is no walk, although no single move at 10 Hz is over the limit."""
    watch = OdomWatch()
    assert any(watch.update(0.1 * k, 0.1 * k, 0.0) for k in range(11))


def test_a_pose_back_at_the_last_good_one_ends_the_fault():
    """The odometry that found its way back is good, and the poses on its way count no more."""
    watch = OdomWatch()
    x = _walk(watch, 0.0, 1.0, 0.0)
    assert watch.update(1.1, x + 3.0, 0.0) is not None
    assert watch.update(1.2, x + JUMP_M + 0.05, 0.0) is not None
    assert watch.update(1.3, x + JUMP_M - 0.05, 0.0) is None
    assert watch.update(1.4, x, 0.0) is None
    # the watch is on again: the next jump is noticed like the first
    assert watch.update(1.5, x + 1.9, 0.0) is not None
    assert watch.update(1.6, x + 3.8, 0.0) is not None


def test_the_fault_says_what_happened_and_what_to_do():
    """How far it jumped, how far off it is now, and what to restart together."""
    watch = OdomWatch()
    watch.update(1.0, 0.0, 0.0)
    assert 'jumped 0.40 m in 0.10 s' in watch.update(1.1, 0.4, 0.0)
    why = watch.update(1.2, 1.07, 0.0)
    assert 'jumped 0.40 m in 0.10 s' in why and 'now 1.07 m from the last good place' in why
    assert 'map may be wrong' in why and 'the skills node together' in why


def test_a_watch_that_starts_after_the_jump_takes_the_wrong_place_for_good():
    """SAFETY: so the fault's text asks for the mapping's restart too."""
    watch = OdomWatch()
    assert all(watch.update(5.0 + 0.1 * k, 1.07, 0.0) is None for k in range(20))


def test_a_clock_set_back_starts_again_and_a_late_reader_does_not():
    """A new run of the simulator is no jump; an older pose from another thread changes nothing."""
    watch = OdomWatch()
    watch.update(50.0, 5.0, 0.0)
    assert watch.update(49.95, 9.0, 0.0) is None
    assert watch.update(50.1, 5.0, 0.0) is None
    assert watch.update(1.0, 0.0, 0.0) is None
    assert watch.update(1.1, 3.0, 0.0) is not None
    assert watch.update(1.05, 0.0, 0.0) is not None
    watch = OdomWatch()
    watch.update(50.0, 5.0, 0.0)
    watch.update(50.1, 9.0, 0.0)
    assert watch.update(2.0, 0.0, 0.0) is None


def test_a_pose_that_is_no_number_is_a_jump():
    """SAFETY: a comparison with NaN must not pass for a walk."""
    watch = OdomWatch()
    watch.update(1.0, 0.0, 0.0)
    assert watch.update(1.1, float('nan'), 0.0) is not None
