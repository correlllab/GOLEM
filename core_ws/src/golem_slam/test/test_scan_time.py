"""Test that what looks at the scans goes by their time, whatever the lidar's rate is."""
from collections import deque

from golem_slam.scan_time import drop_old, Gather, seconds_of
import numpy as np
import pytest
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header


def scans(hz, seconds, start=0.0):
    """Return (stamp s, points) of each scan; a scan's points are its stamp."""
    return [(start + k / hz, np.full((1, 3), start + k / hz)) for k in range(int(seconds * hz))]


@pytest.mark.parametrize('hz', [10, 15, 20, 30])
@pytest.mark.parametrize('span', [0.1, 1.0])
def test_scans_are_put_together_over_time_and_not_by_number(hz, span):
    """Every look holds the scans of `span` s; from the second on each scan is in one of them."""
    gather, looks = Gather(span), []
    for stamp, points in scans(hz, 10.0):
        look = gather.add(stamp, points)
        if look is not None:
            looks.append(look[:, 0])
    assert len(looks) == pytest.approx(10.0 / max(span, 1.0 / hz), rel=0.35)
    for look in looks[1:]:
        assert span - 0.05 < len(look) / hz < span + 0.05
    used = np.concatenate(looks[1:])
    assert np.allclose(np.diff(used), 1.0 / hz)


def test_at_10_hz_each_scan_is_a_look_of_its_own():
    """The floor is held at 10 Hz as it was when it looked at single scans."""
    gather = Gather(0.1)
    looks = [gather.add(*scan) for scan in scans(10, 2.0)]
    assert looks[0] is None and all(len(look) == 1 for look in looks[2:])


def test_stamps_that_waver_leave_no_scan_out():
    """A 10 Hz scan that comes some ms early is still a look."""
    gather, rng = Gather(0.1), np.random.default_rng(0)
    looks = [gather.add(t + rng.uniform(-0.01, 0.01), p) for t, p in scans(10, 20.0)]
    assert all(look is not None for look in looks[1:])


def test_old_scans_are_no_part_of_a_look():
    """After a pause of the lidar the scans from before it are gone."""
    gather = Gather(0.1)
    waits = [gather.add(*scan) is None for scan in scans(30, 0.2)]
    assert waits == [True] * 3 + [False, True, True]
    look = gather.add(9.0, np.full((1, 3), 9.0))
    assert look is not None and (look == 9.0).all()


def test_the_first_look_is_whole_also_after_a_pause():
    """SAFETY: the robot is looked for in a full second of scans, never in what is left of one."""
    gather = Gather(1.0)
    for scan in scans(30, 0.5):
        assert gather.add(*scan) is None
    looks = [gather.add(*scan) for scan in scans(30, 1.1, start=3.0)]
    (look,) = [look for look in looks if look is not None]
    assert look.min() == 3.0 and len(look) >= 29


def test_a_first_look_ends_at_odd_rates_too():
    """Scans that never lie a whole span apart still make a first look."""
    for hz in (7.3, 9.5, 11.7, 28.9):
        gather = Gather(1.0)
        looks = [gather.add(k / hz, np.zeros((1, 3))) for k in range(int(1.3 * hz))]
        assert any(look is not None for look in looks)


def test_repeated_stamps_do_not_pile_up():
    """A source that repeats one stamp does not fill the memory; its newest scan counts."""
    gather, queue = Gather(0.1), deque()
    for k in range(50):
        assert gather.add(5.0, np.full((1, 3), k)) is None
        queue.append(message(5.0))
        drop_old(queue, 0.5)
    assert len(queue) == 1 and gather.add(5.1, np.zeros((1, 3)))[:, 0].tolist() == [49, 0]


def test_a_clock_set_back_starts_anew():
    """A simulator's restart does not stop the looks."""
    gather = Gather(0.1)
    for scan in scans(10, 1.0, start=100.0):
        gather.add(*scan)
    looks = [gather.add(*scan) for scan in scans(10, 1.0)]
    assert looks[0] is None and all(look is not None and look.max() < 2.0 for look in looks[1:])


def message(stamp):
    """Return a message with this stamp (s)."""
    return PointCloud2(header=Header(stamp=Time(nanoseconds=round(stamp * 1e9)).to_msg()))


@pytest.mark.parametrize('hz, left', [(10, 5), (30, 15)])
def test_messages_wait_for_a_time_and_not_by_number(hz, left):
    """Half a second of scans stays, at any rate."""
    queue = deque()
    for k in range(3 * hz):
        queue.append(message(7.0 + k / hz))
        drop_old(queue, 0.5)
    assert len(queue) == left and np.isclose(seconds_of(queue[-1]), 7.0 + (3 * hz - 1) / hz)


def test_waiting_messages_of_another_time_go():
    """After the clock was set back the messages from before it do not wait on."""
    queue = deque([message(50.0), message(50.1), message(1.0)])
    assert drop_old(queue, 0.5) == 2 and seconds_of(queue[0]) == 1.0
