"""Verify when the way left is walked, and that a stopped sender must pause before it counts."""

import threading
import time

from geometry_msgs.msg import PoseStamped
from golem_control.inputs.way import PAUSE, WAY_MAX_AGE, WayInput
import numpy as np
import pytest
from test_waypoint import pose_policy
from whole_body_harness import make_controller, SharedSearch, wait_for

AHEAD = (0.3, 0.0, 0.1)


class Stream:
    """Feed a WayInput a way every 1/30 s, 60 ms after its pose; the clock is 1000 s ahead."""

    def __init__(self):
        """Start with an input that has never heard a way."""
        self.input, self.now, self.way, self.late = WayInput(1.0), 50.0, AHEAD, 0.06
        self.sending, self.whys = True, []

    def send(self, refusal=None):
        """Send the way once; return why it was refused, or None."""
        clock = self.now + 1000.0
        return self.input.receive(self.way, clock - self.late, clock, self.now, refusal)

    def run(self, seconds):
        """Run for seconds; return what update() gave at each 10 ms tick."""
        out = []
        for _ in range(round(seconds * 100)):
            self.now += 0.01
            if self.sending and round(self.now * 100) % 3 == 0:
                self.whys.append(self.send())
            out.append(self.input.update(self.now + 1000.0, self.now))
        return out

    def begin(self):
        """Send until the way is walked."""
        assert self.run(0.2)[-1] is not None, self.whys
        return self

    def stays_closed_until_a_pause(self):
        """Assert that a sender that streams on is not heard, and one that pauses is."""
        assert all(way is None for way in self.run(2.0))
        assert 'not paused' in self.whys[-1]
        self.sending = False
        self.run(PAUSE + 0.05)
        self.sending = True
        assert self.run(0.2)[-1] is not None, 'a new start is not taken'


def test_each_renewed_way_is_walked_as_it_comes():
    """The newest way counts, and an exact zero is one like any other."""
    stream = Stream().begin()
    for way in ((0.25, 0.02, 0.05), (0.0, 0.0, 0.0), AHEAD):
        stream.way = way
        np.testing.assert_array_equal(stream.run(0.1)[-1], way)


def test_a_silent_sender_leaves_the_robot_standing():
    """SAFETY: the way counts until its pose is 0.2 s old, not longer after the last message."""
    stream = Stream().begin()
    stream.sending = False
    walked = sum(way is not None for way in stream.run(1.0))
    assert walked <= (WAY_MAX_AGE - stream.late) * 100 + 1


def test_ways_from_old_poses_are_not_walked():
    """SAFETY: a way that arrives now from a pose 0.25 s old is none; fresh ones go on."""
    stream = Stream()
    stream.late = 0.25
    assert all(way is None for way in stream.run(0.5))
    assert '0.25 s old' in stream.whys[-1]
    stream.late = 0.06
    stream.begin()


def test_an_overtaken_way_changes_nothing():
    """A way from an older pose that arrives later is left out."""
    stream = Stream().begin()
    stream.way, stream.late, stream.sending = (0.9, 0.0, 0.0), 0.15, False
    assert stream.send() is None
    np.testing.assert_array_equal(stream.run(0.01)[-1], AHEAD)


@pytest.mark.parametrize('way, late, why', [
    ((1.2, 0, 0), 0.06, 'over 1.00 m'), ((0, np.inf, 0), 0.06, 'not finite'),
    ((0, 0, np.nan), 0.06, 'not finite'), (AHEAD, -0.3, 'clocks differ')])
def test_a_way_that_cannot_be_right_stops_the_walk(way, late, why):
    """SAFETY: too long, no number, or from the future: the sender must start anew."""
    stream = Stream().begin()
    good = stream.way, stream.late
    stream.way, stream.late = way, late
    assert why in stream.send()
    stream.way, stream.late = good
    stream.stays_closed_until_a_pause()


def test_a_stop_ends_the_walk_until_the_sender_pauses():
    """SAFETY: whoever stops the robot isn't overruled by a sender that streams on."""
    stream = Stream().begin()
    stream.input.close(stream.now + 1000.0)
    assert stream.input.update(stream.now + 1000.0, stream.now) is None
    stream.stays_closed_until_a_pause()


def test_a_refusal_of_the_caller_ends_the_walk_too():
    """SAFETY: a wrong frame or a velocity that drives is no reason to go on afterwards."""
    stream = Stream().begin()
    assert stream.send('the operator drives') == 'the operator drives'
    stream.stays_closed_until_a_pause()


def test_a_way_from_before_a_stop_is_not_walked_after_it():
    """SAFETY: with the input open again, a way whose pose is from before the stop is none."""
    stream = Stream()
    stream.sending = False
    stream.run(1.0)
    stream.input.close(stream.now + 1000.0)
    assert 'before the last stop' in stream.send()
    assert stream.input.update(stream.now + 1000.0, stream.now) is None
    stream.sending = True
    stream.begin()


class Sender:
    """Publish a way left to a Rig's node at 30 Hz, each stamped as measured 40 ms before."""

    def __init__(self, rig):
        """Start silent."""
        self.rig, self.x, self.frame, self.w, self.late = rig, None, 'base_footprint', 1.0, 0.04
        self.ways = rig.plant.create_publisher(PoseStamped, '/nav_cmd_pose', 10)
        rig.plant.create_timer(1 / 30, self._send)

    def _send(self):
        """Publish the way if there is one."""
        if self.x is None:
            return
        msg = PoseStamped()
        stamp = self.rig.plant.get_clock().now().nanoseconds - round(self.late * 1e9)
        msg.header.frame_id = self.frame
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
        msg.pose.position.x, msg.pose.orientation.w = self.x, self.w
        self.ways.publish(msg)

    def start(self, x=0.3):
        """Pause as a sender must, then order x m ahead from now on."""
        self.x = None
        time.sleep(PAUSE + 0.1)
        self.x = x

    def walked(self, seconds=3.0):
        """Return whether the legs come to see this way within seconds."""
        return wait_for(lambda: abs(self.rig.seen('waypoint')[0, 0] - self.x) < 1e-6, seconds)

    def stands(self, seconds=0.5):
        """Return whether the legs come to see no way left within seconds."""
        return wait_for(lambda: not self.rig.seen('waypoint').any(), seconds)


def pose_rig(whole_body):
    """Return an (engaged rig with a policy that walks to poses, its sender)."""
    rig = whole_body(make_controller(make_search=SharedSearch, **pose_policy()))
    sender = Sender(rig)
    rig.engage()
    return rig, sender


def test_the_node_walks_the_way_as_it_is_renewed_and_stands_when_it_stops(whole_body):
    """SAFETY: the legs see the newest way, and none 0.2 s after its sender fell silent."""
    rig, sender = pose_rig(whole_body)
    for x in (0.3, 0.2, -0.1):
        sender.x = x
        assert sender.walked(), rig.log
    sender.x = None
    assert sender.stands()
    rig.node._tick_report_at = 0.0
    assert wait_for(lambda: any('% over the 120 ms' in line for line in rig.log), 3.0), rig.log


def test_any_velocity_ends_the_walk_for_a_sender_that_streams_on(whole_body):
    """SAFETY: a zero of Nav2 or of the operator stops the robot, and it does not walk again."""
    rig, sender = pose_rig(whole_body)
    for topic in (rig.nav_cmd_vel, rig.cmd_vel):
        sender.start()
        assert sender.walked(), rig.log
        rig.walk[topic] = 0.0
        assert sender.stands()
        rig.walk.clear()
        assert not wait_for(lambda: rig.seen('waypoint').any(), 1.0), 'it walks again by itself'


def test_a_sender_from_before_the_engage_is_not_heard(whole_body):
    """SAFETY: an engage begins with a robot that stands, whoever already streams."""
    rig = whole_body(make_controller(make_search=SharedSearch, **pose_policy()))
    sender = Sender(rig)
    sender.x = 0.3
    rig.engage()
    assert not wait_for(lambda: rig.seen('waypoint').any(), 1.0)
    sender.start()
    assert sender.walked(), rig.log
    done = threading.Event()
    rig.plant.create_timer(0.0, lambda: done.is_set() or (
        rig.node._engage(rig.node._now(), blend=False), done.set()))
    assert done.wait(2.0)
    time.sleep(0.05)
    assert not wait_for(lambda: rig.seen('waypoint').any(), 1.0)


@pytest.mark.parametrize('wrong, why', [
    ({'frame': 'odom'}, 'not base_footprint'), ({'w': 0.0}, 'quaternion'), ({'x': 5.0}, 'long')])
def test_the_node_refuses_ways_it_cannot_trust(whole_body, wrong, why):
    """SAFETY: a wrong frame, no orientation, a way too long: logged, not walked."""
    rig, sender = pose_rig(whole_body)
    sender.start()
    assert sender.walked(), rig.log
    for name, value in wrong.items():
        setattr(sender, name, value)
    assert wait_for(lambda: any(why in line for line in rig.log), 2.0), rig.log
    assert sender.stands()


def test_the_operator_keeps_the_robot_against_a_new_way(whole_body):
    """SAFETY: while the operator drives, a sender that makes a new start is not walked."""
    rig, sender = pose_rig(whole_body)
    time.sleep(0.6)
    rig.walk[rig.cmd_vel] = -0.3
    assert wait_for(lambda: rig.seen('waypoint')[0, 0] < -0.1, 3.0)
    sender.start()
    assert not wait_for(lambda: rig.seen('waypoint')[0, 0] > 0.0, 1.0)
    assert any('a velocity drives the robot' in line for line in rig.log)


def test_an_old_velocity_does_not_walk_the_robot_after_a_way(whole_body):
    """SAFETY: a way that ends leaves the robot standing, whatever was ordered before it."""
    rig, sender = pose_rig(whole_body)
    time.sleep(0.6)
    rig.walk[rig.nav_cmd_vel] = -0.4
    assert wait_for(lambda: rig.seen('waypoint')[0, 0] < -0.19, 3.0)
    rig.walk.clear()
    sender.start()
    assert sender.walked(), rig.log
    sender.x = None
    assert sender.stands()
    assert not wait_for(lambda: rig.seen('waypoint').any(), 0.6)


def test_a_velocity_policy_hears_no_poses(whole_body):
    """The shipped policy's node does not listen, so a sender can tell that nobody would walk."""
    rig = whole_body()
    sender = Sender(rig)
    rig.engage()
    sender.x = 0.3
    assert not wait_for(lambda: rig.seen('velocity_commands').any(), 1.0)
    assert sender.ways.get_subscription_count() == 0
