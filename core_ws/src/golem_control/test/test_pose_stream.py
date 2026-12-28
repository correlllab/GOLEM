"""
Check the rules a streamed end-effector trajectory is followed by, without a ROS graph.

Each rule that stops the arms is shown to stop them and to leave a correct stream alone.
"""
from types import SimpleNamespace

from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import PoseStamped
from golem_control.ros.grasp_server import GoalError
from golem_control.ros.pose_stream import (
    PoseStreams,
    STREAM_FRAME,
    STREAM_SILENT_S,
    STREAM_STALL_S,
    STREAM_START_S,
    streamed_goal,
    StreamedPose,
    StreamFault,
    StreamFollower,
    StreamStalled,
)
import numpy as np
import pytest
from rclpy.clock import ClockType
from rclpy.time import Time

QUAT = np.array([1.0, 0.0, 0.0, 0.0])
DT = 1.0 / 30.0


def at(x):
    """Return the pose x m ahead, level."""
    return np.array([x, 0.0, 0.0]), QUAT


class Streams:
    """Hold what PoseStreams would have received."""

    def __init__(self):
        """Start with silent streams of one sender each."""
        self.poses, self.refused, self.count = {}, {}, 1

    def send(self, x, now, arm=0):
        """Receive arm's pose x at now."""
        self.poses[arm] = StreamedPose(*at(x), stamp=now, arrival=now)

    def newest(self, arm):
        """Return arm's newest pose and refusal."""
        return self.poses.get(arm), self.refused.get(arm)

    def senders(self, arm):
        """Return the scripted number of publishers."""
        return self.count


def follower(*goals):
    """Return (streams, follower) of a goal from 0 s with one end x per arm."""
    streams = Streams()
    return streams, StreamFollower(streams, {arm: at(x) for arm, x in enumerate(goals)}, 0.0)


def test_follows_the_newest_pose_until_the_goals_own():
    """The arm aims at each pose in turn; silence at the goal's own pose is no fault."""
    streams, follow = follower(0.2)
    for k, x in enumerate(np.linspace(0.0, 0.2, 21)):
        now = (k + 1) * DT
        streams.send(x, now)
        assert follow.follow(now, {0: at(x)})[0][0][0] == pytest.approx(x)
        assert follow.delivered == (x == 0.2)
    assert follow.ages_text().startswith('followed 21 streamed poses')
    assert follow.follow(now + 10.0, {0: at(0.2)})[0][0][0] == 0.2, 'silence no longer matters'


def test_a_path_through_the_goals_pose_is_followed_to_its_end():
    """A pose that only passes the goal's neither ends the stream nor cuts the path short."""
    streams, follow = follower(0.05)
    for k, x in enumerate((0.0, 0.05, 0.08, 0.0504, 0.05)):
        now = (k + 1) * DT
        streams.send(x, now)
        assert follow.follow(now, {0: at(x)})[0][0][0] == pytest.approx(x, abs=5e-4)
        assert follow.delivered == (k in (1, 3, 4))
    streams.send(0.08, now + 5.0)
    assert follow.follow(now + 5.0, {0: at(0.05)})[0][0][0] == 0.08
    with pytest.raises(StreamFault, match='no usable left pose'):
        follow.follow(now + 6.0, {0: at(0.08)})


def test_no_aim_until_both_arms_streams_have_begun():
    """An arm does not start alone, and both must have delivered for the end."""
    streams, follow = follower(0.0, 0.05)
    streams.send(0.0, DT, arm=0)
    assert follow.follow(DT, {0: at(0.0), 1: at(0.0)}) == {}
    streams.send(0.0, 2 * DT, arm=1)
    assert set(follow.follow(2 * DT, {0: at(0.0), 1: at(0.0)})) == {0, 1}
    assert not follow.delivered
    streams.send(0.05, 3 * DT, arm=1)
    follow.follow(3 * DT, {0: at(0.0), 1: at(0.0)})
    assert follow.delivered


def test_a_pose_from_before_the_goal_is_not_followed():
    """A leftover of the last stream neither starts the arms nor counts as heard."""
    streams, follow = follower(0.2)
    streams.send(0.0, 0.0)
    assert follow.follow(DT, {0: at(0.0)}) == {}
    with pytest.raises(StreamFault, match='no usable left pose'):
        follow.follow(STREAM_START_S + DT, {0: at(0.0)})


def test_silence_is_a_fault_that_names_the_refusal():
    """A stream that stops, or sends only refused poses, ends the goal after STREAM_SILENT_S."""
    streams, follow = follower(0.2)
    streams.send(0.0, DT)
    follow.follow(DT, {0: at(0.0)})
    follow.follow(DT + STREAM_SILENT_S - 0.01, {0: at(0.0)})
    streams.refused[0] = 'it is not finite'
    with pytest.raises(StreamFault, match='not finite'):
        follow.follow(DT + STREAM_SILENT_S + 0.01, {0: at(0.0)})


@pytest.mark.parametrize('first, hand, words', [
    (0.0, 0.0, 'from the last pose'),  # a jump: the hand has come along, the stream leaps
    (None, 0.0, 'from the hand'),  # the first pose is not where the hand is
])
def test_a_pose_too_far_away_is_a_fault(first, hand, words):
    """A pose more than STREAM_GAP from the last one or from the hand is never aimed at."""
    streams, follow = follower(0.5)
    if first is not None:
        streams.send(first, DT)
        follow.follow(DT, {0: at(hand)})
        hand = 0.08
    streams.send(0.15, 2 * DT)
    with pytest.raises(StreamFault, match=words):
        follow.follow(2 * DT, {0: at(hand)})


def test_a_second_sender_is_a_fault():
    """Two publishers on one arm's stream stop the arms."""
    streams, follow = follower(0.2)
    streams.send(0.0, DT)
    follow.follow(DT, {0: at(0.0)})
    streams.count = 2
    with pytest.raises(StreamFault, match='2 senders'):
        follow.follow(2 * DT, {0: at(0.0)})


@pytest.mark.parametrize('hand, stalls', [(0.02, True), (0.045, False)])
def test_only_a_hand_that_stays_behind_a_waiting_stream_stalls(hand, stalls):
    """A repeated pose is no silence: near it the goal waits on, far from it it ends."""
    streams, follow = follower(0.2)
    streams.send(0.05, DT)
    follow.follow(DT, {0: at(hand)})
    ended = False
    for k in range(2, int((STREAM_STALL_S + 1.0) / DT)):
        streams.send(0.05, k * DT)
        try:
            follow.follow(k * DT, {0: at(hand)})
        except StreamStalled:
            ended = True
            break
    assert ended == stalls
    assert not stalls or k * DT == pytest.approx(STREAM_STALL_S + DT, abs=2.5 * DT)


def goal_in(left, right=''):
    """Return a goal with the arms' targets in these frames."""
    goal = GraspFrameTarget.Goal()
    goal.left.header.frame_id, goal.right.header.frame_id = left, right
    return goal


def test_only_the_stream_frame_asks_for_a_stream():
    """A direct goal, stamped or not, stays direct; a half-streamed one is refused."""
    direct = goal_in('pelvis')
    direct.left.header.stamp.sec = 5
    assert streamed_goal(direct) is None
    request = goal_in(STREAM_FRAME, STREAM_FRAME)
    goal = streamed_goal(request)
    assert (goal.left.header.frame_id, goal.right.header.frame_id) == ('pelvis', 'pelvis')
    assert request.left.header.frame_id == STREAM_FRAME
    with pytest.raises(GoalError):
        streamed_goal(goal_in(STREAM_FRAME, 'pelvis'))


def receiver(now):
    """Return a PoseStreams on a stand-in node whose clocks read now (s)."""
    ros_now = Time(nanoseconds=round(now * 1e9), clock_type=ClockType.ROS_TIME)
    node = SimpleNamespace(
        get_clock=lambda: SimpleNamespace(now=lambda: ros_now),
        create_subscription=lambda *args, **kwargs: None)
    return PoseStreams(node, SimpleNamespace(now=lambda: now))


def message(stamp, frame='pelvis', x=0.3, w=2.0):
    """Return a streamed message."""
    msg = PoseStamped()
    msg.header.stamp = Time(nanoseconds=round(stamp * 1e9)).to_msg()
    msg.header.frame_id = frame
    msg.pose.position.x, msg.pose.orientation.w = x, w
    return msg


@pytest.mark.parametrize('bad, words', [
    (message(100.0, frame='map'), 'frame'),
    (message(100.0, x=float('nan')), 'not finite'),
    (message(100.0, w=float('inf')), 'not finite'),
    (message(100.0, w=0.0), 'no orientation'),
    (message(99.7), 'clocks of the two computers differ'),
    (message(100.3), 'old'),
    (message(99.9), 'older than the last'),
])
def test_an_unusable_pose_is_refused_and_the_last_one_kept(bad, words):
    """What cannot be followed never becomes the newest pose; the next good one can."""
    streams = receiver(100.0)
    streams.receive(0, message(99.95))
    streams.receive(0, bad)
    pose, refused = streams.newest(0)
    assert pose.stamp == pytest.approx(99.95) and words in refused
    assert pose.age == pytest.approx(0.05)
    np.testing.assert_allclose(pose.quat, QUAT)
    streams.receive(0, message(100.0))
    pose, refused = streams.newest(0)
    assert pose.stamp == pytest.approx(100.0) and refused is None
    assert streams.newest(1) == (None, None)
