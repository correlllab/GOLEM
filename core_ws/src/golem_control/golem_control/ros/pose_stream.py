"""
Follow an end-effector trajectory streamed as poses while a /grasp_frame_target goal runs.

A goal whose targets are in STREAM_FRAME asks for a stream: the arms follow the newest pose on
each targeted arm's STREAM_TOPICS topic (geometry_msgs/PoseStamped, pelvis frame, stamped when
sent, about 30 Hz) until the stream rests at the goal's own pose, which then ends the goal like
a direct one. The sender sets the pace: it repeats a pose while the hand is behind.
StreamFollower holds the rules without ROS; PoseStreams receives the poses.
"""

from copy import deepcopy
from dataclasses import dataclass
import threading

from geometry_msgs.msg import PoseStamped
import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from golem_control.ros.grasp_server import ARMS, GoalError, pose_error, POSE_FRAME
from golem_control.sensors.rotations import quat_unique, xyzw_to_wxyz

__all__ = [
    'PoseStreams',
    'STREAM_BEHIND',
    'STREAM_FRAME',
    'STREAM_GAP',
    'STREAM_SILENT_S',
    'STREAM_STALL_S',
    'STREAM_START_S',
    'STREAM_TOPICS',
    'StreamFault',
    'StreamFollower',
    'StreamStalled',
    'StreamedPose',
    'streamed_goal',
]

STREAM_TOPICS = ('/left_grasp_frame_stream', '/right_grasp_frame_stream')
# SAFETY: no TF frame has this name, so a controller that cannot follow a stream refuses the goal
# instead of moving straight to its end
STREAM_FRAME = 'pelvis_stream'  # a goal's end pose, in POSE_FRAME, reached along the stream
STREAM_START_S = 1.0  # s of robot time a goal waits for its first pose
STREAM_SILENT_S = 0.2  # s without a usable pose, and the largest age of a pose's stamp
STREAM_STALL_S = 3.0  # s a hand may stay STREAM_BEHIND a pose the sender repeats
STREAM_GAP = (0.10, 0.35)  # m, rad: farthest a pose may be from the last one and the hand
STREAM_BEHIND = (0.010, 0.05)  # m, rad
STREAM_END = (0.001, 0.005)  # m, rad: a pose this near the goal's is the goal's

Pose = tuple[np.ndarray, np.ndarray]  # (pos m, quat wxyz) in POSE_FRAME


class StreamFault(Exception):
    """Signal a stream the arms must not follow any longer."""


class StreamStalled(Exception):
    """Signal a hand that does not come up to the pose the sender waits at."""


@dataclass(frozen=True)
class StreamedPose:
    """Hold one usable pose of a stream."""

    pos: np.ndarray  # m
    quat: np.ndarray  # wxyz, unit
    stamp: float  # s, the sender's ROS time
    arrival: float  # s, robot time
    age: float = 0.0  # s from stamp to arrival, by this node's clock


def streamed_goal(goal):
    """
    Return a copy of goal with its targets in POSE_FRAME when it asks for a stream, else None.

    SAFETY: such a goal never becomes a direct move to its end pose, so one that asks for a
    stream for only one of its two arms raises GoalError.
    """
    frames = {getattr(goal, name).header.frame_id for name in ARMS} - {''}
    if STREAM_FRAME not in frames:
        return None
    if len(frames) > 1:
        raise GoalError(f'both targets must be in {STREAM_FRAME} to follow a stream, or neither')
    goal = deepcopy(goal)
    for name in ARMS:
        if getattr(goal, name).header.frame_id:
            getattr(goal, name).header.frame_id = POSE_FRAME
    return goal


class PoseStreams:
    """Receive both arms' streams and keep the newest usable pose of each."""

    def __init__(self, node, clock):
        """Subscribe on node; clock is the RobotClock arrival times are read from."""
        self._node = node
        self._clock = clock
        self._lock = threading.Lock()
        self._newest: dict[int, StreamedPose] = {}
        self._refused: dict[int, str] = {}
        group = MutuallyExclusiveCallbackGroup()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._subs = [
            node.create_subscription(
                PoseStamped, topic, lambda msg, arm=arm: self.receive(arm, msg), qos,
                callback_group=group,
            )
            for arm, topic in enumerate(STREAM_TOPICS)
        ]

    def receive(self, arm: int, msg: PoseStamped) -> None:
        """Keep msg as arm's newest pose, or the reason it cannot be used."""
        now = self._node.get_clock().now()
        age = (now - Time.from_msg(msg.header.stamp, clock_type=now.clock_type)).nanoseconds * 1e-9
        p, o = msg.pose.position, msg.pose.orientation
        pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        quat = xyzw_to_wxyz(np.array([o.x, o.y, o.z, o.w], dtype=np.float64))
        norm = float(np.linalg.norm(quat))
        problem = None
        if msg.header.frame_id != POSE_FRAME:
            problem = f'its frame is {msg.header.frame_id!r}, not {POSE_FRAME}'
        elif not (np.all(np.isfinite(pos)) and np.isfinite(norm)):
            problem = 'it is not finite'
        elif norm < 1e-6:
            problem = 'it has no orientation'
        elif abs(age) > STREAM_SILENT_S:
            problem = (
                f'its stamp is {age:.2f} s old: the clocks of the two computers differ, or the '
                'network is late'
            )
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self._lock:
            if problem is None and arm in self._newest and stamp < self._newest[arm].stamp:
                problem = 'its stamp is older than the last one'
            if problem is not None:
                self._refused[arm] = problem
                return
            self._refused.pop(arm, None)
            self._newest[arm] = StreamedPose(
                pos, quat_unique(quat / norm), stamp, self._clock.now(), age
            )

    def newest(self, arm: int) -> tuple[StreamedPose | None, str | None]:
        """Return arm's newest usable pose and why the latest message was refused, if it was."""
        with self._lock:
            return self._newest.get(arm), self._refused.get(arm)

    def senders(self, arm: int) -> int:
        """Return how many publishers arm's topic has."""
        return self._node.count_publishers(STREAM_TOPICS[arm])


class StreamFollower:
    """Decide which poses one goal's arms aim at, tick by tick."""

    def __init__(self, streams, goals: dict[int, Pose], now: float):
        """Follow streams (a PoseStreams) to goals with the poses that arrive after now (s)."""
        self._streams = streams
        self._goals = goals
        self._began = now
        self._last: dict[int, StreamedPose] = {}
        self._behind_since: dict[int, float] = {}
        self._at_end: set[int] = set()
        self._ages: list[float] = []

    @property
    def delivered(self) -> bool:
        """
        Return whether every arm's newest pose is the goal's.

        It turns False again when a path that only passes the goal's pose moves on.
        """
        return len(self._at_end) == len(self._goals)

    def ages_text(self) -> str:
        """Return how long after their stamps the followed poses arrived."""
        if not self._ages:
            return 'followed no streamed pose'
        low, mid, high = (1000.0 * np.quantile(self._ages, q) for q in (0.0, 0.5, 1.0))
        return (
            f'followed {len(self._ages)} streamed poses, {low:.0f} to {high:.0f} ms old on '
            f'arrival (median {mid:.0f})'
        )

    def follow(self, now: float, hands: dict[int, Pose]) -> dict[int, Pose]:
        """
        Return the pose each arm aims at now, empty until every arm's stream has begun.

        now is robot time (s) and hands the measured grasp frames. Raises StreamFault for a
        stream that is silent, jumps, runs away from the hand or has a second sender, and
        StreamStalled for a hand that stays behind; the caller then stops the arms.
        """
        for arm in self._goals:
            self._take(arm, now, hands[arm])
        if len(self._last) < len(self._goals):
            return {}
        return {
            arm: goal if arm in self._at_end else (self._last[arm].pos, self._last[arm].quat)
            for arm, goal in self._goals.items()
        }

    def _take(self, arm: int, now: float, hand: Pose) -> None:
        """Take arm's newest pose if it may be followed."""
        name = ARMS[arm]
        # SAFETY: two senders would swing the arm between two paths
        senders = self._streams.senders(arm)
        if senders > 1:
            raise StreamFault(f'{senders} senders on {STREAM_TOPICS[arm]}')
        pose, refused = self._streams.newest(arm)
        last = self._last.get(arm)
        fresh = pose is not None and pose.arrival > self._began
        heard = pose.arrival if fresh else self._began
        # SAFETY: a refused pose never counts as heard, so a broken stream ends as a silent one
        silent = now - heard > (STREAM_SILENT_S if fresh else STREAM_START_S)
        if silent and arm not in self._at_end:
            raise StreamFault(
                f'no usable {name} pose for {now - heard:.2f} s'
                + (f' (the latest was refused: {refused})' if refused else '')
            )
        if not fresh:
            return
        if last is None or pose.stamp > last.stamp:
            for what, other in (('hand', hand), ('last pose', last and (last.pos, last.quat))):
                if other is None:
                    continue
                gap_m, gap_rad = pose_error(pose.pos, pose.quat, *other)
                if gap_m > STREAM_GAP[0] or gap_rad > STREAM_GAP[1]:
                    raise StreamFault(
                        f'the {name} pose is {gap_m * 1000.0:.0f} mm, {gap_rad:.2f} rad from '
                        f'the {what}'
                    )
            self._last[arm] = pose
            self._ages.append(pose.age)
        self._watch(arm, now, hand, last)

    def _watch(self, arm: int, now: float, hand: Pose, before: StreamedPose | None) -> None:
        """Note whether arm is sent the goal's pose, else time how long its hand stays behind."""
        pose = self._last[arm]
        gap_m, gap_rad = pose_error(pose.pos, pose.quat, *self._goals[arm])
        if gap_m <= STREAM_END[0] and gap_rad <= STREAM_END[1]:
            self._at_end.add(arm)
            return
        moved = arm in self._at_end or before is None or not (
            np.array_equal(pose.pos, before.pos) and np.array_equal(pose.quat, before.quat)
        )
        self._at_end.discard(arm)
        gap_m, gap_rad = pose_error(*hand, pose.pos, pose.quat)
        if moved or (gap_m <= STREAM_BEHIND[0] and gap_rad <= STREAM_BEHIND[1]):
            self._behind_since[arm] = now
        elif now - self._behind_since[arm] > STREAM_STALL_S:
            raise StreamStalled(
                f'the {ARMS[arm]} hand stays {gap_m * 1000.0:.0f} mm, {gap_rad:.2f} rad behind '
                'the stream'
            )
