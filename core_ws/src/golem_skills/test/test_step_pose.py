"""Verify /skill/step with a policy that walks to poses: the same checks, ways for speeds."""

import math
from types import SimpleNamespace

from custom_ros_messages.action import SkillStep
from geometry_msgs.msg import PoseStamped
import pytest
from rclpy.time import Time
from test_step import _after, _run, StubNode

R = SkillStep.Result
PERIOD = 1 / 30   # s between two measured poses


class PoseNode(StubNode):
    """Run StepSkill on a base that walks the way left sent last, until a velocity comes."""

    def __init__(self, share=0.1, arrive=0.0):
        """Close `share` of the way left each tick, until a walk's rest is `arrive` m or less."""
        super().__init__()
        self.params['step_profile'] = 'pose'
        self.share, self.arrive, self.listener = share, arrive, 'whole_body_control_node'
        self.ways, self.way, self.walks = [], None, 0
        self.posing, self.measured, self.late = True, -math.inf, 0.04
        self._step_way_pub = self
        self.hooks.append(PoseNode._walk)

    def get_subscriptions_info_by_topic(self, topic):
        """Return a recorder, and the node that takes poses."""
        assert topic == '/nav_cmd_pose'
        return [SimpleNamespace(node_name=name) for name in ('rosbag2_recorder', self.listener)]

    def get_clock(self):
        """Return the node itself as its clock."""
        return self

    def now(self):
        """Return the fake clock's time."""
        return Time(nanoseconds=round(self.t * 1e9))

    def publish(self, msg):
        """Take a way left as the controller does."""
        assert msg.header.frame_id == 'base_footprint'
        assert Time.from_msg(msg.header.stamp).nanoseconds * 1e-9 == pytest.approx(
            self.t - self.late, abs=1e-6)
        q = msg.pose.orientation
        self.walks += self.way is None
        self.way = (msg.pose.position.x, msg.pose.position.y, 2.0 * math.atan2(q.z, q.w))
        self.ways.append((self.t, self.way))

    def _step_send(self, cmd):
        """Let any velocity end the walk."""
        super()._step_send(cmd)
        self.way = None

    def _walk(self):
        """Move the base along the way, then measure the pose."""
        if self.way is not None and (
                not self.arrive or math.hypot(*self.way[:2]) > self.arrive):
            (x, y, yaw), (dx, dy, turn) = self.pose, self.way
            c, s = math.cos(yaw), math.sin(yaw)
            self.pose = [x + self.share * (c * dx - s * dy), y + self.share * (s * dx + c * dy),
                         yaw + self.share * turn]
        if self.posing and self.t - self.measured > PERIOD - 1e-6:
            self.measured = self.t
            msg = PoseStamped()
            msg.header.frame_id = 'odom'
            msg.header.stamp = Time(nanoseconds=round((self.t - self.late) * 1e9)).to_msg()
            msg.pose.position.x, msg.pose.position.y = self.pose[:2]
            msg.pose.orientation.z = math.sin(self.pose[2] / 2.0)
            msg.pose.orientation.w = math.cos(self.pose[2] / 2.0)
            self._step_on_base_pose(msg)


@pytest.mark.parametrize('goal', [{'dx': 0.1}, {'dx': -0.3}, {'dy': 0.05}, {'dyaw': -0.5},
                                  {'dx': 0.1, 'dy': -0.1, 'dyaw': 0.3}])
def test_a_step_is_walked_on_the_way_left(goal):
    """A move is one walk, nearer than the tolerance, its ways shrink, and a zero ends it."""
    node = PoseNode()
    result, gh = _run(node, **goal)
    assert result.success and result.outcome == R.REACHED, result.message
    assert node.walks == 1
    first, last = (math.hypot(*way) for way in (node.ways[0][1], node.ways[-1][1]))
    assert first == pytest.approx(math.hypot(*goal.values()), abs=0.01) and last < 0.1 * first
    for name in ('dx', 'dy', 'dyaw'):
        assert getattr(result, f'moved_{name}') == pytest.approx(goal.get(name, 0.0), abs=0.015)
    assert set(node.sent) == {(0.0, 0.0, 0.0)}
    assert node.way is None
    assert {'wait_cmd_vel_quiet', 'step', 'settle', 'done'} <= set(gh.feedback)


@pytest.mark.parametrize('change, why', [
    (lambda n: setattr(n, 'posing', False), 's old'), (lambda n: setattr(n, 'late', 0.3), 's old'),
    (lambda n: setattr(n, 'late', -0.3), 'clocks differ')])
def test_a_pose_that_cannot_be_walked_on_halts_the_step_and_says_what_is_left(change, why):
    """SAFETY: after a stale or wrongly stamped pose the step starts no new walk by itself."""
    node = PoseNode(share=0.02)
    node.hooks.append(_after(2.0, change))
    result, _ = _run(node, dy=0.4)
    assert result.outcome == R.HALTED, result.message
    assert why in result.message and 'left dx' in result.message
    assert node.walks == 1 and node.way is None


def test_a_controller_that_takes_no_poses_is_refused():
    """A profile that doesn't fit the running policy moves nothing; a recorder is no policy."""
    node = PoseNode()
    node.listener = 'golem_rviz'
    result, _ = _run(node, dx=-0.2)
    assert result.outcome == R.REFUSED and not node.ways
    assert node.pose == [0.0, 0.0, 0.0]


def test_an_arrival_just_outside_the_tolerance_is_corrected():
    """A policy that stands 5 cm off by its own limits gets a new walk, not a failed step."""
    node = PoseNode(arrive=0.05)

    def arrive_closer(n):
        """Let the second walk end nearer, as another arrival does."""
        n.arrive = 0.05 if n.walks < 2 else 0.01
    node.hooks.append(arrive_closer)
    result, _ = _run(node, dx=-0.3)
    assert result.outcome == R.REACHED, result.message
    assert node.walks == 2
    # the controller takes ways again only after a pause of 0.5 s
    times = [t for t, _ in node.ways]
    assert max(b - a for a, b in zip(times, times[1:])) > 0.5


def test_the_legs_are_judged_as_walking_while_a_way_is_walked():
    """An ankle that swings toward its limit after the walk ends no step: it isn't at rest yet."""
    node = PoseNode()
    node.params['step_lmg_coast_forward'] = [0.3, 0.0, 0.0]   # of another policy: has no effect
    seen = []
    node.hooks.append(lambda n: seen.append((n.way is not None, n._step_zero_since)))
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.REACHED, result.message
    assert all(since is None for walking, since in seen if walking)
    assert seen[-1][1] is not None


def test_a_base_that_does_not_come_stalls():
    """A base held by something ends the step, and the walk with it."""
    node = PoseNode(share=0.0)
    result, _ = _run(node, dx=-0.2)
    assert result.outcome == R.STALLED and node.way is None


@pytest.mark.parametrize('change, outcome', [
    (lambda n: setattr(n, 'halt', 'estop'), R.HALTED),
    (lambda n: setattr(n, 'odom_age', 2.0), R.HALTED),
    (lambda n: setattr(n, 'map_fault', 'no map'), R.HALTED),
    (lambda n: setattr(n, 'pose', [1.5, 0.0, 0.0]), R.HALTED),
    (lambda n: setattr(n, '_step_foreign_t', n.t), R.BLOCKED)])
def test_what_stops_a_step_on_velocities_stops_it_on_a_pose(change, outcome):
    """SAFETY: halt, stale or jumping odometry, a lost map and another sender end the walk."""
    node = PoseNode(share=0.02)
    node.hooks.append(_after(2.0, change))
    result, _ = _run(node, dy=0.4)
    assert result.outcome == outcome, result.message
    assert node.way is None and node.sent[-1] == (0.0, 0.0, 0.0)


def test_an_approach_walks_to_its_distance_from_the_obstacle():
    """A forward step at a table ends at the clearance asked for, measured at rest."""
    node = PoseNode()
    node.table_x = 1.0
    result, _ = _run(node, dx=0.45)
    assert result.outcome == R.REACHED, result.message
    assert node.table_x - node.pose[0] == pytest.approx(0.55, abs=0.02)
