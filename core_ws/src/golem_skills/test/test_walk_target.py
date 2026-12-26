"""Test step_walk_target_topic: the policy's node walks a step, and every way that ends."""

import math
from types import SimpleNamespace

from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from golem_skills.skills.step import cell_in_the_way, Outline, way_poses
from golem_skills.walk_target import (LOST, REFUSED, STATE_TOPIC, STOPPED, STOPPING, STRAYED,
                                      THERE, WALKING, WalkTarget, way_off)
import pytest
from rclpy.clock import ClockType
from rclpy.time import Time
from std_msgs.msg import Empty, String
from test_step import _after, _coasting_node, _foreign, _run, _shared, COASTS, R
from tf2_ros import TransformException

TARGETS, POSES = '/skills/walk_target', '/skills/base_pose'
ZERO = (0.0, 0.0, 0.0)


def _with_poses(node, period=0.1):
    """Give a stub node TF of its base every `period` (s), 0.05 s old, a clock and publishers."""
    # (robot time, stamp ns, x, yaw) of every pose sent, the newest transform, and how to break TF
    node.poses, node.lost, node.tf = [], False, None

    def transform(n):
        """Publish the base's transform every `period`."""
        if n.tf is None or n.t - n.tf[0] >= period - 1e-6:
            n.tf = (n.t, round((n.t - 0.05) * 1e9), tuple(n.pose))

    def lookup(parent, child, _time):
        """Return the newest transform, or raise as a buffer without one."""
        assert (parent, child) == ('odom', 'base_footprint')
        if node.lost:
            raise TransformException('gone')
        _, stamp, (x, y, yaw) = node.tf
        tf = TransformStamped()
        tf.header.stamp = Time(nanoseconds=stamp).to_msg()
        tf.transform.translation.x, tf.transform.translation.y = float(x), float(y)
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return tf

    def publisher(kind, topic, _qos):
        """Return a publisher that records the poses it is given."""
        assert kind is PoseStamped and topic == POSES

        def publish(msg):
            """Record one pose."""
            assert msg.header.frame_id == 'odom'
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            q = msg.pose.orientation
            node.poses.append((node.t, stamp, msg.pose.position.x, 2 * math.atan2(q.z, q.w)))
        return SimpleNamespace(publish=publish, get_subscription_count=lambda: 1)

    node.tf_buffer = SimpleNamespace(lookup_transform=lookup)
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(
        nanoseconds=round(node.t * 1e9), clock_type=ClockType.ROS_TIME))
    node.create_publisher = publisher
    transform(node)
    node.hooks.append(transform)


class LegNode:
    """
    Stand in for lmg_deploy's node: walk the stub's base to a target and say how it goes.

    Straight at 0.3 m/s and 0.5 rad/s, braking for 0.3 s after a cancel and standing 0.5 s later.
    `word`: what it says of a target instead of walking; '' says nothing. `off`: (x, y, yaw) it
    ends off the target, by its own pose. `coast`: m it goes on, at its speed, after a cancel;
    `skip`: how many cancels it does not hear; `listen`: 0 when no node takes targets.
    """

    def __init__(self, node, word=None, off=ZERO, deaf=False, coast=0.0, skip=0, listen=1):
        """Listen on `node`'s publishers and move its base with its clock."""
        self.node, self.word, self.off, self.deaf = node, word, off, deaf
        self.coast, self.skip, self.left, self.listen = coast, skip, 0.0, listen
        self.target, self.stamp, self.targets, self.cancels, self.said = None, None, [], [], []
        self.stop_at, self.on_state, self.speed = None, None, 0.3
        made = node.create_publisher

        def publisher(kind, topic, qos):
            """Hand targets and cancels to this node; leave the poses to _with_poses."""
            if kind not in (PoseStamped, Empty) or not topic.startswith(TARGETS):
                return made(kind, topic, qos)
            name = 'walk' if kind is PoseStamped else 'cancel'
            return type('Pub', (), {'publish': staticmethod(
                lambda msg: getattr(self, name)(msg)), 'get_subscription_count':
                                    staticmethod(lambda: self.listen)})()

        def subscription(kind, topic, callback, _qos, callback_group=None):
            """Keep the state's callback and give it an earlier walk's latched word."""
            assert kind is String and topic == '/marl_deploy_node/walk_state' and callback_group
            self.on_state = callback
            callback(String(data='stopped 1.000000000'))
        node.create_publisher, node.create_subscription = publisher, subscription
        node.hooks.insert(0, self.tick)

    def say(self, word, why=''):
        """Say `word` of the target in force."""
        self.said.append((self.node.t, word))
        self.on_state(String(data=' '.join(w for w in (word, self.stamp, why) if w)))

    def walk(self, msg):
        """Take a target, or say `word` of it."""
        q = msg.pose.orientation
        self.stamp = f'{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}'
        self.targets.append((msg.pose.position.x, msg.pose.position.y, 2 * math.atan2(q.z, q.w)))
        assert msg.header.frame_id == 'odom'
        if self.word is None:
            self.target = tuple(a + b for a, b in zip(self.targets[-1], self.off))
            self.say('walking')
        elif self.word:
            self.say(self.word, 'for a reason')

    def cancel(self, _msg):
        """Brake, unless `deaf` or without a target."""
        self.cancels.append(self.node.t)
        if self.target is not None and not self.deaf and len(self.cancels) > self.skip:
            self.target, self.stop_at, self.left = None, self.node.t + 0.8, self.coast
            self.say('stopping')

    def tick(self, node):
        """Walk on by the time since the last tick, and say what changed."""
        dt = node.t - getattr(self, 'last', node.t)
        self.last = node.t
        if self.stop_at is not None and node.t >= self.stop_at:
            self.stop_at = None
            self.say('stopped')
        if self.target is None:
            on = min(self.left, self.speed * dt)
            self.left -= on
            node.pose = [node.pose[0] + on, *node.pose[1:]]
            return
        dx, dy, turn = (a - b for a, b in zip(self.target, node.pose))
        way, there = math.hypot(dx, dy), self.said[-1][1] in ('there', 'done')
        share = min(1.0, self.speed * dt / way) if way > 0.0 else 0.0
        node.pose = [node.pose[0] + share * dx, node.pose[1] + share * dy,
                     node.pose[2] + max(-0.5 * dt, min(0.5 * dt, turn))]
        if way <= 0.04 and abs(turn) <= 0.05 and not there:
            self.say('there')


def _walker(table_x=None, **leg):
    """Return a stub node with coasts whose steps the LegNode, its `leg`, walks."""
    node = _shared(_coasting_node(True))
    node.table_x = table_x
    _with_poses(node)
    node.params.update(step_walk_target_topic=TARGETS, step_base_pose_topic=POSES,
                       use_sim_time=True)
    node.leg = LegNode(node, **leg)
    return node


@pytest.mark.parametrize('goal', [{'dy': 0.3}, {'dx': -0.4}, {'dyaw': 0.4}, {'dyaw': -0.3},
                                  {'dx': 0.3, 'dy': -0.2, 'dyaw': 0.3}, {'dx': 0.12}])
def test_the_node_walks_a_step_to_one_target_and_is_stopped_there(goal):
    """One target where the step ends, no velocity, and a cancel as soon as it is there."""
    node = _walker(table_x=2.0)
    result, _ = _run(node, **goal)
    assert result.outcome == R.REACHED, result.message
    want = tuple(goal.get(k, 0.0) for k in ('dx', 'dy', 'dyaw'))
    assert node.leg.targets == [pytest.approx(want, abs=1e-6)]
    assert set(node.sent) == {ZERO}
    there = next(t for t, word in node.leg.said if word == 'there')
    assert there <= node.leg.cancels[0] <= there + 0.11
    # each pose once, with its transform's own stamp, no longer than the walk
    stamps = [stamp for _, stamp, *_ in node.poses]
    assert stamps == sorted(set(stamps))
    assert max(b - a for a, b in zip(stamps, stamps[1:])) < 0.13e9
    # sent on within a look or two of its coming, 0.05 s after its stamp; the first may be older
    assert max(t - stamp * 1e-9 for t, stamp, *_ in node.poses[1:]) < 0.08
    stopped = next(t for t, word in node.leg.said if word == 'stopped')
    assert there < node.poses[-1][0] <= stopped + 0.06


def test_without_a_node_that_takes_targets_nothing_is_sent():
    """A policy's node started without targets is noticed before the walk, not by its silence."""
    node = _walker(listen=0)
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.REFUSED and 'no node walks to targets' in result.message
    assert not node.leg.targets


def test_a_walk_that_is_done_is_there_too():
    """The node says done of a target it needs no more steps for, without there before it."""
    node = _walker()
    say = node.leg.say
    node.leg.say = lambda word, why='': say('done' if word == 'there' else word, why)
    assert _run(node, dy=0.3)[0].outcome == R.REACHED


def test_only_the_word_on_the_last_target_counts():
    """Each target has a stamp of its own, and a word on any other is not kept."""
    node = _walker()
    walk = WalkTarget(node, TARGETS, POSES, 'odom', 'base_footprint')
    node.leg.word = ''
    walk.send((1.0, 0.0, 0.0))
    first = node.leg.stamp
    node.leg.on_state(String(data=f'walking {first}'))
    assert walk.state() == ('walking', '')
    walk.send((1.0, 0.0, 0.0))
    assert node.leg.stamp != first
    node.leg.on_state(String(data=f'there {first}'))
    node.leg.on_state(String(data='none'))
    assert walk.state() == (None, '')


def test_poses_go_out_before_the_first_target():
    """The node takes no target without a pose of the robot that is fresh."""
    node, began = _walker(), []
    take = node.leg.walk
    node.leg.walk = lambda msg: began.append(node.t) or take(msg)
    _run(node, dy=0.3)
    assert sum(t < began[0] for t, *_ in node.poses) >= 3


def test_an_approach_ends_at_the_asked_distance():
    """A walk in to a table is one target, and the room is judged at rest."""
    node = _walker(table_x=0.8)
    result, _ = _run(node, dx=0.5)
    assert result.outcome == R.REACHED, result.message
    assert node.table_x - node.pose[0] == pytest.approx(0.3, abs=0.05)
    assert len(node.leg.targets) == 1


def test_a_walk_in_the_map_cuts_ends_at_the_clearance_before_the_edge():
    """With the map 0.06 m nearer than the camera's edge the target is 0.24 m from the edge."""
    node = _walker(table_x=0.70)
    node.edge = 0.76 - node.params['step_camera_edge_offset']
    node.params['step_forward_clearance'] = 0.24
    result, _ = _run(node, dx=0.60)
    assert result.message.startswith('shortened: forward')
    assert node.leg.targets[0][0] == pytest.approx(0.52, abs=1e-6)


def test_a_walk_in_that_runs_past_its_target_is_stopped_on_the_way():
    """SAFETY: it is cancelled LMG_PAST_STOP_M past the target, though it never says there."""
    node = _walker(table_x=0.8, off=(0.25, 0.0, 0.0))
    _run(node, dx=0.5)
    first = node.leg.cancels[0]
    assert all(word != 'there' for t, word in node.leg.said if t <= first)
    assert min(node.table_x - x for t, _, x, _ in node.poses) > 0.15


@pytest.mark.parametrize('table_x, past', [(0.8, 0.10), (0.75, 0.05), (0.7, 0.04)])
def test_the_nearer_the_table_the_sooner_a_walk_past_its_target_ends(table_x, past):
    """SAFETY: the pelvis is still 0.20 m from the edge when the walk is cancelled."""
    node = _walker(table_x=table_x, off=(0.25, 0.0, 0.0))
    _run(node, dx=0.5)
    first = node.leg.cancels[0]
    x = max(x for t, _, x, _ in node.poses if t <= first)
    assert x - node.leg.targets[0][0] == pytest.approx(past, abs=0.04)
    assert table_x - x > 0.13


def test_an_obstacle_that_comes_near_while_it_brakes_is_stepped_back_from():
    """SAFETY: the way after the cancel is watched like the walk, and the goal ends BLOCKED."""
    node = _walker(table_x=0.8, coast=0.30)
    node.leg.speed = 0.4
    back = []
    node.hooks.append(lambda n: back.append(n.t) if n.cmd[0] < 0.0 else None)
    result, _ = _run(node, dx=0.5)
    assert result.outcome == R.BLOCKED and 'stepped back' in result.message
    assert back[0] < next(t for t, word in node.leg.said if word == 'stopped')


def test_a_step_back_during_the_walk_cancels_it_first():
    """SAFETY: no velocity backward goes out while the node still has a target to walk to."""
    node, targets = _walker(table_x=3.0), []
    node.hooks.append(_after(2.6, lambda n: setattr(n, 'table_x', n.pose[0] + 0.05)))
    send = node._step_send

    def sending(cmd):
        """Record the target in force at every velocity backward."""
        if cmd[0] < 0.0:
            targets.append(node.leg.target)
        send(cmd)
    node._step_send = sending
    assert _run(node, dx=0.5)[0].outcome == R.BLOCKED
    assert targets and set(targets) == {None}


def test_a_cancel_that_is_not_heard_is_sent_again():
    """SAFETY: one that overtakes its target ends nothing, so it is repeated until answered."""
    node = _walker(skip=2)
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.REACHED, result.message
    assert len(node.leg.cancels) == 3 and node.leg.said[-1][1] == 'stopped'


def test_a_miss_is_walked_again_and_then_reported():
    """Where it stands is judged by the step's own tolerances, whatever the node says."""
    node = _walker(off=(0.0, -0.12, 0.0))
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.STALLED and 'outside tolerance' in result.message
    assert len(node.leg.targets) == 1 + node.params['step_max_corrections']


@pytest.mark.parametrize('word, says', [
    ('refused', 'refused for a reason'), ('lost', 'lost for a reason'),
    ('stopped', 'ended the walk'), ('none', 'ended the walk'), ('new', 'ended the walk'),
    ('', 'does not answer')])
def test_a_node_that_does_not_walk_ends_the_goal(word, says):
    """No holds replace the walk: what a node says instead, or its silence, is the reason."""
    node = _walker(word=word)
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.HALTED and says in result.message
    # the harness repeats a step that lost its odometry
    assert ('odometry' in result.message) == (word == 'lost')
    assert len(node.leg.targets) == 1 and node.leg.cancels
    assert set(node.sent) == {ZERO}


def test_the_last_walks_word_does_not_count_for_the_next():
    """The state is latched, so the word on an earlier target comes first; its stamp tells."""
    node = _walker()
    assert _run(node, dy=0.3)[0].outcome == R.REACHED
    node.leg.word = ''
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.HALTED and 'does not answer' in result.message


def test_a_walk_that_never_arrives_is_stopped():
    """The node never gives up by itself, so the skill does after step_walk_target_sec."""
    node = _walker()
    node.leg.speed = 0.02
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.STALLED and 'did not arrive within 10.' in result.message
    assert node.leg.cancels and node.leg.said[-1][1] == 'stopped'


def test_a_walk_that_leaves_its_line_is_stopped():
    """A robot that drifts away is not followed to the time limit."""
    node = _walker(off=(-0.6, 0.0, 0.0))
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.STALLED and 'off its line' in result.message
    assert node.leg.said[-1][1] == 'stopped' and math.hypot(*node.pose[:2]) < 0.5


@pytest.mark.parametrize('away, stopped', [((-0.6, 0.0), True), ((0.1, 0.0), False)])
def test_a_walk_that_goes_away_from_its_target_is_stopped(away, stopped):
    """SAFETY: 0.15 m farther than its nearest, still going, ends it; a turn's 0.10 m does not."""
    node = _walker()

    def turn_back(n):
        """Send the robot elsewhere, `away` from where it stands, as a policy that strays."""
        n.leg.target = (n.pose[0] + away[0], n.pose[1] + away[1], n.pose[2])
    node.hooks.append(_after(2.6, turn_back))
    say = node.leg.say
    node.leg.say = lambda word, why='': say(word, why) if word != 'there' else None
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.STALLED
    assert ('went away from its target' in result.message) == stopped, result.message
    if stopped:
        x = [x for t, _, x, _ in node.poses if t <= node.leg.cancels[0]]
        assert max(x) - x[-1] < 0.15 + 0.06


def _cancel_goal(gh):
    """Return a hook that cancels the goal."""
    return lambda _node: setattr(gh[0], 'is_cancel_requested', True)


@pytest.mark.parametrize('event, outcome', [
    (_foreign, R.BLOCKED), (lambda n: setattr(n, 'halt', 'no heartbeat'), R.HALTED),
    (lambda n: setattr(n, 'table_x', n.pose[0] + 0.05), R.BLOCKED),
    (lambda n: setattr(n, 'odom_age', 9.0), R.HALTED)])
def test_whatever_ends_a_step_on_the_way_cancels_the_walk(event, outcome):
    """SAFETY: an operator, a halt, an obstacle or lost odometry leaves no target in force."""
    node = _walker(table_x=3.0)
    node.hooks.append(_after(2.6, event))
    result, _ = _run(node, dx=0.5)
    assert result.outcome == outcome, result.message
    assert node.leg.target is None and node.leg.cancels
    assert node.sent[-1] == ZERO


def test_an_exception_on_the_way_cancels_the_walk():
    """SAFETY: a fault of the skill itself stops the node too."""
    node = _walker()

    def fail(_node):
        """Fail once the walk is on."""
        raise RuntimeError('broken')
    node.hooks.append(_after(2.6, fail))
    with pytest.raises(RuntimeError):
        _run(node, dy=0.6)
    assert node.leg.cancels


def test_a_node_that_does_not_stop_loses_its_poses():
    """SAFETY: without its word that the robot stands the poses end, which brakes it."""
    node = _walker(deaf=True)
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.HALTED and 'does not say that the robot stands' in result.message
    ended = node.poses[-1][0]
    assert ended < node.t
    node._sleep_robot(1.0, None)
    assert node.poses[-1][0] == ended


@pytest.mark.parametrize('missing', ['step_base_pose_topic', 'coasts', 'nav topic', 'simulator'])
def test_without_what_a_walk_needs_the_goal_is_refused(missing):
    """SAFETY: no walk without poses, the measured values, Nav2's own topic, or on a real robot."""
    node = _walker()
    if missing == 'nav topic':
        node._step_nav_pub = None
    if missing == 'simulator':
        node.params['use_sim_time'] = False
    for key in list(node.params):
        if key == missing or key in COASTS and missing == 'coasts':
            node.params[key] = '' if key.endswith('topic') else [0.0, 0.0, 0.0]
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.REFUSED and 'a walk to a target needs' in result.message
    assert not node.leg.targets


def test_a_place_without_clearance_is_refused_before_the_base_moves():
    """The target itself keeps the clearances beside and behind and the workspace."""
    node = _walker()
    asked = []
    node._step_clear = lambda _cfg, _tol: lambda *points: asked.append(points)
    result, _ = _run(node, dy=0.3, dyaw=0.5)
    assert result.outcome == R.REFUSED and 'clearances' in result.message
    assert not node.leg.targets
    # the turn first, the target, and back along the line, as the goal itself was checked
    assert asked[0] == tuple(pytest.approx(pose, abs=1e-9) for pose in (
        (0.0, 0.0, 0.5), (0.0, 0.3, 0.5), (0.0, 0.0, 0.0)))


@pytest.mark.parametrize('pose, off', [
    ((0.0, 0.0), (-1.0, 0.0)), ((0.5, 0.2), (-0.5, 0.2)), ((1.2, 0.0), (0.2, 0.2)),
    ((-0.3, 0.4), (-1.3, 0.5)), ((1.0, -0.1), (0.0, 0.1))])
def test_past_is_along_the_heading_and_beside_from_the_line(pose, off):
    """A walk 1 m ahead: past only beyond its end, beside from the nearest point of the line."""
    assert way_off((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), pose) == pytest.approx(off)


def test_the_words_are_those_lmg_deploy_writes():
    """The states marl_deploy_node's README lists; a word renamed on one side ends every walk."""
    assert STATE_TOPIC == '/marl_deploy_node/walk_state'
    assert (WALKING, *THERE, STOPPING, STOPPED, LOST, STRAYED, REFUSED) == (
        'walking', 'there', 'done', 'stopping', 'stopped', 'lost', 'strayed', 'refused')


def test_a_skill_that_hangs_sends_no_poses():
    """SAFETY: no timer sends them on, so the node loses them and brakes by itself."""
    node, during = _walker(), []
    guard = node._step_guard

    def hang(run, cfg):
        """Let 2 s pass in one look at the map, once, while the node walks."""
        if node.leg.target is not None and not during:
            before = len(node.poses)
            for _ in range(200):
                node._sleep_robot(0.01, None)
            during.append(len(node.poses) - before)
        guard(run, cfg)
    node._step_guard = hang
    _run(node, dy=0.6)
    assert during == [0]


def test_a_velocity_of_nav2_ends_the_walk():
    """SAFETY: another publisher on the topic the walk leaves quiet takes over, and is let."""
    node = _walker()

    def nav2(n):
        """Deliver a velocity the skill did not send."""
        msg = Twist()
        msg.linear.x = 0.2
        n._step_on_nav_cmd_vel(msg)
    node.hooks.append(_after(2.6, nav2))
    result, _ = _run(node, dy=0.6)
    assert result.outcome == R.BLOCKED and node.leg.target is None and node.leg.cancels


def test_a_turn_on_the_way_is_checked_turned_at_once_and_evenly():
    """SAFETY: a cell only the whole turn at the start sweeps, or only an even one, is found."""
    cfg = _walker()._step_config()
    way = way_poses(0.5, 0.0, 1.0, cfg)
    body = Outline(0.10, 0.10, 0.45, 0.45)

    def hit(point, poses):
        """Return whether `point` is in the way of the body on `poses`."""
        return cell_in_the_way([(*point, 0.5)], poses, body, body, 1.0) is not None
    first = (-0.36, 0.22)
    assert hit(first, way) and not hit(first, ((0.5, 0.0, 1.0),))
    even = (0.33, -0.44)
    assert hit(even, way) and not hit(even, ((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)))
    assert way_poses(0.5, 0.0, 0.1, cfg) == ((0.5, 0.0, 0.1),)


def test_with_a_target_every_move_over_the_tolerance_can_be_walked():
    """A short way the holds' coasts pass is offered to grasp and place too."""
    node = _walker()
    assert node.walkable_steps(((0.12, 0.0), (0.0, 0.0, 0.01))) == ((0.12, 0.0),)
    node.params['step_walk_target_topic'] = ''
    assert node.walkable_steps(((0.12, 0.0),)) == ()
