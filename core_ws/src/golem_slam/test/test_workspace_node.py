"""Tests of the workspace node: drafts, confirming, the masks, the guard and map jumps."""
import math
import os
import threading
import time
from types import SimpleNamespace

os.environ['ROS_DOMAIN_ID'] = '98'  # never 0 (the real robots) or 1 (the sim)

from action_msgs.msg import GoalStatus, GoalStatusArray  # noqa: E402
from action_msgs.srv import CancelGoal  # noqa: E402
from geometry_msgs.msg import (  # noqa: E402
    Point32, PointStamped, Polygon, PoseStamped, TransformStamped, Twist)
from nav_msgs.msg import OccupancyGrid, Path  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from rcl_interfaces.msg import ParameterValue, SetParametersResult  # noqa: E402
from rcl_interfaces.srv import GetParameters, SetParameters  # noqa: E402
import rclpy  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from rclpy.serialization import serialize_message  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402
from unique_identifier_msgs.msg import UUID  # noqa: E402

from golem_slam import drive_sign, places  # noqa: E402
from golem_slam.workspace import FORBIDDEN, NO_SAY, WorkspaceState  # noqa: E402
from golem_slam.workspace_node import (  # noqa: E402
    map_jump, MASK_CELLS, pad_mask, PATH_MAX_AGE, read_file, shows_keepout,
    too_narrow_for_the_arms, WorkspaceNode)

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
SQUARE = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]


class _World:
    """
    Broadcast map -> odom -> base_footprint and count Nav2 cancels, beside the node.

    Also publishes a map, and a planner's costmap that applies the newest global mask, each
    until switched off (mapping, planning).
    """

    def __init__(self, **parameters):
        """Start the node with the robot at (3, 3)."""
        self.robot, self.map_to_odom = (3.0, 3.0, 0.0), (0.0, 0.0, 0.0)
        self.cancels, self.mapping, self.planning, self.mask = 0, True, True, None
        # TF goes on; Nav2 sends 0.3 m/s ahead; the speeds that came through the node
        self.tracking, self.driving, self.passed, self.velocity = True, False, [], 0.3
        # how far ahead the outline reaches, m, or None for no outline; a mapped cell or None
        self.reach, self.occupied = 0.49, None
        self.helper = rclpy.create_node('workspace_test_world')
        self.tf = TransformBroadcaster(self.helper)
        self.helper.create_timer(0.02, self._broadcast)
        self.maps = self.helper.create_publisher(OccupancyGrid, '/projected_map', LATCHED)
        self.outlines = self.helper.create_publisher(Polygon, '/nav_outline', 1)
        self.costmaps = self.helper.create_publisher(
            OccupancyGrid, '/global_costmap/costmap', LATCHED)
        self.helper.create_subscription(OccupancyGrid, '/workspace/global_keepout',
                                        lambda msg: setattr(self, 'mask', msg), 1)
        self.helper.create_timer(0.1, self._plan)
        self.goals = self.helper.create_publisher(
            GoalStatusArray, '/navigate_to_pose/_action/status', LATCHED)
        self.nav2 = self.helper.create_publisher(Twist, 'cmd_vel_unchecked', 1)
        self.helper.create_subscription(
            Twist, 'cmd_vel_nav', lambda msg: self.passed.append(msg.linear.x), 10)
        self.helper.create_timer(0.05, self._drive)
        self.helper.create_service(CancelGoal, '/navigate_to_pose/_action/cancel_goal',
                                   self._cancel)
        self.clicks = self.helper.create_publisher(PointStamped, '/clicked_point', 10)
        self.node = WorkspaceNode(parameter_overrides=[
            Parameter(name, value=value)
            for name, value in parameters.items()])
        # the tests put the robot elsewhere at once, which the odometry's watch takes for a fault
        self.node.odometry.update = lambda *_: ''
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.helper)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        assert self.wait(self._located) and self.wait(lambda: not (
            self.node.map_quiet() or self.node.outline_fault()))

    def _located(self):
        """Return whether the node knows where the robot is."""
        try:
            return self.node.robot_pose() is not None
        except ValueError:
            return False

    def _plan(self):
        """Send the map, and the mask as the planner's costmap."""
        if self.mapping:
            grid = OccupancyGrid()
            if self.occupied is not None:
                grid.info.resolution, grid.info.width, grid.info.height = 0.1, 1, 1
                grid.info.origin.position.x = self.occupied[0] - 0.05
                grid.info.origin.position.y = self.occupied[1] - 0.05
                grid.data = [100]
            self.maps.publish(grid)
        if self.reach is not None:
            self.outlines.publish(Polygon(points=[
                Point32(x=float(x), y=float(y)) for x, y in (
                    (-0.2, -0.275), (self.reach, 0.0), (0.41, 0.33), (-0.2, 0.275))]))
        if self.planning and self.mask is not None:
            self.mask.header.stamp = self.helper.get_clock().now().to_msg()
            self.costmaps.publish(self.mask)

    def ready(self):
        """Return whether the node's workspace is ready."""
        return self.node.state().ready

    def _broadcast(self):
        """Send both transforms, stamped now, while tracking."""
        if not self.tracking:
            return
        for parent, child, (x, y, yaw) in (('map', 'odom', self.map_to_odom),
                                           ('odom', 'base_footprint', self.robot)):
            t = TransformStamped()
            t.header.stamp = self.helper.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = parent, child
            t.transform.translation.x, t.transform.translation.y = x, y
            t.transform.rotation.z = math.sin(yaw / 2)
            t.transform.rotation.w = math.cos(yaw / 2)
            self.tf.sendTransform(t)

    def _drive(self):
        """Send Nav2's velocity while driving."""
        if self.driving:
            msg = Twist()
            msg.linear.x = self.velocity
            self.nav2.publish(msg)

    def speed(self):
        """Return the last speed that came through the node, or None."""
        return self.passed[-1] if self.passed else None

    def _cancel(self, request, response):
        """Count a cancel of every goal."""
        assert not any(request.goal_info.goal_id.uuid)
        self.cancels += 1
        return response

    @staticmethod
    def wait(predicate, timeout=5.0):
        """Wait up to timeout s for predicate(); return its last value."""
        end = time.monotonic() + timeout
        while time.monotonic() < end and not predicate():
            time.sleep(0.02)
        return predicate()

    def click(self, points, frame='map'):
        """Publish clicked points one by one."""
        for x, y in points:
            msg = PointStamped()
            msg.header.frame_id = frame
            msg.point.x, msg.point.y = x, y
            self.clicks.publish(msg)

    def close(self):
        """Stop spinning and destroy both nodes."""
        self.executor.shutdown()
        self.thread.join(timeout=5.0)
        self.node.destroy_node()
        self.helper.destroy_node()


@pytest.fixture(scope='module', autouse=True)
def ros():
    """Initialise rclpy once for the module."""
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def world():
    """Return a _World, closed after the test."""
    w = _World()
    yield w
    w.close()


def test_clicked_points_bound_nothing_until_they_are_confirmed(world):
    """A clicked draft leaves the state not ready; confirming puts it in force, and clears it."""
    assert 'no workspace' in world.node.state().reason
    world.click([(9.0, 9.0)], frame='odom')
    world.click(SQUARE)
    assert world.wait(lambda: len(world.node.draft) == 4)
    assert world.node.draft == SQUARE
    assert not world.node.state().ready and world.node.workspace is None
    world.node.confirm()
    assert world.wait(world.ready)
    state = WorkspaceState.from_json(world.node.state().to_json())
    assert state.ready and state.workspace.polygon.tolist() == [list(p) for p in SQUARE]
    world.node.clear()
    assert not world.node.state().ready


def test_corners_are_saved_where_the_robot_stands(world):
    """save_corner adds the robot's place in the map; undo takes it back."""
    world.node.save_corner()
    assert world.node.draft == [pytest.approx((3.0, 3.0))]
    world.node.undo()
    with pytest.raises(ValueError):
        world.node.undo()


@pytest.mark.parametrize('draft, why', [
    ([], 'no draft'), (SQUARE[:2], 'at least 3'),
    ([SQUARE[0], SQUARE[2], SQUARE[1], SQUARE[3]], 'cross'),
    ([(2.2, 2.2), (3.8, 2.2), (3.8, 3.8), (2.2, 3.8)], 'too small'),
    ([(x + 10.0, y) for x, y in SQUARE], 'does not stand inside')])
def test_a_draft_that_cannot_bound_the_robot_is_not_confirmed(world, draft, why):
    """No draft, a bad polygon, a cramped one and one without the robot in it are refused."""
    world.node.draft = list(draft)
    with pytest.raises(ValueError, match=why):
        world.node.confirm()
    assert world.node.workspace is None


@pytest.mark.parametrize('confirmed', [False, True])
def test_a_places_polygon_is_a_draft_that_only_the_simulator_confirms(tmp_path, confirmed):
    """A loaded polygon bounds nothing until confirmed; `confirmed` does it once in the map."""
    places.write_polygon(str(tmp_path), 'id', SQUARE)
    w = _World(polygon_file=str(tmp_path / places.POLYGON))
    try:
        # as the parameter `confirmed` does, which needs the simulator's clock
        w.node.confirm_file = confirmed
        assert w.wait(w.ready, timeout=3.0 if confirmed else 1.0) == confirmed
        assert w.node.draft == ([] if confirmed else SQUARE)
    finally:
        w.close()


@pytest.mark.parametrize('text', [
    '', 'polygon: [[0, 0], [1, 0], [0, 1]]',
    'frame: odom\npolygon: [[0, 0], [1, 0], [0, 1]]', 'frame: map\npolygon: 3',
    'frame: map\npolygon: [[0, 0], [1, 0]]'])
def test_a_bad_file_is_refused(tmp_path, text):
    """An empty file, a missing or other frame, and a bad polygon each raise."""
    path = tmp_path / 'bad.yaml'
    path.write_text(text)
    with pytest.raises(ValueError):
        read_file(str(path))


def test_the_launch_may_confirm_only_in_simulation(tmp_path):
    """Asking the start to confirm without use_sim_time is refused."""
    with pytest.raises(ValueError, match='simulation'):
        WorkspaceNode(parameter_overrides=[Parameter('confirmed', value=True)])


def test_each_costmap_gets_its_own_mask(world):
    """The global mask keeps the centre further in than the local one keeps the footprint."""
    sent = {}
    for name, publisher in world.node.masks.items():
        publisher.publish = lambda msg, name=name: sent.__setitem__(name, msg)
    world.node.clear()
    assert all(set(m.data) == {NO_SAY} for m in sent.values())
    world.node.draft = list(SQUARE)
    world.node.confirm()
    free = {}
    for name, msg in sent.items():
        assert msg.header.frame_id == 'map'
        data = np.array(msg.data).reshape(msg.info.height, msg.info.width)
        assert data[0, 0] == FORBIDDEN
        assert name == 'local' or min(data.shape) >= MASK_CELLS
        free[name] = math.sqrt((data == NO_SAY).sum()) * msg.info.resolution
    w = world.node.workspace
    assert free['global'] == pytest.approx(6.0 - 2 * w.centre_margin, abs=0.11)
    assert free['local'] == pytest.approx(6.0 - 2 * 0.6, abs=0.11)


def test_nav2_is_canceled_past_the_margin_and_not_before(world):
    """Inside, nothing is canceled; with the footprint past the stop margin every goal is."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    time.sleep(0.5)
    assert world.cancels == 0
    world.robot = (5.3, 3.0, 0.0)
    assert world.wait(lambda: world.cancels > 0)


def test_nav2_is_left_alone_without_a_workspace(world):
    """Driving anywhere cancels nothing while no workspace is confirmed."""
    world.robot = (50.0, 3.0, 0.0)
    time.sleep(0.5)
    assert world.cancels == 0


def test_an_old_pose_stops_nav2_without_a_workspace(world):
    """
    Commands pass while the pose is fresh; once it is old they are zero and goals canceled.

    Nav2 takes the last pose for the present one: with the lidar or the odometry dead it
    would drive on until its progress check, and again after every recovery.
    """
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    world.tracking = False
    assert world.wait(lambda: world.speed() == 0.0, timeout=1.0)
    assert world.wait(lambda: world.cancels > 0)


@pytest.mark.parametrize('bounded', [False, True])
def test_a_drive_ends_when_the_map_stops(world, bounded):
    """
    SAFETY: with a fresh pose and no new map the drive ends, polygon or not, and says why.

    The same drive stays at zero once maps come again; the next one passes.
    """
    world.node.map_max_age = 0.5
    if bounded:
        world.node.draft = list(SQUARE)
        world.node.confirm()
        assert world.wait(world.ready)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    world.mapping = False
    assert world.wait(lambda: world.speed() == 0.0, timeout=1.0)
    assert world.wait(lambda: world.cancels > 0)
    assert 'no new /projected_map' in world.node.must_stop()[0] and world._located()
    assert not bounded or 'no new /projected_map' in world.node.state().reason
    world.mapping = True
    assert world.wait(lambda: not world.node.map_stopped())
    world.passed.clear()
    time.sleep(1.2)
    assert set(world.passed) == {0.0}
    world.driving = False
    time.sleep(1.2)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)


def _goal(world, uuid, status):
    """Say as Nav2 does how a goal stands; return its id."""
    msg = GoalStatusArray(status_list=[GoalStatus(status=status)])
    msg.status_list[0].goal_info.goal_id.uuid = uuid
    world.goals.publish(msg)
    return UUID(uuid=uuid)


def test_a_drive_ends_when_its_sender_dies(world, monkeypatch):
    """
    SAFETY: signs that came for the running goal and stopped end the drive; the next one passes.

    A sign for another goal does not help, and one that is only late ends nothing.
    """
    monkeypatch.setattr(drive_sign, 'SIGN_MAX_AGE', 1.0)
    signs = world.helper.create_publisher(UUID, drive_sign.SIGN_TOPIC, 10)
    goal = _goal(world, [1] * 16, GoalStatus.STATUS_EXECUTING)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3 and signs.get_subscription_count())
    for pause in (0.2, 0.2, 0.7, 0.2):
        signs.publish(goal)
        time.sleep(pause)
    assert world.speed() == 0.3 and not world.cancels
    for _ in range(6):
        signs.publish(UUID(uuid=[2] * 16))
        time.sleep(0.2)
    assert world.speed() == 0.0 and world.cancels
    assert 'has not signed it' in world.node.must_stop()[0]
    _goal(world, [1] * 16, GoalStatus.STATUS_CANCELED)
    world.driving = False
    time.sleep(1.2)
    assert not world.node.must_stop()[0]
    _goal(world, [3] * 16, GoalStatus.STATUS_EXECUTING)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)


def test_a_goal_that_nobody_signs_runs_on(world, monkeypatch):
    """A drive from RViz is as before: RViz signs nothing."""
    monkeypatch.setattr(drive_sign, 'SIGN_MAX_AGE', 0.3)
    _goal(world, [4] * 16, GoalStatus.STATUS_EXECUTING)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    time.sleep(1.0)
    assert world.speed() == 0.3 and not world.cancels


def test_a_map_that_comes_late_ends_no_drive(world):
    """Maps 1.2 s apart, more than a busy processor caused, let the drive go on."""
    world.driving, world.mapping = True, False
    assert world.wait(lambda: world.speed() == 0.3)
    world.passed.clear()
    for _ in range(3):
        time.sleep(1.2)
        world.maps.publish(OccupancyGrid())
    assert set(world.passed) == {0.3} and not world.cancels


def test_a_paused_simulation_makes_no_map_old(world, monkeypatch):
    """With sim time standing still no map is due; once it runs on without one, it is old."""
    world.mapping = False
    time.sleep(0.3)
    heard = world.node.map_heard
    monkeypatch.setattr(world.node, 'get_parameter',
                        lambda name: Parameter(name, value=name == 'use_sim_time'))
    monkeypatch.setattr(world.node, 'map_came', world.node.map_came - 60.0)
    now = heard + Duration(seconds=0.1)
    monkeypatch.setattr(world.node, 'get_clock', lambda: SimpleNamespace(now=lambda: now))
    assert not world.node.map_stopped()
    now = heard + Duration(seconds=2.5)
    assert 'for 2.5 s' in world.node.map_stopped()


def test_a_clock_set_back_does_not_make_an_old_map_fresh(world, monkeypatch):
    """SAFETY: on the real robot the map's age does not follow the wall clock."""
    world.mapping = False
    time.sleep(0.3)
    past = world.node.map_heard - Duration(seconds=3600.0)
    monkeypatch.setattr(world.node, 'get_clock', lambda: SimpleNamespace(now=lambda: past))
    monkeypatch.setattr(world.node, 'map_came', world.node.map_came - 3.0)
    assert 'no new /projected_map' in world.node.map_stopped()


def test_goals_are_canceled_on_an_old_pose_though_no_command_comes(world):
    """A goal that waits for the scans is canceled too: it would go on when they return."""
    world.tracking = False
    assert world.wait(lambda: world.cancels > 0, timeout=1.5)
    assert world.speed() is None


def test_a_stopped_drive_does_not_go_on_when_the_pose_returns(world):
    """The same drive stays at zero with a fresh pose; the next one, a second later, passes."""
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    world.tracking = False
    assert world.wait(lambda: world.speed() == 0.0)
    world.tracking = True
    assert world.wait(world._located)
    world.passed.clear()
    time.sleep(1.5)
    assert set(world.passed) == {0.0}
    world.driving = False
    time.sleep(1.2)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)


@pytest.mark.parametrize('bounded', [True, False])
def test_a_jump_of_the_odometry_stops_nav2_until_the_operator_confirms(world, bounded):
    """
    The pose is young and wrong after a jump: no later goal drives either, polygon or not.

    The reason is in the state, which the skills and RViz read.
    """
    del world.node.odometry.update
    if bounded:
        world.node.draft = list(SQUARE)
        world.node.confirm()
    world.driving = True
    assert world.wait(lambda: world.ready() == bounded and world.speed() == 0.3)
    time.sleep(0.5)  # the watch needs a pose from before the jump
    world.robot = (3.0, 3.8, 0.0)
    assert world.wait(lambda: world.speed() == 0.0, timeout=1.0)
    assert world.wait(lambda: world.cancels > 0)
    assert not world.ready() and 'the odometry moved 0.80 m' in world.node.state().reason
    world.driving = False
    time.sleep(1.5)
    world.driving, world.passed[:] = True, []
    assert world.wait(lambda: len(world.passed) > 10)
    assert not any(world.passed), 'a new goal drove on the wrong position'
    world.driving = False
    world.node.confirm()
    assert world.wait(lambda: world.ready() == bounded)
    time.sleep(1.5)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)


def test_clear_does_not_trust_the_position_again(world):
    """Taking the polygon away after a jump leaves the drive stopped."""
    del world.node.odometry.update
    world.node.draft = list(SQUARE)
    world.node.confirm()
    time.sleep(0.5)  # the watch needs a pose from before the jump
    world.robot = (3.0, 3.8, 0.0)
    assert world.wait(lambda: world.node.lost)
    world.node.clear()
    world.driving = True
    assert world.wait(lambda: len(world.passed) > 10)
    assert not any(world.passed)


def test_the_stop_margin_holds_the_commands_too(world):
    """Past the stop margin Nav2's commands are zero at once, not only its goals canceled."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    world.robot = (5.3, 3.0, 0.0)
    assert world.wait(lambda: world.speed() == 0.0, timeout=1.0)


def test_a_diagonal_order_is_no_faster_than_a_straight_one(world):
    """SAFETY: ahead and sideways together stay within max_speed, on the same curve."""
    order = Twist()
    order.linear.x, order.linear.y, order.angular.z = 0.3, -0.3, 0.4
    slowed = world.node._slowed(order)
    assert math.hypot(slowed.linear.x, slowed.linear.y) == pytest.approx(world.node.max_speed)
    assert slowed.linear.x == pytest.approx(-slowed.linear.y)
    assert slowed.angular.z / slowed.linear.x == pytest.approx(0.4 / 0.3)
    order.linear.y = 0.0
    assert world.node._slowed(order) is order
    world.driving, world.velocity = True, 0.5
    assert world.wait(lambda: world.speed() == pytest.approx(world.node.max_speed))


def test_no_drive_with_an_arm_too_far_out(world):
    """SAFETY: past reach_max Nav2 does not look, so the commands are zero until the arm is in."""
    world.reach = 1.1
    world.driving = True
    assert world.wait(lambda: world.cancels > 0) and world.speed() == 0.0
    assert '1.10 m' in world.node.outline_fault()
    world.driving, world.reach = False, 0.6
    assert world.wait(lambda: not world.node.outline_fault())
    time.sleep(1.1)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)


def test_no_drive_without_the_outline(world):
    """SAFETY: once the outline stops coming nobody knows where the arms are."""
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    world.reach = None
    assert world.wait(lambda: world.speed() == 0.0, timeout=4.0)
    assert 'no outline' in world.node.outline_fault()


@pytest.mark.parametrize('yaw', [0.0, 2.0])
def test_a_drive_does_not_start_with_a_hand_over_something(world, yaw):
    """SAFETY: Nav2 clears what the hand is over; only away from it may it go."""
    world.robot = (3.0, 3.0, yaw)
    world.reach = 0.8
    world.occupied = (3.0 + 0.7 * math.cos(yaw), 3.0 + 0.7 * math.sin(yaw))
    time.sleep(0.4)
    world.driving = True
    assert world.wait(lambda: world.cancels > 0) and not any(world.passed)
    state = world.node.state()
    assert 'step away from it first' in state.stopped and state.arms_block
    world.driving = False
    time.sleep(1.1)
    world.node._hold('the map is old')
    state = world.node.state()
    assert state.stopped == 'the map is old' and not state.arms_block
    world.velocity, world.driving = -0.15, True
    assert world.wait(lambda: world.speed() == -0.15)
    # the walk after it is asked anew
    world.velocity = 0.3
    assert world.wait(lambda: world.speed() == 0.0)
    assert 0.3 not in world.passed


@pytest.mark.parametrize('order, held', [
    ((-0.1, 0.0, 0.0), False), ((-0.1, 0.05, 0.0), False), ((0.0, -0.1, 0.0), True),
    ((0.0, 0.1, 0.0), True), ((0.1, 0.0, 0.0), True), ((-0.1, 0.0, 0.1), True)])
def test_the_way_off_a_table_leads_away_from_all_of_it(order, held):
    """SAFETY: a hand over a table's edge may leave it, but not turn there or go along it."""
    grid = OccupancyGrid()
    grid.info.resolution, grid.info.width, grid.info.height = 0.1, 1, 9
    grid.info.origin.position.x, grid.info.origin.position.y = 0.6, -0.45
    grid.data = [100] * 9
    node = SimpleNamespace(map_raw=serialize_message(grid),
                           outline=np.array([(0.8, -0.3), (0.8, 0.3), (-0.2, 0.2), (-0.2, -0.2)]),
                           footprint=np.array([(0.2, -0.2), (0.2, 0.2), (-0.2, 0.2),
                                               (-0.2, -0.2)]))
    why = WorkspaceNode.start_fault(node, (0.0, 0.0, 0.0), order)
    assert ('step away from it first' in why) == held and not node.started


def _door(width, centre=0.0):
    """Return a map (0.05 m cells) of a wall across x = 2 with a door `width` m wide."""
    grid = OccupancyGrid()
    grid.info.resolution, grid.info.width, grid.info.height = 0.05, 80, 120
    grid.info.origin.position.y = -3.0
    y = -3.0 + (np.arange(120) + 0.5) * 0.05 - centre
    cells = np.zeros((120, 80), dtype=np.int8)
    cells[np.abs(y) > width / 2.0, 39:41] = 100
    grid.data = cells.ravel().tolist()
    return grid


BODY = np.array([(0.49, -0.28), (0.49, 0.28), (0.41, 0.33), (-0.2, 0.275), (-0.2, -0.275),
                 (0.41, -0.33)])
# the arms at 'prep', with their padding
ARMS = np.array([(0.49, -0.28), (0.49, 0.28), (0.2, 0.46), (-0.2, 0.46), (-0.2, -0.46),
                 (0.2, -0.46)])


@pytest.mark.parametrize('width, told', [(0.6, False), (0.9, True), (1.2, False)])
@pytest.mark.parametrize('beside', [0.0, 0.2])
def test_a_door_only_the_arms_do_not_fit_through_is_told(width, told, beside):
    """Not one the body does not fit through either, nor a wide one the path cuts close."""
    path = np.array([(1.2, beside), (3.5, beside)])
    far = too_narrow_for_the_arms(_door(width), path, ARMS, BODY)
    assert (far is not None) == told
    if told:
        assert 0.0 < far < 1.0


def test_a_narrow_door_farther_on_is_not_told_yet():
    """What ended the drive is near: a door 1.5 m ahead did not."""
    path = np.array([(0.0, 0.0), (3.5, 0.0)])
    assert too_narrow_for_the_arms(_door(0.9), path, ARMS, BODY) is None


@pytest.mark.parametrize('door, half, home, told', [
    (0.9, 0.46, 0.46, 'even with the arms drawn in: take another way'),
    (1.1, 0.65, 0.46, "draw them in to 'home' first"),
    (0.9, 0.65, 0.46, 'even with the arms drawn in: take another way'),
    (0.9, 0.46, None, 'without; take another way')])
def test_drawing_the_arms_in_is_advised_only_where_that_helps(door, half, home, told):
    """At 'home', or before a door too narrow for it as well, the agent would go in circles."""
    def reaching(y):
        """Return the outline with the arms `y` m out to each side."""
        return np.array([(0.49, -0.28), (0.49, 0.28), (0.2, y), (-0.2, y), (-0.2, -y), (0.2, -y)])
    grid = _door(door)
    node = SimpleNamespace(
        map_raw=serialize_message(grid), footprint=BODY, outline=reaching(half),
        arms_home=None if home is None else reaching(home), outline_fault=lambda: '')
    path = Path()
    for x in (1.2, 3.5):
        pose = PoseStamped()
        pose.pose.position.x = x
        path.poses.append(pose)
    WorkspaceNode._on_path(node, path)
    assert 'too narrow for the arms' in node.narrow and told in node.narrow
    assert ('draw them in' in node.narrow) == told.startswith('draw')
    path.poses[1].pose.position.x = -1.0
    WorkspaceNode._on_path(node, path)
    assert node.narrow == ''


def test_the_state_tells_of_the_narrow_way_until_it_is_old(world):
    """Whoever sent the drive reads it from the state, for PATH_MAX_AGE after the last path."""
    world.node.narrow, world.node.path_came = 'too narrow', time.monotonic()
    state = world.node.state()
    # another goal may have a wider way
    assert state.stopped == 'too narrow' and not state.arms_block
    world.node.path_came -= PATH_MAX_AGE + 1.0
    assert world.node.state().stopped == ''


def test_a_hand_that_comes_over_something_later_does_not_end_the_drive(world):
    """Only a start is asked: on the way Nav2 itself keeps the outline off the obstacles."""
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    world.reach, world.occupied = 0.8, (3.7, 3.0)
    time.sleep(0.5)
    assert world.speed() == 0.3 and not world.cancels


def test_what_stands_against_the_body_does_not_hold_a_start(world):
    """A cell under the body's own outline is not the arms': Nav2 may walk away from it."""
    world.occupied = (3.3, 3.0)
    time.sleep(0.4)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)


def test_a_velocity_that_is_no_number_is_zero(world):
    """SAFETY: Nav2's smoother drops NaN and repeats its last velocity, so zero goes on instead."""
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    for velocity in (math.nan, math.inf):
        world.velocity = velocity
        assert world.wait(lambda: world.speed() == 0.0)
    world.velocity = 0.3
    assert world.wait(lambda: world.speed() == 0.3)
    assert set(world.passed) == {0.0, 0.3} and not world.cancels


def test_a_controller_stuck_on_no_number_is_reset(world):
    """SAFETY: MPPI goes on with NaN until a parameter is set; the robot stands meanwhile."""
    asked, written, value = [], [], ParameterValue(type=3, double_value=1.0)

    def read(request, response):
        """Give the parameter's value."""
        asked.append(request.names)
        response.values = [value]
        return response

    def write(request, response):
        """Forget the NaN, as MPPI does whichever parameter is set."""
        written.append((time.monotonic(), request.parameters))
        if len(written) > 1:
            world.velocity = 0.3
        response.results = [SetParametersResult(successful=True)]
        return response

    world.helper.create_service(GetParameters, '/controller_server/get_parameters', read)
    world.helper.create_service(SetParameters, '/controller_server/set_parameters', write)
    assert world.wait(world.node.read_parameters.service_is_ready)
    assert world.wait(world.node.set_parameters_of.service_is_ready)
    world.driving = True
    assert world.wait(lambda: world.speed() == 0.3)
    time.sleep(0.3)
    assert not asked
    world.velocity = math.nan
    assert world.wait(lambda: world.speed() == 0.0)
    world.passed.clear()
    assert world.wait(lambda: len(written) == 1)
    assert not any(world.passed)
    # the first reset did not help: another follows, but not at every command
    assert world.wait(lambda: len(written) == 2)
    assert written[1][0] - written[0][0] > 0.4
    assert world.wait(lambda: world.speed() == 0.3)
    assert set(world.passed) == {0.0, 0.3} and not world.cancels
    for _, parameters in written:
        assert [(p.name, p.value) for p in parameters] == [('FollowPath.reset_period', value)]
    time.sleep(0.7)
    assert len(written) == 2


def test_a_clock_set_back_does_not_make_an_old_pose_fresh(world, monkeypatch):
    """With the clock standing at the pose's stamp, or a second before it, the pose is old."""
    class Clock:
        """Return a set time as now."""

        def __init__(self, now):
            """Keep the time (rclpy Time)."""
            self.now = lambda: now

    world.tracking = False
    time.sleep(0.1)
    _, stamp = world.node._lookup('map', 'base_footprint')
    monkeypatch.setattr(world.node, 'get_clock', lambda: Clock(stamp))
    time.sleep(0.7)
    with pytest.raises(ValueError, match='s old'):
        world.node.robot_pose()
    monkeypatch.setattr(world.node, 'get_clock', lambda: Clock(stamp - Duration(seconds=1.0)))
    with pytest.raises(ValueError, match='ahead of the clock'):
        world.node.robot_pose()


def test_a_map_jump_needs_a_new_confirm_and_a_small_one_does_not(world):
    """A 0.1 m correction passes; a 0.5 m one stops the drive until confirm, masks in force."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    world.map_to_odom = (0.1, 0.0, 0.0)
    time.sleep(0.4)
    assert world.wait(world.ready)
    world.map_to_odom = (0.6, 0.0, 0.0)
    assert world.wait(lambda: not world.node.state().ready)
    assert world.node.workspace is not None and 'map moved' in world.node.state().reason
    assert world.wait(lambda: world.cancels > 0)
    world.node.confirm()
    assert world.wait(world.ready)


def test_it_is_ready_only_once_the_planner_shows_it(world):
    """Confirmed but not in the planner's costmap, the workspace guards and is not ready."""
    world.planning = False
    world.node.draft = list(SQUARE)
    world.node.confirm()
    time.sleep(0.5)
    assert not world.ready() and 'does not show' in world.node.state().reason
    assert world.node.workspace is not None
    world.planning = True
    assert world.wait(world.ready)


def test_a_quiet_map_confirms_nothing_and_ends_ready(world):
    """Without /projected_map a confirmed workspace is no longer ready and none is confirmed."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    assert world.wait(world.ready)
    world.node.map_timeout, world.mapping = 0.3, False
    assert world.wait(lambda: not world.ready())
    assert 'quiet' in world.node.state().reason
    with pytest.raises(ValueError, match='quiet'):
        world.node.confirm()
    world.mapping = True
    assert world.wait(world.ready)


def test_one_free_cell_outside_is_noticed(world):
    """shows_keepout wants every cell round the polygon lethal, and none further off."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    assert world.wait(world.ready)
    assert shows_keepout(world.mask, world.node.workspace)
    msg, w = world.mask, world.node.workspace
    msg.data[0] = 0
    assert shows_keepout(msg, w)
    # 0.5 m outside the edge x = 0, at y = 3
    col = int((-0.5 - msg.info.origin.position.x) / msg.info.resolution)
    row = int((3.0 - msg.info.origin.position.y) / msg.info.resolution)
    msg.data[row * msg.info.width + col] = 0
    assert not shows_keepout(msg, w)


def test_past_the_planners_limit_a_way_in_opens_and_closes(world):
    """The mask opens round the robot, the workspace stays ready, and it closes once back."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    assert world.wait(world.ready)
    limit = 6.0 - world.node.workspace.centre_margin

    def free_at(x):
        """Return whether the planner's mask is open at (x, 3)."""
        info = world.mask.info
        col = int((x - info.origin.position.x) / info.resolution)
        row = int((3.0 - info.origin.position.y) / info.resolution)
        return world.mask.data[row * info.width + col] == NO_SAY
    assert not free_at(limit + 0.2)
    world.robot = (limit + 0.2, 3.0, math.pi)
    assert world.wait(lambda: free_at(limit + 0.2))
    assert not free_at(limit + 0.4) and world.ready() and world.cancels == 0
    world.node.draft = list(SQUARE)
    world.node.confirm()
    assert world.wait(world.ready)
    world.robot = (3.0, 3.0, 0.0)
    assert world.wait(lambda: not free_at(limit + 0.2))


def test_past_the_stop_margin_nothing_opens(world):
    """Where the guard stops the drive, the planner's mask stays closed."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    world.robot = (5.7, 3.0, math.pi)
    assert world.wait(lambda: world.cancels > 0)
    time.sleep(0.5)
    assert world.node.way_in is None


def test_a_padded_mask_stays_in_place():
    """Growing a mask moves its origin so that its own cells stay where they were."""
    (x, y), data = pad_mask((1.0, 2.0), np.full((2, 3), NO_SAY, dtype=np.int8), 0.5, FORBIDDEN, 6)
    assert data.shape == (6, 6)
    row, col = np.argwhere(data == NO_SAY)[0]
    assert (x + col * 0.5, y + row * 0.5) == (1.0, 2.0) and (data == NO_SAY).sum() == 6


def test_map_jump_is_measured_at_the_robot():
    """A turn about the map's origin moves a robot far from it, and is measured there."""
    distance, turn = map_jump((0, 0, 0), (0, 0, 0.1), (10.0, 0.0))
    assert distance == pytest.approx(2 * 10 * math.sin(0.05)) and turn == pytest.approx(0.1)
