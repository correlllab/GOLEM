"""Tests of the workspace node: drafts, confirming, the masks, the guard and map jumps."""
import math
import os
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '98'  # never 0 (the real robots) or 1 (the sim)

from action_msgs.srv import CancelGoal  # noqa: E402
from geometry_msgs.msg import PointStamped, TransformStamped  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402

from golem_slam.workspace import FORBIDDEN, NO_SAY, WorkspaceState  # noqa: E402
from golem_slam.workspace_node import map_jump, read_file, WorkspaceNode  # noqa: E402

SQUARE = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]


class _World:
    """Broadcast map -> odom -> base_footprint and count Nav2 cancels, beside the node."""

    def __init__(self, tmp_path, **parameters):
        """Start the node with a file in tmp_path and the robot at (3, 3)."""
        self.path = str(tmp_path / 'workspace.yaml')
        self.robot, self.map_to_odom = (3.0, 3.0, 0.0), (0.0, 0.0, 0.0)
        self.cancels = 0
        self.helper = rclpy.create_node('workspace_test_world')
        self.tf = TransformBroadcaster(self.helper)
        self.helper.create_timer(0.02, self._broadcast)
        self.helper.create_service(CancelGoal, '/navigate_to_pose/_action/cancel_goal',
                                   self._cancel)
        self.clicks = self.helper.create_publisher(PointStamped, '/clicked_point', 10)
        self.node = WorkspaceNode(parameter_overrides=[
            Parameter(name, value=value)
            for name, value in {'workspace_file': self.path, **parameters}.items()])
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.helper)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        assert self.wait(self._located)

    def _located(self):
        """Return whether the node knows where the robot is."""
        try:
            return self.node.robot_pose() is not None
        except ValueError:
            return False

    def _broadcast(self):
        """Send both transforms, stamped now."""
        for parent, child, (x, y, yaw) in (('map', 'odom', self.map_to_odom),
                                           ('odom', 'base_footprint', self.robot)):
            t = TransformStamped()
            t.header.stamp = self.helper.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = parent, child
            t.transform.translation.x, t.transform.translation.y = x, y
            t.transform.rotation.z = math.sin(yaw / 2)
            t.transform.rotation.w = math.cos(yaw / 2)
            self.tf.sendTransform(t)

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
def world(tmp_path):
    """Return a _World, closed after the test."""
    w = _World(tmp_path)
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


def test_a_saved_workspace_is_only_a_draft_at_the_next_start(world, tmp_path):
    """What save writes loads as a draft that still has to be confirmed."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    world.node.save()
    assert read_file(world.path) == SQUARE
    again = WorkspaceNode(parameter_overrides=[Parameter('workspace_file', value=world.path)])
    try:
        assert again.draft == SQUARE and again.workspace is None and not again.state().ready
    finally:
        again.destroy_node()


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
    assert all(list(m.data) == [NO_SAY] for m in sent.values())
    world.node.draft = list(SQUARE)
    world.node.confirm()
    free = {}
    for name, msg in sent.items():
        assert msg.header.frame_id == 'map'
        data = np.array(msg.data).reshape(msg.info.height, msg.info.width)
        assert data[0, 0] == FORBIDDEN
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


def test_a_map_jump_needs_a_new_confirm_and_a_small_one_does_not(world):
    """A 0.1 m correction passes; a 0.5 m one stops the drive until confirm, masks in force."""
    world.node.draft = list(SQUARE)
    world.node.confirm()
    world.map_to_odom = (0.1, 0.0, 0.0)
    time.sleep(0.4)
    assert world.node.state().ready
    world.map_to_odom = (0.6, 0.0, 0.0)
    assert world.wait(lambda: not world.node.state().ready)
    assert world.node.workspace is not None and 'map moved' in world.node.state().reason
    assert world.wait(lambda: world.cancels > 0)
    world.node.confirm()
    assert world.node.state().ready


def test_map_jump_is_measured_at_the_robot():
    """A turn about the map's origin moves a robot far from it, and is measured there."""
    distance, turn = map_jump((0, 0, 0), (0, 0, 0.1), (10.0, 0.0))
    assert distance == pytest.approx(2 * 10 * math.sin(0.05)) and turn == pytest.approx(0.1)
