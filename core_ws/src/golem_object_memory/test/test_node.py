"""Tests of the object_memory node against a stub /embed, a fake camera and a static TF."""

import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import CameraInfo, CompressedImage
from tf2_ros import TransformBroadcaster
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from custom_ros_messages.action import SkillRetrieveMemory
from custom_ros_messages.srv import Embed, MarkMemoryStale

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEmbedder, frame  # noqa: E402

from golem_object_memory.node import ObjectMemoryNode, session_dir  # noqa: E402


class _World:
    """Run a stub /embed, a camera publisher and a TF broadcaster on one executor thread."""

    def __init__(self):
        """Create the helper node; nothing is served or published until asked."""
        self.node = rclpy.create_node('object_memory_test_world')
        self.embedder = FakeEmbedder()
        self.embed_calls = 0
        self._service = None
        self._camera = self.node.create_publisher(CompressedImage, '/test_camera', 10)
        self._depth = self.node.create_publisher(CompressedImage, '/test_depth', 10)
        self._info = self.node.create_publisher(CameraInfo, '/test_info', 10)
        self._tf = StaticTransformBroadcaster(self.node)
        self._moving_tf = TransformBroadcaster(self.node)
        self._turning = None
        self.observed = []
        self.node.create_subscription(
            OccupancyGrid, '/object_memory/observed', self.observed.append,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._thread = threading.Thread(target=self.executor.spin, daemon=True)
        self._thread.start()

    def serve_embed(self):
        """Start serving /test_embed with the fake embedder."""
        self._service = self.node.create_service(Embed, '/test_embed', self._embed)

    def _embed(self, request, response):
        """Answer one Embed request with the fake embedder's rows."""
        self.embed_calls += 1
        if request.images:
            rgbs = [cv2.cvtColor(cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8),
                                              cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    for m in request.images]
            rows = self.embedder.embed_images(rgbs)
        else:
            rows = self.embedder.embed_texts(list(request.texts))
        response.embeddings = rows.astype(np.float32).ravel().tolist()
        response.dim = int(rows.shape[1])
        response.model = 'fake'
        response.success = True
        return response

    def publish_pose(self, x, y, yaw):
        """Latch map -> pelvis at (x, y, yaw) on /tf_static."""
        t = TransformStamped()
        t.header.frame_id = 'map'
        t.child_frame_id = 'pelvis'
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.rotation.z = math.sin(yaw / 2.0)
        t.transform.rotation.w = math.cos(yaw / 2.0)
        self._tf.sendTransform(t)

    def turn_camera(self, rate):
        """Publish the camera 1 m up, looking straight down and turning at `rate` rad/s."""
        def tick():
            """Broadcast pelvis -> camera at the angle reached now."""
            now = self.node.get_clock().now()
            t = TransformStamped()
            t.header.stamp = now.to_msg()
            t.header.frame_id = 'pelvis'
            t.child_frame_id = 'head_color_optical_frame'
            t.transform.translation.z = 1.0
            half = rate * (now.nanoseconds * 1e-9 % 1000.0) / 2.0
            # the half turn about x that points the optical axis down, then the yaw
            t.transform.rotation.x = math.cos(half)
            t.transform.rotation.y = math.sin(half)
            t.transform.rotation.w = 0.0
            self._moving_tf.sendTransform(t)
        self._turning = self.node.create_timer(0.02, tick)

    def publish_view(self, colour):
        """Publish intrinsics, a depth image of a floor 1 m away and its colour frame."""
        stamp = self.node.get_clock().now().to_msg()
        info = CameraInfo(width=256, height=256)
        info.k = [256.0, 0.0, 128.0, 0.0, 256.0, 128.0, 0.0, 0.0, 1.0]
        self._info.publish(info)
        depth = CompressedImage(format='16UC1; compressedDepth png')
        depth.header.stamp = stamp
        depth.data = bytes(12) + cv2.imencode('.png', np.full((256, 256), 1000, np.uint16))[
            1].tobytes()
        self._depth.publish(depth)
        time.sleep(0.1)
        self.publish_frame(colour, stamp)

    def publish_frame(self, colour, stamp=None):
        """Publish one JPEG frame of `colour`, stamped `stamp` (default: now)."""
        msg = CompressedImage()
        msg.header.stamp = stamp or self.node.get_clock().now().to_msg()
        msg.header.frame_id = 'head_color_optical_frame'
        msg.format = 'jpeg'
        msg.data = cv2.imencode('.jpg', cv2.cvtColor(frame(colour).repeat(8, 0).repeat(8, 1),
                                                     cv2.COLOR_RGB2BGR))[1].tobytes()
        self._camera.publish(msg)

    def add(self, node):
        """Spin `node` on the same executor."""
        self.executor.add_node(node)

    def close(self):
        """Stop spinning and destroy the helper node."""
        self.executor.shutdown()
        self._thread.join(timeout=5.0)
        self.node.destroy_node()


@pytest.fixture(scope='module', autouse=True)
def ros():
    """Initialise rclpy once for the module."""
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def world():
    """Return a fresh _World, closed after the test."""
    w = _World()
    yield w
    w.close()


def _memory_node(world, data_dir, robot_frame='pelvis'):
    """Start an ObjectMemoryNode on the test topics, spinning on the world's executor."""
    node = ObjectMemoryNode(parameter_overrides=[
        Parameter('data_dir', value=data_dir),
        Parameter('camera_topic', value='/test_camera'),
        Parameter('depth_topic', value='/test_depth'),
        Parameter('camera_info_topic', value='/test_info'),
        Parameter('embed_service', value='/test_embed'),
        Parameter('robot_frame', value=robot_frame),
        Parameter('capture_interval_sec', value=0.2),
        Parameter('embed_timeout_sec', value=5.0),
    ])
    world.add(node)
    return node


def _wait(predicate, timeout=10.0):
    """Wait up to `timeout` s for predicate(); return its last value."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _frames(data_dir):
    """Return the stored frame files of a data directory."""
    return sorted(Path(data_dir, 'capture', 'color').glob('*.png'))


def _query(world, text, top_k=0, rerank=False, after=''):
    """Send one retrieval goal and return (status, result)."""
    client = ActionClient(world.node, SkillRetrieveMemory, '/skill/retrieve_memory')
    assert client.wait_for_server(timeout_sec=5.0)
    goal = SkillRetrieveMemory.Goal(query=text, top_k=top_k, rerank=rerank,
                                    after_memory_id=after)
    sent = client.send_goal_async(goal)
    assert _wait(sent.done)
    handle = sent.result()
    result = handle.get_result_async()
    assert _wait(result.done)
    client.destroy()
    return result.result().status, result.result().result


def test_a_frame_is_stored_with_its_pose_and_recalled(world):
    """A frame is stored with map -> pelvis at its stamp and recalled by text with that pose."""
    world.serve_embed()
    world.publish_pose(1.0, 2.0, math.pi / 2)
    with tempfile.TemporaryDirectory() as d:
        node = _memory_node(world, d)
        try:
            world.publish_frame('red')
            assert _wait(lambda: len(_frames(d)) == 1)
            node._memory.flush()
            pose = Path(d, 'capture', 'robot_xy', '000000.txt').read_text().split()
            assert [round(float(v), 6) for v in pose] == [1.0, 2.0, round(math.pi / 2, 6)]
            status, result = _query(world, 'the red thing')
            assert result.success, result.message
            assert result.memory_ids == ['mem_000000']
            assert (result.robot_poses[0].x, result.robot_poses[0].y) == (1.0, 2.0)
            assert abs(result.robot_poses[0].theta - math.pi / 2) < 1e-6
            assert result.timestamps[0].endswith('+00:00')
            assert not result.rerank_attempted
        finally:
            node.destroy_node()


def test_a_still_view_is_observed_in_the_map(world):
    """A frame with depth from a still camera observes the floor below it, stamped as it was."""
    world.serve_embed()
    world.publish_pose(2.0, 3.0, 0.0)
    world.turn_camera(0.0)
    with tempfile.TemporaryDirectory() as d:
        node = _memory_node(world, d)
        try:
            time.sleep(1.0)
            world.publish_view('red')
            assert _wait(lambda: world.observed)
            grid = world.observed[-1]
            assert grid.header.frame_id == 'map' and grid.header.stamp.sec > 0
            data = np.array(grid.data).reshape(grid.info.height, grid.info.width)
            rows, cols = np.nonzero(data == 100)
            x = grid.info.origin.position.x + (cols + 0.5) * grid.info.resolution
            y = grid.info.origin.position.y + (rows + 0.5) * grid.info.resolution
            # 256 px at a focal length of 256 px, 1 m away: a 1 m square below (2, 3)
            assert abs(x.mean() - 2.0) < 0.1 and abs(y.mean() - 3.0) < 0.1
            assert 0.8 <= np.ptp(x) <= 1.1 and 0.8 <= np.ptp(y) <= 1.1
        finally:
            node.destroy_node()


def test_a_view_from_a_turning_camera_is_stored_but_not_observed(world):
    """A frame taken while the camera turns fast can be recalled and observes nothing."""
    world.serve_embed()
    world.publish_pose(0.0, 0.0, 0.0)
    world.turn_camera(1.0)
    with tempfile.TemporaryDirectory() as d:
        node = _memory_node(world, d)
        try:
            time.sleep(1.0)
            world.publish_view('red')
            assert _wait(lambda: len(_frames(d)) == 1)
            node._memory.flush()
            time.sleep(0.6)
            assert not world.observed
            assert _query(world, 'red')[1].success
        finally:
            node.destroy_node()


def test_marking_a_frame_stale_hides_it_from_that_query(world):
    """The service marks a frame for one object, refuses an unknown one, and says so."""
    world.serve_embed()
    world.publish_pose(0.0, 0.0, 0.0)
    with tempfile.TemporaryDirectory() as d:
        node = _memory_node(world, d)
        client = world.node.create_client(MarkMemoryStale, '/object_memory/mark_stale')

        def mark(ids):
            """Mark `ids` stale for 'red mug'; return the response."""
            sent = client.call_async(MarkMemoryStale.Request(query='red mug', memory_ids=ids))
            assert _wait(sent.done)
            return sent.result()

        try:
            world.publish_frame('red')
            assert _wait(lambda: len(_frames(d)) == 1)
            node._memory.flush()
            assert client.wait_for_service(timeout_sec=5.0)
            assert not mark(['mem_000007']).success
            assert _query(world, 'red mug')[1].success
            assert mark(['mem_000000']).success
            assert not _query(world, 'red mug')[1].success
            assert _query(world, 'red cup')[1].success
            assert not _query(world, 'red cup', after='mem_000000')[1].success
        finally:
            node.destroy_node()


def test_the_same_frame_is_stored_once(world):
    """A capture with no new camera frame since the last stores nothing."""
    world.serve_embed()
    world.publish_pose(0.0, 0.0, 0.0)
    with tempfile.TemporaryDirectory() as d:
        node = _memory_node(world, d)
        try:
            world.publish_frame('blue')
            assert _wait(lambda: len(_frames(d)) == 1)
            time.sleep(1.0)
            assert len(_frames(d)) == 1
        finally:
            node.destroy_node()


def test_nothing_is_captured_without_embed(world):
    """No frame is stored while /embed is missing: it would stay unindexed."""
    world.publish_pose(0.0, 0.0, 0.0)
    with tempfile.TemporaryDirectory() as d:
        node = _memory_node(world, d)
        try:
            world.publish_frame('red')
            time.sleep(1.0)
            assert _frames(d) == []
        finally:
            node.destroy_node()


def test_nothing_is_captured_without_a_pose(world):
    """No frame is stored when TF has no pose of the robot frame at its stamp."""
    world.serve_embed()
    world.publish_pose(0.0, 0.0, 0.0)
    with tempfile.TemporaryDirectory() as d:
        node = _memory_node(world, d, robot_frame='no_such_frame')
        try:
            world.publish_frame('red')
            time.sleep(1.0)
            assert _frames(d) == []
        finally:
            node.destroy_node()


def test_goals_that_cannot_be_answered_abort(world):
    """An empty query or an empty memory aborts; a rerank asked for says it did not run."""
    world.serve_embed()
    world.publish_pose(0.0, 0.0, 0.0)
    with tempfile.TemporaryDirectory() as d:
        node = _memory_node(world, d)
        try:
            _, result = _query(world, '   ')
            assert not result.success and 'empty' in result.message
            _, result = _query(world, 'red')
            assert not result.success and result.message == 'no matching memory frames'
            world.publish_frame('green')
            assert _wait(lambda: len(_frames(d)) == 1)
            node._memory.flush()
            _, result = _query(world, 'green', rerank=True)
            assert result.success
            assert result.fallback_reason == 'rerank_unavailable'
        finally:
            node.destroy_node()


def test_an_empty_data_dir_opens_a_session_per_start():
    """An empty data_dir names a directory for the start time; a given one is kept."""
    from datetime import datetime, timezone
    now = datetime(2026, 11, 28, 12, 34, 56, tzinfo=timezone.utc)
    assert session_dir('', now).endswith(os.path.join('golem_object_memory', '20261128T123456Z'))
    assert session_dir('/data/mem', now) == '/data/mem'


def test_destroy_propagates_failure_and_finishes_cleanup(monkeypatch):
    """A failing embedder cannot hide the error or prevent memory and ROS cleanup."""
    node = object.__new__(ObjectMemoryNode)
    node._action, node._embedder, node._memory = Mock(), Mock(), Mock()
    node._embedder.close.side_effect = RuntimeError('close failed')
    destroy = Mock()
    monkeypatch.setattr(ObjectMemoryNode.__base__, 'destroy_node', destroy)
    with pytest.raises(RuntimeError, match='close failed'):
        node.destroy_node()
    node._memory.close.assert_called_once()
    destroy.assert_called_once()
