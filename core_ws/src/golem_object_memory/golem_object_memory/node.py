"""
Capture head-camera frames into ObjectMemory and serve /skill/retrieve_memory.

The spatial-memory branch's SpatialMemoryNode on main: every capture_interval_sec it
stores the latest head-camera frame with the pose of robot_frame in world_frame (TF at
the image's stamp) and the UTC wall time, and model_server's /embed indexes it. The
action custom_ros_messages/action/SkillRetrieveMemory answers a text query with the
frames that match best and the poses they were taken from (not the objects' positions);
it never moves the robot.

The world frame is `map` (slam_toolbox on FAST-LIO), which starts anew with every
bringup, so each start opens a new data directory unless data_dir names one. No
simulator ground truth is read.

ROS parameters (launch/object_memory.launch.py describes each):
  data_dir, camera_topic, world_frame, robot_frame, capture_interval_sec,
  capture_enabled, default_top_k, embed_service, embed_timeout_sec
"""

from contextlib import ExitStack
from datetime import datetime, timezone
import math
import os
import threading

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Pose2D
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage
from tf2_ros import Buffer, TransformException, TransformListener

from custom_ros_messages.action import SkillRetrieveMemory

from golem_object_memory.embed_client import EmbedClient
from golem_object_memory.memory import ObjectMemory

DEFAULT_CAMERA_TOPIC = '/realsense/head/color/image_raw/compressed'
# where a start without data_dir opens its session directory, <root>/<UTC start time>
DEFAULT_DATA_ROOT = os.path.join('~', '.ros', 'golem_object_memory')
# ObjectMemory's encoder name, as EmbodiedAgent records it; /embed runs that model
EMBEDDING_MODEL = 'siglip_base'


def yaw_from_quaternion(q) -> float:
    """Return the yaw (rad, about z) of a geometry_msgs quaternion."""
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def session_dir(data_dir: str, now: datetime) -> str:
    """Return `data_dir`, or if empty a directory under DEFAULT_DATA_ROOT named for `now`."""
    if data_dir:
        return os.path.expanduser(data_dir)
    stamp = now.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return os.path.join(os.path.expanduser(DEFAULT_DATA_ROOT), stamp)


class ObjectMemoryNode(Node):
    """Capture timestamped, posed head-camera frames and answer text queries over them."""

    def __init__(self, **node_kwargs):
        """Read the parameters, open the memory, start capturing and serving; kwargs go to Node."""
        super().__init__('object_memory', **node_kwargs)
        self._cb_group = ReentrantCallbackGroup()
        self.declare_parameter('data_dir', '')
        self.declare_parameter('camera_topic', DEFAULT_CAMERA_TOPIC)
        self.declare_parameter('world_frame', 'map')
        self.declare_parameter('robot_frame', 'pelvis')
        self.declare_parameter('capture_interval_sec', 2.0)
        self.declare_parameter('capture_enabled', True)
        self.declare_parameter('default_top_k', 3)
        self.declare_parameter('embed_service', 'embed')
        self.declare_parameter('embed_timeout_sec', 10.0)

        self._world_frame = self.get_parameter('world_frame').value
        self._robot_frame = self.get_parameter('robot_frame').value
        self._capture_enabled = bool(self.get_parameter('capture_enabled').value)
        self._default_top_k = max(1, int(self.get_parameter('default_top_k').value))
        interval = float(self.get_parameter('capture_interval_sec').value)
        if interval <= 0.0:
            raise ValueError('capture_interval_sec must be positive')

        self._embedder = EmbedClient(
            self, self.get_parameter('embed_service').value,
            timeout_sec=float(self.get_parameter('embed_timeout_sec').value),
            callback_group=self._cb_group)
        self.data_dir = session_dir(self.get_parameter('data_dir').value,
                                    datetime.now(timezone.utc))
        self._memory = ObjectMemory(self.data_dir, self._embedder, model=EMBEDDING_MODEL)

        self._image_lock = threading.Lock()
        self._latest_image = None
        self._latest_sequence = 0
        self._captured_sequence = 0
        self._capture_in_progress = threading.Lock()
        camera_topic = self.get_parameter('camera_topic').value
        self.create_subscription(CompressedImage, camera_topic, self._on_image,
                                 qos_profile_sensor_data, callback_group=self._cb_group)
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        # robot time: under use_sim_time a capture every interval of sim time
        self.create_timer(interval, self._capture_latest, callback_group=self._cb_group)
        self._action = ActionServer(
            self, SkillRetrieveMemory, '/skill/retrieve_memory',
            execute_callback=self._execute_query,
            cancel_callback=lambda _request: CancelResponse.ACCEPT,
            callback_group=self._cb_group)
        self.get_logger().info(
            f'object memory ready: camera={camera_topic}, interval={interval:.1f}s, '
            f'frames={self._world_frame}->{self._robot_frame}, data={self.data_dir}')

    def _on_image(self, message: CompressedImage) -> None:
        """Keep the latest camera frame for the next capture."""
        with self._image_lock:
            self._latest_image = message
            self._latest_sequence += 1

    def _capture_latest(self) -> None:
        """Store the latest frame, if new, with its pose at its stamp; skip it lacking either."""
        if not self._capture_enabled:
            return
        if not self._capture_in_progress.acquire(blocking=False):
            return
        try:
            if not self._embedder.ready():
                # a frame stored now would stay unindexed until the next start
                self.get_logger().warn('waiting for the embed service before capturing',
                                       throttle_duration_sec=10.0)
                return
            with self._image_lock:
                message = self._latest_image
                sequence = self._latest_sequence
            if message is None or sequence == self._captured_sequence:
                return
            stamp = Time.from_msg(message.header.stamp)
            lookup_stamp = stamp if stamp.nanoseconds else Time()
            try:
                transform = self._tf_buffer.lookup_transform(
                    self._world_frame, self._robot_frame, lookup_stamp,
                    timeout=Duration(seconds=0.2))
            except TransformException as exc:
                self.get_logger().warn(f'skipping memory frame: pose unavailable ({exc})',
                                       throttle_duration_sec=5.0)
                return
            bgr = cv2.imdecode(np.frombuffer(bytes(message.data), dtype=np.uint8),
                               cv2.IMREAD_COLOR)
            if bgr is None:
                self.get_logger().warn('skipping memory frame: image decode failed')
                return
            translation = transform.transform.translation
            pose = (float(translation.x), float(translation.y),
                    yaw_from_quaternion(transform.transform.rotation))
            memory_id = self._memory.add_frame(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), pose,
                timestamp=datetime.now(timezone.utc).isoformat(),
                metadata={
                    'ros_stamp_ns': int(stamp.nanoseconds),
                    'camera_frame': message.header.frame_id,
                    'world_frame': self._world_frame,
                    'robot_frame': self._robot_frame,
                })
            self._captured_sequence = sequence
            self.get_logger().info(
                f'captured {memory_id} at ({pose[0]:.2f}, {pose[1]:.2f}, '
                f'yaw={math.degrees(pose[2]):.0f} deg)')
        except Exception as exc:
            self.get_logger().error(f'memory capture failed: {exc}')
        finally:
            self._capture_in_progress.release()

    @staticmethod
    def _feedback(goal_handle, phase: str, progress: float) -> None:
        """Publish one feedback message."""
        feedback = SkillRetrieveMemory.Feedback()
        feedback.phase = phase
        feedback.progress = float(progress)
        goal_handle.publish_feedback(feedback)

    def _execute_query(self, goal_handle):
        """Answer one retrieval goal; succeed with at least one hit, abort otherwise."""
        result = SkillRetrieveMemory.Result()
        request = goal_handle.request
        if not request.query.strip():
            result.success = False
            result.message = 'query must not be empty'
            goal_handle.abort()
            return result
        if goal_handle.is_cancel_requested:
            result.success = False
            result.message = 'canceled'
            goal_handle.canceled()
            return result

        self._feedback(goal_handle, 'recall', 0.1)
        try:
            outcome = self._memory.query(
                request.query, top_k=(int(request.top_k) or self._default_top_k),
                rerank=bool(request.rerank),
                time_from=request.time_from, time_to=request.time_to)
        except Exception as exc:
            result.success = False
            result.message = str(exc)
            goal_handle.abort()
            return result
        if goal_handle.is_cancel_requested:
            result.success = False
            result.message = 'canceled after current retrieval call'
            goal_handle.canceled()
            return result
        self._feedback(goal_handle, 'rerank' if outcome.rerank_attempted else 'recall', 0.9)

        for hit in outcome.hits:
            result.memory_ids.append(hit.memory_id)
            result.image_paths.append(hit.image_path)
            pose = Pose2D()
            if len(hit.robot_pose) >= 2:
                pose.x, pose.y = hit.robot_pose[0], hit.robot_pose[1]
                pose.theta = hit.robot_pose[2] if len(hit.robot_pose) >= 3 else 0.0
            result.robot_poses.append(pose)
            result.scores.append(hit.score)
            result.timestamps.append(hit.timestamp)
        result.rerank_attempted = outcome.rerank_attempted
        result.rerank_valid = outcome.rerank_valid
        result.fallback_reason = outcome.fallback_reason
        result.success = bool(outcome.hits)
        result.message = (f'{len(outcome.hits)} memory candidate(s)' if outcome.hits
                          else 'no matching memory frames')
        self._feedback(goal_handle, 'done', 1.0)
        if result.success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    def destroy_node(self):
        """Stop serving, then close the memory; frames still queued stay on disk, unindexed."""
        try:
            with ExitStack() as cleanup:
                cleanup.callback(self._memory.close)
                cleanup.callback(self._embedder.close)
                self._action.destroy()
        finally:
            result = super().destroy_node()
        return result


def main(args=None):
    """Run the object memory node on a multithreaded executor until interrupted."""
    rclpy.init(args=args)
    node = ObjectMemoryNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        with ExitStack() as cleanup:
            cleanup.callback(rclpy.try_shutdown)
            cleanup.callback(node.destroy_node)
            executor.shutdown()


if __name__ == '__main__':
    main()
