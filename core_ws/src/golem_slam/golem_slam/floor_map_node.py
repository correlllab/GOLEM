"""
Publish the floor's height and the drops below it (golem_slam.floor_map).

Subscribes cloud (sensor_msgs/PointCloud2, FAST-LIO's scan without the robot's body) and looks up
its pose in map at its stamp. Publishes floor_map (sensor_msgs/PointCloud2 in map, latched, 1 Hz):
one point per known cell of `cell` m, with x, y, the floor's height z (m) and `kind`: 0 floor that
was seen, 1 floor assumed under and round the robot at the start, 3 floor of the saved place in
floor_file that nobody has seen in this run, 2 drop, where z is the height of the floor beside it.

SAFETY: it says how high the floor is, not that it is free: OctoMap knows what stands on it. A cell
that is not in it is unknown. The lidar sees nothing on the floor within about 1 m of the robot,
and often nothing at all below an edge: this is no protection from a stair.

ROS parameters: floor_file (path of a place's floor.npz to start with, '' for none), map_frame,
base_frame, cell and size (m), rate (Hz, clouds looked at; the others are skipped), and drop_max
and slope_max_deg, which config/example.pipeline.yaml describes.
"""

from collections import deque
import os

# A map gives way to the controllers, which run at 0. Linux keeps this number per thread, so it
# is set before the imports below start theirs; one thread is enough for numpy's small systems.
NICE = 10
os.nice(NICE)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402
from sensor_msgs_py import point_cloud2  # noqa: E402
from std_msgs.msg import Header  # noqa: E402
from tf2_ros import Buffer, TransformException, TransformListener  # noqa: E402

from golem_slam import places  # noqa: E402
from golem_slam.floor_map import FloorMap  # noqa: E402
from golem_slam.robot_geometry import transform_to_rt  # noqa: E402
from golem_slam.self_filter import cloud_points  # noqa: E402

FIELDS = [PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
          for i, name in enumerate(('x', 'y', 'z', 'kind'))]


class FloorMapNode(Node):
    """Feed the newest clouds to a FloorMap and publish it."""

    def __init__(self):
        """Declare the parameters and start the subscription and the timers."""
        super().__init__('floor_map')

        def value(name, default):
            """Declare a parameter and return its value."""
            return self.declare_parameter(name, default).value

        self.map_frame = value('map_frame', 'map')
        self.base_frame = value('base_frame', 'base_footprint')
        self.map = FloorMap(value('cell', 0.1), value('size', 40.0), value('drop_max', 0.08),
                            np.radians(value('slope_max_deg', 8.0)))
        saved = value('floor_file', '')
        if saved:
            self.map.start_from(places.read_floor(saved))
        # the last clouds, as the newest may still wait for its pose
        self.waiting = deque(maxlen=5)
        self.stamp = None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.publisher = self.create_publisher(
            PointCloud2, 'floor_map',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(PointCloud2, 'cloud', self.waiting.append,
                                 qos_profile_sensor_data)
        self.create_timer(1.0 / value('rate', 5.0), self.take)
        self.create_timer(1.0, self.publish)

    def take(self):
        """Take the newest cloud whose pose is known, and drop those before it."""
        for k in range(len(self.waiting) - 1, -1, -1):
            msg = self.waiting[k]
            try:
                rot, trans = transform_to_rt(self.buffer.lookup_transform(
                    self.map_frame, msg.header.frame_id, msg.header.stamp).transform)
                base = self.buffer.lookup_transform(
                    self.map_frame, self.base_frame, msg.header.stamp).transform.translation
            except TransformException:
                continue
            for _ in range(k + 1):
                self.waiting.popleft()
            _, xyz = cloud_points(msg)
            if not self.map.add(xyz @ rot.T + trans, (base.x, base.y)):
                self.get_logger().warn('no floor seen round the robot; the last one known counts',
                                       throttle_duration_sec=10.0)
            self.stamp = msg.header.stamp
            return

    def publish(self):
        """Publish every known cell."""
        if self.stamp is None:
            return
        places, height, kind = self.map.cells()
        self.publisher.publish(point_cloud2.create_cloud(
            Header(stamp=self.stamp, frame_id=self.map_frame), FIELDS,
            np.column_stack([places, height, kind]).astype(np.float32)))


def main(args=None):
    """Run the floor_map node."""
    rclpy.init(args=args)
    node = FloorMapNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
