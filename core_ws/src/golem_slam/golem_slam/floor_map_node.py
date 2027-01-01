"""
Publish the floor's height and drops, and the map of what stands on that floor.

Subscribes cloud (sensor_msgs/PointCloud2, FAST-LIO's scan without the robot's body) and looks up
its pose in map at its stamp. Publishes floor_map (sensor_msgs/PointCloud2 in map, latched, 1 Hz):
one point per known cell of `cell` m, with x, y, the floor's height z (m) and `kind`: 0 floor that
was seen, 1 floor assumed under and round the robot at the start, 3 floor of the saved place in
floor_file that nobody has seen in this run, 2 drop, where z is the height of the floor beside it.

SAFETY: /floor_map says how high the floor is, not that it is free: OctoMap knows what stands on
it. A cell that is not in it is unknown. The lidar sees nothing on the floor within about 1 m of
the robot, and often nothing at all below an edge: this is no protection from a stair.

Publishes projected_map (nav_msgs/OccupancyGrid, latched), which Nav2 plans on: OctoMap's own
projection (octomap_projected_map), whose cells are judged anew by the floor beside them. A cell is
blocked (100) when one of OctoMap's occupied voxels (voxels, their centres) lies more than
obstacle_min and less than obstacle_max over that floor, or when three looks have shown a drop
there and beside it (1 s at 2 Hz: 0.3 m of a walk at 0.3 m/s); else it is free (0) where OctoMap
had it blocked. Unknown cells stay unknown. Farther than 2 m from known floor OctoMap's own
judgement by z stays, and so it does while no floor is known.

ROS parameters: floor_file (path of a place's floor.npz to start with, '' for none), map_frame,
base_frame, cell and size (m), rate (Hz, looks, each at the
newest LOOK s of scans (scan_time.py); the others are skipped), map_rate (Hz, the most
projected_map comes), and drop_max, slope_max_deg, obstacle_min and obstacle_max, which
config/example.pipeline.yaml describes.
"""

from array import array
from collections import deque
import os
import time

# A map gives way to the controllers, which run at 0. Linux keeps this number per thread, so it
# is set before the imports below start theirs; one thread is enough for numpy's small systems.
NICE = 10
os.nice(NICE)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import (  # noqa: E402
    ExternalShutdownException, ShutdownException, SingleThreadedExecutor, TimeoutException)
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402
from sensor_msgs_py import point_cloud2  # noqa: E402
from std_msgs.msg import Header  # noqa: E402
from tf2_ros import Buffer, TransformException, TransformListener  # noqa: E402

from golem_slam import places  # noqa: E402
from golem_slam.floor_map import FloorMap  # noqa: E402
from golem_slam.robot_geometry import transform_to_rt  # noqa: E402
from golem_slam.scan_time import drop_old, EARLY, LOOK, seconds_of  # noqa: E402
from golem_slam.self_filter import cloud_points  # noqa: E402

FIELDS = [PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
          for i, name in enumerate(('x', 'y', 'z', 'kind'))]
# s between two looks at the messages that have come
PAUSE = 0.05
# s a scan waits for its pose at most
WAIT = 0.5


class FloorMapNode(Node):
    """Feed the newest scans to a FloorMap and publish it."""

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
        self.band = value('obstacle_min', 0.09), value('obstacle_max', 1.9)
        saved = value('floor_file', '')
        if saved:
            self.map.start_from(places.read_floor(saved))
        # the last scans, as the newest may still wait for its pose
        self.waiting = deque()
        self.stamp = None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(PointCloud2, 'floor_map', latched)
        # OctoMap's newest projection and voxels, and the newest two of one update
        self.grid, self.voxels, self.update = None, None, None
        self.projection = self.create_publisher(OccupancyGrid, 'projected_map', latched)
        self.create_subscription(OccupancyGrid, 'octomap_projected_map',
                                 lambda msg: self.pair(grid=msg), latched)
        self.create_subscription(PointCloud2, 'voxels',
                                 lambda msg: self.pair(voxels=msg), latched)
        self.create_subscription(PointCloud2, 'cloud', self.hear,
                                 qos_profile_sensor_data)
        self.create_timer(1.0 / value('rate', 2.0), self.take)
        self.create_timer(1.0 / value('map_rate', 5.0), self.project)
        self.create_timer(1.0, self.publish)

    def hear(self, msg):
        """Keep a scan until its pose is known, at most WAIT s."""
        self.waiting.append(msg)
        drop_old(self.waiting, WAIT)

    def _place(self, msg):
        """Return (the scan's points, the robot's (x, y)), m in map, or None without a pose."""
        try:
            rot, trans = transform_to_rt(self.buffer.lookup_transform(
                self.map_frame, msg.header.frame_id, msg.header.stamp).transform)
            base = self.buffer.lookup_transform(
                self.map_frame, self.base_frame, msg.header.stamp).transform.translation
        except TransformException:
            return None
        return cloud_points(msg)[1] @ rot.T + trans, (base.x, base.y)

    def take(self):
        """Look at the newest LOOK s of scans whose pose is known, and drop the scans before."""
        look, newest = [], None
        for msg in reversed(self.waiting):
            if newest is not None and seconds_of(newest) - seconds_of(msg) > LOOK - EARLY:
                break
            placed = self._place(msg)
            if placed is None:
                continue
            look.append(placed)
            newest = newest or msg
        if newest is None:
            return
        while self.waiting.popleft() is not newest:
            pass
        if not self.map.add(np.vstack([points for points, _ in look]), look[0][1]):
            self.get_logger().warn('no floor seen round the robot; the last one known counts',
                                   throttle_duration_sec=10.0)
        self.stamp = newest.header.stamp

    def pair(self, grid=None, voxels=None):
        """Keep OctoMap's two topics, and put those of one update together by their stamp."""
        self.grid, self.voxels = grid or self.grid, voxels or self.voxels
        if self.grid and self.voxels and self.grid.header.stamp == self.voxels.header.stamp:
            self.update = self.grid, self.voxels

    def project(self):
        """Publish OctoMap's newest projection, judged by the floor; once per update of it."""
        if self.update is None:
            return
        (grid, voxels), self.update = self.update, None
        info, cell = grid.info, self.map.cell
        data = np.array(grid.data, np.int8).reshape(info.height, info.width)
        if abs(info.resolution - cell) > 1e-6:
            self.get_logger().error(f"OctoMap's cells are {info.resolution:.3f} m and not "
                                    f'{cell:.3f} m: its own judgement stays', once=True)
        else:
            _, xyz = cloud_points(voxels)
            stands, known = self.map.stands_on_floor(xyz, *self.band)
            # the grid's cells (row: y, column: x) on the floor map's (x, y)
            i = np.arange(info.width) + self.map.half + round(info.origin.position.x / cell)
            j = np.arange(info.height) + self.map.half + round(info.origin.position.y / cell)
            on_i, on_j = (np.flatnonzero((k >= 0) & (k < 2 * self.map.half)) for k in (i, j))
            here, there = np.ix_(on_j, on_i), np.ix_(i[on_i], j[on_j])
            old = data[here]
            new = np.where(known[there].T & (old > 0), 0, old)
            new[stands[there].T | self.map.edges()[there].T] = 100
            data[here] = new
        grid.data = array('b', data.tobytes())
        self.projection.publish(grid)

    def publish(self):
        """Publish every known cell."""
        if self.stamp is None:
            return
        places, height, kind = self.map.cells()
        self.publisher.publish(point_cloud2.create_cloud(
            Header(stamp=self.stamp, frame_id=self.map_frame), FIELDS,
            np.column_stack([places, height, kind]).astype(np.float32)))


def spin(node):
    """
    Run node's callbacks until the shutdown, in batches PAUSE apart.

    rclpy.spin wakes for each message: /tf's 140 and, in the simulator, /clock's 500 a second cost
    more than the maps.
    """
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    while rclpy.ok():
        time.sleep(PAUSE)
        ran = True
        while ran:   # one message of each topic a round
            ran = False
            try:
                while True:
                    callback, _, _ = executor.wait_for_ready_callbacks(timeout_sec=0)
                    callback()
                    if callback.exception() is not None:
                        raise callback.exception()
                    ran = True
            except TimeoutException:
                pass


def main(args=None):
    """Run the floor_map node."""
    rclpy.init(args=args)
    node = FloorMapNode()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, ShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
