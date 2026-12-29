"""
Remove the robot's own body from a point cloud.

Every URDF link with collision geometry is approximated by its padded
axis-aligned bounding box in the link frame (robot_geometry.link_boxes). Each
cloud is tested against the boxes posed by TF at the cloud's stamp, and points
inside any box are dropped. All point fields are passed through unchanged.

A cloud is dropped while any link lacks a TF: publishing it would put the
body back into the maps. A link that never had a TF (for example the Dex3
finger links when no hand driver publishes their joints) is skipped instead,
and logged once, once ``unseen_link_grace`` has passed since the first cloud in
which any link had a TF; until then the cloud is dropped, so the TF tree has
time to come up. A link that had a TF and has none now always drops the cloud.

The H1-2's description holds the gripper's fingers wide open, so between their boxes there
is a slot, where closed fingers and a held object are. finger_pairs closes it.

SAFETY: whatever is inside a box is no obstacle to anything that reads the filtered cloud, Nav2
and /skill/step among them: a person's fingers within ``padding`` of the robot, or in the space
between a gripper's open fingers. An object held in the gripper is hidden only as far as the
fingers' boxes reach: 5 cm is, 10 cm is not and is mapped as an obstacle that the robot carries.

Subscribes ``cloud_in`` (sensor_msgs/PointCloud2) and ``/robot_description``
(std_msgs/String, transient local, from robot_state_publisher); publishes
``cloud_out`` in the input cloud's frame.

ROS parameters:
  padding         m added on every side of each link box; covers TF latency
                  while the arms move and lidar range noise
  exclude_links   links never filtered
  finger_pairs    links two by two, [a, b, c, d]: the gap between a's and b's box, and
                  between c's and d's, is filtered too (robot_geometry.close_gap)
  max_tf_age      s; if TF at the cloud stamp is unavailable, the latest
                  transform is used as long as it is at most this old
  unseen_link_grace
                  s, measured on the cloud stamps (sim time under
                  use_sim_time); how long after the first cloud with any TF
                  a link without one is waited for before it is skipped
"""

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from golem_slam.robot_geometry import close_gap, link_boxes, points_in_box, transform_to_rt

# sensor_msgs/PointField datatype -> numpy type.
_FIELD_TYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def cloud_dtype(msg):
    """Return the numpy dtype of one point of a PointCloud2 (scalar fields only)."""
    endian = '>' if msg.is_bigendian else '<'
    fields = [f for f in msg.fields if f.count == 1]
    return np.dtype({
        'names': [f.name for f in fields],
        'formats': [endian + _FIELD_TYPES[f.datatype] for f in fields],
        'offsets': [f.offset for f in fields],
        'itemsize': msg.point_step,
    })


def cloud_points(msg):
    """Return (structured array of all points, (N, 3) float64 xyz) of a PointCloud2."""
    arr = np.frombuffer(msg.data, dtype=cloud_dtype(msg),
                        count=msg.width * msg.height)
    xyz = np.stack([arr['x'], arr['y'], arr['z']], axis=1).astype(np.float64)
    return arr, xyz


class SelfFilter(Node):
    """Republish each cloud without the points inside the robot's link boxes."""

    def __init__(self):
        """Declare the parameters and subscribe to the robot description and the cloud."""
        super().__init__('self_filter')
        self.padding = self.declare_parameter('padding', 0.05).value
        self.exclude = set(self.declare_parameter('exclude_links', ['']).value) - {''}
        self.finger_pairs = [n for n in self.declare_parameter('finger_pairs', ['']).value if n]
        if len(self.finger_pairs) % 2:
            raise ValueError(f'finger_pairs has a link without a partner: {self.finger_pairs}')
        self.max_tf_age = Duration(
            seconds=self.declare_parameter('max_tf_age', 0.2).value)

        self.unseen_link_grace = self.declare_parameter('unseen_link_grace', 2.0).value

        self.boxes = None
        self.seen_links = set()
        self.first_tf_stamp = None  # s, stamp of the first cloud with any link's TF
        self.reported_unseen = frozenset()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(
            String, '/robot_description', self._on_description,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub = self.create_publisher(PointCloud2, 'cloud_out', qos_profile_sensor_data)
        self.create_subscription(PointCloud2, 'cloud_in', self._on_cloud,
                                 qos_profile_sensor_data)

    def _on_description(self, msg):
        """Build the link boxes from the URDF, leaving out exclude_links; join finger_pairs."""
        try:
            boxes = link_boxes(msg.data, self.padding)
            for link, other in zip(self.finger_pairs[::2], self.finger_pairs[1::2]):
                close_gap(boxes, msg.data, link, other)
        except (OSError, ValueError, KeyError) as e:
            self.get_logger().error(f'cannot build link boxes from robot_description: {e}')
            return
        self.boxes = {k: v for k, v in boxes.items() if k not in self.exclude}
        self.get_logger().info(f'filtering {len(self.boxes)} links, padding {self.padding} m')

    def _lookup(self, frame, link, stamp):
        """Return frame -> link at stamp, else the latest within max_tf_age; else raise."""
        try:
            return self.tf_buffer.lookup_transform(frame, link, stamp)
        except TransformException:
            pass
        tf = self.tf_buffer.lookup_transform(frame, link, Time())
        if Time.from_msg(stamp) - Time.from_msg(tf.header.stamp) > self.max_tf_age:
            raise TransformException(f'{frame}->{link} older than max_tf_age')
        return tf

    def _on_cloud(self, msg):
        """Publish the cloud without the body's points, or drop it while a link lacks TF."""
        if self.boxes is None or msg.width * msg.height == 0:
            return
        arr, xyz = cloud_points(msg)
        keep = np.isfinite(xyz).all(axis=1)
        lost = []
        unseen = set()
        for link, (lo, hi) in self.boxes.items():
            try:
                tf = self._lookup(msg.header.frame_id, link, msg.header.stamp)
            except TransformException:
                if link in self.seen_links:
                    lost.append(link)
                else:
                    unseen.add(link)
                continue
            self.seen_links.add(link)
            rot, trans = transform_to_rt(tf.transform)
            # Only points within the box's bounding sphere are tested against the box.
            centre = rot @ (0.5 * (lo + hi)) + trans
            radius = 0.5 * np.linalg.norm(hi - lo)
            near = keep & (np.sum((xyz - centre) ** 2, axis=1) <= radius * radius)
            if near.any():
                idx = np.flatnonzero(near)
                keep[idx[points_in_box(xyz[idx], rot, trans, lo, hi)]] = False
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self.first_tf_stamp is None and self.seen_links:
            self.first_tf_stamp = stamp
        waiting = self.first_tf_stamp is None or (
            stamp - self.first_tf_stamp < self.unseen_link_grace)
        if lost or (unseen and waiting):
            waited = sorted(lost) + sorted(unseen if waiting else ())
            self.get_logger().warn(
                f'no TF for {len(waited)} links (e.g. {waited[0]}); dropping cloud',
                throttle_duration_sec=5.0)
            return
        unseen = frozenset(unseen)
        if unseen != self.reported_unseen:
            self.reported_unseen = unseen
            if unseen:
                self.get_logger().warn(
                    f'no TF has ever come for {len(unseen)} links, not filtering them: '
                    + ', '.join(sorted(unseen)))

        out = PointCloud2()
        out.header = msg.header
        out.height = 1
        out.width = int(keep.sum())
        out.fields = msg.fields
        out.is_bigendian = msg.is_bigendian
        out.point_step = msg.point_step
        out.row_step = msg.point_step * out.width
        out.is_dense = True
        out.data = arr[keep].tobytes()
        self.pub.publish(out)


def main(args=None):
    """Run the self_filter node."""
    rclpy.init(args=args)
    node = SelfFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
