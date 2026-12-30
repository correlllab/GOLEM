"""
Publish the local costmap's footprint from the arms' measured pose and what the hands hold.

The footprint is the convex hull, on the floor (base_footprint's x-y plane), of
the fixed body polygon (the local costmap's ``footprint`` from nav2.yaml), the
corners of the arm links' padded collision boxes (robot_geometry.link_boxes,
posed by TF) and a circle round each hand that takes in what it holds. It never
shrinks inside the body polygon, so an arm held ahead of the robot widens it, and
the arms at the sides change nothing.

SAFETY: nothing goes out while the place of an arm is not known; the workspace
node lets Nav2 drive only on a fresh footprint.

Each of ``hand_topics`` carries a sphere (visualization_msgs/Marker, golem_skills
publishes them) in a frame of the hand: the hand and what it holds, whichever way
that is turned. SAFETY: until both have come nobody has said whether a hand holds
something, and every arm link counts ``unknown_padding`` wider.

Nav2's costmap reads a polygon on its ``footprint`` topic in place of its
``footprint`` parameter (nav2_costmap_2d's Costmap2DROS); the launch remaps
``footprint`` to the local costmap's. The global costmap keeps the fixed
polygon, so the planner's paths do not change with the arms.

Subscribes ``/robot_description`` (std_msgs/String, transient local) and
``hand_topics``; publishes ``footprint`` (geometry_msgs/Polygon, in
``base_frame``: Humble's costmap takes a Polygon with no frame and reads it in its
robot_base_frame).

ROS parameters:
  base_frame          the costmap's robot frame
  body_footprint      the body polygon, Nav2's string form "[[x, y], ...]" (m)
  arm_links           URDF links whose boxes widen the footprint
  padding             m added on every side of each link box
  hand_topics         the topics of the spheres round the hands
  unknown_padding     m more on every side of each link box without them
  rate                Hz, how often the footprint is recomputed
  min_change          m; a new polygon is published when a vertex of the hull
                      moves by more than this, and at least once a second
  max_tf_age          s; with an older TF of an arm link nothing is published
"""

import yaml

import numpy as np
import rclpy
from geometry_msgs.msg import Point32, Polygon
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker

from golem_slam.robot_geometry import link_boxes, transform_to_rt

# Corners of the polygon drawn round a hand's sphere.
CIRCLE_POINTS = 12
# s, the longest time between two publishes, for a costmap that starts late.
REPUBLISH_PERIOD = 1.0


def parse_polygon(text):
    """Return Nav2's footprint string "[[x, y], ...]" as an (n, 2) array; raise on a bad one."""
    points = np.asarray(yaml.safe_load(text), dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError(f'not a polygon of at least 3 [x, y] points: {text!r}')
    return points


def convex_hull(points):
    """Return the convex hull of 2D points, counter-clockwise, without repeats."""
    pts = sorted(set(map(tuple, np.round(np.asarray(points, dtype=float), 6))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        """Return the z of (a - o) x (b - o)."""
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def box_corners(lo, hi):
    """Return the 8 corners of the axis-aligned box [lo, hi], as an (8, 3) array."""
    return np.array([[x, y, z] for x in (lo[0], hi[0])
                     for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def footprint(body, arm_points):
    """Return the hull of the body polygon and the arm points' x-y (m, base frame)."""
    if len(arm_points) == 0:
        return convex_hull(body)
    return convex_hull(np.vstack([body, np.asarray(arm_points)[:, :2]]))


def moved(old, new, tolerance):
    """Return whether polygon new differs from old by more than tolerance (m)."""
    if old is None or len(old) != len(new):
        return True
    # Each vertex's distance to the nearest vertex of the other polygon.
    d = np.linalg.norm(old[:, None, :] - new[None, :, :], axis=2)
    return max(d.min(axis=0).max(), d.min(axis=1).max()) > tolerance


def circle(centre, radius):
    """Return a polygon of CIRCLE_POINTS points (x, y) [m] that has the circle inside it."""
    turn = np.arange(CIRCLE_POINTS) * 2.0 * np.pi / CIRCLE_POINTS
    out = radius / np.cos(np.pi / CIRCLE_POINTS)
    return np.asarray(centre)[:2] + out * np.stack([np.cos(turn), np.sin(turn)], axis=1)


class DynamicFootprint(Node):
    """Publish the local costmap's footprint widened by the arms."""

    def __init__(self, **node_kwargs):
        """Declare the parameters, subscribe to the description and the hands, start the timer."""
        super().__init__('dynamic_footprint', **node_kwargs)
        self.base_frame = self.declare_parameter('base_frame', 'base_footprint').value
        self.body = parse_polygon(self.declare_parameter(
            'body_footprint', '[[0.2, 0.2], [0.2, -0.2], [-0.2, -0.2], [-0.2, 0.2]]').value)
        self.arm_links = [n for n in self.declare_parameter('arm_links', ['']).value if n]
        self.padding = self.declare_parameter('padding', 0.05).value
        rate = self.declare_parameter('rate', 5.0).value
        self.min_change = self.declare_parameter('min_change', 0.03).value
        self.max_tf_age = Duration(seconds=self.declare_parameter('max_tf_age', 0.5).value)
        self.hand_topics = [t for t in self.declare_parameter(
            'hand_topics', ['/hand_extent/left', '/hand_extent/right']).value if t]
        self.unknown_padding = self.declare_parameter('unknown_padding', 0.15).value

        self.boxes = None
        # topic -> its last sphere
        self.hands = {}
        self.published = None
        self.last_publish = None
        self.reason = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(
            String, '/robot_description', self._on_description,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        for topic in self.hand_topics:
            self.create_subscription(
                Marker, topic, lambda msg, topic=topic: self.hands.__setitem__(topic, msg), 1)
        self.pub = self.create_publisher(Polygon, 'footprint', 10)
        self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(
            f'footprint from {len(self.arm_links)} arm links, body '
            f'{self.body.tolist()}, hands on {self.hand_topics}')

    def _on_description(self, msg):
        """Build the arm links' boxes from the URDF."""
        try:
            boxes = link_boxes(msg.data, self.padding)
        except (OSError, ValueError, KeyError) as e:
            self.get_logger().error(f'cannot build link boxes from robot_description: {e}')
            return
        missing = [n for n in self.arm_links if n not in boxes]
        if missing:
            self.get_logger().error(
                f'arm links with no collision geometry, left out: {", ".join(missing)}')
        self.boxes = {n: boxes[n] for n in self.arm_links if n in boxes}

    def _place(self, frame):
        """Return `frame`'s (rotation, place) in base_frame; ValueError when not known now."""
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, frame, Time())
        except TransformException:
            raise ValueError(f'no TF {self.base_frame} -> {frame}') from None
        if self.get_clock().now() - Time.from_msg(tf.header.stamp) > self.max_tf_age:
            raise ValueError(f'TF {self.base_frame} -> {frame} older than max_tf_age')
        return transform_to_rt(tf.transform)

    def _arm_points(self):
        """Return points round the arms and hands in base_frame; ValueError when one is missing."""
        if self.boxes is None:
            raise ValueError('no robot_description yet')
        known = all(topic in self.hands for topic in self.hand_topics)
        more = 0.0 if known else self.unknown_padding
        points = [np.empty((0, 2))]
        for link, (lo, hi) in self.boxes.items():
            rot, trans = self._place(link)
            points.append((box_corners(lo - more, hi + more) @ rot.T + trans)[:, :2])
        for hand in list(self.hands.values()):
            _, trans = self._place(hand.header.frame_id)
            points.append(circle(trans, hand.scale.x / 2.0))
        return np.vstack(points)

    def _tick(self):
        """Recompute the footprint and publish it when it moved, or once a second."""
        arms, reason = None, None
        try:
            arms = self._arm_points()
        except ValueError as error:
            reason = str(error)
        if reason != self.reason:
            self.reason = reason
            self.get_logger().info(
                f'no footprint: {reason}' if reason else 'the footprint follows the arms')
        if arms is None:
            return
        polygon = footprint(self.body, arms)
        now = self.get_clock().now()
        due = self.last_publish is None or (
            now - self.last_publish > Duration(seconds=REPUBLISH_PERIOD))
        if not (due or moved(self.published, polygon, self.min_change)):
            return
        msg = Polygon()
        msg.points = [Point32(x=float(x), y=float(y), z=0.0) for x, y in polygon]
        self.pub.publish(msg)
        self.published = polygon
        self.last_publish = now


def main(args=None):
    """Run the dynamic_footprint node."""
    rclpy.init(args=args)
    node = DynamicFootprint()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
