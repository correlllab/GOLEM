"""
Have the whole-body policy's node walk the base to a place instead of following velocities.

lmg_deploy's marl_deploy_node takes a pose of base_footprint in odom and makes the velocities
itself, at every policy step, from the base poses it is sent. It says how the walk goes on a
latched topic, each time with the target's own stamp, so what it said of an earlier target never
counts. It never gives up on a target it does not reach: the sender watches the way and cancels.
"""

import math
import threading

from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Empty, String
from tf2_ros import TransformException

STATE_TOPIC = '/marl_deploy_node/walk_state'
# the node's words: on the way; at the target, where it may still correct or takes no more steps;
# after a cancel until it takes no more steps, and then
WALKING, STOPPING, STOPPED = 'walking', 'stopping', 'stopped'
THERE = ('there', 'done')
# those of a walk that failed: no poses, away from the target, not taken (then the target before it
# stays in force until a cancel)
LOST, STRAYED, REFUSED = 'lost', 'strayed', 'refused'


def way_off(start, target, pose):
    """
    Return (past, beside): m `pose` is past `target`, and m it is off the line between the two.

    All (x, y, yaw) in one frame. Past is along `target`'s heading, negative before it; beside is
    the distance to the nearest point of the line from `start` to `target`.
    """
    past = ((pose[0] - target[0]) * math.cos(target[2])
            + (pose[1] - target[1]) * math.sin(target[2]))
    wx, wy = target[0] - start[0], target[1] - start[1]
    length = wx * wx + wy * wy
    share = 0.0 if length <= 0.0 else min(1.0, max(0.0, (
        (pose[0] - start[0]) * wx + (pose[1] - start[1]) * wy) / length))
    return past, math.hypot(pose[0] - start[0] - share * wx, pose[1] - start[1] - share * wy)


class WalkTarget:
    """Send the node one target at a time and the base poses, and keep what it says of the last."""

    def __init__(self, node, target_topic, pose_topic, frame, child):
        """Create the publishers and the state's subscriber; the poses are `frame` -> `child`."""
        self.topics = (target_topic, pose_topic)
        self._node, self._frame, self._child = node, frame, child
        self._lock = threading.Lock()
        # the last target's stamp as the node writes it, and what it said of it: (word, why)
        self._stamp, self._said = None, (None, '')
        # ns, the stamps of the last target and the last pose
        self._target_ns = self._pose_ns = 0
        self._target_pub = node.create_publisher(PoseStamped, target_topic, QoSProfile(depth=1))
        self._cancel_pub = node.create_publisher(Empty, f'{target_topic}/cancel',
                                                 QoSProfile(depth=1))
        self._pose_pub = node.create_publisher(PoseStamped, pose_topic, QoSProfile(depth=1))
        # its own group: heard while the skill's own callback waits
        self._sub = node.create_subscription(
            String, STATE_TOPIC, self._on_state,
            QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE),
            callback_group=MutuallyExclusiveCallbackGroup())

    def _on_state(self, msg):
        """Keep '<word> <stamp> <why>' when the stamp is the last target's."""
        word, stamp, why = (msg.data.split(' ', 2) + ['', ''])[:3]
        with self._lock:
            if stamp and stamp == self._stamp:
                self._said = (word, why)

    def taken(self):
        """Return whether a node listens for targets, for their cancel and for the poses."""
        return all(pub.get_subscription_count() > 0
                   for pub in (self._target_pub, self._cancel_pub, self._pose_pub))

    def send_pose(self):
        """Send the newest base pose with its own stamp, once; nothing without one."""
        try:
            tf = self._node.tf_buffer.lookup_transform(self._frame, self._child, Time())
        except TransformException:
            return
        stamp = Time.from_msg(tf.header.stamp).nanoseconds
        if stamp <= self._pose_ns:
            return
        self._pose_ns = stamp
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = tf.header.stamp, self._frame
        t = tf.transform.translation
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = t.x, t.y, t.z
        msg.pose.orientation = tf.transform.rotation
        self._pose_pub.publish(msg)

    def send(self, target):
        """Send `target` (x, y m, yaw rad); state() is about it from now on."""
        msg = PoseStamped()
        # two targets of one clock tick must not share a stamp
        self._target_ns = max(self._node.get_clock().now().nanoseconds, self._target_ns + 1)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(self._target_ns, 10 ** 9)
        msg.header.frame_id = self._frame
        msg.pose.position.x, msg.pose.position.y = float(target[0]), float(target[1])
        msg.pose.orientation.z = math.sin(0.5 * target[2])
        msg.pose.orientation.w = math.cos(0.5 * target[2])
        with self._lock:
            self._stamp = f'{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}'
            self._said = (None, '')
        self._target_pub.publish(msg)

    def state(self):
        """Return the node's last (word, why) on the last target; the word None before any."""
        with self._lock:
            return self._said

    def cancel(self):
        """Have the node give the target up and brake; without one it does nothing."""
        self._cancel_pub.publish(Empty())
