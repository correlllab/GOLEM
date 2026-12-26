"""Test that marl_deploy_node walks to targets that come over ROS topics (walk_target_topic), with the shipped policy.

    ROS_DOMAIN_ID=<not 0> python -m pytest test/test_walk_topics.py

test_heartbeat_gate's rig (a real node, a plant that holds the default pose) and a base that goes where the command says.
Skipped on domain 0 (the real robots' bus). The rule itself: test_walk_target.py.
"""

import math
import os

import numpy as np
import pytest
from geometry_msgs.msg import PoseStamped
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger

from test_heartbeat_gate import Rig

POSE, TARGET = "/test/base_pose", "/test/walk_target"


@pytest.fixture
def rig():
    """Yield an engaged rig whose base moves as commanded and sends its pose 10 times a second."""
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        pytest.skip("publishes /lowstate and /safety/heartbeat: set ROS_DOMAIN_ID to a non-zero domain")
    r = Rig(f"base_pose_topic:={POSE}", f"walk_target_topic:={TARGET}")
    try:
        node, plant = r.node, r.plant
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        r.said, r.place, r.sending = [], np.array([1.0, -2.0, 0.5]), True
        plant.create_subscription(String, "/marl_deploy_node/walk_state", lambda m: r.said.append(m.data), latched)
        poses, r.targets = plant.create_publisher(PoseStamped, POSE, 10), plant.create_publisher(PoseStamped, TARGET, 1)
        r.cancel = plant.create_publisher(Empty, f"{TARGET}/cancel", 1)

        def pose(place):
            m = PoseStamped()
            m.header.stamp, m.header.frame_id = plant.get_clock().now().to_msg(), "odom"
            m.pose.position.x, m.pose.position.y = float(place[0]), float(place[1])
            m.pose.orientation.w, m.pose.orientation.z = math.cos(place[2] / 2), math.sin(place[2] / 2)
            return m
        r.message = pose

        def move():
            v, (c, s) = node.controller.observed_command(), (math.cos(r.place[2]), math.sin(r.place[2]))
            r.place = r.place + 0.02 * np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])
        plant.create_timer(0.02, move)
        plant.create_timer(0.1, lambda: r.sending and poses.publish(pose(r.place)))
        r.pose, node._ramp_min_s, r.beating = node.controller.default.copy(), 0.01, True
        r.spin(10.0, until=lambda: r.states and r.states[-1] == "waiting_confirm")
        node._on_confirm(Trigger.Request(), Trigger.Response())
        r.spin(5.0, until=lambda: node._engaged)
        assert node._engaged
        r.spin(0.5)
        yield r
    finally:
        r.close()


def _go(rig, forward):
    """Send a target forward (m) of the base, and return it with its stamp as ~/walk_state writes it."""
    target = rig.place + [forward * math.cos(rig.place[2]), forward * math.sin(rig.place[2]), 0.0]
    message = rig.message(target)
    rig.targets.publish(message)
    return target, f"{message.header.stamp.sec}.{message.header.stamp.nanosec:09d}"


def test_the_robot_walks_to_a_target_and_says_so(rig):
    """walking, then done, with the target's stamp, and the base stands there."""
    target, stamp = _go(rig, 0.3)
    rig.spin(12.0, until=lambda: rig.said and rig.said[-1].startswith("done"))
    assert rig.said[-1] == f"done {stamp}" and f"walking {stamp}" in rig.said, rig.said
    assert np.linalg.norm((rig.place - target)[:2]) < 0.08


def test_a_cancel_and_a_silent_pose_stop_it(rig):
    """SAFETY: both end in a stand, and no target is taken without a pose to go by."""
    _, stamp = _go(rig, 1.0)
    rig.spin(1.0)
    assert np.linalg.norm(rig.node.controller.observed_command()) > 0.1
    rig.cancel.publish(Empty())
    rig.spin(4.0, until=lambda: rig.said[-1].startswith("stopped"))
    assert rig.said[-2:] == [f"stopping {stamp}", f"stopped {stamp}"]
    _, stamp = _go(rig, 1.0)
    rig.spin(1.0)
    rig.sending = False
    rig.spin(3.0, until=lambda: rig.said[-1].startswith("lost"))
    assert rig.said[-1].startswith(f"lost {stamp} no pose for")
    rig.spin(1.0)
    assert np.linalg.norm(rig.node.controller.observed_command()) < 1e-6
    _, stamp = _go(rig, 1.0)
    rig.spin(1.0)
    assert rig.said[-1].startswith(f"refused {stamp} ")
