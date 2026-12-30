"""Test that the controllers are heard as they publish, on a real node."""

import time

from golem_skills import onboard
import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

# as the controllers publish
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


@pytest.fixture
def graph():
    """Yield (Onboard on a node, a robot node, a function spinning both until a condition)."""
    context = rclpy.Context()
    rclpy.init(context=context, domain_id=97)
    node = rclpy.create_node('skills', context=context)
    robot = rclpy.create_node('robot', context=context)
    executor = MultiThreadedExecutor(num_threads=4, context=context)
    executor.add_node(node)
    executor.add_node(robot)

    def spin_until(done, limit=15.0):
        """Spin until done() or `limit` s; return whether it was done."""
        end = time.monotonic() + limit
        while time.monotonic() < end and not done():
            executor.spin_once(timeout_sec=0.02)
        return done()
    changes = []
    yield onboard.Onboard(node, lambda: changes.append(1)), robot, spin_until
    executor.shutdown()
    node.destroy_node()
    robot.destroy_node()
    rclpy.shutdown(context=context)


def test_what_was_latched_before_is_heard_and_forgotten_with_its_publisher(graph):
    """A late joiner hears the policy and its state; when their node goes, nothing walks."""
    onboard_, robot, spin_until = graph
    pubs = [robot.create_publisher(String, topic, LATCHED)
            for topic in (onboard.POLICY_TOPIC, onboard.STATE_TOPIC)]
    for pub, text in zip(pubs, ('run/agent_1', 'engaged')):
        pub.publish(String(data=text))
    assert spin_until(lambda: onboard_.stack() == ('run/agent_1', 'engaged', None))
    assert onboard.refusal(onboard_.stack()) is None
    for pub in pubs:
        robot.destroy_publisher(pub)
    assert spin_until(lambda: onboard_.stack() == (None, None, None))
    assert 'no controller heard' in onboard.refusal(onboard_.stack())


def test_a_controller_started_again_does_not_walk_until_it_says_so(graph):
    """SAFETY: the state of a node that went does not count for the next, still silent one."""
    onboard_, robot, spin_until = graph
    first = robot.create_publisher(String, onboard.STATE_TOPIC, LATCHED)
    first.publish(String(data='engaged'))
    assert spin_until(lambda: onboard_.stack().state == 'engaged')
    robot.destroy_publisher(first)
    assert spin_until(lambda: not onboard_._last)
    second = robot.create_publisher(String, onboard.STATE_TOPIC, LATCHED)
    assert spin_until(lambda: robot.count_publishers(onboard.STATE_TOPIC) == 1)
    assert onboard_.stack().state is None
    assert onboard.refusal(onboard_.stack()) is not None
    second.publish(String(data='engaged'))
    assert spin_until(lambda: onboard.refusal(onboard_.stack()) is None)


def test_the_last_of_a_burst_of_states_is_kept(graph):
    """SAFETY: a fault right after a walking state is not overwritten by it, nor the reverse."""
    onboard_, robot, spin_until = graph
    pub = robot.create_publisher(String, onboard.STATE_TOPIC, LATCHED)
    assert spin_until(lambda: pub.get_subscription_count() == 1)
    groups = {sub.callback_group for sub in onboard_._subs}
    assert len(groups) == 1
    assert type(groups.pop()).__name__ == 'MutuallyExclusiveCallbackGroup'
    for i in range(20):
        pub.publish(String(data='engaged'))
        pub.publish(String(data=f'fault: {i}'))
        assert spin_until(lambda: onboard_.stack().state == f'fault: {i}')
        assert onboard.refusal(onboard_.stack()) is not None
    pub.publish(String(data='fault: last'))
    pub.publish(String(data='engaged'))
    assert spin_until(lambda: onboard_.stack().state == 'engaged')
    assert onboard.refusal(onboard_.stack()) is None


def test_the_states_are_the_controllers_own():
    """A renamed state, node name or idle word in golem_control fails here, not on the robot."""
    supervisor = pytest.importorskip('golem_control.lifecycle.supervisor')
    lower_node = pytest.importorskip('golem_control.ros.lower_node')
    whole_body_node = pytest.importorskip('golem_control.ros.whole_body_node')
    assert supervisor.Phase.RUNNING.value in onboard.LEG_STATES
    assert onboard.IDLE == lower_node.IDLE
    assert onboard.LOWER_NODE == lower_node.NODE_NAME
    assert onboard.WHOLE_BODY_NODE == whole_body_node.NODE_NAME
