"""Test the topic tools' functions against real publishers and readers."""

import threading
import time

from geometry_msgs.msg import PoseStamped
from golem_agent import topics
from golem_agent.goals import Refused
from golem_agent.node import AgentNode
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, String

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
BEST_EFFORT = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)


@pytest.fixture
def pair():
    """Yield (an AgentNode, a node of the robot's that spins on its own thread)."""
    rclpy.init()
    agent, robot = AgentNode(), rclpy.create_node('robot')
    executor = SingleThreadedExecutor()
    executor.add_node(robot)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    yield agent, robot
    executor.shutdown()
    thread.join(5.0)
    for node in (agent, robot):
        node.destroy_node()
    rclpy.try_shutdown()


def _pose(robot):
    """Return a pose stamped now."""
    message = PoseStamped()
    message.header.stamp = robot.get_clock().now().to_msg()
    message.pose.position.x = 0.3
    return message


def test_lists_topics_by_name_or_type(pair):
    """Every topic is there, and a word picks some by name or by type."""
    agent, robot = pair
    robot.create_publisher(PoseStamped, '/robot/hand', 10)
    assert {'/robot/hand', '/safety/heartbeat'} <= set(topics.list_topics(agent))
    for word in ('/robot/ha', 'posestamped'):
        assert topics.list_topics(agent, word)['/robot/hand'] == (
            'geometry_msgs/msg/PoseStamped, 1 publishers, 0 subscribers')
    assert '/robot/hand' not in topics.list_topics(agent, 'laser')
    # the topics under an action are not for a reader
    assert not topics.list_topics(agent, '_action')


def test_names_the_ends_of_a_topic_and_those_that_cannot_match(pair):
    """A reliable reader of a best effort publisher is named as one that gets nothing."""
    agent, robot = pair
    robot.create_publisher(String, '/word', BEST_EFFORT)
    robot.create_subscription(String, '/word', print, 10)
    answer = topics.describe(agent, 'word')
    assert answer['type'] == ['std_msgs/msg/String']
    assert answer['publishers'] == [
        {'node': '/robot', 'reliability': 'best_effort', 'durability': 'volatile'}]
    assert answer['subscribers'][0]['reliability'] == 'reliable'
    assert '/robot gets nothing from /robot' in answer['qos_problems'][0]
    # one that is only read has readers, and no publisher to match
    robot.create_subscription(String, '/unsaid', print, 10)
    unsaid = topics.describe(agent, '/unsaid')
    assert unsaid['publishers'] == [] and len(unsaid['subscribers']) == 1


def test_says_which_topic_was_meant(pair):
    """A wrong name is refused with one like it; a topic without a publisher as that."""
    agent, robot = pair
    robot.create_publisher(String, '/control/words', 10)
    robot.create_subscription(String, '/unsaid', print, 10)
    for call in (topics.describe, lambda *a: topics.rate(*a, 0.2)):
        with pytest.raises(Refused, match='there is /control/words'):
            call(agent, '/control/word')
    with pytest.raises(Refused, match='nobody publishes /unsaid'):
        topics.rate(agent, '/unsaid', 0.2)
    with pytest.raises(Refused, match='name a topic'):
        topics.describe(agent, ' / ')


def test_measures_a_rate(pair):
    """20 Hz is measured as that, with the messages' size and the age of their stamp."""
    agent, robot = pair
    source = robot.create_publisher(PoseStamped, '/hand', 10)
    robot.create_timer(0.05, lambda: source.publish(_pose(robot)))
    answer = topics.rate(agent, '/hand', 1.5)
    assert answer['hz'] == pytest.approx(20.0, rel=0.1)
    assert answer['gap_ms']['median'] == pytest.approx(50.0, abs=10.0)
    assert 1.0 < answer['kbyte_per_s'] < 4.0 and 0.0 <= answer['newest_stamp_age_s'] < 0.3


def test_a_publisher_that_stops_shows_as_a_gap(pair):
    """The silence up to the end of the measurement counts as a gap."""
    agent, robot = pair
    source = robot.create_publisher(PoseStamped, '/hand', 10)
    left = iter(range(20))
    robot.create_timer(
        0.02, lambda: source.publish(_pose(robot)) if next(left, None) is not None else None)
    assert topics.rate(agent, '/hand', 1.5)['gap_ms']['longest'] > 700.0


def test_a_silent_topic_has_no_rate(pair):
    """No message is no error and no rate."""
    agent, robot = pair
    robot.create_publisher(String, '/word', 10)
    answer = topics.rate(agent, '/word', 0.2)
    assert answer['messages'] == 0 and answer['hz'] is None
    with pytest.raises(Refused, match='nothing came from /word'):
        topics.read(agent, '/word', '', 0.2)


def test_reads_a_message_that_was_sent_before(pair):
    """A latched message is read long after it was sent."""
    agent, robot = pair
    robot.create_publisher(String, '/control/state', LATCHED).publish(String(data='running'))
    assert topics.read(agent, '/control/state', '', 2.0)['message'] == {'data': 'running'}


def test_reads_a_field(pair):
    """A field is given by its path, an array's element by its index, and long arrays are cut."""
    agent, robot = pair
    source = robot.create_publisher(JointState, '/joints', LATCHED)
    source.publish(JointState(name=['knee'], position=[0.5 * i for i in range(100)]))

    def read(field):
        """Return the field of the latched message."""
        return topics.read(agent, '/joints', field, 2.0)['message']

    assert read('position.3') == 1.5 and read('name.0') == 'knee'
    assert read('header.stamp') == {'sec': 0, 'nanosec': 0}
    assert len(read('position')) == topics.ARRAY_MAX + 1
    assert read('position')[-1] == '... 100 in all'
    for field, why in (('__class__', 'it has header'), ('position.100', 'no index'),
                       ('position.-1', 'no index'), ('position.0.real', 'nothing is below')):
        with pytest.raises(Refused, match=why):
            read(field)


def test_names_the_fields_of_a_message_that_is_too_long(pair, monkeypatch):
    """A message too long for one answer is refused with the fields to choose from."""
    agent, robot = pair
    monkeypatch.setattr(topics, 'MESSAGE_MAX', 50)
    robot.create_publisher(Float32MultiArray, '/many', LATCHED).publish(
        Float32MultiArray(data=[1.0] * 40))
    with pytest.raises(Refused, match='layout, data'):
        topics.read(agent, '/many', '', 2.0)


@pytest.mark.parametrize('topic', ['/sim/ground_truth', 'robocasa/success', '/odom'])
def test_does_not_read_out_what_only_a_simulator_knows(pair, topic):
    """The scene's truth, the task's success and the true base pose are refused."""
    agent, robot = pair
    robot.create_publisher(String, topic, LATCHED).publish(String(data='the answer'))
    with pytest.raises(Refused, match='only the simulator'):
        topics.read(agent, topic, '', 0.5)


def test_listens_alone_without_publishing_or_holding_anybody_up(pair):
    """A listener is one best effort reader that publishes nothing and leaves nothing behind."""
    agent, robot = pair
    source = robot.create_publisher(PoseStamped, '/hand', 10)
    robot.create_timer(0.02, lambda: source.publish(_pose(robot)))
    thread = threading.Thread(target=topics.rate, args=(agent, '/hand', 1.0))
    thread.start()
    time.sleep(0.5)
    reader, = robot.get_subscriptions_info_by_topic('/hand')
    published = dict(robot.get_publisher_names_and_types_by_node('agent_listener', '/'))
    with pytest.raises(Refused, match='another call'):
        topics.rate(agent, '/hand', 0.2)
    thread.join(5.0)
    assert reader.node_name == 'agent_listener'
    assert reader.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT
    # every rclpy node has this one, for its own parameters
    assert set(published) <= {'/parameter_events'}
    assert robot.get_subscriptions_info_by_topic('/hand') == []
    assert topics.rate(agent, '/hand', 0.3)['messages'] > 0
