"""Prove that a running safety layer is found, by its publishers on a domain of the tests' own."""

import os
import time
from types import SimpleNamespace

from golem_safety import running_stack
from launch import LaunchContext
import pytest

DOMAIN = '91'       # golem_safety's integration tests'; never 0, the real robots' command bus


@pytest.fixture
def publish(monkeypatch):
    """Return a function that starts a node with a publisher on a topic."""
    import rclpy
    from rclpy.context import Context
    from std_msgs.msg import Bool
    from unitree_hg.msg import LowCmd
    monkeypatch.setitem(os.environ, 'ROS_DOMAIN_ID', DOMAIN)
    context = Context()
    rclpy.init(context=context)
    nodes = []       # a node nobody holds is destroyed

    def start(node_name, topic):
        node = rclpy.create_node(node_name, context=context)
        nodes.append(node)
        node.create_publisher(LowCmd if topic == '/lowcmd' else Bool, topic, 1)

    yield start
    rclpy.shutdown(context=context)


@pytest.mark.parametrize('name, topic', [
    ('safety_node', '/lowcmd'), ('estop_node', '/estop/triggered'),
    ('estop_node', '/estop/plugged_in')])
def test_each_topic_of_a_running_layer_is_found(publish, name, topic):
    """One publisher on any of the three topics is enough, and its node is named."""
    publish(name, topic)
    assert running_stack.other_writers() == {topic: name}


def test_other_topics_are_looked_for_when_named(publish):
    """A caller's own topics replace the safety layer's."""
    publish('safety_node', '/lowcmd')
    publish('mapper', '/a_map')
    assert running_stack.other_writers(topics=('/a_map',)) == {'/a_map': 'mapper'}


def test_a_free_robot_is_looked_at_for_the_whole_time(publish):
    """Other topics don't count, and nothing found is only believed after LOOK_SECONDS."""
    publish('leg_node', '/safety/lowcmd_lower_in')
    start = time.monotonic()
    assert running_stack.other_writers() == {}
    assert time.monotonic() - start >= running_stack.LOOK_SECONDS


def test_the_topics_are_the_shipped_configs():
    """Every shipped config writes the command topic, and the estop topics, looked for here."""
    from pathlib import Path

    from ament_index_python.packages import get_package_share_directory
    import yaml
    shipped = sorted(Path(get_package_share_directory('golem_safety')).glob('config/*/*.yaml'))
    assert shipped
    for path in shipped:
        if path.name.startswith('example'):
            continue
        config = yaml.safe_load(path.read_text())
        named = [config['topics'].get('low_cmd_out', '/lowcmd')]
        estop = config.get('estop') or {}
        named += [estop[key] for key in ('triggered_topic', 'plugged_in_topic') if key in estop]
        assert set(named) <= set(running_stack.TOPICS), path


def test_a_launch_looks_once_and_ends_when_it_finds_one(monkeypatch):
    """A second look of the same launch is skipped; a layer that is found ends the launch."""
    answers = [{}, {'/lowcmd': 'safety_node'}]
    monkeypatch.setattr(running_stack, 'other_writers', lambda: answers.pop(0))
    context = LaunchContext()
    running_stack.refuse_a_second_stack(context)
    running_stack.refuse_a_second_stack(context)
    assert len(answers) == 1
    with pytest.raises(RuntimeError, match='already being driven .*/lowcmd by safety_node'):
        running_stack.refuse_a_second_stack(LaunchContext())


def _writers(*names):
    """Return publisher infos with these node names."""
    return [SimpleNamespace(node_name=name) for name in names]


def test_a_writer_that_is_no_ros_node_is_warned_about_but_not_refused(monkeypatch):
    """Unitree's own writer of /lowcmd is no second stack of ours; beside one of ours it is left out."""
    bare = running_stack._names(_writers('_CREATED_BY_BARE_DDS_APP_', '_NODE_NAME_UNKNOWN_'))
    assert bare == running_stack.NOT_ROS
    assert running_stack._names(_writers('_NODE_NAME_UNKNOWN_', 'safety_node')) == 'safety_node'
    assert running_stack._names([]) == ''
    warnings = []
    monkeypatch.setattr(running_stack, 'get_logger',
                        lambda _: SimpleNamespace(warning=warnings.append))
    monkeypatch.setattr(running_stack, 'other_writers', lambda: {'/lowcmd': bare})
    running_stack.refuse_a_second_stack(LaunchContext())
    assert len(warnings) == 1 and '/lowcmd' in warnings[0]
