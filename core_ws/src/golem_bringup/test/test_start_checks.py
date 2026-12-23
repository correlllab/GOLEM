"""Test what start_checks says of the robot's clock, the arm planner and the cameras."""

import importlib.util
import os
import time

from ament_index_python.packages import get_package_share_directory
from golem_bringup import start_checks
from launch import LaunchContext
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest
import rclpy
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, JointState


@pytest.mark.parametrize('delays, fault, words', [
    ([0.004, 0.006, 0.5], '', 'agree'),
    ([-0.47, -0.48, -0.46], 'ahead of', '0.47 s ahead of'),
    ([0.31, 0.30, 0.32], 'behind', '0.31 s behind'),
    ([], 'unknown', 'not checked'),
])
def test_the_clock_is_judged_by_the_usual_delay(delays, fault, words):
    """One late message is no clock error; a lasting offset is named with its side."""
    got, text = start_checks.clock_report(delays)
    assert got == fault
    assert words in text


@pytest.mark.parametrize('camera, colour, depth, fault, words', [
    ('head', 14.8, 14.6, '', 'delivers'),
    ('left_hand', 29.0, 0.0, 'silent aligned depth', 'no aligned depth'),
    ('right_hand', 0.0, 0.0, 'silent colour aligned depth', 'no colour and no aligned'),
    ('left_hand', 15.0, 30.0, 'slow', 'only colour 15 Hz of 30'),
])
def test_the_silent_or_slow_stream_is_named(camera, colour, depth, fault, words):
    """Each camera is held to its own rate, and what is wrong is named."""
    got, text = start_checks.camera_report(camera, {'colour': colour, 'aligned depth': depth})
    assert got == fault
    assert camera in text and words in text


@pytest.mark.parametrize('expected, fault', [(True, 'lost'), (False, start_checks.OFF)])
def test_a_camera_nothing_publishes_for_is_lost_only_when_expected(expected, fault):
    """A camera that should be there is told from one that may be off on purpose."""
    got, text = start_checks.camera_report(
        'left_hand', {'colour': 0.0, 'aligned depth': 0.0}, driven=False, expected=expected)
    assert got == fault
    assert 'nothing publishes' in text


@pytest.mark.parametrize('launch_file', ['h12_headcamera', 'h12_hand_cameras'])
def test_the_rates_are_those_cl_realsense_asks_for(launch_file):
    """CAMERAS holds the colour profile's frames per second of each camera's launch file."""
    path = os.path.join(get_package_share_directory('cl_realsense'), 'launch',
                        f'{launch_file}.launch.py')
    spec = importlib.util.spec_from_file_location(launch_file, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = LaunchContext()
    context.launch_configurations['head_pointcloud'] = 'true'
    rates = {}
    for node in module.generate_launch_description().entities:
        if isinstance(node, Node) and node.node_package == 'realsense2_camera':
            (params,) = evaluate_parameters(context, node._Node__parameters)
            (profile,) = [v for k, v in params.items() if k.endswith('color_profile')]
            rates[params['camera_name']] = float(profile.split('x')[2])
    assert rates
    assert rates == {name: start_checks.CAMERAS[name] for name in rates}


@pytest.fixture
def graph(monkeypatch):
    """Return (the node, a robot node, a function spinning both), waiting no start time."""
    monkeypatch.setattr(start_checks, 'START_SEC', 0.0)
    context = rclpy.Context()
    rclpy.init(context=context)
    node = start_checks.StartChecks(context=context)
    robot = rclpy.create_node('robot', context=context)
    executor = rclpy.executors.SingleThreadedExecutor(context=context)
    executor.add_node(node)
    executor.add_node(robot)

    def spin_until(done, limit=15.0):
        """Run both nodes until done() or `limit` s; return whether it was done."""
        end = time.monotonic() + limit
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=0.02)
            if done():
                return True
        return False
    yield node, robot, spin_until
    executor.shutdown()
    node.destroy_node()
    robot.destroy_node()
    rclpy.shutdown(context=context)


def test_it_measures_what_arrives(graph):
    """A clock 0.48 s ahead and a head camera without depth are read from their topics."""
    node, robot, spin_until = graph
    joints = robot.create_publisher(JointState, '/joint_states', 10)
    # best effort, as the cameras publish: a reliable subscription would get nothing
    colour = robot.create_publisher(CameraInfo, '/realsense/head/color/camera_info',
                                    qos_profile_sensor_data)

    def send():
        """Publish one of each, stamped by a clock that runs ahead."""
        msg = JointState()
        msg.header.stamp = (robot.get_clock().now() + Duration(seconds=0.48)).to_msg()
        joints.publish(msg)
        colour.publish(CameraInfo())
    robot.create_timer(1.0 / 30.0, send)
    key = ('head', 'colour')
    assert spin_until(lambda: node._counts[key] > 0 and node._delays)
    node.reports()
    assert spin_until(lambda: node._counts[key] >= 30)
    found = node.reports()
    assert found['clock'][0] == 'ahead of'
    # colour counts as delivered or slow with the load on this machine, never as silent
    assert found['head'][0] == 'silent aligned depth'
    assert found['planner'][0] == 'missing'
    assert found['left_hand'][0] == start_checks.OFF
    # the next look counts afresh: what stopped since is silent, not remembered
    found = node.reports()
    assert found['clock'][0] == 'unknown'
    assert found['head'][0] == 'silent colour aligned depth'


def test_a_camera_that_goes_away_is_lost(graph):
    """The head is always expected; a hand camera is once it has published."""
    node, robot, spin_until = graph
    topic = '/realsense/left_hand/color/camera_info'
    assert node.reports()['head'][0] == 'lost'
    assert node.reports()['left_hand'][0] == start_checks.OFF
    hand = robot.create_publisher(CameraInfo, topic, qos_profile_sensor_data)
    assert spin_until(lambda: node.count_publishers(topic) == 1)
    assert node.reports()['left_hand'][0] == 'silent colour aligned depth'
    robot.destroy_publisher(hand)
    assert spin_until(lambda: node.count_publishers(topic) == 0)
    assert node.reports()['left_hand'][0] == 'lost'


@pytest.fixture
def said(graph, monkeypatch):
    """Return (look, lines): look(fault) is one look that finds `fault`; lines is what it said."""
    node, _, _ = graph
    lines = []
    logger = type('Log', (), {'info': lambda _, text: lines.append(('info', text)),
                              'warning': lambda _, text: lines.append(('warning', text))})()
    monkeypatch.setattr(node, 'get_logger', lambda: logger)

    def look(fault):
        """Look once, finding `fault`."""
        monkeypatch.setattr(node, 'reports', lambda: {'item': (fault, fault or 'fine')})
        node.look()
    return look, lines


def test_a_fault_is_said_when_it_starts_changes_and_clears(said):
    """Two looks must agree; the terminal then shows each change, not one line per look."""
    look, lines = said
    look('gone')
    assert lines == []
    for fault in ('gone', 'gone', 'late', 'late', 'late', '', '', ''):
        look(fault)
    assert lines == [('warning', 'start check: gone'), ('warning', 'start check: late'),
                     ('info', 'start check: fine')]


def test_faults_that_alternate_are_said_once(said):
    """Two different faults in a row are a fault, but not one line per look."""
    look, lines = said
    for fault in ('slow', 'silent', 'slow', 'silent', 'slow'):
        look(fault)
    assert lines == [('warning', 'start check: silent')]


def test_a_single_bad_look_is_no_fault(said):
    """One look that finds a fault between good ones says nothing."""
    look, lines = said
    for fault in ('', '', 'slow', '', '', 'slow', ''):
        look(fault)
    assert lines == [('info', 'start check: fine')]


def test_only_a_lasting_fault_is_repeated(said, monkeypatch):
    """REMIND_SEC repeats what is wrong, but not a camera left off or an item that is fine."""
    look, lines = said
    monkeypatch.setattr(start_checks, 'REMIND_SEC', 0.0)
    for fault in ('gone', 'gone', 'gone', '', '', '', start_checks.OFF, start_checks.OFF,
                  start_checks.OFF):
        look(fault)
    assert [text for _, text in lines] == [
        'start check: gone', 'start check: gone', 'start check: fine', 'start check: off']


def test_nothing_is_missing_while_the_robot_still_starts(said, monkeypatch):
    """Within START_SEC a silent item is not reported."""
    look, lines = said
    monkeypatch.setattr(start_checks, 'START_SEC', 1000.0)
    look('gone')
    look('gone')
    assert lines == []
