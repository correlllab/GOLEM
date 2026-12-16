"""Test that the wrist_step and joint_excite launches shut down when their node exits."""

import importlib.util
import os
import shutil
import subprocess
import sys
import time

from launch import LaunchContext
from launch.actions import EmitEvent, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.events.process import ProcessExited
import pytest

HERE = os.path.dirname(__file__)
LAUNCH_DIR = os.path.join(HERE, '..', 'launch')
# A ROS domain of its own, never 0 (the real robots' bus): the end-to-end runs start
# golem_safety's safety_node against a fake /lowstate.
TEST_DOMAIN = '93'
FAKE_LOWSTATE = """
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_hg.msg import LowState

rclpy.init()
node = Node('fake_lowstate')
publisher = node.create_publisher(LowState, '/lowstate', QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
msg = LowState()
msg.mode_machine = 6


def tick():
    msg.tick = (msg.tick + 5) % (1 << 32)
    publisher.publish(msg)


node.create_timer(0.005, tick)
rclpy.spin(node)
"""
CASES = {
    'h12_wrist_step.launch.py': ['joint:=right_wrist_pitch_joint', 'hold_s:=0.3', 'cycles:=1'],
    'h12_joint_excite.launch.py': ['joint:=right_elbow_joint', 'mode:=step', 'kp:=20.0',
                                   'kd:=0.5', 'hold_s:=0.3', 'cycles:=1'],
}


def load(name):
    """Return the launch file `name`'s LaunchDescription."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(LAUNCH_DIR, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description()


def started_actions(name, tmp_path, joint):
    """Return the actions the launch file starts, with its defaults and joint."""
    description = load(name)
    context = LaunchContext()
    for entity in description.entities:
        if type(entity).__name__ == 'DeclareLaunchArgument':
            default = entity.default_value
            context.launch_configurations[entity.name] = default[0].text if default else ''
    context.launch_configurations.update({'joint': joint, 'bag_dir': str(tmp_path)})
    return description.entities[-1].execute(context)


@pytest.mark.parametrize('name, joint', [
    ('h12_wrist_step.launch.py', 'right_wrist_pitch_joint'),
    ('h12_wrist_step_sim.launch.py', 'right_wrist_pitch_joint'),
    ('h12_joint_excite.launch.py', 'right_elbow_joint'),
    ('h12_joint_excite_sim.launch.py', 'right_elbow_joint'),
])
def test_the_node_exiting_shuts_the_launch_down(name, joint, tmp_path):
    """The launch registers a handler: when its delayed node exits, it emits Shutdown."""
    started = started_actions(name, tmp_path, joint)
    node = next(a for a in started if isinstance(a, TimerAction)).actions[0]
    handler = next(a for a in started if isinstance(a, RegisterEventHandler)).event_handler
    assert isinstance(handler, OnProcessExit)
    emits = [e for e in handler.describe()[1] if isinstance(e, EmitEvent)]
    assert emits and isinstance(emits[0].event, Shutdown)

    def exited(action):
        """Return a process-exit event of action."""
        return ProcessExited(action=action, name='x', cmd=['x'], cwd=None, env=None, pid=1,
                             returncode=0)

    assert handler.matches(exited(node))                       # the delayed node's exit
    assert not handler.matches(exited(started[0]))             # not another process's


@pytest.mark.skipif(shutil.which('ros2') is None, reason='needs the ros2 command')
@pytest.mark.parametrize('name', sorted(CASES))
def test_launch_exits_by_itself_and_closes_its_bag(name, tmp_path):
    """Against a fake /lowstate, the launch ends on its own and the bag has metadata.yaml."""
    env = dict(os.environ, ROS_DOMAIN_ID=TEST_DOMAIN)
    assert env['ROS_DOMAIN_ID'] != '0'
    fake = subprocess.Popen([sys.executable, '-c', FAKE_LOWSTATE], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.0)
        launch = subprocess.run(
            ['ros2', 'launch', 'golem_sys_id', name, *CASES[name], f'bag_dir:={tmp_path}',
             'bag_name:=run', 'safety_delay:=0.0', 'step_delay:=2.0'],
            env=env, capture_output=True, text=True, timeout=90)
    finally:
        fake.terminate()
        fake.wait(timeout=10)
    log = launch.stdout + launch.stderr
    assert 'done, zero command sent' in log, log[-3000:]
    assert 'exited: shutting the launch down' in log, log[-3000:]
    assert (tmp_path / 'run' / 'metadata.yaml').exists(), sorted(os.listdir(tmp_path / 'run'))
