"""Test that the real and sim launch files pass safety_node the right sim and clock."""

import importlib.util
import os

from golem_sys_id import zero_motors_launch
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.actions import Node
import pytest

LAUNCH_DIR = os.path.join(os.path.dirname(__file__), '..', 'launch')


def load(name):
    """Return the launch file `name`'s LaunchDescription."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(LAUNCH_DIR, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description()


def actions(description, tmp_path):
    """Return the actions the description starts, with its defaults and the bag under tmp_path."""
    context = LaunchContext()
    for entity in description.entities:
        if type(entity).__name__ == 'DeclareLaunchArgument':
            context.launch_configurations[entity.name] = entity.default_value[0].text
    context.launch_configurations['bag_dir'] = str(tmp_path)
    opaque = description.entities[-1]
    return opaque.execute(context)


def safety_arguments(started):
    """Return the launch arguments of the safety.launch.py include."""
    include = next(a for a in started if isinstance(a, IncludeLaunchDescription))
    context = LaunchContext()

    def text(value):
        """Return a launch argument's key or value as text."""
        return perform_substitutions(context, normalize_to_list_of_substitutions(value))

    return {text(key): text(value) for key, value in include.launch_arguments}


@pytest.mark.parametrize('name, sim', [
    ('h12_zero_motors.launch.py', 'false'),
    ('h12_zero_motors_sim.launch.py', 'true'),
])
def test_safety_node_sim_and_clock(name, sim, tmp_path):
    """The real file runs safety_node with sim and use_sim_time false, the sim file true."""
    started = actions(load(name), tmp_path)
    arguments = safety_arguments(started)
    assert arguments['sim'] == sim
    assert arguments['use_sim_time'] == sim
    assert arguments['use_estop'] == 'true'
    assert arguments['config'].endswith('config/h12/zero_torque_full.yaml')
    timer = next(a for a in started if isinstance(a, TimerAction))
    assert isinstance(timer.actions[0], Node)


@pytest.mark.parametrize('name', ['h12_zero_motors.launch.py', 'h12_zero_motors_sim.launch.py'])
def test_motors_on_at_zero_gains_and_bag_recorded_by_default(name):
    """Both files default to motor_mode 1 (on, every gain and torque 0) and record the bag."""
    defaults = {entity.name: entity.default_value[0].text for entity in load(name).entities
                if type(entity).__name__ == 'DeclareLaunchArgument'}
    assert defaults['motor_mode'] == '1'
    assert defaults['record_bag'] == 'true'


def test_sim_estop_port_follows_the_domain(monkeypatch):
    """The sim's estop box is on port 15700 + ROS_DOMAIN_ID."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '42')
    assert zero_motors_launch.sim_estop_port() == 'socket://127.0.0.1:15742'


def test_existing_bag_is_refused(tmp_path):
    """A bag name that already exists stops the launch before any node starts."""
    (tmp_path / 'taken').mkdir()
    description = load('h12_zero_motors.launch.py')
    context = LaunchContext()
    for entity in description.entities:
        if type(entity).__name__ == 'DeclareLaunchArgument':
            context.launch_configurations[entity.name] = entity.default_value[0].text
    context.launch_configurations.update({'bag_dir': str(tmp_path), 'bag_name': 'taken'})
    with pytest.raises(RuntimeError, match='already exists'):
        description.entities[-1].execute(context)
