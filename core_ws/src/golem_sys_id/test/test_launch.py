"""Test that the real and sim launch files start their own safety layer and refuse a used bag."""

import importlib.util
import os

from golem_safety import running_stack
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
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


def safety_layer(started):
    """Return the name and launch arguments of golem_safety's launch file in `started`."""
    include = next(a for a in started if isinstance(a, IncludeLaunchDescription))
    context = LaunchContext()
    include.launch_description_source.get_launch_description(context)

    def text(value):
        """Return a launch argument's key or value as text."""
        return perform_substitutions(context, normalize_to_list_of_substitutions(value))

    name = os.path.basename(include.launch_description_source.location)
    return name, {text(key): text(value) for key, value in include.launch_arguments}


@pytest.mark.parametrize('name, layer', [
    ('h12_zero_motors.launch.py', 'safety_real.launch.py'),
    ('h12_zero_motors_sim.launch.py', 'safety_sim.launch.py'),
])
def test_the_safety_layer_is_the_platforms(name, layer, tmp_path):
    """SAFETY: the real file runs golem_safety's real layer, the sim file its sim layer."""
    started = actions(load(name), tmp_path)
    included, arguments = safety_layer(started)
    assert included == layer
    # empty is each layer's own box: USB, or the one the sim serves
    assert (arguments['robot'], arguments['estop_serial_port']) == ('h12', '')
    assert arguments['start_delay'] == '3.0'
    assert arguments['config'].endswith('config/h12/zero_torque_full.yaml')
    timer = next(a for a in started if isinstance(a, TimerAction))
    assert isinstance(timer.actions[0], Node)


def test_existing_bag_is_refused(tmp_path):
    """A bag name that already exists stops the launch before any node starts."""
    (tmp_path / 'taken').mkdir()
    description = load('h12_zero_motors.launch.py')
    context = LaunchContext()
    for entity in description.entities:
        if type(entity).__name__ == 'DeclareLaunchArgument':
            context.launch_configurations[entity.name] = entity.default_value[0].text
    context.launch_configurations.update(
        {'record_bag': 'true', 'bag_dir': str(tmp_path), 'bag_name': 'taken'})
    with pytest.raises(RuntimeError, match='already exists'):
        description.entities[-1].execute(context)


@pytest.mark.parametrize('name', [
    'h12_zero_motors.launch.py', 'h12_wrist_step.launch.py', 'h12_joint_excite.launch.py'])
def test_nothing_starts_on_a_robot_that_is_being_driven(name, monkeypatch):
    """SAFETY: the look for a running stack comes before every process, the bag recorder's too."""
    monkeypatch.setattr(running_stack, 'other_writers', lambda: {'/lowcmd': 'safety_node'})
    first = next(entity for entity in load(name).entities
                 if not isinstance(entity, DeclareLaunchArgument))
    with pytest.raises(RuntimeError, match='already being driven'):
        first.execute(LaunchContext())
