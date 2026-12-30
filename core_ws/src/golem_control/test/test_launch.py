"""Check launch/lower_control.launch.py arguments, safety refusals and node startup."""

import importlib.util
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from golem_control.lifecycle.launch_check import lower_control_refusal
from launch import LaunchContext
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest
import yaml

LAUNCH_FILE = Path(__file__).resolve().parents[1] / 'launch' / 'lower_control.launch.py'
ARGUMENTS = {
    'robot',
    'config',
    'policy',
    'sim',
    'start_position_verified',
    'use_sim_time',
    'start_delay',
}
REFUSED = '^golem_control: not starting: '


@pytest.fixture(autouse=True)
def sim_domain(monkeypatch):
    """Run each launch test on a simulation ROS domain."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '97')


def _description():
    """Load launch description from lower_control.launch.py."""
    spec = importlib.util.spec_from_file_location('lower_control_launch', LAUNCH_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description()


def _declared(description):
    """Return {name: DeclareLaunchArgument}."""
    return {
        entity.name: entity
        for entity in description.entities
        if isinstance(entity, DeclareLaunchArgument)
    }


def _text(context, value):
    """Resolve substitution value to text."""
    return perform_substitutions(context, normalize_to_list_of_substitutions(value))


def _launch(**args):
    """Execute launch OpaqueFunctions in order with args over defaults."""
    description = _description()
    context = LaunchContext()
    for name, argument in _declared(description).items():
        if argument.default_value is not None:
            context.launch_configurations[name] = _text(context, argument.default_value)
    context.launch_configurations.update(args)
    started = []
    for entity in description.entities:
        if isinstance(entity, OpaqueFunction):
            started += entity.execute(context) or []
    return started, context


def _real_config(tmp_path, name, **changes):
    """Write a modified copy of h12/real.yaml."""
    source = os.path.join(
        get_package_share_directory('golem_control'), 'config', 'h12', 'real.yaml'
    )
    with open(source, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    for section, values in changes.items():
        raw[section].update(values)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def test_arguments_and_required_defaults():
    """Every launch argument is documented; robot, config and sim are required."""
    declared = _declared(_description())
    assert set(declared) == ARGUMENTS
    for name, argument in declared.items():
        assert argument.description and argument.description != 'no description given', name
    for name in ('robot', 'config', 'sim'):
        assert declared[name].default_value is None, name


@pytest.mark.parametrize('robot', ['h12', 'g1'])
@pytest.mark.parametrize('config, sim', [('real', 'true'), ('sim', 'false')])
def test_refuses_sim_mismatch(robot, config, sim):
    """Mismatched sim flag and run config are refused before starting any node."""
    with pytest.raises(RuntimeError, match=REFUSED + f"run config '{config}' is for "):
        _launch(robot=robot, config=config, sim=sim)


def test_refuses_real_without_confirm_or_with_band_or_unverified(tmp_path):
    """SAFETY: real launches require wait_for_confirm, band.release false, and verified start."""
    no_confirm = _real_config(tmp_path, 'no_confirm.yaml', startup={'wait_for_confirm': False})
    with pytest.raises(RuntimeError, match=REFUSED + '.*startup.wait_for_confirm false'):
        _launch(robot='h12', config=no_confirm, sim='false')
    band = _real_config(tmp_path, 'band.yaml', band={'release': True})
    with pytest.raises(RuntimeError, match=REFUSED + '.*band.release true'):
        _launch(robot='h12', config=band, sim='false')
    with pytest.raises(RuntimeError, match=REFUSED + '.*start_position_verified:=true'):
        _launch(robot='h12', config='real', sim='false')


@pytest.mark.parametrize('domain', ['0', '', None])
def test_refuses_sim_config_on_domain_0(domain, monkeypatch):
    """SAFETY: domain 0 refuses simulator run configs."""
    if domain is None:
        monkeypatch.delenv('ROS_DOMAIN_ID')
    else:
        monkeypatch.setenv('ROS_DOMAIN_ID', domain)
    for robot in ('h12', 'g1'):
        with pytest.raises(RuntimeError, match=REFUSED + ".*ROS domain 0 is the real robots' bus"):
            _launch(robot=robot, config='sim', sim='true')
        assert 'domain 0' in lower_control_refusal(robot, 'sim', '', None, 0)
        assert lower_control_refusal(robot, 'sim', '', None, 97) is None


@pytest.mark.parametrize('robot, config, sim, policy', [
    ('h12', 'sim', 'true', 'almi'),
    ('h12', 'real', 'false', 'fame'),
    ('g1', 'sim', 'true', ''),
])
def test_launch_starts_lower_control_node(robot, config, sim, policy):
    """Valid launches return TimerAction wrapping golem_control's lower_control_node."""
    started, context = _launch(
        robot=robot,
        config=config,
        sim=sim,
        policy=policy,
        start_position_verified='true',
        use_sim_time=sim,
        start_delay='2.0',
    )
    (timer,) = started
    assert isinstance(timer, TimerAction)
    assert timer.period == 2.0
    (node,) = timer.actions
    assert isinstance(node, Node)
    assert (node.node_package, node.node_executable) == ('golem_control', 'lower_control_node')
    parameters = {}
    for params in evaluate_parameters(context, node._Node__parameters):
        parameters.update(params)
    assert parameters == {
        'robot': robot,
        'config': config,
        'policy': policy,
        'use_sim_time': sim == 'true',
    }


def _split_includes(**args):
    """Run split_control.launch.py's checks; return the files it includes, in order."""
    spec = importlib.util.spec_from_file_location(
        'split_control_launch', LAUNCH_FILE.with_name('split_control.launch.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = LaunchContext()
    context.launch_configurations.update(
        {'policy': '', 'start_position_verified': 'false', **args})
    included = []
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, OpaqueFunction):
            assert not included, 'a check after the first include'
            entity.execute(context)
        elif isinstance(entity, IncludeLaunchDescription):
            entity.launch_description_source.get_launch_description(context)
            included.append(Path(entity.launch_description_source.location).name)
    return included


@pytest.mark.parametrize('lower, sim, reason', [
    ('real', 'true', "run config 'real' is for the real robot"),
    ('real', 'false', 'on a real robot the legs move'),
])
def test_split_control_refuses_the_legs_before_any_arm_node(lower, sim, reason):
    """SAFETY: refused legs start no arm node, whose include comes after both checks."""
    with pytest.raises(RuntimeError, match=REFUSED + reason):
        _split_includes(robot='h12', lower_config=lower, sim=sim)


def test_split_control_starts_the_arms_then_the_legs():
    """Permitted runs include the arm controller, then the leg controller."""
    assert _split_includes(robot='h12', lower_config='sim', sim='true') == [
        'upper_control.launch.py', 'lower_control.launch.py']


@pytest.mark.parametrize('name, required', [
    ('upper_control.launch.py', ('robot', 'config', 'safety_config', 'sim')),
    ('split_control.launch.py', ('robot', 'upper_config', 'safety_config', 'lower_config', 'sim')),
])
def test_the_pairing_check_cannot_be_skipped(name, required):
    """SAFETY: safety_config and sim have no default, which would skip the pairing check."""
    spec = importlib.util.spec_from_file_location('launch_file', LAUNCH_FILE.with_name(name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    declared = _declared(module.generate_launch_description())
    for argument in required:
        assert declared[argument].default_value is None, argument
