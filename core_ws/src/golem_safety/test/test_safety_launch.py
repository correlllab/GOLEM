"""
Test the nodes safety_sim.launch.py and safety_real.launch.py start, for each robot.

The launch files are the installed ones, walked as ros2 launch runs them; no node starts.
"""

import importlib.util
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from golem_safety import running_stack, safety_layer
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest
import yaml

SHARE = Path(get_package_share_directory('golem_safety'))
SIM, REAL = 'safety_sim.launch.py', 'safety_real.launch.py'
ROBOTS = sorted(path.stem for path in (SHARE / 'robots').glob('*.yaml'))


@pytest.fixture(autouse=True)
def no_other_stack(monkeypatch):
    """Find no running stack: these tests are about what the files start on a free robot."""
    monkeypatch.setattr(running_stack, 'other_writers', dict)


def _description(launch_file):
    """Return the LaunchDescription of an installed launch file."""
    spec = importlib.util.spec_from_file_location(
        launch_file.split('.')[0], SHARE / 'launch' / launch_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description()


def _declared(launch_file):
    """Return {name: DeclareLaunchArgument} of a launch file."""
    return {entity.name: entity for entity in _description(launch_file).entities
            if isinstance(entity, DeclareLaunchArgument)}


def _started(launch_file, **args):
    """Return [(package, executable, name, delay, parameters)] the file starts, in order."""
    context = LaunchContext()
    for name, argument in _declared(launch_file).items():
        if argument.default_value is not None:
            context.launch_configurations[name] = perform_substitutions(
                context, argument.default_value)
    context.launch_configurations.update(args)
    started = []

    def walk(entities, delay):
        """Record each Node under entities, with its total TimerAction delay."""
        for entity in entities:
            if isinstance(entity, Node):
                parameters = {}
                for params in evaluate_parameters(context, entity._Node__parameters):
                    parameters.update(params)
                started.append((entity.node_package, entity.node_executable,
                                entity._Node__node_name, delay, parameters))
            elif isinstance(entity, TimerAction):
                walk(entity.actions, delay + float(entity.period))
            else:
                walk(entity.visit(context) or [], delay)

    walk(_description(launch_file).entities, 0.0)
    return started


@pytest.mark.parametrize('launch_file', [SIM, REAL])
def test_the_files_cannot_be_mixed_up(launch_file):
    """SAFETY: neither file takes sim, the clock or the use of the estop as an argument."""
    declared = _declared(launch_file)
    assert set(declared) == {'robot', 'config', 'estop_serial_port', 'start_delay'}
    assert declared['robot'].default_value is None
    assert declared['config'].default_value is None


@pytest.mark.parametrize('launch_file, sim, port', [
    (SIM, True, 'socket://127.0.0.1:15707'), (REAL, False, '')])
def test_the_h12_starts_its_estop_box_then_safety_node(launch_file, sim, port, monkeypatch):
    """
    SAFETY: the H1-2's layer is estop_node at once and a safety_node that obeys it, later.

    Beside them runs the node that reports the wrench on each hand.

    An empty estop_serial_port is the sim's box in the sim, never a USB one, and the USB box
    on the real robot. The sim's estop_node keeps off its raw DDS topic, which is always on
    domain 0, the real robot's bus.
    """
    monkeypatch.setenv('ROS_DOMAIN_ID', '7')
    estop, wrench, safety = _started(launch_file, robot='h12', config='relax_safety_split',
                             start_delay='2.5')
    assert estop == ('estop', 'estop_node', 'estop_node', 0.0,
                     {'use_sim_time': sim, 'serial_port': port,
                      'raw_dds_enabled': not sim})
    assert wrench == ('golem_safety', 'hand_wrench_node.py', 'hand_wrench_node', 0.0,
                      {'robot': 'h12', 'use_sim_time': sim})
    assert safety == ('golem_safety', 'safety_node', 'safety_node', 2.5, {
        'robot': 'h12', 'config': 'relax_safety_split', 'sim': sim, 'use_estop': True,
        'use_sim_time': sim})
    given, *_ = _started(launch_file, robot='h12', config='x', estop_serial_port='/dev/ttyACM3')
    assert given[4]['serial_port'] == '/dev/ttyACM3'


@pytest.mark.parametrize('launch_file, sim', [(SIM, True), (REAL, False)])
def test_the_g1_starts_safety_node_alone(launch_file, sim):
    """The G1 has no estop box and no wrench config: no estop_node, and use_estop false."""
    (safety,) = _started(launch_file, robot='g1', config='split', start_delay='0.0')
    assert safety == ('golem_safety', 'safety_node', 'safety_node', 0.0, {
        'robot': 'g1', 'config': 'split', 'sim': sim, 'use_estop': False, 'use_sim_time': sim})


@pytest.mark.parametrize('launch_file, robot, around', [
    (REAL, 'h12', {'sim': 'true'}), (SIM, 'h12', {'sim': 'false'}),
    (REAL, 'g1', {'sim': 'true'}), (REAL, 'g1', {'use_sim_time': 'true'}),
    (REAL, 'h12', {'use_estop': 'false'}), (SIM, 'g1', {'use_estop': 'true'})])
def test_a_contradicting_argument_is_refused(launch_file, robot, around):
    """SAFETY: an argument neither file declares, which ros2 launch lets through, is refused."""
    with pytest.raises(RuntimeError, match=f'{launch_file} is not starting: {next(iter(around))}'):
        _started(launch_file, robot=robot, config='x', **around)


def test_agreeing_arguments_pass():
    """A bringup's own sim and use_sim_time pass, and a sim's nodes may be on the wall clock."""
    real = _started(REAL, robot='h12', config='x')
    assert _started(REAL, robot='h12', config='x', sim='false', use_sim_time='false') == real
    sim = _started(SIM, robot='h12', config='x')
    for clock in ('true', 'false'):
        assert _started(SIM, robot='h12', config='x', sim='true', use_sim_time=clock) == sim


@pytest.mark.parametrize('launch_file', [SIM, REAL])
def test_every_robot_with_a_profile_has_a_layer(launch_file):
    """The files start each robot in robots/ and refuse any other before a node starts."""
    assert ROBOTS == ['g1', 'h12']
    for robot in ROBOTS:
        assert _started(launch_file, robot=robot, config='x')[-1][1] == 'safety_node'
    with pytest.raises(RuntimeError, match='no robot "h1"'):
        _started(launch_file, robot='h1', config='x')


@pytest.mark.parametrize('text', ['', 'estop_box: true\n',
                                  'estop_box: "true"\nhand_wrench: true\n',
                                  'estop_box: true\nhand_wrench: true\nother: true\n'])
def test_a_wrong_layer_file_is_refused(text, tmp_path, monkeypatch):
    """SAFETY: a missing, misspelt or non-boolean key stops the launch, never the estop alone."""
    (tmp_path / 'layers').mkdir()
    (tmp_path / 'layers' / 'h12.yaml').write_text(text)
    monkeypatch.setattr(safety_layer, 'get_package_share_directory', lambda _: str(tmp_path))
    with pytest.raises(RuntimeError, match='layers/h12.yaml must give estop_box'):
        safety_layer.load_layer('h12')


def test_the_example_layer_names_every_key():
    """config/example.layer.yaml documents exactly the keys a layer file has."""
    example = yaml.safe_load((SHARE / 'config' / 'example.layer.yaml').read_text())
    assert set(example) == safety_layer.LAYER_KEYS


def test_the_default_delay_covers_the_estop_boxs_start():
    """SAFETY: by default safety_node starts after estop_node, which it would latch on."""
    for launch_file in (SIM, REAL):
        delays = {node[1]: node[3] for node in _started(launch_file, robot='h12', config='x')}
        assert delays['estop_node'] == 0.0 and delays['safety_node'] == 3.0


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_driven_robot_gets_no_second_layer(monkeypatch, robot):
    """SAFETY: safety_real starts nothing while another safety layer runs; a sim doesn't look."""
    monkeypatch.setattr(running_stack, 'other_writers', lambda: {'/lowcmd': 'safety_node'})
    with pytest.raises(RuntimeError, match='already being driven .*/lowcmd by safety_node'):
        _started(REAL, robot=robot, config='x')
    assert _started(SIM, robot=robot, config='x')
