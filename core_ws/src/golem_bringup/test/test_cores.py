"""Test that the real robot's controllers get CPUs that no other program of the bringup uses."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix
from golem_bringup import cores
from launch import LaunchDescription, LaunchService
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
import pytest

ROBOT = set(range(12))      # the H1-2's onboard processor: 2 fast cores, 8 slow ones
FAST = {0, 1, 2, 3}


def test_auto_gives_the_controllers_the_fast_cores():
    """The controllers get both threads of the fast cores, all others the slow ones."""
    assert cores.split_cpus('auto', ROBOT, FAST) == (FAST, set(range(4, 12)))


@pytest.mark.parametrize('wanted, usable, fast', [
    ('auto', ROBOT, set()),             # no hybrid processor
    ('auto', set(range(4, 12)), FAST),  # started where the fast cores are not usable
    ('auto', set(range(6)), FAST),      # too few left
    ('none', ROBOT, FAST)])
def test_no_split_leaves_every_cpu_to_every_program(wanted, usable, fast):
    """Without a sensible split nothing is confined."""
    assert cores.split_cpus(wanted, usable, fast) == (set(), set())


@pytest.mark.parametrize('wanted', ['', 'fast', '3-1', '0,', '0-20', '0-9'])
def test_a_bad_list_starts_nothing(wanted):
    """SAFETY: a malformed list, an unknown CPU or too few left for the rest ends the launch."""
    with pytest.raises(RuntimeError, match='not starting'):
        cores.split_cpus(wanted, ROBOT, FAST)


def test_the_fast_cpus_are_read_from_linux(tmp_path):
    """fast_cpus reads the kernel's list and returns none without the file."""
    (tmp_path / 'cpus').write_text('0-3\n')
    assert cores.fast_cpus(tmp_path / 'cpus') == FAST
    assert cores.fast_cpus(tmp_path / 'missing') == set()


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < cores.OTHERS_AT_LEAST + 1,
                    reason='needs a CPU for the controllers and OTHERS_AT_LEAST others')
def test_started_processes_run_on_their_cpus(tmp_path):
    """
    Real processes of a launch run on the CPUs the split names.

    A controller, started late as safety_node is, gets the controllers' and its child too; a
    driver gets the others.
    """
    before = os.sched_getaffinity(0)
    own = str(min(before))
    commands = []
    for name in ('whole_body_control_node', 'camera_node', 'safety_node_monitor'):
        script = tmp_path / name
        script.write_text(f'#!/bin/bash\n(taskset -cp $BASHPID; grep Cpus_allowed_list '
                          f'/proc/self/status | cut -f2) > {tmp_path}/{name}.cpus\n')
        script.chmod(0o755)
        commands.append(ExecuteProcess(cmd=[str(script)]))
    service = LaunchService()
    service.include_launch_description(LaunchDescription([
        DeclareLaunchArgument('controller_cpus', default_value=own),
        cores.controller_cores(), *commands[1:], TimerAction(period=0.2, actions=commands[:1])]))
    try:
        assert service.run() == 0
    finally:
        os.sched_setaffinity(0, before)

    def ran_on(name):
        """Return the CPUs the child of script name was allowed on."""
        return cores.cpu_list((tmp_path / f'{name}.cpus').read_text().splitlines()[-1])
    assert ran_on('whole_body_control_node') == {int(own)}
    assert ran_on('camera_node') == ran_on('safety_node_monitor') == before - {int(own)}


@pytest.mark.parametrize('launch_file', ['lmg_real', 'h12_real'])
def test_the_real_bringups_split_before_any_node(launch_file):
    """SAFETY: only declarations and checks come before the split, so no program escapes it."""
    path = Path(__file__).resolve().parents[1] / 'launch' / 'h12' / f'{launch_file}.launch.py'
    scope = {}
    exec(compile(path.read_text(), str(path), 'exec'), scope)
    entities = scope['generate_launch_description']().entities
    functions = [getattr(e, '_OpaqueFunction__function', None) for e in entities]
    place = functions.index(cores._split)
    assert all(isinstance(e, (DeclareLaunchArgument, OpaqueFunction)) for e in entities[:place])
    assert not any(isinstance(e, OpaqueFunction) for e in entities[place + 1:])


def test_the_named_controllers_are_installed():
    """Every name in CONTROLLERS is an executable, so that a rename cannot undo the split."""
    package = {'safety_node': 'golem_safety', 'estop_node': 'estop'}
    for name in cores.CONTROLLERS:
        folder = get_package_prefix(package.get(name, 'golem_control'))
        assert os.access(Path(folder, 'lib', package.get(name, 'golem_control'), name), os.X_OK)
