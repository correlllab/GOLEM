"""Test which of the real H1-2's two computers runs the navigation, and that only one does."""

from golem_bringup.navigation import refuse_a_second_navigation, TOPICS
from golem_safety import running_stack
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
import pytest

from test_bringup_packages import _context, _load, _location

REAL = ('h12_real.launch.py', 'lmg_real.launch.py', 'h12_real_slam.launch.py',
        'h12_desktop.launch.py')


def _runs_navigation(launch_file, **args):
    """Return whether launch_file, given args, includes golem_slam's navigation."""
    description = _load(launch_file).generate_launch_description()
    context = _context(description, **args)
    (include,) = [entity for entity in description.entities
                  if isinstance(entity, IncludeLaunchDescription)
                  and _location(entity).endswith('/navigation.launch.py')]
    return include.condition is None or include.condition.evaluate(context)


@pytest.mark.parametrize('launch_file, runs', [
    ('h12_desktop.launch.py', True), ('h12_real_slam.launch.py', True),
    ('lmg_real.launch.py', False), ('h12_real.launch.py', False)])
def test_the_desktop_navigates_for_the_real_robot(launch_file, runs, monkeypatch):
    """On domain 0 the desktop runs SLAM and Nav2, not the onboard launch; use_slam says else."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '0')
    assert _runs_navigation(launch_file) is runs
    assert _runs_navigation(launch_file, use_slam='true')
    assert not _runs_navigation(launch_file, use_slam='false')


def test_each_sim_navigates_in_its_own_launch(monkeypatch):
    """On a sim's domain the desktop leaves the navigation to the sim's launch file."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '193')
    assert not _runs_navigation('h12_desktop.launch.py')
    for launch_file in ('h12_sim.launch.py', 'lmg_sim.launch.py'):
        assert _runs_navigation(launch_file), launch_file


@pytest.mark.parametrize('launch_file', REAL)
def test_every_real_file_looks_before_it_starts_anything(launch_file, monkeypatch):
    """SAFETY: a running navigation ends each launch file before its first include or node."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '0')
    monkeypatch.setattr(running_stack, 'other_writers',
                        lambda topics=(): {'/map': 'slam_toolbox'} if '/map' in topics else {})
    description = _load(launch_file).generate_launch_description()
    context = _context(description, use_slam='true')
    with pytest.raises(RuntimeError, match='a navigation runs already.*slam_toolbox'):
        for entity in description.entities:
            if isinstance(entity, DeclareLaunchArgument):
                continue
            assert isinstance(entity, OpaqueFunction), f'{entity} starts before the check'
            entity.execute(context)


def _refuse(**configurations):
    """Run the check with the launch configurations."""
    context = LaunchContext()
    context.launch_configurations.update(configurations)
    refuse_a_second_navigation(context)


def test_without_navigation_nothing_is_looked_for(monkeypatch):
    """The onboard launch starts beside the desktop's navigation, whose topics it finds."""
    monkeypatch.setattr(running_stack, 'other_writers', lambda **_: {TOPICS[0]: 'fast_lio'})
    _refuse(use_slam='false', load_map='')
    with pytest.raises(RuntimeError, match='a navigation runs already'):
        _refuse(use_slam='true', load_map='')


def test_a_map_is_refused_where_no_navigation_starts():
    """load_map on the computer that does not navigate ends the launch, not a silent new map."""
    with pytest.raises(RuntimeError, match='h12_desktop'):
        _refuse(use_slam='false', load_map='lab')
    _refuse(use_slam='true', load_map='lab')
