"""Test h12_desktop's bag_name: what is recorded, where, and which names it refuses."""

from golem_bringup import bag
from launch.actions import ExecuteProcess, OpaqueFunction
import pytest

from test_bringup_packages import _context, _load, _text


def _bag(monkeypatch, folder, **args):
    """Return the command h12_desktop records a bag with, [] for none, with folder for bags/."""
    monkeypatch.setattr(bag, 'bags_dir', lambda: folder)
    description = _load('h12_desktop.launch.py').generate_launch_description()
    context = _context(description, **args)
    started = [entity for entity in description.entities
               if not hasattr(entity, 'default_value')]
    # SAFETY: a name it refuses must end the launch before any node starts
    assert isinstance(started[0], OpaqueFunction)
    actions = started[0].execute(context)
    if not actions:
        return []
    (recorder,) = actions
    assert isinstance(recorder, ExecuteProcess)
    return [_text(context, part) for part in recorder.cmd]


def test_no_bag_without_a_name(monkeypatch, tmp_path):
    """The default records nothing."""
    assert _bag(monkeypatch, tmp_path) == []


@pytest.mark.parametrize('sim', ['true', 'false'])
def test_a_name_records_the_robot_into_the_bags_folder(monkeypatch, tmp_path, sim):
    """The bag gets the name, the robot's state and commands, and the clock of the nodes."""
    command = _bag(monkeypatch, tmp_path, bag_name='walk_1', use_sim_time=sim)
    assert command[:5] == ['ros2', 'bag', 'record', '-o', str(tmp_path / 'walk_1')]
    assert {'/lowstate', '/lowcmd', '/cmd_vel', '/control/state', '/rosout'} <= set(command)
    assert ('--use-sim-time' in command) is (sim == 'true')


def test_no_pictures_or_point_clouds():
    """The recorder adds no camera or lidar stream to the robot's network."""
    assert not [topic for topic in bag.BAG_TOPICS
                if any(word in topic for word in ('image', 'realsense', 'cloud', 'livox',
                                                  'points', 'picture'))]


@pytest.mark.parametrize('name', ['taken', '../walk', '/tmp/walk', 'day/walk', '..'])
def test_a_name_it_cannot_use_is_refused(monkeypatch, tmp_path, name):
    """An existing bag is never written to, and no name leads out of the folder."""
    (tmp_path / 'taken').mkdir()
    with pytest.raises(RuntimeError, match='not starting'):
        _bag(monkeypatch, tmp_path, bag_name=name)


def test_the_folder_is_golem_sys_ids(monkeypatch):
    """The bags go to the source tree, beside the package's other recordings."""
    monkeypatch.setattr(bag, 'get_package_prefix', lambda name: f'/w/core_ws/install/{name}')
    assert str(bag.bags_dir()) == '/w/core_ws/src/golem_sys_id/bags'
