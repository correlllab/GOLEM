"""Tests of the place folders: what a save writes, refuses and leaves behind when it fails."""
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import yaml

from golem_slam import places

SQUARE = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]


def save(root, name='kitchen', polygon=SQUARE, overwrite=False, fail=None, robot='h12'):
    """Save a small place; `fail` is raised once every file but place.yaml is written."""
    with places.new_place(str(root), name, overwrite) as (folder, map_id):
        with open(os.path.join(folder, places.OCTREE), 'wb') as target:
            target.write(b'octree of ' + map_id.encode())
        if polygon:
            places.write_polygon(folder, map_id, polygon)
        if fail:
            raise fail
        places.finish_place(folder, map_id, name, robot)
    return map_id


def _change(place, edit):
    """Edit a place's place.yaml with `edit`, a callable on its content."""
    content = yaml.safe_load((place / 'place.yaml').read_text())
    edit(content)
    (place / 'place.yaml').write_text(yaml.safe_dump(content))


def test_a_saved_place_reads_back(tmp_path):
    """What was saved is what is read, and nothing hidden stays beside it."""
    map_id = save(tmp_path)
    place = places.read_place(str(tmp_path), 'kitchen')
    assert place['map_id'] == map_id and place['robot'] == 'h12'
    assert place['polygon'] == SQUARE
    assert os.listdir(tmp_path) == ['kitchen']


def test_a_place_without_a_polygon(tmp_path):
    """A map saved with no polygon in force has none."""
    save(tmp_path, polygon=None)
    assert places.read_place(str(tmp_path), 'kitchen')['polygon'] is None


def test_the_floor_reads_back_and_an_old_place_has_none(tmp_path):
    """The heights come back to a tenth of a millimetre; a place without them still loads."""
    save(tmp_path)
    assert places.read_place(str(tmp_path), 'kitchen')['floor'] is False
    cells = np.array([[0.05, 0.05, 0.012], [0.15, 0.05, -0.034]])
    with places.new_place(str(tmp_path), 'hall') as (folder, map_id):
        (pathlib.Path(folder) / places.OCTREE).write_bytes(b'tree')
        places.write_floor(folder, cells)
        places.finish_place(folder, map_id, 'hall', 'h12')
    place = places.read_place(str(tmp_path), 'hall')
    assert place['floor'] is True
    read = places.read_floor(os.path.join(place['path'], places.FLOOR))
    assert np.abs(read - cells).max() < 1e-4


@pytest.mark.parametrize('content', [
    b'no archive', None, np.zeros((3, 2)), np.full((2, 3), np.nan)])
def test_a_floor_that_is_none_is_refused(tmp_path, content):
    """A broken file is named before a node starts from it."""
    path = tmp_path / places.FLOOR
    if isinstance(content, bytes):
        path.write_bytes(content)
    elif content is not None:
        np.savez(path, cells=content)
    with pytest.raises(ValueError, match='floor.npz'):
        places.read_floor(str(path))


def test_an_existing_place_is_only_replaced_when_asked(tmp_path):
    """A taken name is refused and unharmed; overwrite replaces all of it."""
    first = save(tmp_path)
    with pytest.raises(ValueError, match='exists'):
        save(tmp_path)
    assert places.read_place(str(tmp_path), 'kitchen')['map_id'] == first
    second = save(tmp_path, polygon=None, overwrite=True)
    place = places.read_place(str(tmp_path), 'kitchen')
    assert place['map_id'] == second != first and place['polygon'] is None
    assert os.listdir(tmp_path) == ['kitchen']


@pytest.mark.parametrize('overwrite', [False, True])
def test_a_failed_save_changes_nothing(tmp_path, overwrite):
    """An error, or Ctrl-C, halfway leaves no new place and the old one whole."""
    first = save(tmp_path) if overwrite else None
    for error in (ValueError('no map'), KeyboardInterrupt()):
        with pytest.raises(type(error)):
            save(tmp_path, overwrite=overwrite, fail=error)
    assert os.listdir(tmp_path) == (['kitchen'] if overwrite else [])
    if overwrite:
        assert places.read_place(str(tmp_path), 'kitchen')['map_id'] == first


def test_two_processes_cannot_save_into_one_folder_at_once(tmp_path):
    """While one saves, another process's save and recover are refused and change nothing."""
    other = """
import sys
from golem_slam import places
for run in (lambda: places.new_place(sys.argv[1], 'kitchen').__enter__(),
            lambda: places.recover(sys.argv[1])):
    try:
        run()
    except ValueError as error:
        print(error)
"""
    save(tmp_path)
    with pytest.raises(ValueError, match='not finished'), \
            places.new_place(str(tmp_path), 'kitchen', overwrite=True) as (folder, _):
        before = sorted(os.listdir(tmp_path))
        said = subprocess.run([sys.executable, '-c', other, str(tmp_path)], check=True,
                              capture_output=True, text=True,
                              env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)}).stdout
        assert said.count('is running') == 2, said
        assert sorted(os.listdir(tmp_path)) == before and os.path.isdir(folder)
    # the lock ends with the save, a failed one too
    save(tmp_path, overwrite=True)


@pytest.mark.parametrize('calls_before_death', [0, 1, 2])
def test_a_save_killed_while_it_replaces_loses_no_place(tmp_path, monkeypatch,
                                                        calls_before_death):
    """Killed at any of the renames, the next save finds a whole place under the name."""
    first = save(tmp_path)
    real, calls = os.rename, []

    def rename(source, target):
        """Rename until the process 'dies'; from then on nothing runs."""
        if len(calls) >= calls_before_death:
            raise SystemExit
        calls.append(source)
        real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(places.os, 'rename', rename)
        patch.setattr(places.shutil, 'rmtree', lambda *_, **__: None)
        patch.setattr(places, '_recover', lambda _root: None)
        try:
            save(tmp_path, overwrite=True)
        except SystemExit:
            assert calls_before_death < 2
    if calls_before_death == 1:
        said = places.describe(str(tmp_path))
        assert 'kitchen: NOT USABLE: it is being replaced, or' in said
    places.recover(str(tmp_path))
    found = places.read_place(str(tmp_path), 'kitchen')['map_id']
    assert (found == first) == (calls_before_death < 2)
    save(tmp_path, name='hall')
    save(tmp_path, overwrite=True)
    assert sorted(os.listdir(tmp_path)) == ['hall', 'kitchen']


@pytest.mark.parametrize('name', ['', '..', 'a/b', '.hidden', '-x', 'my kitchen', 'x' * 65])
def test_bad_names_are_refused(tmp_path, name):
    """A name that could leave the folder, hide or read as an option is refused."""
    with pytest.raises(ValueError, match='place name'):
        save(tmp_path, name=name)
    assert not os.listdir(tmp_path)


def test_a_save_without_its_octree_is_refused(tmp_path):
    """A saver that ended without a file does not make a place."""
    with pytest.raises(ValueError, match='octree.ot was not written'):
        with places.new_place(str(tmp_path), 'kitchen') as (folder, map_id):
            places.finish_place(folder, map_id, 'kitchen', 'h12')
    assert not os.listdir(tmp_path)


def test_a_polygon_from_another_map_is_refused(tmp_path):
    """A polygon copied in from another place is refused, also with its checksum made right."""
    save(tmp_path)
    save(tmp_path, name='hall')
    stolen = (tmp_path / 'hall' / 'polygon.yaml').read_bytes()
    (tmp_path / 'kitchen' / 'polygon.yaml').write_bytes(stolen)
    with pytest.raises(ValueError, match='has changed'):
        places.read_place(str(tmp_path), 'kitchen')
    meta = tmp_path / 'kitchen' / 'place.yaml'
    place = yaml.safe_load(meta.read_text())
    place['files']['polygon.yaml'] = places._sha256(str(tmp_path / 'hall' / 'polygon.yaml'))
    meta.write_text(yaml.safe_dump(place))
    with pytest.raises(ValueError, match='another map'):
        places.read_place(str(tmp_path), 'kitchen')


@pytest.mark.parametrize('damage, said', [
    (lambda p: (p / 'octree.ot').unlink(), 'octree.ot is missing'),
    (lambda p: (p / 'octree.ot').write_bytes(b'cut'), 'has changed'),
    (lambda p: (p / 'place.yaml').write_text('format: 1'), 'has format 1'),
    (lambda p: (p / 'place.yaml').write_text('format: 2'), 'lacks its map_id'),
    (lambda p: (p / 'place.yaml').write_text('[]'), 'not a mapping'),
    (lambda p: _change(p, lambda c: c.pop('robot')), 'lacks its map_id, robot'),
    (lambda p: _change(p, lambda c: c.update(map_id=7)), 'lacks its map_id'),
    (lambda p: _change(p, lambda c: c['files'].pop('polygon.yaml')), 'was not saved with'),
    (lambda p: (p / 'place.yaml').unlink(), 'cannot read')])
def test_a_damaged_place_is_named_and_not_read(tmp_path, damage, said):
    """Reading refuses a damaged place, and the list shows it as such beside a good one."""
    save(tmp_path)
    save(tmp_path, name='hall')
    damage(tmp_path / 'kitchen')
    with pytest.raises(ValueError, match=said):
        places.read_place(str(tmp_path), 'kitchen')
    text = places.describe(str(tmp_path))
    assert 'kitchen: NOT USABLE' in text and 'hall: h12' in text and 'polygon of 4' in text


def test_a_file_that_cannot_be_read_does_not_break_the_list(tmp_path, monkeypatch):
    """An unreadable place is named as such, and the others are still listed."""
    save(tmp_path)
    save(tmp_path, name='hall')
    real = places._sha256

    def sha256(path):
        """Fail as the disk would for one place."""
        if 'kitchen' in path:
            raise PermissionError(f'no access to {path}')
        return real(path)
    monkeypatch.setattr(places, '_sha256', sha256)
    text = places.describe(str(tmp_path))
    assert 'kitchen: NOT USABLE: no access' in text and 'hall: h12' in text


def test_listing_leaves_out_what_is_not_a_place(tmp_path):
    """Files and hidden folders are not listed; no folder is no places."""
    (tmp_path / 'notes.yaml').write_text('')
    (tmp_path / '.partial-hall').mkdir()
    assert places.list_places(str(tmp_path)) == {}
    assert 'no places' in places.describe(str(tmp_path / 'none'))


def test_places_are_stored_in_the_sourced_workspace(tmp_path, monkeypatch):
    """The folder is beside the workspace's install, which a container keeps."""
    (tmp_path / 'install').mkdir()
    monkeypatch.setenv('COLCON_PREFIX_PATH', f'{tmp_path}/install:/opt/other/install')
    assert places.storage_dir() == str(tmp_path / 'places')
    monkeypatch.delenv('COLCON_PREFIX_PATH')
    assert places.storage_dir() == os.path.expanduser('~/.ros/golem_slam')


def test_the_commit_is_recorded_or_unknown(tmp_path, monkeypatch):
    """$GOLEM_COMMIT is stored; without it or a checkout the commit is 'unknown'."""
    monkeypatch.setenv('GOLEM_COMMIT', 'abc123')
    assert places.golem_commit() == 'abc123'
    monkeypatch.delenv('GOLEM_COMMIT')
    (tmp_path / 'install').mkdir()
    monkeypatch.setenv('COLCON_PREFIX_PATH', f'{tmp_path}/install')
    assert places.golem_commit() == 'unknown'
