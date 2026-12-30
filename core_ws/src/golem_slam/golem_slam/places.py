"""
Keep saved places: one named folder each, with an octree, the floor and the polygon in it.

  place.yaml        format, map_id, name, robot, saved (UTC), golem_commit and files (each
                    file's SHA-256)
  octree.ot         octomap_server's tree. The 2D map and the obstacles of Nav2 and the arm
                    planner are made from it again at each start, and the robot finds itself in it
  floor.npz         the floor's heights in it (cells: x, y, height in m, map), only when the
                    floor map was running; not what it only assumed
  polygon.yaml      the workspace polygon, only when one was confirmed: map_id, frame, polygon (m)

map_id is new with each save. A file that only holds in this map carries it, and read_place
refuses one that carries another, so a polygon cannot be used in a map it was not drawn in.

A save is written to a hidden folder and renamed once complete, so a folder with a place's
name is always a whole one. Replacing a place moves the old one aside first; recover() puts it
back when the save stopped between the two renames.

No ROS here: golem_slam.places_node takes the files from the running nodes, and
navigation_launch.py starts from a place (load_map).
"""
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import uuid
import zipfile

import numpy as np
import yaml

from golem_slam.workspace import polygon_error

FORMAT = 2
# octomap_server reads the kind of tree from the extension
PLACE, OCTREE, POLYGON = 'place.yaml', 'octree.ot', 'polygon.yaml'
FLOOR = 'floor.npz'
MAP_FRAME = 'map'
# hidden folders beside the places: a save being written, and a place being replaced
PARTIAL, REPLACED = '.partial-', '.replaced-'


def storage_dir():
    """
    Return the folder golem_slam saves in: the built workspace's, else ~/.ros/golem_slam.

    A container keeps its workspace (core_ws is mounted from the host) and loses its home.
    COLCON_PREFIX_PATH, which sourcing the workspace sets, starts with <workspace>/install.
    """
    prefix = os.environ.get('COLCON_PREFIX_PATH', '').split(os.pathsep)[0]
    if os.path.basename(prefix) == 'install' and os.path.isdir(prefix):
        return os.path.join(os.path.dirname(prefix), 'places')
    return os.path.expanduser('~/.ros/golem_slam')


def name_error(name):
    """Return why name cannot be a place's, or ''."""
    if re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_-]{0,63}', name):
        return ''
    return (f'{name!r} is not a place name: use 1 to 64 letters, digits, "_" and "-", '
            'not starting with "-"')


def golem_commit():
    """Return the GOLEM commit running: $GOLEM_COMMIT, else the checkout's, else 'unknown'."""
    given = os.environ.get('GOLEM_COMMIT', '').strip()
    if given:
        return given
    try:
        found = subprocess.run(['git', '-C', storage_dir().rpartition(os.sep)[0], 'rev-parse',
                                'HEAD'], capture_output=True, text=True, timeout=5.0)
    except (OSError, subprocess.TimeoutExpired):
        return 'unknown'
    return found.stdout.strip() if found.returncode == 0 else 'unknown'


def _sha256(path):
    """Return a file's SHA-256 as hex."""
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _sync(path):
    """Have the disk hold a file or a folder's entries before going on."""
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _write_yaml(path, content):
    """Write content as YAML."""
    with open(path, 'w') as target:
        yaml.safe_dump(content, target, sort_keys=False)


def write_polygon(folder, map_id, polygon):
    """Write polygon.yaml: the workspace polygon ([[x, y], ...], m, map frame) of map map_id."""
    _write_yaml(os.path.join(folder, POLYGON), {
        'map_id': map_id, 'frame': MAP_FRAME,
        'polygon': [[float(x), float(y)] for x, y in polygon]})


@contextmanager
def _locked(root):
    """
    Hold root for one save, against other processes too: ValueError when another one has it.

    The lock is the system's own on the folder, so it ends with the process that holds it.
    """
    handle = os.open(root, os.O_RDONLY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'another save into {root} is running') from None
        yield
    finally:
        os.close(handle)


def recover(root):
    """
    Put back every place a save had moved aside and not replaced; drop the replaced ones.

    ValueError when a save is running: that save does it.
    """
    if os.path.isdir(root):
        with _locked(root):
            _recover(root)


def _recover(root):
    """Do recover's work on a root that is locked."""
    for entry in os.listdir(root):
        if entry.startswith(REPLACED):
            old, place = os.path.join(root, entry), os.path.join(root, entry[len(REPLACED):])
            if os.path.exists(place):
                shutil.rmtree(old)
            else:
                os.rename(old, place)


@contextmanager
def new_place(root, name, overwrite=False):
    """
    Give (folder, map_id) to write a place's files into; the place appears when the body ends.

    The caller writes the octree and maybe the polygon, then finish_place(). An
    exception in the body leaves root as it was. ValueError: the name is bad or taken, or
    another save into root is running, in this process or another.
    """
    error = name_error(name)
    if error:
        raise ValueError(error)
    os.makedirs(root, exist_ok=True)
    with _locked(root):
        with _new_place(root, name, overwrite) as made:
            yield made


@contextmanager
def _new_place(root, name, overwrite):
    """Do new_place's work on a root that is locked."""
    place = os.path.join(root, name)
    _recover(root)
    if os.path.lexists(place) and not overwrite:
        raise ValueError(f'the place {name!r} exists; nothing was changed. Choose another name, '
                         'or ask to overwrite it')
    partial, replaced = (os.path.join(root, prefix + name) for prefix in (PARTIAL, REPLACED))
    # what a save that was killed left behind
    shutil.rmtree(partial, ignore_errors=True)
    os.mkdir(partial)
    try:
        yield partial, uuid.uuid4().hex
        if not os.path.exists(os.path.join(partial, PLACE)):
            raise ValueError('the save was not finished')
        for entry in os.listdir(partial):
            _sync(os.path.join(partial, entry))
        _sync(partial)
        if os.path.lexists(place):
            os.rename(place, replaced)
        os.rename(partial, place)
        # the new place is in force from here on, so nothing may report the save as failed
        with suppress(OSError):
            _sync(root)
        shutil.rmtree(replaced, ignore_errors=True)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        _recover(root)
        raise


def write_floor(folder, cells):
    """Write the floor's cells, (n, 3): x, y and height in m in map."""
    np.savez_compressed(os.path.join(folder, FLOOR), cells=np.asarray(cells, np.float32))


def read_floor(path):
    """Return the floor's cells (n, 3) of a floor.npz; ValueError says what is wrong with it."""
    try:
        with np.load(path, allow_pickle=False) as content:
            cells = content['cells']
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f'cannot read {path}: {error}') from None
    if cells.ndim != 2 or cells.shape[1] != 3 or cells.dtype.kind != 'f' \
            or not np.isfinite(cells).all():
        raise ValueError(f'{path} has no cells of x, y and height')
    return cells.astype(float)


def finish_place(folder, map_id, name, robot):
    """Check that the octree is there and write place.yaml over all files."""
    octree = os.path.join(folder, OCTREE)
    if not os.path.isfile(octree) or not os.path.getsize(octree):
        raise ValueError(f'{OCTREE} was not written')
    _write_yaml(os.path.join(folder, PLACE), {
        'format': FORMAT, 'map_id': map_id, 'name': name, 'robot': robot,
        'saved': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'golem_commit': golem_commit(),
        'files': {entry: _sha256(os.path.join(folder, entry))
                  for entry in sorted(os.listdir(folder))}})


def _read_yaml(path):
    """Return a YAML file's mapping; ValueError says what is wrong with it."""
    try:
        with open(path) as source:
            content = yaml.safe_load(source)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError(f'cannot read {path}: {error}') from None
    if not isinstance(content, dict):
        raise ValueError(f'{path} is not a mapping')
    return content


def read_place(root, name):
    """
    Return a place's place.yaml with where its files are and what it holds.

    Beside place.yaml's keys: path (its folder), polygon ([(x, y), ...] m or None) and floor
    (whether it has the floor's heights).

    ValueError when it is missing, of another format, incomplete or changed since it was
    saved, or when its polygon is not valid or belongs to another map.
    """
    error = name_error(name)
    if error:
        raise ValueError(error)
    path = os.path.join(root, name)
    if not os.path.isdir(path):
        raise ValueError(f'there is no place {name!r} in {root}')
    place = _read_yaml(os.path.join(path, PLACE))
    if place.get('format') != FORMAT:
        raise ValueError(f'{path} has format {place.get("format")!r}; this version reads '
                         f'{FORMAT}')
    files = place.get('files')
    if (not isinstance(files, dict) or not all(isinstance(entry, str) for entry in files)
            or not isinstance(place.get('map_id'), str)
            or not place['map_id'] or not place.get('saved') or 'robot' not in place
            or OCTREE not in files):
        raise ValueError(f'{path}/{PLACE} lacks its map_id, robot, date or some of its files')
    for entry in (POLYGON, FLOOR):
        if os.path.exists(os.path.join(path, entry)) and entry not in files:
            raise ValueError(f'{path}/{entry} was not saved with the place')
    for entry, digest in files.items():
        file = os.path.join(path, os.path.basename(entry))
        if not os.path.isfile(file):
            raise ValueError(f'{file} is missing')
        if _sha256(file) != digest:
            raise ValueError(f'{file} has changed since the place was saved')
    polygon = None
    if os.path.exists(os.path.join(path, POLYGON)):
        content = _read_yaml(os.path.join(path, POLYGON))
        if content.get('map_id') != place['map_id']:
            raise ValueError(f'{path}/{POLYGON} was drawn in another map')
        points = content.get('polygon')
        error = polygon_error(points if isinstance(points, list) else [])
        if error or content.get('frame') != MAP_FRAME:
            raise ValueError(f'{path}/{POLYGON}: {error or "it is not in the map frame"}')
        polygon = [(float(x), float(y)) for x, y in points]
    if FLOOR in files:
        read_floor(os.path.join(path, FLOOR))
    return {**place, 'path': path, 'polygon': polygon, 'floor': FLOOR in files}


def list_places(root):
    """Return {name: read_place's result, or the text of what is wrong with it}, by name."""
    places = {}
    entries = sorted(os.listdir(root)) if os.path.isdir(root) else []
    for name in (e[len(REPLACED):] for e in entries if e.startswith(REPLACED)):
        if name not in entries:
            places[name] = ('it is being replaced, or that was interrupted: then the next '
                            'bringup or save puts it back')
    for name in entries:
        if name_error(name) or not os.path.isdir(os.path.join(root, name)):
            continue
        try:
            places[name] = read_place(root, name)
        except (ValueError, OSError) as error:
            places[name] = str(error)
    return places


def describe(root):
    """Return the places in root as text, one line each."""
    lines = []
    for name, place in list_places(root).items():
        if isinstance(place, str):
            lines.append(f'{name}: NOT USABLE: {place}')
            continue
        corners = place['polygon']
        lines.append(f'{name}: {place["robot"]}, saved {place["saved"]}, map '
                     f'{place["map_id"][:8]}, '
                     + (f'polygon of {len(corners)} points' if corners else 'no polygon'))
    return '\n'.join(lines) or f'no places in {root}'
