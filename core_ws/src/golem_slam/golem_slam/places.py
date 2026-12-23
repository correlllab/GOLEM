"""
Keep saved places: one named folder each, with a map and what belongs to it.

  place.yaml        format, map_id, name, robot, saved (UTC), golem_commit, resolution (m), spots
                    (name: [x m, y m, yaw rad] in map) and files (each file's SHA-256)
  graph.posegraph   slam_toolbox's serialized pose graph, with graph.data
  map.pgm, map.yaml the 2D map as nav2_map_server reads it
  polygon.yaml      the workspace polygon, only when one was confirmed: map_id, frame, polygon (m)

map_id is new with each save. A file that only holds in this map carries it, and read_place
refuses one that carries another, so a polygon cannot be used in a map it was not drawn in.

A save is written to a hidden folder and renamed once complete, so a folder with a place's
name is always a whole one. Replacing a place moves the old one aside first; recover() puts it
back when the save stopped between the two renames.

No ROS here: golem_slam.places_node takes the map and the graph from the running nodes.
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

import numpy as np
import yaml

from golem_slam.workspace import polygon_error

FORMAT = 1
PLACE, POLYGON = 'place.yaml', 'polygon.yaml'
MAP_IMAGE, MAP_META = 'map.pgm', 'map.yaml'
# slam_toolbox appends the extensions
GRAPH = 'graph'
GRAPH_FILES = ('graph.posegraph', 'graph.data')
MAP_FRAME = 'map'
# hidden folders beside the places: a save being written, and a place being replaced
PARTIAL, REPLACED = '.partial-', '.replaced-'
# /map's cells: occupied from, free up to (slam_toolbox writes 0, 100 and -1)
OCCUPIED_FROM, FREE_TO = 65, 25
# map.pgm's grey values, as nav2_map_server writes them
OCCUPIED_GREY, FREE_GREY, UNKNOWN_GREY = 0, 254, 205
# map.yaml's thresholds on (255 - grey) / 255. The unknown grey is 0.1961: with the usual 0.25
# for free, nav2_map_server loads all unknown space as free floor
OCCUPIED_THRESH, FREE_THRESH = 0.65, 0.196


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


def write_map(folder, cells, resolution, origin):
    """
    Write map.pgm and map.yaml.

    cells: HxW of /map's values, row 0 at the lowest y; resolution: m; origin: (x m, y m,
    yaw rad) of cell (0, 0)'s corner.
    """
    cells = np.asarray(cells)
    grey = np.full(cells.shape, UNKNOWN_GREY, dtype=np.uint8)
    grey[(cells >= 0) & (cells <= FREE_TO)] = FREE_GREY
    grey[cells >= OCCUPIED_FROM] = OCCUPIED_GREY
    with open(os.path.join(folder, MAP_IMAGE), 'wb') as target:
        target.write(b'P5\n%d %d\n255\n' % (cells.shape[1], cells.shape[0]))
        # an image's first row is its top, the map's highest y
        target.write(grey[::-1].tobytes())
    _write_yaml(os.path.join(folder, MAP_META), {
        'image': MAP_IMAGE, 'mode': 'trinary', 'resolution': float(resolution),
        'origin': [float(v) for v in origin], 'negate': 0,
        'occupied_thresh': OCCUPIED_THRESH, 'free_thresh': FREE_THRESH})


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

    The caller writes the graph, the map and maybe the polygon, then finish_place(). An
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


def finish_place(folder, map_id, name, robot, resolution, spots):
    """Check that the graph and map files are there and write place.yaml over all of them."""
    for needed in (*GRAPH_FILES, MAP_IMAGE, MAP_META):
        path = os.path.join(folder, needed)
        if not os.path.isfile(path) or not os.path.getsize(path):
            raise ValueError(f'{needed} was not written')
    _write_yaml(os.path.join(folder, PLACE), {
        'format': FORMAT, 'map_id': map_id, 'name': name, 'robot': robot,
        'saved': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'golem_commit': golem_commit(), 'resolution': float(resolution),
        'spots': {spot: [float(v) for v in pose] for spot, pose in spots.items()},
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
    Return a place's place.yaml plus path (its folder) and polygon ([(x, y), ...] m or None).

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
            or not {*GRAPH_FILES, MAP_IMAGE, MAP_META} <= set(files)):
        raise ValueError(f'{path}/{PLACE} lacks its map_id, robot, date or some of its files')
    if os.path.exists(os.path.join(path, POLYGON)) and POLYGON not in files:
        raise ValueError(f'{path}/{POLYGON} was not saved with the place')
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
    return {**place, 'path': path, 'polygon': polygon}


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
