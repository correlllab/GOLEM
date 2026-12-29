"""Tests of finding the robot in a saved octree from one look of its lidar."""
import math
import struct

import numpy as np
import pytest

from golem_slam import relocate

RES = 0.1


def write_octree(path, block):
    """Write a Block as octomap does, leaving out what is unknown."""
    origin = np.round(np.array(block.low) / RES).astype(int) + (1 << (relocate.DEPTH - 1))
    known = {}
    for cell in np.argwhere(block.cells != relocate.UNKNOWN):
        value = 0.8 if block.cells[tuple(cell)] == relocate.OCCUPIED else -0.4
        known[tuple(cell + origin)] = struct.pack('<fB', value, 0)
    for _ in range(relocate.DEPTH):
        parents = {}
        for key, data in known.items():
            child = (key[0] & 1) | (key[1] & 1) << 1 | (key[2] & 1) << 2
            parents.setdefault(tuple(k >> 1 for k in key), {})[child] = data
        known = {key: struct.pack('<fB', 0.0, sum(1 << child for child in children))
                 + b''.join(children[child] for child in sorted(children))
                 for key, children in parents.items()}
    with open(path, 'wb') as target:
        target.write(b'# Octomap OcTree file\nid OcTree\nsize 1\nres 0.1\ndata\n'
                     + known[(0, 0, 0)])


def room(symmetric=False):
    """Return a 6 x 4 m room with its corner at (-2, -1): walls, and unless symmetric furniture."""
    cells = np.full((60, 40, 26), relocate.FREE, dtype=np.int8)
    for wall in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]):
        cells[wall] = relocate.OCCUPIED
    if not symmetric:
        cells[10:35, 1:7, :10] = relocate.OCCUPIED
        cells[1:8, 25:33, :20] = relocate.OCCUPIED
        cells[40:44, 38:40, :14] = relocate.OCCUPIED
    return relocate.Block(cells, np.array([-2.0, -1.0, 0.0]), RES)


def look(block, x, y, yaw):
    """Return the centres of the occupied voxels in the frame of a robot at (x, y, yaw)."""
    points = block.low + (np.argwhere(block.cells == relocate.OCCUPIED) + 0.5) * RES
    c, s = math.cos(yaw), math.sin(yaw)
    ahead, aside = points[:, 0] - x, points[:, 1] - y
    return np.column_stack([c * ahead + s * aside, c * aside - s * ahead, points[:, 2]])


def test_an_octree_reads_back(tmp_path):
    """Occupied, free and unknown voxels come back where they were."""
    block = room()
    block.cells[20:30, 20:30] = relocate.UNKNOWN
    write_octree(tmp_path / 'a.ot', block)
    read = relocate.read_octree(tmp_path / 'a.ot')
    assert read.res == RES and read.low == pytest.approx(block.low)
    assert (read.cells == block.cells).all()


@pytest.mark.parametrize('content, said', [
    (b'', 'not an octree'), (b'# Octomap OcTree file\nid ColorOcTree\ndata\n', 'not an octree'),
    (b'# Octomap OcTree file\nid OcTree\nres 0.1\ndata\n\0\0', 'damaged'),
    (b'# Octomap OcTree file\nid OcTree\ndata\n' + bytes(5), 'damaged')])
def test_a_broken_octree_is_named(tmp_path, content, said):
    """An empty file, another tree, a cut one and one without its resolution are refused."""
    (tmp_path / 'a.ot').write_bytes(content)
    with pytest.raises(ValueError, match=said):
        relocate.read_octree(tmp_path / 'a.ot')


@pytest.mark.parametrize('pose', [(0.0, 0.4, 0.0), (2.53, 1.27, 2.2), (3.1, 0.6, -1.63)])
def test_the_robot_is_found_with_no_first_guess(pose):
    """Anywhere in the room and at any heading, to 5 cm and 1.5 degrees."""
    block = room()
    found = relocate.find_pose(block, look(block, *pose))
    assert math.dist(found[:2], pose[:2]) < 0.05
    assert abs(math.remainder(found.yaw - pose[2], 2 * math.pi)) < math.radians(1.5)


def test_a_room_that_looks_the_same_from_both_ends_is_refused():
    """SAFETY: with two spots alike the robot must not drive on one of them."""
    block = room(symmetric=True)
    with pytest.raises(ValueError, match='look alike'):
        relocate.find_pose(block, look(block, 0.0, 0.0, 0.0))


def test_another_room_is_refused():
    """SAFETY: a cloud the map does not explain gives no pose, and neither does an empty one."""
    block = room()
    other = np.random.default_rng(0).uniform((-4, -4, 0.3), (4, 4, 2.3), (4000, 3))
    with pytest.raises(ValueError, match='not the mapped place'):
        relocate.find_pose(block, other)
    with pytest.raises(ValueError, match='only 0'):
        relocate.find_pose(block, np.zeros((0, 3)))
