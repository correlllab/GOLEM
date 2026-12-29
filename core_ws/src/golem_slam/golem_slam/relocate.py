"""
Find where the robot stands in a saved place from what its lidar sees, with no first guess.

The place's octree (places.OCTREE) is compared with a cloud in a frame at the robot that is
level and has its origin on the floor, so only x, y and yaw are looked for: a correlation over
every yaw and every cell of the map gives candidates, and each is then fitted to the nearest
occupied voxels.
find_pose refuses when no candidate explains the cloud, and when two places of the map do about
as well as each other.

No ROS here: golem_slam.level_odom gathers the cloud and places odom with the result.
"""
from collections import namedtuple
import math
import struct

import numpy as np
from scipy import fft, ndimage, optimize

# octomap's trees have 16 levels below the root, whose middle is the map's origin
DEPTH = 16
# an octree as a dense block: cells (x, y, z) of FREE, UNKNOWN or OCCUPIED; low: the block's
# corner (m); res: m per cell
Block = namedtuple('Block', 'cells low res')
FREE, UNKNOWN, OCCUPIED = -1, 0, 1
# m above the floor of what is compared: above the scan's floor returns, below the octree's top
LOW, HIGH = 0.3, 2.4
# m: octomap_server inserts no returns from farther away (config/<robot>/octomap.yaml)
RANGE = 6.0
# yaws looked at, and height layers summed into one for the first look
YAWS, LAYERS = 120, 2
# candidates fitted, and how far apart (m, rad) two must be to be different places
CANDIDATES, APART_M, APART_RAD = 12, 0.5, math.radians(20)
# m: a point this near an occupied voxel's centre is explained by it
NEAR = 0.12
# the least share of explained points, and by how much it must beat every other place's
MIN_SHARE, MIN_LEAD = 0.60, 0.10

# x, y (m) and yaw (rad) in the map; share: of the points explained; lead: over the next place's
Found = namedtuple('Found', 'x y yaw share lead')


def read_octree(path):
    """Return an octomap .ot file as a Block; ValueError when it is not one or is empty."""
    with open(path, 'rb') as source:
        head, found, data = source.read().partition(b'\ndata\n')
    fields = dict(line.split(None, 1) for line in head.decode(errors='replace').splitlines()
                  if len(line.split(None, 1)) == 2 and not line.startswith('#'))
    if not found or not head.startswith(b'# Octomap OcTree file') or fields.get('id') != 'OcTree':
        raise ValueError(f'{path} is not an octree')
    try:
        res, leaves = float(fields['res']), _leaves(data)
    except (KeyError, ValueError, struct.error) as error:
        raise ValueError(f'{path} is damaged: {error}') from None
    if not leaves:
        raise ValueError(f'{path} is empty')
    corners, sizes, values = (np.array(column) for column in zip(*leaves))
    low = corners.min(axis=0)
    cells = np.zeros((corners + sizes[:, None]).max(axis=0) - low, dtype=np.int8)
    for (x, y, z), size, value in zip(corners - low, sizes, values):
        cells[x:x + size, y:y + size, z:z + size] = OCCUPIED if value > 0.0 else FREE
    return Block(cells, (low - (1 << (DEPTH - 1))) * res, res)


def _leaves(data):
    """Return a tree's leaves as (corner cell, cells per side, log-odds), from octomap's bytes."""
    leaves, position, todo = [], 0, [((0, 0, 0), 1 << DEPTH)]
    while todo:
        corner, size = todo.pop()
        value, children = struct.unpack_from('<fB', data, position)
        position += 5
        if not children:
            leaves.append((corner, size, value))
            continue
        half = size // 2
        if not half:
            raise ValueError('it is too deep')
        # depth first, child 0 first: so child 7 goes on the stack first
        todo += [((corner[0] + half * (child & 1), corner[1] + half * (child >> 1 & 1),
                   corner[2] + half * (child >> 2)), half)
                 for child in reversed(range(8)) if children >> child & 1]
    return leaves


def _thin(points, res):
    """Return the points that count, one for each voxel of res m."""
    points = points[(points[:, 2] > LOW) & (points[:, 2] < HIGH)
                    & (np.hypot(points[:, 0], points[:, 1]) < RANGE)]
    _, first = np.unique(np.floor(points / res).astype(int), axis=0, return_index=True)
    return points[first]


def _turned(points, yaw):
    """Return the points' x and y after a turn by yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    return c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]


def _candidates(block, points):
    """Return the best (x, y, yaw), each a different place, by correlation, best first."""
    res, reach = block.res, int(RANGE / block.res) + 1
    first = int(round((LOW - block.low[2]) / res))
    count = int(round((HIGH - LOW) / res)) // LAYERS
    # a hit counts for a voxel, half beside one, and against known free space
    layers = np.zeros((count, *block.cells.shape[:2]), dtype=np.float32)
    for index in range(count):
        start = first + index * LAYERS
        cut = block.cells[:, :, max(0, start):max(0, start + LAYERS)]
        if not cut.shape[2]:
            continue
        hit = (cut == OCCUPIED).any(axis=2)
        layers[index][(cut == FREE).any(axis=2)] = -0.5
        layers[index][ndimage.binary_dilation(hit, np.ones((3, 3), bool))] = 0.5
        layers[index][hit] = 1.0
    shape = [fft.next_fast_len(n + 2 * reach, real=True) for n in layers.shape[1:]]
    seen = fft.rfft2(layers, shape, workers=-1)
    layer = ((points[:, 2] - LOW) / (LAYERS * res)).astype(int).clip(0, count - 1)
    # the robot stood where nothing is in the way and the lidar saw the space to be free
    body = block.cells[:, :, max(0, first):first + int(1.2 / res)]
    open_ = ((body == FREE).any(axis=2) & ~(body == OCCUPIED).any(axis=2))
    scores = np.empty((YAWS, *open_.shape), dtype=np.float32)
    for index in range(YAWS):
        x, y = _turned(points, 2 * math.pi * index / YAWS)
        scan = np.zeros((count, *shape), dtype=np.float32)
        np.add.at(scan, (layer, np.floor(x / res + 0.5).astype(int) % shape[0],
                         np.floor(y / res + 0.5).astype(int) % shape[1]), 1.0)
        match = fft.irfft2((seen * np.conj(fft.rfft2(scan, workers=-1))).sum(axis=0), shape,
                           workers=-1)
        scores[index] = np.where(open_, match[:open_.shape[0], :open_.shape[1]], -np.inf)
    found = []
    far_yaw, far = int(APART_RAD / (2 * math.pi) * YAWS), int(APART_M / res)
    while len(found) < CANDIDATES and np.isfinite(scores.max()):
        index, i, j = np.unravel_index(scores.argmax(), scores.shape)
        yaw = 2 * math.pi * index / YAWS
        found.append((block.low[0] + (i + 0.5) * res, block.low[1] + (j + 0.5) * res, yaw))
        near = np.arange(index - far_yaw, index + far_yaw + 1) % YAWS
        scores[near, max(0, i - far):i + far + 1, max(0, j - far):j + far + 1] = -np.inf
    return found


def find_pose(block, cloud):
    """
    Return the Found pose of the cloud's frame in a place's map.

    cloud: (n, 3) points (m), z up from the floor, the robot at about x = y = 0.
    ValueError says why the pose is not known: too few points, nothing in the map like them, or
    more than one place that is.
    """
    points = _thin(np.asarray(cloud, dtype=float), block.res)
    if len(points) < 200:
        raise ValueError(f'the lidar sees only {len(points)} voxels of the room')
    pad = int(1.0 / block.res)
    away = ndimage.distance_transform_edt(np.pad(block.cells, pad) != OCCUPIED) * block.res
    low = block.low - (pad - 0.5) * block.res

    def distances(pose):
        """Return each point's distance to the nearest occupied voxel, at most 1 m."""
        x, y = _turned(points, pose[2])
        at = (np.stack([x + pose[0], y + pose[1], points[:, 2]]) - low[:, None]) / block.res
        return np.minimum(ndimage.map_coordinates(away, at, order=1, mode='constant', cval=1.0),
                          1.0)

    fitted = []
    for start in _candidates(block, points):
        pose = optimize.least_squares(distances, start, loss='cauchy', f_scale=block.res,
                                      x_scale=(0.1, 0.1, 0.03), diff_step=1e-3, max_nfev=40).x
        fitted.append((float((distances(pose) < NEAR).mean()), pose))
    fitted.sort(key=lambda entry: -entry[0])
    if not fitted:
        raise ValueError('the map has no open floor')
    share, (x, y, yaw) = fitted[0]
    others = [other for other, pose in fitted[1:]
              if math.hypot(pose[0] - x, pose[1] - y) > APART_M
              or abs(math.remainder(pose[2] - yaw, 2 * math.pi)) > APART_RAD]
    found = Found(x, y, math.remainder(yaw, 2 * math.pi), share, share - max(others, default=0.0))
    if share < MIN_SHARE:
        raise ValueError(f'this is not the mapped place, or it changed: at best {share:.0%} of '
                         'what the lidar sees is in the map')
    if found.lead < MIN_LEAD:
        raise ValueError(f'two spots in the map look alike ({share:.0%} and '
                         f'{share - found.lead:.0%} of what the lidar sees)')
    return found
