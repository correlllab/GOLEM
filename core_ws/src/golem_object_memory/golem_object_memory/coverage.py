"""
Keep which map cells the head camera has seen well enough to have recorded what is there.

A cell counts as observed when a frame of the memory shows it: enough of the frame's depth
pixels fall in it, within the useful range and below max_height, and the camera was nearly
still. The depth ends at the first surface, so what lies behind a wall or a counter is not
observed. The lidar map plays no part: a mapped cell the camera never saw is not observed.

World z = 0 is the floor (golem_slam levels `map` on it).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import cv2
import numpy as np

# bytes of compressed_depth_image_transport's ConfigHeader, ahead of the PNG
DEPTH_HEADER_BYTES = 12


@dataclass(frozen=True)
class CoverageSettings:
    """Hold what makes a view useful; the speed limits are unmeasured on the real robots."""

    resolution: float = 0.10      # m, side of a cell
    min_range: float = 0.3        # m from the camera
    max_range: float = 3.0        # m from the camera
    max_height: float = 1.4       # m above the floor: a wall cabinet does not hide a counter
    min_pixels: int = 3           # sampled depth pixels a cell needs in one frame
    pixel_stride: int = 4         # depth pixels are sampled every this many, both ways
    max_speed: float = 0.15       # m/s of the camera
    max_turn_rate: float = 0.25   # rad/s of the camera

    def check(self):
        """Raise ValueError for a setting that cannot be used."""
        for name in ('resolution', 'max_range', 'max_speed', 'max_turn_rate'):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f'{name} must be positive, not {value}')
        if not 0.0 <= self.min_range < self.max_range:
            raise ValueError('min_range must be at least 0 and below max_range')
        if not math.isfinite(self.max_height):
            raise ValueError('max_height must be finite')
        if self.min_pixels < 1 or self.pixel_stride < 1:
            raise ValueError('min_pixels and pixel_stride must be at least 1')


def decode_depth(data) -> np.ndarray:
    """Return compressedDepth bytes (16UC1 mm, PNG) as HxW m; ValueError if they are not that."""
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    image = (cv2.imdecode(raw[DEPTH_HEADER_BYTES:], cv2.IMREAD_UNCHANGED)
             if raw.size > DEPTH_HEADER_BYTES else None)
    if image is None or image.dtype != np.uint16 or image.ndim != 2:
        raise ValueError('not a 16UC1 PNG compressedDepth image')
    return image.astype(np.float32) / 1000.0


def camera_motion(before, after, seconds: float) -> tuple[float, float]:
    """Return the speed (m/s) and turn rate (rad/s) between two 4x4 camera poses."""
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    turn = before[:3, :3].T @ after[:3, :3]
    angle = math.acos(float(np.clip((np.trace(turn) - 1.0) / 2.0, -1.0, 1.0)))
    return float(np.linalg.norm(after[:3, 3] - before[:3, 3])) / seconds, angle / seconds


def observed_cells(depth, intrinsics, camera_pose, settings: CoverageSettings) -> np.ndarray:
    """
    Return the (N, 2) int cells (x, y in units of resolution) one depth image observes.

    depth: HxW m, 0 where unknown; intrinsics: (fx, fy, cx, cy) px on the depth's grid;
    camera_pose: 4x4, the optical frame (z forward) in the world.
    """
    fx, fy, cx, cy = intrinsics
    step = settings.pixel_stride
    z = np.asarray(depth, dtype=float)[::step, ::step]
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    points = np.stack(((u - cx) / fx * z, (v - cy) / fy * z, z), axis=-1).reshape(-1, 3)
    distance = np.linalg.norm(points, axis=1)
    useful = (np.isfinite(distance) & (points[:, 2] > 0.0)
              & (distance >= settings.min_range) & (distance <= settings.max_range))
    pose = np.asarray(camera_pose, dtype=float)
    world = points[useful] @ pose[:3, :3].T + pose[:3, 3]
    world = world[world[:, 2] <= settings.max_height]
    if not len(world):
        return np.empty((0, 2), dtype=int)
    cells, counts = np.unique(np.floor(world[:, :2] / settings.resolution).astype(int),
                              axis=0, return_counts=True)
    return cells[counts >= settings.min_pixels]


class Coverage:
    """
    Collect the observed cells of the frames that have reached the index.

    A frame's cells wait (expect) until the memory reports it indexed (indexed): a frame
    that cannot be recalled has not been observed. Callable from any thread.
    """

    def __init__(self):
        """Start with nothing observed."""
        self._lock = threading.Lock()
        self._waiting = {}
        self._cells = set()
        self._stamp_ns = 0
        self._version = 0

    def expect(self, image_path: str, cells, stamp_ns: int) -> None:
        """Hold the cells the frame at `image_path`, taken at stamp_ns, shows once indexed."""
        with self._lock:
            self._waiting[image_path] = (cells, int(stamp_ns))

    def indexed(self, image_path: str, success: bool) -> None:
        """Count the frame's cells as observed, or drop them when its indexing failed."""
        with self._lock:
            cells, stamp_ns = self._waiting.pop(image_path, (None, 0))
            if cells is None or not success:
                return
            self._cells.update(map(tuple, np.asarray(cells, dtype=int).tolist()))
            self._stamp_ns = max(self._stamp_ns, stamp_ns)
            self._version += 1

    def grid(self):
        """
        Return (version, stamp ns, (x0, y0) lowest cell, HxW int8 rows y, 100 observed, else 0).

        version counts the frames counted so far and the stamp is the newest one's; the
        grid is 0x0 while nothing is observed.
        """
        with self._lock:
            version, stamp_ns = self._version, self._stamp_ns
            cells = np.array(sorted(self._cells), dtype=int).reshape(-1, 2)
        if not len(cells):
            return version, stamp_ns, (0, 0), np.zeros((0, 0), dtype=np.int8)
        low = cells.min(axis=0)
        width, height = cells.max(axis=0) - low + 1
        data = np.zeros((height, width), dtype=np.int8)
        data[cells[:, 1] - low[1], cells[:, 0] - low[0]] = 100
        return version, stamp_ns, (int(low[0]), int(low[1])), data
