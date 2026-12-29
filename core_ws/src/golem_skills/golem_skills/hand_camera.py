"""
Pair each hand camera's colour frame with its aligned depth, by stamp, for the visual servo.

The hand cameras publish the RealSense driver's topics (the profile's
hand_camera_ns): a JPEG colour frame, the depth aligned to the colour grid
(compressedDepth, uint16 mm) and the colour intrinsics. HandCameraCache keeps
the last frames of each stream; frame() pairs a colour frame with the depth
whose stamp is nearest it, within HAND_PAIR_MAX_SKEW_SEC, and decodes that
into a HandFrame. mask_point and box_point lift a SAM mask or a pixel box of
a HandFrame to one point in the camera's optical frame.
"""

from collections import deque
from dataclasses import dataclass, replace
import threading
from typing import Optional

import numpy as np

from .perception_utils import decode_compressed_depth_image, deproject_mask


# s: the widest stamp gap between a colour frame and the aligned depth paired
# with it. The sim renders both from one snapshot and stamps them alike (gap 0);
# the real D405 driver runs with enable_sync false at 30 fps, so its two streams
# can lie up to one frame period (33 ms) apart. Wider would let a depth image
# from another vantage point (before the hand moved) range a box measured on
# this colour frame.
HAND_PAIR_MAX_SKEW_SEC = 0.05
# frames kept per stream and camera: about 2 s at the real 30 fps, so a box
# source whose answer refers to a slightly older frame still finds it
HAND_FRAME_HISTORY = 60
# frames kept of the head camera: only its newest pair is read, so enough for a depth
# image to arrive after its colour frame
HEAD_FRAME_HISTORY = 5
# px: an object this near its image's edge may be cut there, its top face out of view.
# From such a cloud the top read 6 cm low in the Blocks sim (a 67 px sliver of a block at
# the image's bottom row), and the middle is that of the part in view.
EDGE_MARGIN_PX = 2


def stamp_tuple(stamp):
    """Return (sec, nanosec) of a builtin_interfaces/Time, for ordering stamps."""
    return (int(stamp.sec), int(stamp.nanosec))


def stamp_sec(stamp):
    """Return a builtin_interfaces/Time or (sec, nanosec) tuple as float seconds."""
    if isinstance(stamp, tuple):
        return stamp[0] + stamp[1] * 1e-9
    return stamp.sec + stamp.nanosec * 1e-9


def nearest_by_stamp(msgs, stamp, max_skew):
    """Return the message of `msgs` stamped nearest `stamp`, within `max_skew` [s], or None."""
    t = stamp_sec(stamp)
    best, best_dt = None, None
    for m in msgs:
        dt = abs(stamp_sec(m.header.stamp) - t)
        if dt <= max_skew and (best_dt is None or dt < best_dt):
            best, best_dt = m, dt
    return best


@dataclass(frozen=True)
class HandFrame:
    """Hold one hand-camera colour frame with its aligned depth and intrinsics."""

    # the JPEG colour frame, the box sources' and SAM's input
    color: object
    # m, HxW, aligned to the colour grid; 0 where the camera has no depth
    depth: np.ndarray
    # sensor_msgs/CameraInfo of the colour stream
    info: object
    # the optical frame the depth is in, when a header other than the colour
    # one names it (the head camera's depth); None: the colour header's
    optical_frame: Optional[str] = None

    @property
    def frame_id(self):
        """Return the optical frame: optical_frame, else the colour header's or intrinsics'."""
        return (self.optical_frame or self.color.header.frame_id
                or self.info.header.frame_id or None)

    @property
    def stamp(self):
        """Return the colour frame's capture stamp as (sec, nanosec)."""
        return stamp_tuple(self.color.header.stamp)


def make_hand_frame(color, depth_msg, info):
    """
    Decode `depth_msg` and build the HandFrame of `color`; return (frame, None) or (None, reason).

    The depth must be on the colour grid of `info`, where the boxes are measured.
    """
    if not info.width or not info.height:
        return None, 'no camera_info yet'
    if not (info.k[0] > 0.0 and info.k[4] > 0.0):
        return None, 'camera_info without intrinsics'
    try:
        depth = decode_compressed_depth_image(depth_msg).astype(np.float32) / 1000.0
    except (ValueError, TypeError) as e:
        return None, f'depth decode failed: {e}'
    if (int(info.height), int(info.width)) != depth.shape:
        return None, (f'depth {depth.shape[0]}x{depth.shape[1]} != camera_info '
                      f'{info.height}x{info.width}: the depth is not aligned to the '
                      'colour grid')
    return HandFrame(color, depth, info), None


class HandCameraCache:
    """Keep one camera's recent colour, aligned-depth and intrinsics messages."""

    def __init__(self, history=HAND_FRAME_HISTORY, max_skew=HAND_PAIR_MAX_SKEW_SEC,
                 depth_names_frame=False):
        """
        Hold up to `history` messages per stream; pair within `max_skew` [s].

        `depth_names_frame`: the depth's header names the optical frame (the head
        camera), not the colour's.
        """
        self._lock = threading.Lock()
        self._color = deque(maxlen=history)
        self._depth = deque(maxlen=history)
        self._info = None
        self.max_skew = max_skew
        self.depth_names_frame = depth_names_frame

    def add_color(self, msg):
        """Store a colour CompressedImage (subscription callback)."""
        with self._lock:
            self._color.append(msg)

    def add_depth(self, msg):
        """Store an aligned-depth CompressedImage (subscription callback)."""
        with self._lock:
            self._depth.append(msg)

    def set_info(self, msg):
        """Store the colour CameraInfo (subscription callback)."""
        with self._lock:
            self._info = msg

    def frame(self, after=None, stamp=None):
        """
        Return (HandFrame, None), or (None, reason); reason is None when there is no frame yet.

        With `stamp` ((sec, nanosec)), the colour frame nearest it within the
        skew; otherwise the newest colour frame that has a depth within the skew.
        The depth paired with it is the one stamped nearest it within max_skew.
        With `after` ((sec, nanosec) or None), both the colour frame and its depth
        are stamped strictly after it: a pair whose either half was captured
        before (while the hand still moved) is never returned.
        """
        with self._lock:
            colors, depths, info = list(self._color), list(self._depth), self._info
        if not colors or info is None:
            return None, None
        if after is not None:
            depths = [d for d in depths if stamp_tuple(d.header.stamp) > after]
        if stamp is not None:
            candidates = [c for c in [nearest_by_stamp(colors, stamp, self.max_skew)]
                          if c is not None]
        else:
            candidates = list(reversed(colors))
        candidates = [c for c in candidates
                      if after is None or stamp_tuple(c.header.stamp) > after]
        if not candidates:
            return None, None
        for color in candidates:
            depth = nearest_by_stamp(depths, color.header.stamp, self.max_skew)
            if depth is not None:
                frame, why = make_hand_frame(color, depth, info)
                if frame is not None and self.depth_names_frame:
                    frame = replace(frame, optical_frame=depth.header.frame_id or None)
                return frame, why
        return None, (f'no aligned depth within {self.max_skew * 1000:.0f} ms of the '
                      'colour frame')


def mask_point(frame, mask_msg, min_depth, max_depth, support_m=0.01):
    """
    Return one on-object (x, y, z) point [m, optical frame] of a mono8 mask on `frame`, or None.

    Back-projects the mask with the frame's aligned depth and takes the masked
    point nearest the mask's 3-D centroid, median-averaged with its neighbours
    within `support_m` [m]. Unlike the centroid, that point lies on the part
    even when the part is bent or hollow.
    """
    if frame is None or mask_msg is None:
        return None
    mask = mask_array(mask_msg)
    if mask.shape != frame.depth.shape:
        return None
    pts = _deproject(frame, mask, min_depth, max_depth)
    if len(pts) == 0:
        return None
    nearest = pts[np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1))]
    near = pts[np.linalg.norm(pts - nearest, axis=1) <= support_m]
    return np.median(near, axis=0)


def box_point(frame, box, min_depth, max_depth):
    """
    Return the median (x, y, z) point [m, optical frame] of the central quarter of a pixel box.

    `box` is [x1, y1, x2, y2] on `frame`'s colour grid. The central quarter
    (half the box's width and height, about its centre) keeps the box edges
    out: they pick up background depth, which on a small part is the support
    surface and would bias the range. None when no pixel there has depth.
    """
    if frame is None or box is None:
        return None
    mask = box_quarter_mask(frame.depth.shape, box)
    if mask is None:
        return None
    pts = _deproject(frame, mask, min_depth, max_depth)
    if len(pts) == 0:
        return None
    return np.median(pts, axis=0)


def lift(frame, mask, T, min_depth, max_depth):
    """
    Return the (N, 3) points [m] of `mask`'s pixels of `frame`, in the frame `T` maps into.

    `mask`: HxW bool on the colour grid, or None for every pixel; `T`: the 4x4
    transform from the camera's optical frame into the target frame, at the
    frame's stamp. Pixels with depth outside (`min_depth`, `max_depth`) are
    dropped. None when the mask is off the depth grid.
    """
    if mask is None:
        mask = np.ones(frame.depth.shape, dtype=bool)
    elif mask.shape != frame.depth.shape:
        return None
    pts = _deproject(frame, mask, min_depth, max_depth)
    T = np.asarray(T, dtype=float)
    return (pts @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def box_quarter_mask(shape, box):
    """Return the HxW bool mask of the central quarter of pixel box [x1, y1, x2, y2], or None."""
    h, w = shape
    cx_box = (box[0] + box[2]) / 2.0
    cy_box = (box[1] + box[3]) / 2.0
    half_w = max(1.0, abs(box[2] - box[0]) * 0.25)
    half_h = max(1.0, abs(box[3] - box[1]) * 0.25)
    u0, u1 = max(0, int(round(cx_box - half_w))), min(w, int(round(cx_box + half_w)))
    v0, v1 = max(0, int(round(cy_box - half_h))), min(h, int(round(cy_box + half_h)))
    if u1 <= u0 or v1 <= v0:
        return None
    mask = np.zeros((h, w), dtype=bool)
    mask[v0:v1, u0:u1] = True
    return mask


def mask_array(mask_msg):
    """Return a mono8 sensor_msgs/Image mask as an HxW bool array (pixels over 127)."""
    return (np.frombuffer(bytes(mask_msg.data), dtype=np.uint8)
            .reshape(mask_msg.height, mask_msg.width) > 127)


def mask_box(mask):
    """Return the pixel [x1, y1, x2, y2] around an HxW bool mask, or None for an empty one."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    return [float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)]


def cut_sides(box, width, height):
    """
    Return the sides of a width x height image where pixel box [x1, y1, x2, y2] may be cut.

    Those within EDGE_MARGIN_PX of the box, of 'left', 'right', 'top' and 'bottom'; an
    empty list for a box that is whole.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    gaps = {'left': min(x1, x2), 'right': width - 1 - max(x1, x2),
            'top': min(y1, y2), 'bottom': height - 1 - max(y1, y2)}
    return [side for side, gap in gaps.items() if gap <= EDGE_MARGIN_PX]


def _deproject(frame, mask, min_depth, max_depth):
    """Return the (N, 3) optical-frame points [m] of `mask`'s pixels with depth in range."""
    k = frame.info.k
    pts = deproject_mask(mask, frame.depth, k[0], k[4], k[2], k[5], min_depth, max_depth)
    return np.zeros((0, 3)) if pts is None else np.asarray(pts).reshape(-1, 3)
