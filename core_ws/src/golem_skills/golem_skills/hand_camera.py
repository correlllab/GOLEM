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

import cv2
import numpy as np

from .perception_utils import decode_compressed_depth_image, deproject_mask


# s: the widest stamp gap between a colour frame and the aligned depth paired
# with it. The sim renders both from one snapshot and stamps them alike (gap 0);
# the real D405 driver runs with enable_sync false at 15 fps, so the depth nearest a
# colour frame can lie up to half a frame period (33 ms) from it. Wider would let a depth image
# from another vantage point (before the hand moved) range a box measured on
# this colour frame.
HAND_PAIR_MAX_SKEW_SEC = 0.05
# frames kept per stream and camera: about 4 s at the real 15 fps, so a box
# source whose answer refers to a slightly older frame still finds it
HAND_FRAME_HISTORY = 60
# frames kept of the head camera: only its newest pair is read, so enough for a depth
# image to arrive after its colour frame
HEAD_FRAME_HISTORY = 5
# px: an object this near its image's edge may be cut there, its top face out of view.
# From such a cloud the top read 6 cm low in the Blocks sim (a 67 px sliver of a block at
# the image's bottom row), and the middle is that of the part in view.
EDGE_MARGIN_PX = 2
# px: how far in from a mask's outline its pixels may lie on what is behind or in front
# of the object: a mask is off by a pixel or two, and a depth camera mixes both there
# (set on the simulator's sharp edges; the rim's width is unmeasured on the real H1-2)
MASK_RIM_PX = 3
# share of the depth by which one pixel's depth may differ from its neighbour's on the
# same object. A face seen at a grazing angle of 5 deg or more stays within it (one pixel
# is 0.0023 rad); the support behind an edge 1 cm high lies beyond it
MASK_RIM_STEP = 0.03
# longest sides of the mask by which an object's points may differ in depth from its
# middle: a thin thing that points away from a camera 20 deg above it stays within it
FAR_SIZES = 1.5
# share of a mask's inside that may lie farther off: more moves the 2nd percentile of the
# points (grasp_synthesis.common.robust_extents), and with it the object's size
FAR_SHARE = 0.02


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


def trim_rim(mask, depth):
    """
    Return `mask` without the rim pixels whose depth does not continue the mask's inside.

    `mask`: HxW bool, `depth`: HxW [m], 0 where unknown, on the same grid. The inside is
    the mask less its outer MASK_RIM_PX pixels (the image's edge is no outline). It grows
    back out as many pixels, each time to the neighbours in the mask whose depth is
    within MASK_RIM_STEP of its own. A rim pixel not reached so shows the support behind
    the object, or what stands in front of it, and is left out. Parts too thin to have an
    inside stay whole.
    """
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return mask.copy()
    side = 2 * MASK_RIM_PX + 1
    # one pixel wider than the mask, for the erosion to see what is outside it; at the
    # image's edge there is nothing more, which cv2 takes as inside
    crop = tuple(slice(max(0, i[0] - 1), i[-1] + 2) for i in (rows, cols))
    m, d = mask[crop], np.where(mask, depth, 0.0)[crop]
    inside = cv2.erode(m.astype(np.uint8), np.ones((side, side), np.uint8)) > 0
    near, reached = inside.copy(), inside & (d > 0.0)
    for _ in range(MASK_RIM_PX):
        near = m & (cv2.dilate(near.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        reached = _grow_along_depth(reached, d)
    out = mask.copy()
    out[crop] &= reached | ~near
    return out


def _grow_along_depth(region, depth):
    """Return bool `region` with every neighbour whose depth is within MASK_RIM_STEP of its own."""
    h, w = region.shape
    own = np.pad(np.where(region, depth, np.nan), 1, constant_values=np.nan)
    out = region.copy()
    for dv in (0, 1, 2):
        for du in (0, 1, 2):
            beside = own[dv:dv + h, du:du + w]
            out |= np.abs(depth - beside) <= MASK_RIM_STEP * beside
    return out


def own_pixels(frame, mask, min_depth, max_depth, least):
    """
    Return (the pixels of an object's `mask` on `frame` that show it, None) or (None, why not).

    `mask`: HxW bool; pixels with depth outside (`min_depth`, `max_depth`) [m] give no points
    (lift) and are not judged. A mask is off by a pixel or two, so its rim may show what is
    behind or in front of the object: such pixels are left out (trim_rim; the rim stays when
    fewer than `least` pixels with depth would remain), and so is what lies farther from the
    mask's middle depth than FAR_SIZES of its longest side. A mask with more than FAR_SHARE of
    that in its inside, or that loses half its pixels with its rim, shows a second thing, a
    finger in front of the object or what is behind it; the points would have the size and
    middle of both, or be the finger's.
    """
    if mask.shape != frame.depth.shape:
        return None, f'a mask of {mask.shape} on a depth image of {frame.depth.shape}'
    in_range = (frame.depth > min_depth) & (frame.depth < max_depth)
    depth = np.where(in_range, frame.depth, 0.0)
    known = mask & in_range
    kept = trim_rim(mask, depth)
    if (kept & known).sum() < min(least, known.sum()):
        kept = mask.copy()
    if 0 < 2 * (kept & known).sum() <= known.sum():
        return None, 'half of its mask or more lies at another depth than its inside'
    if not (kept & known).any():
        return kept, None
    middle = float(np.median(depth[kept & known]))
    x1, y1, x2, y2 = mask_box(mask)
    limit = FAR_SIZES * max(x2 - x1, y2 - y1) * middle / frame.info.k[0]
    far = kept & known & (np.abs(depth - middle) > limit)
    side = 2 * MASK_RIM_PX + 1
    patch = far & (cv2.erode(mask.astype(np.uint8), np.ones((side, side), np.uint8)) > 0)
    if patch.sum() > FAR_SHARE * known.sum():
        off = float(np.median(depth[patch])) - middle
        return None, (f'{100.0 * patch.sum() / known.sum():.0f} % of its mask lies '
                      f'{abs(off) * 100:.0f} cm {"behind" if off > 0 else "in front of"} the '
                      'rest, on something else')
    return kept & ~far, None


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
