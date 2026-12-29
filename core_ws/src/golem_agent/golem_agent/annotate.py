"""
Draw coordinate frames into a camera picture.

Poses are 4x4 transforms into the camera's optical frame (x right, y down, z ahead, m). Nothing
here knows whether a frame is hidden behind something: it is drawn all the same.
"""

from collections import namedtuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# m: how long each axis is drawn
AXIS_M = 0.10
# m: a point nearer to the camera plane than this is not in the picture
NEAREST_M = 0.03
# BGR of the axes x, y, z
AXIS_COLORS = ((0, 0, 255), (0, 200, 0), (255, 80, 0))
FONT, FONT_SCALE, FONT_WIDTH = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
# px between a label and its frame's origin, and round its text
LABEL_GAP, LABEL_PAD = 10, 3
# how far past the picture's edges, in its sizes, a point is still projected: far outside, a
# lens model folds points back into the picture
FAR_OUTSIDE = 0.5

# a frame that is in the picture: its origin and the ends of its x, y and z axis (px; None for
# an end that cannot be drawn), and how far ahead of the camera it lies (m)
Mark = namedtuple('Mark', 'name origin ends ahead_m')


def pose_matrix(position, rotation):
    """Return the 4x4 pose of a position (its x, y, z, m) and a Quaternion."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(
        [rotation.x, rotation.y, rotation.z, rotation.w]).as_matrix()
    pose[:3, 3] = position.x, position.y, position.z
    return pose


def project(points, info, margin=0.0):
    """
    Return the pixel (x, y) of each of the (N, 3) `points`, None for one outside the picture.

    `info`: the picture's sensor_msgs CameraInfo. `margin`: how far outside, in the picture's
    sizes, still counts.
    """
    k = np.array(info.k, dtype=float).reshape(3, 3)
    size = np.array([info.width, info.height], dtype=float)
    pixels = []
    for point in np.asarray(points, dtype=float).reshape(-1, 3):
        if not point[2] > NEAREST_M:
            pixels.append(None)
            continue
        straight = (k @ (point / point[2]))[:2]
        if np.any(straight < -FAR_OUTSIDE * size) or np.any(straight > (1 + FAR_OUTSIDE) * size):
            pixels.append(None)
            continue
        found, _ = cv2.projectPoints(point.reshape(1, 1, 3), np.zeros(3), np.zeros(3), k,
                                     np.array(info.d, dtype=float) if len(info.d) else None)
        pixel = found.reshape(2)
        inside = np.all(pixel >= -margin * size) and np.all(pixel <= (1 + margin) * size - 1)
        pixels.append(tuple(pixel.tolist()) if inside else None)
    return pixels


def find_mark(name, camera_from_frame, info):
    """Return (the Mark of frame `name`, None), or (None, why it is not in the picture)."""
    origin = camera_from_frame[:3, 3]
    if not origin[2] > NEAREST_M:
        return None, 'behind the camera'
    pixel, = project([origin], info)
    if pixel is None:
        return None, 'outside the picture'
    ends = project(origin + AXIS_M * camera_from_frame[:3, :3].T, info, FAR_OUTSIDE)
    return Mark(name, pixel, tuple(ends), float(origin[2])), None


def _apart(box, other):
    """Return whether two boxes (x, y, width, height) do not touch."""
    return (box[0] + box[2] <= other[0] or other[0] + other[2] <= box[0]
            or box[1] + box[3] <= other[1] or other[1] + other[3] <= box[1])


def place_labels(marks, size, sizes):
    """
    Return the top left corner (px) of each mark's label, clear of all other labels and axes.

    Where there is no room for that, a label may lie over an axis, and only then over another
    label. `size`: the picture's (width, height); `sizes`: each label's (width, height), px.
    """
    axes = [(*(np.array(mark.origin) + t * np.subtract(end, mark.origin) - 2), 4, 4)
            for mark in marks for end in mark.ends if end is not None
            for t in np.linspace(0.0, 1.0, 12)]
    labels = []
    for mark, (w, h) in zip(marks, sizes):
        x, y = mark.origin
        # beside the origin first, then ever farther up and down
        tries = [(x + LABEL_GAP if right else x - LABEL_GAP - w, y - h / 2 + side * k * (h + 2))
                 for k in range(int(size[1] / (h + 2)) + 1) for side in ((-1, 1) if k else (1,))
                 for right in (True, False)]
        tries = [(int(min(max(0.0, a), size[0] - w)), int(b), w, h)
                 for a, b in tries if 0 <= b <= size[1] - h] or [(0, 0, w, h)]
        clear = [box for box in tries if all(_apart(box, other) for other in labels)] or tries
        free = [box for box in clear if all(_apart(box, axis) for axis in axes)] or clear
        labels.append(free[0])
    return [box[:2] for box in labels]


def draw(jpeg, marks):
    """Return `jpeg` (bytes) with each Mark's axes and name drawn, as jpeg bytes."""
    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        raise ValueError('the picture cannot be decoded')
    texts = [cv2.getTextSize(mark.name, FONT, FONT_SCALE, FONT_WIDTH)[0] for mark in marks]
    sizes = [(w + 2 * LABEL_PAD, h + 2 * LABEL_PAD) for w, h in texts]
    corners = place_labels(marks, (picture.shape[1], picture.shape[0]), sizes)

    def px(point):
        """Return a pixel as cv2 takes it."""
        return int(round(point[0])), int(round(point[1]))

    for mark, (w, h), (a, b) in zip(marks, sizes, corners):
        # a thin line ties a label that had to move away to its frame
        nearest = (min(max(mark.origin[0], a), a + w), min(max(mark.origin[1], b), b + h))
        if np.hypot(*np.subtract(nearest, mark.origin)) > 2 * LABEL_GAP:
            cv2.line(picture, px(mark.origin), px(nearest), (255, 255, 255), 1, cv2.LINE_AA)
    for mark in marks:
        for end, color in zip(mark.ends, AXIS_COLORS):
            if end is not None:
                cv2.line(picture, px(mark.origin), px(end), color, 2, cv2.LINE_AA)
        cv2.circle(picture, px(mark.origin), 3, (255, 255, 255), -1, cv2.LINE_AA)
    for mark, (w, h), (a, b) in zip(marks, sizes, corners):
        cv2.rectangle(picture, (a, b), (a + w, b + h), (0, 0, 0), -1)
        cv2.putText(picture, mark.name, (a + LABEL_PAD, b + h - LABEL_PAD), FONT, FONT_SCALE,
                    (255, 255, 255), FONT_WIDTH, cv2.LINE_AA)
    done, data = cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not done:
        raise ValueError('the picture cannot be encoded')
    return data.tobytes()
