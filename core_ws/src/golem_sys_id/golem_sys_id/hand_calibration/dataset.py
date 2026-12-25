"""
Write a calibration run to disk as it is taken.

    <parent>/hand_calibration_<YYYYmmdd-HHMMSS>/
      run.yaml                         arguments, board, topics, how the run ended, the gaps
      tf_static.yaml                   every static transform heard
      <arm>/camera_info.yaml           the colour camera's intrinsics
      <arm>/view_NNN.yaml              one look at the board
      images/<arm>/view_NNN_frame_K.jpg  its images, the bytes as the camera sent them

A view's images are written before its yaml, and every yaml appears whole or not at all, so a
run cut short at any moment holds only complete views. run.yaml says `running` until finish();
a run whose process died still says so.

Quaternions are xyzw, lengths metres. This module imports no ROS package.
"""

from datetime import datetime
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

IMAGES = 'images'


def plain(value):
    """Return `value` with numpy arrays and scalars, tuples and paths as plain YAML types."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    return value


def transform(T):
    """Return 4x4 pose `T` as {translation, rotation_xyzw}, or None for None."""
    if T is None:
        return None
    return {'translation': plain(np.asarray(T)[:3, 3]),
            'rotation_xyzw': plain(Rotation.from_matrix(np.asarray(T)[:3, :3]).as_quat())}


def matrix(saved):
    """Return the 4x4 pose that transform() returned as `saved`."""
    T = np.eye(4)
    T[:3, 3] = saved['translation']
    T[:3, :3] = Rotation.from_quat(saved['rotation_xyzw']).as_matrix()
    return T


def _write(path, data):
    """Write bytes `data` to `path`, which appears whole or not at all, and reach the disk."""
    part = path.with_name(f'.{path.name}.part')
    with open(part, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(part, path)


def write_yaml(path, value):
    """Write `value` to the YAML file `path`, which appears whole or not at all."""
    text = yaml.safe_dump(plain(value), sort_keys=False, default_flow_style=None, width=100)
    _write(path, text.encode())


class Dataset:
    """Hold one run's folder."""

    def __init__(self, parent, info, now=None):
        """
        Make the run's folder under `parent` and its first run.yaml from dict `info`.

        `now`: the datetime that names the folder, default the time now. FileExistsError when
        the folder is there already.
        """
        now = now or datetime.now()
        self.root = Path(parent).resolve() / f'hand_calibration_{now:%Y%m%d-%H%M%S}'
        self.root.mkdir(parents=True)
        (self.root / IMAGES).mkdir()
        self._counts = {}
        self._run = dict(info, started=now.isoformat(timespec='seconds'),
                         outcome={'state': 'running'})
        self._save_run()

    @property
    def images(self):
        """Return the folder that holds the images, one folder per arm."""
        return self.root / IMAGES

    def _save_run(self):
        """Write run.yaml."""
        write_yaml(self.root / 'run.yaml', self._run)

    def update(self, **info):
        """Add `info` to run.yaml."""
        self._run.update(info)
        self._save_run()

    def static_transforms(self, transforms):
        """Write tf_static.yaml from [(parent, child, 4x4)]."""
        write_yaml(self.root / 'tf_static.yaml',
                   [{'parent': parent, 'child': child, **transform(T)}
                    for parent, child, T in transforms])

    def _arm(self, arm):
        """Return `arm`'s folder, made with its images folder on first use."""
        (self.images / arm).mkdir(exist_ok=True)
        folder = self.root / arm
        folder.mkdir(exist_ok=True)
        return folder

    def camera(self, arm, info):
        """Write `arm`'s camera_info.yaml from dict `info`."""
        write_yaml(self._arm(arm) / 'camera_info.yaml', info)

    def add_view(self, arm, view, frames):
        """
        Write one look at the board and return its number, from 0 per arm.

        `view`: the view's dict; `frames`: [(image bytes, extension, dict)]. Each frame's dict is
        saved with `image`, its image's path relative to the run's folder.
        """
        folder = self._arm(arm)
        number = self._counts.get(arm, 0)
        self._counts[arm] = number + 1
        saved = []
        for k, (data, extension, frame) in enumerate(frames):
            image = Path(IMAGES) / arm / f'view_{number:03d}_frame_{k}.{extension}'
            _write(self.root / image, data)
            saved.append({'image': str(image), **frame})
        write_yaml(folder / f'view_{number:03d}.yaml',
                   {'view': number, 'arm': arm, **view, 'frames': saved})
        return number

    def finish(self, outcome, now=None):
        """Write how the run ended, dict `outcome`, to run.yaml."""
        now = now or datetime.now()
        self.update(ended=now.isoformat(timespec='seconds'), outcome=outcome)
