"""Test that a calibration run on disk is complete, untouched and usable when cut short."""

from datetime import datetime

from golem_sys_id.hand_calibration import dataset as module
from golem_sys_id.hand_calibration.dataset import Dataset, transform
import numpy as np
import pytest
import yaml

NOW = datetime(2026, 1, 2, 3, 4, 5)
JPEG = b'\xff\xd8 not decoded, not re-encoded \xff\xd9'


def read(path):
    """Return a YAML file's contents."""
    return yaml.safe_load(path.read_text())


@pytest.fixture
def run(tmp_path):
    """Return a new run's Dataset."""
    return Dataset(tmp_path, {'board': {'cols': 8}}, NOW)


def test_a_run_has_the_agreed_layout(run, tmp_path):
    """Images lie flat per arm, and each frame's yaml names its image from the run's folder."""
    run.camera('left', {'width': 848, 'd': np.array([0.1, 0.2])})
    run.static_transforms([('a', 'b', np.eye(4))])
    assert run.add_view('left', {'accepted': True}, [(JPEG, 'jpg', {'rms_px': np.float64(0.5)}),
                                                     (JPEG, 'jpg', {'rms_px': 0.6})]) == 0
    assert run.add_view('left', {'accepted': False}, []) == 1
    assert run.add_view('right', {'accepted': True}, [(JPEG, 'jpg', {})]) == 0
    root = tmp_path / 'hand_calibration_20260102-030405'
    assert run.root == root and run.images == root / 'images'
    files = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
    assert files == {
        'run.yaml', 'tf_static.yaml', 'left/camera_info.yaml', 'left/view_000.yaml',
        'left/view_001.yaml', 'right/view_000.yaml', 'images/left/view_000_frame_0.jpg',
        'images/left/view_000_frame_1.jpg', 'images/right/view_000_frame_0.jpg'}
    view = read(root / 'left/view_000.yaml')
    assert view['frames'][1] == {'image': 'images/left/view_000_frame_1.jpg', 'rms_px': 0.6}
    assert (root / view['frames'][0]['image']).read_bytes() == JPEG
    assert read(root / 'left/camera_info.yaml')['d'] == [0.1, 0.2]
    assert read(root / 'tf_static.yaml')[0]['rotation_xyzw'] == [0.0, 0.0, 0.0, 1.0]


def test_run_yaml_says_how_the_run_ended(run):
    """It says running until finish(), and keeps what it was given at the start."""
    path = run.root / 'run.yaml'
    assert read(path)['outcome'] == {'state': 'running'}
    run.finish({'state': 'stopped', 'kind': 'heartbeat'}, NOW)
    ended = read(path)
    assert ended['outcome'] == {'state': 'stopped', 'kind': 'heartbeat'}
    assert ended['board'] == {'cols': 8} and ended['ended'] == '2026-01-02T03:04:05'


def test_a_run_killed_while_writing_a_view_leaves_no_half_view(run, monkeypatch):
    """The images come first, so a yaml never names an image that is not there."""
    written = []
    real = module._write

    def killed_at_the_yaml(path, data):
        """Write images and die at the view's yaml."""
        written.append(path.name)
        if path.suffix == '.yaml':
            raise KeyboardInterrupt
        real(path, data)

    monkeypatch.setattr(module, '_write', killed_at_the_yaml)
    with pytest.raises(KeyboardInterrupt):
        run.add_view('left', {}, [(JPEG, 'jpg', {})])
    assert written == ['view_000_frame_0.jpg', 'view_000.yaml']
    assert not list((run.root / 'left').iterdir())


def test_two_runs_never_share_a_folder(run, tmp_path):
    """A second run in the same second is refused rather than mixed in."""
    with pytest.raises(FileExistsError):
        Dataset(tmp_path, {}, NOW)


def test_a_missing_pose_is_null():
    """No odometry is saved as null, not as an identity pose."""
    assert transform(None) is None
