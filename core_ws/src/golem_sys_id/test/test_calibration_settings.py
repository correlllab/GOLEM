"""Test the hand-camera collector's settings files and what parse_settings refuses."""

import os

from golem_sys_id.hand_calibration.settings import load_settings, parse_settings
import pytest
import yaml

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'h12')
FILES = ('hand_calibration.yaml', 'example.hand_calibration.yaml')


@pytest.fixture
def raw():
    """Return the shipped file's contents, free to change."""
    with open(os.path.join(CONFIG, FILES[0]), encoding='utf-8') as stream:
        return yaml.safe_load(stream)


@pytest.mark.parametrize('name', FILES)
def test_the_shipped_files_load(name):
    """Both files parse and name the colour stream that simulator and robot publish."""
    settings = load_settings(os.path.join(CONFIG, name))
    assert settings.robot == 'h12'
    assert settings.color_stream == 'color/image_rect_raw/compressed'


@pytest.mark.parametrize('section, key, value, words', [
    ('clearance', 'clearance_m', float('nan'), 'clearance.clearance_m'),
    ('clearance', 'clearance_m', -0.01, 'clearance.clearance_m'),
    ('clearance', 'mount_error_m', '0.02', 'clearance.mount_error_m'),
    ('clearance', 'clearance_m', 0.0, 'clearance.clearance_m must be more than 0'),
    ('clearance', 'clearence_m', 0.03, 'unknown settings: clearance.clearence_m'),
    ('scene', 'post_side_m', None, 'scene.post_side_m'),
    ('scene', 'surface_below_m', 250.0, 'scene.surface_below_m must be 0 to 2 m'),
    ('scene', 'surface_below_m', 0.25, 'scene.surface_below_m needs scene.surface_extent_m'),
    ('scene', 'surface_extent_m', 0.0, 'scene.surface_extent_m must be'),
    ('move', 'hop_m', 0.0, 'move.hop_m'),
    ('move', 'back_off_m', [], 'move.back_off_m'),
    ('capture', 'min_frames', 6, 'capture.min_frames'),
    ('sway', 'window_s', 9.0, 'sway.window_s'),
    ('capture', 'frames', True, 'capture.frames'),
])
def test_a_setting_that_cannot_run_is_refused(raw, section, key, value, words):
    """A mistyped, unknown or out-of-range setting is named, never replaced by a default."""
    raw[section][key] = value
    with pytest.raises(ValueError, match=words):
        parse_settings(raw)


def test_a_missing_setting_is_refused(raw):
    """A clearance left out is an error."""
    del raw['clearance']['mount_error_m']
    with pytest.raises(ValueError, match='missing settings: clearance.mount_error_m'):
        parse_settings(raw)


def test_an_unusable_file_is_named(tmp_path):
    """The error says which file is wrong."""
    path = tmp_path / 'bad.yaml'
    path.write_text('robot: h12\n')
    with pytest.raises(ValueError, match='bad.yaml: missing settings'):
        load_settings(path)
