"""
Read the hand-camera calibration collector's settings file.

load_settings() turns config/<robot>/hand_calibration.yaml into a Settings and refuses a
missing, unknown or mistyped key, so a typo never leaves a clearance at some default.
example.hand_calibration.yaml documents every key.

This module imports no ROS package.
"""

from dataclasses import dataclass, fields, is_dataclass
import math
from typing import get_args, get_origin, get_type_hints, Optional

import yaml

ARMS = ('left', 'right')
# m, more than any stand's height: a larger surface_below_m was meant in another unit
SURFACE_BELOW_MAX_M = 2.0
# m, less than any surface a board stands on: a smaller surface_extent_m was also in
# another unit
SURFACE_EXTENT_MIN_M = 0.1
# s, less than the transforms are kept for (10 s)
SWAY_WINDOW_MAX_S = 8.0


@dataclass(frozen=True)
class ArmSettings:
    """Name one arm's camera mount link and its camera's topic namespace."""

    mount_frame: str
    camera_ns: str


@dataclass(frozen=True)
class FootSettings:
    """Name the feet's links."""

    left: str
    right: str


@dataclass(frozen=True)
class ArmsSettings:
    """Hold each arm's settings."""

    left: ArmSettings
    right: ArmSettings


@dataclass(frozen=True)
class MoveSettings:
    """Bound how the arm is moved (example.hand_calibration.yaml has the units)."""

    hop_m: float
    hop_rad: float
    hop_timeout_s: float
    home_timeout_s: float
    near_enough_m: float
    near_enough_rad: float
    back_off_m: tuple[float, ...]
    reach_m: float
    reach_rad: float
    joint_margin_rad: float
    foot_moved_m: float
    foot_moved_rad: float
    foot_slipped_m: float
    foot_slipped_rad: float


@dataclass(frozen=True)
class ClearanceSettings:
    """Set how far the arm stays from the board, its stand and the surface."""

    clearance_m: float
    mount_error_m: float
    watch_slack_m: float


@dataclass(frozen=True)
class SceneSettings:
    """Describe what stands around the board."""

    plate_margin_m: float
    plate_margin_squares: float
    plate_depth_m: float
    post_side_m: float
    surface_below_m: Optional[float]
    surface_extent_m: Optional[float]


@dataclass(frozen=True)
class CaptureSettings:
    """Set when frames are taken and which are good enough."""

    still_rad: float
    still_s: float
    still_timeout_s: float
    frames: int
    frame_gap_s: float
    burst_timeout_s: float
    tf_wait_s: float
    min_frames: int
    home_looks: int


@dataclass(frozen=True)
class SwaySettings:
    """Set how far the body may sway while a hand looks."""

    body_frame: str
    window_s: float
    limit_m: float
    limit_rad: float
    timeout_s: float


@dataclass(frozen=True)
class LimitSettings:
    """Set when the collector gives up."""

    faults_in_a_row: int
    refusals_in_a_row: int
    return_retries: int
    return_wait_s: float
    candidates: int
    proposal_rounds: int


@dataclass(frozen=True)
class Settings:
    """Hold every setting of a run."""

    robot: str
    home_config: str
    base_frame: str
    fixed_frame: str
    odom_frame: str
    feet: FootSettings
    arms: ArmsSettings
    color_stream: str
    move: MoveSettings
    clearance: ClearanceSettings
    scene: SceneSettings
    capture: CaptureSettings
    sway: SwaySettings
    limits: LimitSettings
    planner: dict


def _value(where, hint, value):
    """Return `value` as type `hint`; ValueError naming `where` when it is not one."""
    if is_dataclass(hint):
        return _section(where, hint, value)
    if get_origin(hint) is tuple:
        if not isinstance(value, list) or not value:
            raise ValueError(f'{where} must be a list with at least one item, not {value!r}')
        item = get_args(hint)[0]
        return tuple(_value(f'{where}[{i}]', item, v) for i, v in enumerate(value))
    if type(None) in get_args(hint):
        return None if value is None else _value(where, get_args(hint)[0], value)
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if hint is float:
        if not number or not math.isfinite(value) or value < 0:
            raise ValueError(f'{where} must be a finite number of at least 0, not {value!r}')
        return float(value)
    if hint is int:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{where} must be a whole number of at least 1, not {value!r}')
        return value
    if not isinstance(value, hint) or (hint is str and not value):
        raise ValueError(f'{where} must be a {hint.__name__}, not {value!r}')
    return value


def _section(where, cls, raw):
    """Return dataclass `cls` from mapping `raw`, whose keys must be exactly its fields."""
    if not isinstance(raw, dict):
        raise ValueError(f'{where} must be a mapping, not {raw!r}')
    names = [f.name for f in fields(cls)]
    prefix = f'{where}.' if where else ''
    unknown = [str(key) for key in raw if key not in names]
    if unknown:
        raise ValueError(f'unknown settings: {", ".join(prefix + key for key in unknown)}')
    missing = [name for name in names if name not in raw]
    if missing:
        raise ValueError(f'missing settings: {", ".join(prefix + name for name in missing)}')
    hints = get_type_hints(cls)
    return cls(**{name: _value(prefix + name, hints[name], raw[name]) for name in names})


def check_surface(scene):
    """Raise ValueError when a SceneSettings' surface would not be checked as it stands."""
    below, extent = scene.surface_below_m, scene.surface_extent_m
    # SAFETY: a surface out of reach or next to no size drops out of the clearance check silently
    if below is not None and not 0.0 <= below <= SURFACE_BELOW_MAX_M:
        raise ValueError(f'scene.surface_below_m must be 0 to {SURFACE_BELOW_MAX_M:g} m, '
                         f'not {below:g}')
    if extent is not None and not SURFACE_EXTENT_MIN_M <= extent < math.inf:
        raise ValueError('scene.surface_extent_m must be a finite number of at least '
                         f'{SURFACE_EXTENT_MIN_M:g} m, not {extent:g}')
    if below is not None and extent is None:
        raise ValueError('scene.surface_below_m needs scene.surface_extent_m too: the '
                         "distance from the board's centre to the surface's farthest corner")


def parse_settings(raw):
    """Return the Settings of a parsed settings file; ValueError for one that cannot run."""
    settings = _section('', Settings, raw)
    capture = settings.capture
    if capture.min_frames > capture.frames:
        raise ValueError(f'capture.min_frames ({capture.min_frames}) is more than '
                         f'capture.frames ({capture.frames})')
    for name in ('hop_m', 'hop_rad', 'hop_timeout_s', 'home_timeout_s'):
        if getattr(settings.move, name) <= 0.0:
            raise ValueError(f'move.{name} must be more than 0')
    if not 0.0 < settings.sway.window_s <= SWAY_WINDOW_MAX_S:
        raise ValueError(f'sway.window_s must be more than 0 and at most {SWAY_WINDOW_MAX_S:g} s')
    # SAFETY: clearance_m is the floor under every move, so it may not be contact
    if settings.clearance.clearance_m <= 0.0:
        raise ValueError('clearance.clearance_m must be more than 0')
    check_surface(settings.scene)
    return settings


def load_settings(path):
    """Return the Settings in the YAML file `path`; ValueError naming the file when unusable."""
    with open(path, encoding='utf-8') as stream:
        raw = yaml.safe_load(stream)
    try:
        return parse_settings(raw)
    except ValueError as error:
        raise ValueError(f'{path}: {error}') from None
