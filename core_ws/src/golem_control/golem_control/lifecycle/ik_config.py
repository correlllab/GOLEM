"""
Load upper-body IK controller configs (config/<robot>/ik/<name>.yaml).

load_ik_config(robot, name_or_path) validates every key, fills defaults, and computes
per-body-slot gain and clip arrays. Schema: config/example.ik.yaml.
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
import numpy as np
import yaml

from golem_control.model.profile import RobotProfile, known_robots, load_profile, robot_config

__all__ = ['SAFETY_INPUT_PREFIX', 'SAFETY_OUTPUT_TOPIC', 'load_ik_config']

# SAFETY: controllers write only golem_safety's inputs; golem_safety is the sole /lowcmd writer
SAFETY_INPUT_PREFIX = '/safety/'
SAFETY_OUTPUT_TOPIC = '/lowcmd'

TOPIC_DEFAULTS = {
    'low_cmd': '/safety/lowcmd_upper_in',
    'low_state': '/lowstate',
}
CONTROLLER_DEFAULTS = {
    'v_lim': 1.0,
    'w_lim': 2.0,
    'dq_lim': 1.0,
    'd_min': 0.02,
    'timeout': 10.0,
    'threshold_ik': 0.001,
    'threshold_linear': 0.002,
    'threshold_angular': 0.01,
    'state_timeout': 5.0,
    'startup_timeout': 30.0,
    'startup_move_timeout': 30.0,
    'follow_tolerance': 0.05,
}
NON_NEGATIVE_CONTROLLER_KEYS = ('d_min', 'follow_tolerance')
FREQUENCY_DEFAULTS = {
    'ctrl_hz': 50.0,
    'pub_hz': 500.0,
    'check_hz': 1000.0,
}
CLIP_DEFAULTS = {
    'position_offset': 0.001,
    'velocity_ratio': 0.10,
    'torque_ratio': 0.25,
}
PLANNER_POSITIVE_KEYS = ('timeout', 'moving_speed', 'dt', 'validity_resolution')
PLANNER_NON_NEGATIVE_KEYS = (
    'simplify_time',
    'frame_limit_margin',
    'frame_z_corridor_margin',
    'start_limit_tolerance',
)
PLANNER_COUNT_KEYS = (
    'min_interpolation_steps',
    'max_interpolation_steps',
    'constraint_check_steps',
)
PLANNER_BOUND_KEYS = (
    'frame_x_max',
    'frame_y_min',
    'frame_y_max',
    'frame_z_min',
    'frame_z_max',
)
PLANNER_KEYS = frozenset(
    PLANNER_POSITIVE_KEYS
    + PLANNER_NON_NEGATIVE_KEYS
    + PLANNER_COUNT_KEYS
    + PLANNER_BOUND_KEYS
    + ('frame_names',)
)
SECTION_KEYS = {
    'topics': frozenset(TOPIC_DEFAULTS),
    'controller': (
        frozenset(CONTROLLER_DEFAULTS) | {'hold_targets', 'imu_frame', 'max_state_lag_ms'}
    ),
    'planner': PLANNER_KEYS,
    'frequency': frozenset(FREQUENCY_DEFAULTS),
    'gains': frozenset(('kp', 'kd', 'ki')),
    'limits': frozenset(('clip', 'integral')),
}


class _Where:
    """Build config validation errors naming the robot, file and key."""

    def __init__(self, robot: str, source: str):
        """Record robot and source path."""
        self.robot = robot
        self.source = source

    def error(self, key: str, what: str) -> ValueError:
        """Return a ValueError describing what failed for key."""
        where = f"key '{key}': " if key else ''
        return ValueError(f'IK config {self.source} (robot {self.robot}): {where}{what}')


def _section(where: _Where, raw: dict, name: str) -> dict:
    """Return validated mapping for section name (or empty dict when omitted)."""
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise where.error(name, 'must be a mapping')
    for key in value:
        if key not in SECTION_KEYS[name]:
            raise where.error(f'{name}.{key}', 'unknown key')
    return value


def _number(where: _Where, key: str, value) -> float:
    """Return finite float (accepting scientific-notation strings from PyYAML)."""
    if isinstance(value, bool):
        raise where.error(key, f'must be a number, not {value!r}')
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise where.error(key, f'must be a number, not {value!r}') from None
    if not isinstance(value, (int, float)):
        raise where.error(key, f'must be a number, not {value!r}')
    value = float(value)
    if not math.isfinite(value):
        raise where.error(key, f'must be finite, not {value}')
    return value


def _positive(where: _Where, key: str, value) -> float:
    """Return positive finite float."""
    num = _number(where, key, value)
    if num <= 0.0:
        raise where.error(key, f'must be positive, not {num}')
    return num


def _non_negative(where: _Where, key: str, value) -> float:
    """Return non-negative finite float."""
    num = _number(where, key, value)
    if num < 0.0:
        raise where.error(key, f'must be 0 or positive, not {num}')
    return num


def _count(where: _Where, key: str, value) -> int:
    """Return whole number >= 1."""
    num = _number(where, key, value)
    if not num.is_integer() or num < 1:
        raise where.error(key, f'must be a whole number of at least 1, not {value!r}')
    return int(num)


def _text(where: _Where, key: str, value) -> str:
    """Return non-empty string."""
    if not isinstance(value, str) or not value:
        raise where.error(key, f'must be a non-empty string, not {value!r}')
    return value


def _frame_names(where: _Where, key: str, value) -> list[str]:
    """Return [left, right] planner frame names."""
    if not isinstance(value, list) or len(value) != 2:
        raise where.error(
            key, f'must be a list of two frame names, [left, right], not {value!r}'
        )
    return [_text(where, key, item) for item in value]


def _topic(where: _Where, key: str, value) -> str:
    """Validate ROS topic name; refuse DDS rt/* names."""
    topic = _text(where, key, value)
    if topic.startswith('rt/'):
        raise where.error(
            key, f"'{topic}' is a DDS name: give the ROS topic '/{topic[len('rt/'):]}'"
        )
    if not topic.startswith('/'):
        raise where.error(key, f"'{topic}' must be a ROS topic name starting with '/'")
    return topic


def _joint_values(where: _Where, key: str, value, profile: RobotProfile) -> np.ndarray:
    """Expand scalar, upper_slots list, or body_joints list to per-body-slot float64."""
    count = len(profile.body_joints)
    upper = list(profile.upper_slots)
    if isinstance(value, list):
        values = np.array([_number(where, key, v) for v in value], dtype=np.float64)
        if len(values) == count:
            return values
        if len(values) == len(upper):
            full = np.zeros(count, dtype=np.float64)
            full[upper] = values
            return full
    elif not isinstance(value, dict):
        return np.full(count, _number(where, key, value), dtype=np.float64)
    raise where.error(
        key,
        f'must be a number, a list of {count} (every body joint) or a '
        f'list of {len(upper)} (the upper body), not {value!r}',
    )


def _gains(where: _Where, gains: dict, profile: RobotProfile) -> dict:
    """Validate kp, kd and ki per body slot (float32, legs 0)."""
    missing = [name for name in ('kp', 'kd', 'ki') if name not in gains]
    if missing:
        raise where.error('gains', f'kp, kd and ki must be given; missing {", ".join(missing)}')
    upper = list(profile.upper_slots)
    out = {}
    for name in ('kp', 'kd', 'ki'):
        key = f'gains.{name}'
        value = gains[name]
        full = np.zeros(len(profile.body_joints), dtype=np.float64)
        if isinstance(value, list) and len(value) == len(upper):
            full[upper] = [_number(where, key, v) for v in value]
        elif isinstance(value, (list, dict)):
            raise where.error(
                key, f'must be a number or a list of {len(upper)} (the upper body), not {value!r}'
            )
        else:
            full[upper] = _number(where, key, value)
        out[name] = full.astype(np.float32)
    return out


def _clip_limits(where: _Where, limits: dict, profile: RobotProfile) -> dict:
    """Compute q_clip_limits, dq_clip_limits, tau_clip_limits and integral_limits."""
    policy = limits.get('clip', {})
    if not isinstance(policy, dict):
        raise where.error('limits.clip', 'must be a mapping')
    for key in policy:
        if key not in CLIP_DEFAULTS:
            raise where.error(f'limits.clip.{key}', 'unknown key')
    values = {
        key: _joint_values(where, f'limits.clip.{key}', policy.get(key, default), profile)
        for key, default in CLIP_DEFAULTS.items()
    }
    for key, value in values.items():
        if np.any(value < 0.0):
            slot = int(np.argmax(value < 0.0))
            raise where.error(
                f'limits.clip.{key}',
                f'must be 0 or positive, not {value[slot]} (joint {profile.body_joints[slot]})',
            )
    offset = values['position_offset']
    q_limits = np.stack([profile.q_low + offset, profile.q_high - offset], axis=1)
    for slot, (low, high) in enumerate(q_limits):
        if low >= high:
            raise where.error(
                'limits.clip.position_offset',
                f'too large for joint {slot} ({profile.body_joints[slot]}): '
                f'it leaves [{low}, {high}]',
            )
    tau_limits = profile.tau_max * values['torque_ratio']
    integral = limits.get('integral')
    integral_limits = tau_limits.copy()
    if integral is not None:
        given = _joint_values(where, 'limits.integral', integral, profile)
        if np.any(given < 0.0):
            slot = int(np.argmax(given < 0.0))
            raise where.error(
                'limits.integral',
                f'must be 0 or positive, not {given[slot]} (joint {profile.body_joints[slot]})',
            )
        integral_limits = np.minimum(given, tau_limits)
    return {
        'q_clip_limits': q_limits,
        'dq_clip_limits': profile.dq_max * values['velocity_ratio'],
        'tau_clip_limits': tau_limits,
        'integral_limits': integral_limits,
    }


def _planner(where: _Where, planner: dict, profile: RobotProfile) -> dict:
    """Validate optional planner section consumed by golem_ompl."""
    checks = {key: _positive for key in PLANNER_POSITIVE_KEYS}
    checks.update({key: _non_negative for key in PLANNER_NON_NEGATIVE_KEYS})
    checks.update({key: _count for key in PLANNER_COUNT_KEYS})
    checks['frame_names'] = _frame_names
    out = {}
    for key, value in planner.items():
        if key in PLANNER_BOUND_KEYS:
            out[key] = None if value is None else _number(where, f'planner.{key}', value)
        else:
            out[key] = checks[key](where, f'planner.{key}', value)
    out.setdefault('frame_names', list(profile.planner_frames))
    return out


def _hold_targets(where: _Where, value, profile: RobotProfile) -> dict:
    """Return {held_joint: rad} in profile order; omitted joints default to 0."""
    key = 'controller.hold_targets'
    if not isinstance(value, dict):
        raise where.error(
            key,
            f'must be a mapping {{joint: rad}} over held joints '
            f'({", ".join(profile.held_joints)}), not {value!r}',
        )
    for joint in value:
        if joint not in profile.held_joints:
            raise where.error(
                key,
                f"'{joint}' is not a held joint of robot {profile.robot} "
                f'({", ".join(profile.held_joints)})',
            )
    return {joint: _number(where, f'{key}.{joint}', value.get(joint, 0.0))
            for joint in profile.held_joints}


def _resolve(robot: str, name_or_path: str) -> str:
    """Resolve installed config/<robot>/ik/<name>.yaml or explicit path."""
    path = str(name_or_path)
    if '/' not in path:
        name = path if path.endswith('.yaml') else f'{path}.yaml'
        path = os.path.join(
            get_package_share_directory('golem_control'), 'config', robot, 'ik', name
        )
    parent = os.path.dirname(os.path.abspath(path))
    grandparent = os.path.basename(os.path.dirname(parent))
    directory = os.path.basename(parent)
    for candidate in (directory, grandparent):
        if candidate != robot and candidate in known_robots():
            raise ValueError(
                f'the IK config {path} is in the config directory of robot '
                f'{candidate}, not of robot {robot}'
            )
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no IK config '{name_or_path}' for robot {robot}: {path} does not exist"
        )
    return path


def load_ik_config(robot: str, name_or_path: str) -> dict:
    """Load, validate, and populate defaults for robot's IK controller config."""
    robot_defaults = robot_config(robot)['config_defaults']
    path = _resolve(robot, name_or_path)
    profile = load_profile(robot)
    where = _Where(robot, path)

    with open(path, encoding='utf-8') as handle:
        try:
            raw = yaml.safe_load(handle)
        except yaml.YAMLError as error:
            raise where.error('', f'not valid YAML: {error}') from None
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise where.error('', 'the file must hold a mapping')
    for key in raw:
        if key not in SECTION_KEYS:
            raise where.error(key, 'unknown key')
    sections = {name: _section(where, raw, name) for name in SECTION_KEYS}

    topics_raw = sections['topics']
    topics = {
        key: _topic(where, f'topics.{key}', topics_raw.get(key, default))
        for key, default in TOPIC_DEFAULTS.items()
    }
    if not topics['low_cmd'].startswith(SAFETY_INPUT_PREFIX):
        raise where.error(
            'topics.low_cmd',
            f"'{topics['low_cmd']}' is not a golem_safety input ({SAFETY_INPUT_PREFIX}...)",
        )

    controller_raw = sections['controller']
    controller = {
        key: (_non_negative if key in NON_NEGATIVE_CONTROLLER_KEYS else _positive)(
            where, f'controller.{key}', controller_raw.get(key, default)
        )
        for key, default in CONTROLLER_DEFAULTS.items()
    }
    controller['max_state_lag_ms'] = _number(
        where,
        'controller.max_state_lag_ms',
        controller_raw.get('max_state_lag_ms', robot_defaults['controller.max_state_lag_ms']),
    )
    controller['imu_frame'] = _text(
        where, 'controller.imu_frame', controller_raw.get('imu_frame', profile.imu_frame)
    )
    controller['hold_targets'] = _hold_targets(
        where, controller_raw.get('hold_targets', {}), profile
    )

    frequency_raw = sections['frequency']
    frequency = {
        key: _positive(where, f'frequency.{key}', frequency_raw.get(key, default))
        for key, default in FREQUENCY_DEFAULTS.items()
    }

    return {
        'robot': robot,
        'source': path,
        'topics': topics,
        'controller': controller,
        'planner': _planner(where, sections['planner'], profile),
        'frequency': frequency,
        'gains': _gains(where, sections['gains'], profile),
        'limits': _clip_limits(where, sections['limits'], profile),
    }
