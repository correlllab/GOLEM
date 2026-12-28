"""
Load each robot's unified profile: joint table, legs, policies, upper joints and frames.

The joint table (names in /lowcmd slot order, limits, lower and upper slots, mode_machine,
mode_pr) comes from golem_safety's share/golem_safety/robots/<robot>.yaml. The robot's
control metadata (leg order, policies, upper-body IK/held joints, frames, named postures)
comes from share/golem_control/config/<robot>/robot.yaml (schema: config/example.robot.yaml),
and URDF/sphere paths come from golem_ros2_models.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import math
import os
from types import MappingProxyType

from ament_index_python.packages import get_package_share_directory
from golem_ros2_models import paths as model_files
import numpy as np
import yaml

__all__ = [
    'ARMS',
    'GRASP_FRAME_KEYS',
    'GraspFrame',
    'ROBOT_CONFIG_KEYS',
    'RobotProfile',
    'known_robots',
    'GraspTolerance',
    'load_profile',
    'robot_config',
]

# robot.yaml must hold exactly these keys
ROBOT_CONFIG_KEYS = (
    'display_name',
    'legs',
    'policies',
    'default_policy',
    'enabled_joints',
    'held_joints',
    'shutdown_keeps_held_joints',
    'ee_frames',
    'planner_frames',
    'grasp_frames',
    'grasp_tolerance',
    'imu_frame',
    'named_configs',
    'startup_sequence',
    'config_defaults',
)
# the arms, in the order of every (left, right) pair of a profile
ARMS = ('left', 'right')
# a URDF grasp frame has 'frame' alone; an added grasp frame has all four keys
GRASP_FRAME_KEYS = ('frame', 'parent', 'xyz', 'rot')
# max allowed deviation from SO(3) for a grasp frame's rotation matrix
ROTATION_TOLERANCE = 1e-6


@dataclass(frozen=True, eq=False)
class GraspFrame:
    """
    Name one arm's grasp frame, the pinch point rigidly attached to its wrist.

    A frame of the robot's URDF has parent None. One the URDF lacks is fixed on link
    parent at offset (read-only 4x4 SE3 in parent, m), added by RobotModel.
    """

    name: str
    parent: str | None
    offset: np.ndarray | None


@dataclass(frozen=True)
class GraspTolerance:
    """
    Hold when a hand counts as at its goal, whichever controller moves it.

    It is within position_m and rotation_rad of the goal pose for settle_s on end.
    """

    position_m: float
    rotation_rad: float
    settle_s: float


@dataclass(frozen=True, eq=False)
class RobotProfile:
    """
    Hold one robot's unified joint table, policies, model paths, frames and postures.

    Joint arrays (q_low, q_high rad; dq_max rad/s; tau_max N*m) hold one read-only value
    per body joint in /lowcmd slot order. named_configs maps names to read-only arrays over
    enabled_joints (rad).
    """

    robot: str
    display_name: str
    mode_machine: int
    mode_pr: int
    body_joints: tuple[str, ...]
    q_low: np.ndarray
    q_high: np.ndarray
    dq_max: np.ndarray
    tau_max: np.ndarray
    lower_slots: range
    upper_slots: range
    legs: tuple[str, ...]
    policies: tuple[str, ...]
    default_policy: str
    urdf_path: str
    collision: tuple[str, str] | None
    ee_frames: tuple[str, str]
    planner_frames: tuple[str, str]
    grasp_frames: tuple[GraspFrame, GraspFrame]
    grasp_tolerance: GraspTolerance
    imu_frame: str
    held_joints: tuple[str, ...]
    # SAFETY: true keeps held joints at their hold, gains and torque on upper shutdown
    shutdown_keeps_held_joints: bool
    enabled_joints: tuple[str, ...]
    named_configs: Mapping[str, np.ndarray]
    startup_sequence: tuple[str, ...]

    def slots(self, names: Sequence[str]) -> np.ndarray:
        """
        Return the /lowcmd slot of each joint in names, in order.

        Raises KeyError naming the first joint that is not one of body_joints.
        """
        index = {joint: slot for slot, joint in enumerate(self.body_joints)}
        for joint in names:
            if joint not in index:
                raise KeyError(
                    f"'{joint}' is not a joint of robot {self.robot} "
                    "(golem_safety's robots/<robot>.yaml)"
                )
        return np.array([index[joint] for joint in names], dtype=np.intp)


def _read_only(values) -> np.ndarray:
    """Return values as a read-only float64 array."""
    array = np.array(values, dtype=np.float64)
    array.flags.writeable = False
    return array


def _safety_dir() -> str:
    """Return golem_safety's installed robots/ directory."""
    return os.path.join(get_package_share_directory('golem_safety'), 'robots')


def _config_dir() -> str:
    """Return this package's installed config/ directory."""
    return os.path.join(get_package_share_directory('golem_control'), 'config')


def known_robots() -> tuple[str, ...]:
    """
    Return the robots with data in both golem_safety and golem_control, sorted.

    A robot is known when golem_safety has robots/<robot>.yaml and golem_control has
    config/<robot>/robot.yaml.
    """
    names = (entry[:-5] for entry in os.listdir(_safety_dir()) if entry.endswith('.yaml'))
    return tuple(sorted(
        entry for entry in names
        if os.path.isfile(os.path.join(_config_dir(), entry, 'robot.yaml'))
    ))


def _unknown_robot(robot: str) -> ValueError:
    """Return the error for a robot that is not one of known_robots()."""
    return ValueError(f"unknown robot '{robot}': one of {', '.join(known_robots())}")


def _safety_data(robot: str) -> dict:
    """Return golem_safety's robots/<robot>.yaml; ValueError if it names another robot."""
    path = os.path.join(_safety_dir(), f'{robot}.yaml')
    with open(path, encoding='utf-8') as handle:
        data = yaml.safe_load(handle)
    if data.get('robot') != robot:
        raise ValueError(f"{path} is the data of robot '{data.get('robot')}', not '{robot}'")
    return data


def _strings(where: str, key: str, value, count: int | None = None,
             distinct: bool = False, non_empty: bool = False) -> list[str]:
    """Return value if it is a list (of count, if given) of non-empty strings."""
    ok = (
        isinstance(value, list)
        and (not non_empty or bool(value))
        and all(isinstance(item, str) and item for item in value)
        and (count is None or len(value) == count)
    )
    if not ok:
        size = '' if count is None else f' of {count}'
        prefix = 'non-empty ' if non_empty else ''
        raise ValueError(f"{where}: '{key}' must be a {prefix}list{size} of names, not {value!r}")
    if distinct and len(set(value)) != len(value):
        raise ValueError(f"{where}: '{key}' must name each entry once, not {value!r}")
    return value


def _number(where: str, key: str, value) -> float:
    """Return value if it is an int or float (not a bool) and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: '{key}' must be a finite number, not {value!r}")
    return value


def _finite_numbers(where: str, key: str, value, count: int) -> list[float]:
    """Return value as floats if it is a list of count finite numbers."""
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"{where}: '{key}' must be a list of {count} numbers, not {value!r}")
    return [float(_number(where, key, item)) for item in value]


def _grasp_frames(where: str, value) -> dict:
    """Return grasp_frames checked: {arm: {'frame': name} or every GRASP_FRAME_KEYS key}."""
    if not isinstance(value, dict) or sorted(value) != sorted(ARMS):
        raise ValueError(
            f"{where}: 'grasp_frames' must map left and right to a grasp frame, not {value!r}"
        )
    frames = {}
    for arm in ARMS:
        entry = value[arm]
        key = f'grasp_frames.{arm}'
        if not isinstance(entry, dict) or sorted(entry) not in (
            ['frame'], sorted(GRASP_FRAME_KEYS)
        ):
            raise ValueError(
                f"{where}: '{key}' must hold 'frame' alone (a URDF frame) or "
                f"{', '.join(GRASP_FRAME_KEYS)}, not {entry!r}"
            )
        for field in ('frame', 'parent'):
            if field in entry and not (isinstance(entry[field], str) and entry[field]):
                raise ValueError(f"{where}: '{key}.{field}' must be a name, not {entry[field]!r}")
        frame = {'frame': entry['frame']}
        if 'parent' in entry:
            frame['parent'] = entry['parent']
            frame['xyz'] = _finite_numbers(where, f'{key}.xyz', entry['xyz'], 3)
            rows = entry['rot']
            if not isinstance(rows, list) or len(rows) != 3:
                raise ValueError(f"{where}: '{key}.rot' must be 3 rows of 3 numbers, not {rows!r}")
            rot = np.array([_finite_numbers(where, f'{key}.rot', row, 3) for row in rows])
            if (np.max(np.abs(rot.T @ rot - np.eye(3))) > ROTATION_TOLERANCE
                    or abs(np.linalg.det(rot) - 1.0) > ROTATION_TOLERANCE):
                raise ValueError(f"{where}: '{key}.rot' must be a rotation matrix, not {rows!r}")
            frame['rot'] = rot.tolist()
        frames[arm] = frame
    if frames['left']['frame'] == frames['right']['frame']:
        raise ValueError(
            f"{where}: 'grasp_frames' must name two frames, not {frames['left']['frame']!r} twice"
        )
    return frames


def _grasp_frame(config: dict) -> GraspFrame:
    """Return one checked grasp_frames entry as a GraspFrame."""
    if 'parent' not in config:
        return GraspFrame(name=config['frame'], parent=None, offset=None)
    offset = np.eye(4)
    offset[:3, :3] = config['rot']
    offset[:3, 3] = config['xyz']
    return GraspFrame(name=config['frame'], parent=config['parent'], offset=_read_only(offset))


def _grasp_tolerance(where: str, value) -> dict[str, float]:
    """Return the checked grasp_tolerance: exactly GraspTolerance's keys, all positive."""
    keys = [field.name for field in fields(GraspTolerance)]
    if not isinstance(value, dict) or sorted(value) != sorted(keys):
        raise ValueError(f"{where}: 'grasp_tolerance' must map exactly {keys} to numbers")
    numbers = {key: float(_number(where, f'grasp_tolerance.{key}', value[key])) for key in keys}
    for key, number in numbers.items():
        if not (np.isfinite(number) and number > 0.0):
            raise ValueError(f"{where}: 'grasp_tolerance.{key}' must be positive, not {number}")
    return numbers


def _parse_robot_yaml(robot: str, path: str) -> dict:
    """Return the checked data of a robot.yaml file, keyed by ROBOT_CONFIG_KEYS."""
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    where = f'robot {robot} ({path})'
    if not isinstance(raw, dict):
        raise ValueError(f'{where}: the file must hold a mapping')
    for key in raw:
        if key not in ROBOT_CONFIG_KEYS:
            raise ValueError(f"{where}: unknown key '{key}'")
    for key in ROBOT_CONFIG_KEYS:
        if key not in raw:
            raise ValueError(f"{where}: missing key '{key}'")

    config = dict(raw)
    if not isinstance(raw['display_name'], str) or not raw['display_name']:
        raise ValueError(f"{where}: 'display_name' must be a name, not {raw['display_name']!r}")
    config['legs'] = tuple(_strings(where, 'legs', raw['legs'], distinct=True, non_empty=True))
    config['policies'] = tuple(
        _strings(where, 'policies', raw['policies'], distinct=True, non_empty=True)
    )
    if not isinstance(raw['default_policy'], str) or not raw['default_policy']:
        raise ValueError(
            f"{where}: 'default_policy' must be a name, not {raw['default_policy']!r}"
        )
    if raw['default_policy'] not in config['policies']:
        raise ValueError(
            f"{where}: default_policy '{raw['default_policy']}' is not one of "
            f"policies {list(config['policies'])}"
        )
    for key in ('enabled_joints', 'held_joints', 'startup_sequence'):
        _strings(where, key, raw[key])
    for key in ('ee_frames', 'planner_frames'):
        _strings(where, key, raw[key], 2)
    config['grasp_frames'] = _grasp_frames(where, raw['grasp_frames'])
    config['grasp_tolerance'] = _grasp_tolerance(where, raw['grasp_tolerance'])
    if not isinstance(raw['imu_frame'], str) or not raw['imu_frame']:
        raise ValueError(f"{where}: 'imu_frame' must be a name, not {raw['imu_frame']!r}")
    if not isinstance(raw['shutdown_keeps_held_joints'], bool):
        raise ValueError(
            f"{where}: 'shutdown_keeps_held_joints' must be true or false, not "
            f"{raw['shutdown_keeps_held_joints']!r}"
        )

    named = raw['named_configs']
    if not isinstance(named, dict) or not all(isinstance(k, str) for k in named):
        raise ValueError(f"{where}: 'named_configs' must map names to lists of numbers")
    for cfg_name, values in named.items():
        if not isinstance(values, list):
            raise ValueError(
                f"{where}: 'named_configs': '{cfg_name}' must be a list of numbers, "
                f'not {values!r}'
            )
    config['named_configs'] = {
        cfg_name: [float(_number(where, f'named_configs.{cfg_name}', v)) for v in values]
        for cfg_name, values in named.items()
    }

    defaults = raw['config_defaults']
    if not isinstance(defaults, dict):
        raise ValueError(f"{where}: 'config_defaults' must map config keys to numbers")
    config['config_defaults'] = {
        str(k): _number(where, f'config_defaults.{k}', v)
        for k, v in defaults.items()
    }
    return config


def robot_config(robot: str, robot_yaml: str | None = None) -> dict:
    """
    Return the checked data of config/<robot>/robot.yaml, keyed by ROBOT_CONFIG_KEYS.

    Raises ValueError for an unknown robot, a missing or unknown key, or a wrong type.
    """
    if robot not in known_robots():
        raise _unknown_robot(robot)
    path = robot_yaml or os.path.join(_config_dir(), robot, 'robot.yaml')
    return _parse_robot_yaml(robot, path)


def load_profile(robot: str, robot_yaml: str | None = None) -> RobotProfile:
    """
    Return the unified profile of robot, one of known_robots().

    robot_yaml overrides the installed config/<robot>/robot.yaml when provided.
    Raises ValueError for an unknown robot, invalid config, or leg/upper joint mismatch.
    """
    config = robot_config(robot, robot_yaml=robot_yaml)
    data = _safety_data(robot)
    joints = sorted(data['joints'], key=lambda joint: joint['slot'])
    slots = [joint['slot'] for joint in joints]
    if slots != list(range(len(joints))):
        raise ValueError(
            f"robot {robot}: golem_safety's joint slots must be "
            f'0..{len(joints) - 1}, each once, not {slots}'
        )
    body_joints = tuple(joint['name'] for joint in joints)
    lower_first, lower_last = data['lower_slots']
    lower_slots = range(lower_first, lower_last + 1)
    lower_joints = tuple(body_joints[slot] for slot in lower_slots)
    # SAFETY: the leg node writes golem_safety's lower-body input, which relays the lower
    # slots only, so every leg must be a lower-slot joint and every lower slot commanded
    if sorted(config['legs']) != sorted(lower_joints):
        raise ValueError(
            f'robot {robot}: legs {list(config["legs"])} must be the '
            f'lower-body joints {list(lower_joints)}, each once'
        )

    upper_first, upper_last = data['upper_slots']
    upper_slots = range(upper_first, upper_last + 1)
    upper_joints = tuple(body_joints[slot] for slot in upper_slots)
    held_joints = tuple(config['held_joints'])
    enabled_joints = tuple(config['enabled_joints'])
    # SAFETY: the upper controller drives the upper slots and nothing else, so each upper
    # joint is either solved by the IK or held, never left uncommanded
    if sorted(held_joints + enabled_joints) != sorted(upper_joints):
        raise ValueError(
            f'robot {robot}: the held joints {held_joints} and IK joints {enabled_joints} '
            f'must be the upper-body joints {upper_joints}, each once'
        )

    named_configs = MappingProxyType(
        {cfg_name: _read_only(q) for cfg_name, q in config['named_configs'].items()}
    )
    for cfg_name, q in named_configs.items():
        if q.shape != (len(enabled_joints),):
            raise ValueError(
                f'robot {robot}: named config {cfg_name} has {q.size} values, '
                f'not one per IK joint ({len(enabled_joints)})'
            )
    startup_sequence = tuple(config['startup_sequence'])
    missing = [cfg_name for cfg_name in startup_sequence if cfg_name not in named_configs]
    if missing:
        raise ValueError(f'robot {robot}: start-up postures {missing} are not named configs')

    files = model_files.model_paths(robot)
    return RobotProfile(
        robot=robot,
        display_name=config['display_name'],
        mode_machine=int(data['mode_machine']),
        mode_pr=int(data['mode_pr']),
        body_joints=body_joints,
        q_low=_read_only([joint['position'][0] for joint in joints]),
        q_high=_read_only([joint['position'][1] for joint in joints]),
        dq_max=_read_only([joint['velocity'] for joint in joints]),
        tau_max=_read_only([joint['effort'] for joint in joints]),
        lower_slots=lower_slots,
        upper_slots=upper_slots,
        legs=config['legs'],
        policies=config['policies'],
        default_policy=config['default_policy'],
        urdf_path=files['urdf_path'],
        collision=None if files['collision'] is None else tuple(files['collision']),
        ee_frames=tuple(config['ee_frames']),
        planner_frames=tuple(config['planner_frames']),
        grasp_frames=tuple(_grasp_frame(config['grasp_frames'][arm]) for arm in ARMS),
        grasp_tolerance=GraspTolerance(**config['grasp_tolerance']),
        imu_frame=config['imu_frame'],
        held_joints=held_joints,
        shutdown_keeps_held_joints=bool(config['shutdown_keeps_held_joints']),
        enabled_joints=enabled_joints,
        named_configs=named_configs,
        startup_sequence=startup_sequence,
    )
