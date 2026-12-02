"""Decide which golem_safety and golem_upper_ik configs may run together on each robot.

Also read, from the golem_safety config a controller runs with, the torque its motors
saturate at (safety_torque_limits).

Each robot's config/<robot>/pairing.yaml pairs each of its safety configs with the one
controller config that runs with it. Configs are told apart by name: a directory or a .yaml
suffix is ignored. One rule serves every robot, checked in this order:

- the safety config is one of the robot's pairs;
- the controller config is the one paired with it;
- with sim known, neither is a sim config (named sim*) on the real robot; and when the robot
  pairs a sim config of its own (the G1), neither is a real config in the sim. A robot with
  no sim pair (the H1-2) runs its real configs in the sim.

upper_ik.launch.py applies the rule before it starts the controller, and golem_bringup's G1
core takes its default controller config from default_controller_config().
"""
import os

from ament_index_python.packages import get_package_share_directory
import numpy as np
import yaml

from golem_upper_ik.profile import load_profile, robot_config

__all__ = ['config_stem', 'default_controller_config', 'is_sim_config', 'pairing_refusal',
           'safety_torque_limits']


def config_stem(config_name: str) -> str:
    """Return a config name without its directory or .yaml suffix."""
    stem = config_name.rsplit('/', 1)[-1]
    return stem[:-5] if stem.endswith('.yaml') else stem


def is_sim_config(config_name: str) -> bool:
    """Return whether a config is a sim config: its name starts with sim."""
    return config_stem(config_name).startswith('sim')


def _pairs(robot: str) -> dict[str, str]:
    """Return robot's safety config -> controller config stems; ValueError if unknown."""
    robot_config(robot)
    path = os.path.join(get_package_share_directory('golem_upper_ik'), 'config', robot,
                        'pairing.yaml')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'robot {robot} has no pairing config: {path} does not exist')
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    pairs = raw.get('pairs') if isinstance(raw, dict) and list(raw) == ['pairs'] else None
    if not isinstance(pairs, dict) or not all(
            isinstance(safety, str) and isinstance(controller, str)
            for safety, controller in pairs.items()):
        raise ValueError(f"{path}: the file must hold only 'pairs', a mapping of each safety "
                         'config name to its controller config name')
    return pairs


def _unpaired(robot: str, safety: str, pairs: dict[str, str]) -> str:
    """Return the refusal for a safety config that is in none of robot's pairs."""
    return (f'safety config "{safety}" is not one of the {robot_config(robot)["display_name"]} '
            f'pairs: {", ".join(pairs)}')


def default_controller_config(robot: str, safety_config: str) -> str:
    """Return the controller config that runs with a safety config of robot.

    Raises ValueError for an unknown robot or a safety config in none of its pairs.
    """
    pairs = _pairs(robot)
    safety = config_stem(safety_config)
    if safety not in pairs:
        raise ValueError(_unpaired(robot, safety, pairs))
    return pairs[safety]


def pairing_refusal(robot: str, controller_config: str, safety_config: str,
                    sim: bool | None = None) -> str | None:
    """Return why robot's controller and safety configs must not run together, or None.

    sim is True in the sim, False on the real robot and None when unknown (no sim check).
    """
    pairs = _pairs(robot)
    safety = config_stem(safety_config)
    controller = config_stem(controller_config)
    if safety not in pairs:
        return _unpaired(robot, safety, pairs)
    if controller != pairs[safety]:
        return (f'safety config "{safety}" runs with controller config "{pairs[safety]}", not '
                f'"{controller}": the controller must write the input the safety config '
                'relays, with the limits it was tuned with')
    if sim is not None:
        has_sim_pair = any(is_sim_config(name) for name in pairs)
        for kind, name in (('safety', safety), ('controller', controller)):
            if is_sim_config(name) and not sim:
                return f'{kind} config "{name}" is a sim config; the real robot never runs one'
            if sim and has_sim_pair and not is_sim_config(name):
                return f'{kind} config "{name}" is for the real robot, not the sim'
    return None


def safety_torque_limits(robot: str, safety_config: str) -> np.ndarray:
    """Return the torque (N*m per body joint) robot's motors saturate at under a safety config.

    The joint table's effort, lowered wherever the golem_safety config's
    limits.clip.total_torque_ratio (one number, or a list with one per body joint;
    golem_safety's total-torque bound) bounds the relayed torque below it; the effort where
    the config gives no ratio. A bound above the effort leaves the effort, which the sims'
    motors saturate at. safety_config is resolved as safety_node resolves it: a name without
    '/' (with or without .yaml) under share/golem_safety/config/<robot>/, anything else a
    path. Raises ValueError for a ratio that is not a positive number or a list of the wrong
    length, and OSError when the file cannot be read.
    """
    effort = np.array(load_profile(robot).tau_max, dtype=np.float64)
    if '/' in safety_config:
        path = safety_config
    else:
        name = safety_config if safety_config.endswith('.yaml') else f'{safety_config}.yaml'
        path = os.path.join(get_package_share_directory('golem_safety'), 'config', robot, name)
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    limits = raw.get('limits') if isinstance(raw, dict) else None
    clip = limits.get('clip') if isinstance(limits, dict) else None
    ratio = clip.get('total_torque_ratio') if isinstance(clip, dict) else None
    if ratio is None:
        return effort
    try:
        ratios = np.broadcast_to(np.asarray(ratio, dtype=np.float64), effort.shape)
    except (TypeError, ValueError):
        ratios = None
    if (ratios is None or (np.ndim(ratio) != 0 and np.shape(ratio) != effort.shape)
            or not np.all(ratios > 0.0)):
        raise ValueError(f'{path}: limits.clip.total_torque_ratio must be a positive number or '
                         f'a list of {effort.size} of them, one per body joint of the {robot}')
    return np.minimum(effort, effort * ratios)
