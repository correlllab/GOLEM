"""
Decide which golem_safety and golem_control upper configs may run together on each robot.

Also reads motor torque saturation limits from golem_safety's limits.clip.total_torque_ratio.
"""

import os

from ament_index_python.packages import get_package_share_directory
import numpy as np
import yaml

from golem_control.model.profile import load_profile, robot_config

__all__ = [
    'config_stem',
    'default_controller_config',
    'is_sim_config',
    'pairing_refusal',
    'safety_torque_limits',
]


def config_stem(config_name: str) -> str:
    """Return a config name without its directory or .yaml suffix."""
    stem = config_name.rsplit('/', 1)[-1]
    return stem[:-5] if stem.endswith('.yaml') else stem


def is_sim_config(config_name: str) -> bool:
    """Return whether a config is a sim config (its stem starts with 'sim')."""
    return config_stem(config_name).startswith('sim')


def _pairs(robot: str) -> dict[str, str]:
    """Return robot's safety -> controller config stems from config/<robot>/pairing.yaml."""
    robot_config(robot)
    path = os.path.join(
        get_package_share_directory('golem_control'), 'config', robot, 'pairing.yaml'
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(f'robot {robot} has no pairing config: {path} does not exist')
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    pairs = raw.get('pairs') if isinstance(raw, dict) and list(raw) == ['pairs'] else None
    if not isinstance(pairs, dict) or not all(
        isinstance(safety, str) and isinstance(controller, str)
        for safety, controller in pairs.items()
    ):
        raise ValueError(
            f"{path}: the file must hold only 'pairs', a mapping of each safety "
            'config name to its controller config name'
        )
    return pairs


def _unpaired(robot: str, safety: str, pairs: dict[str, str]) -> str:
    """Return the refusal message for an unpaired safety config."""
    return (
        f'safety config "{safety}" is not one of the {robot_config(robot)["display_name"]} '
        f'pairs: {", ".join(pairs)}'
    )


def default_controller_config(robot: str, safety_config: str) -> str:
    """Return the controller config paired with safety_config for robot."""
    pairs = _pairs(robot)
    safety = config_stem(safety_config)
    if safety not in pairs:
        raise ValueError(_unpaired(robot, safety, pairs))
    return pairs[safety]


def pairing_refusal(
    robot: str,
    controller_config: str,
    safety_config: str,
    sim: bool | None = None,
) -> str | None:
    """Return why robot's controller and safety configs must not run together, or None."""
    pairs = _pairs(robot)
    safety = config_stem(safety_config)
    controller = config_stem(controller_config)
    if safety not in pairs:
        return _unpaired(robot, safety, pairs)
    if controller != pairs[safety]:
        return (
            f'safety config "{safety}" runs with controller config "{pairs[safety]}", not '
            f'"{controller}": the controller must write the input the safety config '
            'relays, with the limits it was tuned with'
        )
    if sim is not None:
        has_sim_pair = any(is_sim_config(entry) for entry in pairs)
        for kind, entry in (('safety', safety), ('controller', controller)):
            if is_sim_config(entry) and not sim:
                return f'{kind} config "{entry}" is a sim config; the real robot never runs one'
            if sim and has_sim_pair and not is_sim_config(entry):
                return f'{kind} config "{entry}" is for the real robot, not the sim'
    return None


def safety_torque_limits(robot: str, safety_config: str) -> np.ndarray:
    """Return motor torque saturation limits (N*m per body joint) under safety_config."""
    effort = np.array(load_profile(robot).tau_max, dtype=np.float64)
    if '/' in safety_config:
        path = safety_config
    else:
        entry = safety_config if safety_config.endswith('.yaml') else f'{safety_config}.yaml'
        path = os.path.join(get_package_share_directory('golem_safety'), 'config', robot, entry)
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
        raise ValueError(
            f'{path}: limits.clip.total_torque_ratio must be a positive number or '
            f'a list of {effort.size} of them, one per body joint of the {robot}'
        )
    return np.minimum(effort, effort * ratios)
