"""Give the real robot's controllers processor cores that nothing else in the bringup uses."""

import os
from pathlib import Path

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.logging import get_logger
from launch.substitutions import LaunchConfiguration

__all__ = ['CONTROLLERS', 'controller_cores', 'controller_cpus_argument', 'cpu_list',
           'fast_cpus', 'split_cpus']

# the executables of the command path, from the policy to /lowcmd; the whole-body controller's
# goal search is its child process and shares its CPUs
CONTROLLERS = ('whole_body_control_node', 'lower_control_node', 'upper_control_node',
               'safety_node', 'estop_node')
# Linux lists a hybrid processor's fast CPUs here; other processors have no such file
FAST_CPUS_FILE = Path('/sys/devices/cpu_core/cpus')
# CPUs that must stay for the drivers, the arm planner and the agent
OTHERS_AT_LEAST = 4


def cpu_list(text: str) -> set[int]:
    """Return the CPU numbers in text, taskset's list syntax ('0-3', '0,2,4-5')."""
    cpus = set()
    for item in text.strip().split(','):
        first, dash, last = item.partition('-')
        if not first.isdecimal() or (dash and not last.isdecimal()):
            raise ValueError(f"'{text}' is no CPU list such as 0-3 or 0,2,4-5")
        low, high = int(first), int(last or first)
        if low > high or high > 65535:
            raise ValueError(f"'{text}' is no CPU list such as 0-3 or 0,2,4-5")
        cpus.update(range(low, high + 1))
    return cpus


def fast_cpus(file: Path = FAST_CPUS_FILE) -> set[int]:
    """Return a hybrid processor's fast CPUs, both threads of each core; none on another one."""
    try:
        return cpu_list(file.read_text())
    except (OSError, ValueError):
        return set()


def split_cpus(wanted: str, usable: set[int], fast: set[int]) -> tuple[set[int], set[int]]:
    """
    Return (the controllers' CPUs, all other programs' CPUs), two empty sets for no split.

    wanted is controller_cpus: 'auto', 'none' or a CPU list. auto takes `fast`, and splits
    nothing without them or if fewer than OTHERS_AT_LEAST of the `usable` CPUs would be left.
    Raises RuntimeError for a list that is malformed, not usable or leaves too few.
    """
    if wanted == 'none':
        return set(), set()
    if wanted == 'auto':
        others = usable - fast
        if not fast or not fast <= usable or len(others) < OTHERS_AT_LEAST:
            return set(), set()
        return fast, others
    try:
        controllers = cpu_list(wanted)
    except ValueError as error:
        raise RuntimeError(f'golem_bringup: not starting: controller_cpus: {error}') from error
    if not controllers <= usable:
        raise RuntimeError(
            f'golem_bringup: not starting: controller_cpus:={wanted} names CPUs this launch may '
            f'not use (it may use {_text(usable)})')
    others = usable - controllers
    if len(others) < OTHERS_AT_LEAST:
        raise RuntimeError(
            f'golem_bringup: not starting: controller_cpus:={wanted} leaves {len(others)} CPUs '
            f'for the drivers, the planner and the agent; they need {OTHERS_AT_LEAST}')
    return controllers, others


def _text(cpus: set[int]) -> str:
    """Return cpus as taskset's list."""
    return ','.join(str(cpu) for cpu in sorted(cpus))


def _split(context: LaunchContext) -> None:
    """
    Move this launch process off the controllers' CPUs and start the controllers on them.

    Every process launch starts inherits its CPUs, those that later includes start too, so no
    launch file can forget one. launch puts launch-prefix before the executables whose name
    launch-prefix-filter matches, and taskset moves them to their own CPUs.
    """
    log = get_logger('golem_bringup')
    controllers, others = split_cpus(
        LaunchConfiguration('controller_cpus').perform(context), os.sched_getaffinity(0),
        fast_cpus())
    if not controllers:
        log.warning('the controllers share their CPUs with every other program (controller_cpus)')
        return
    os.sched_setaffinity(0, others)
    context.launch_configurations['launch-prefix'] = f'taskset -c {_text(controllers)}'
    context.launch_configurations['launch-prefix-filter'] = f"({'|'.join(CONTROLLERS)})$"
    log.info(f'CPUs: controllers {_text(controllers)}, everything else {_text(others)}')


def controller_cpus_argument() -> DeclareLaunchArgument:
    """Return the declaration of controller_cpus, which controller_cores reads."""
    return DeclareLaunchArgument(
        'controller_cpus', default_value='auto',
        description="CPUs for the controllers and golem_safety alone, as taskset's list ('0-3'); "
                    "auto: a hybrid processor's fast cores, none on another one; none: no split. "
                    'Programs that this launch does not start can still use them')


def controller_cores() -> OpaqueFunction:
    """Return the action that splits the CPUs: put it before every node and include."""
    return OpaqueFunction(function=_split)
