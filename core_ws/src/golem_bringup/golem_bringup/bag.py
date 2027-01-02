"""Record the robot's state, commands and motion to a named bag, for the bringups that offer it."""

from pathlib import Path

from ament_index_python.packages import get_package_prefix
from launch.actions import ExecuteProcess, OpaqueFunction
from launch.conditions import evaluate_condition_expression
from launch.substitutions import LaunchConfiguration

__all__ = ['bags_dir', 'BAG_TOPICS', 'record_named_bag']

# A topic is recorded from when it is first published. No camera picture, point cloud or map is
# in the list: each subscriber costs the robot another copy of the stream over the network, and
# the pictures show the room.
BAG_TOPICS = (
    # what the robot measured and what reached the motors
    '/lowstate', '/lowcmd', '/joint_states', '/tf', '/tf_static', '/Odometry',
    # the controllers' commands, and the safety layer and estop box
    '/safety/lowcmd_lower_in', '/safety/lowcmd_upper_in', '/safety/heartbeat',
    '/safety/left_hand_wrench', '/safety/right_hand_wrench',
    '/estop/triggered', '/estop/plugged_in',
    # which policy ran and what it was asked to do
    '/control/state', '/control/active_policy', '/cmd_vel', '/nav_cmd_vel', '/workspace/state',
    '/nav_cmd_pose', '/base_pose',
    # the hands
    '/left_grasp_frame_pose', '/right_grasp_frame_pose',
    '/left/gripper/state', '/right/gripper/state',
    '/left/gripper/command_aperture', '/right/gripper/command_aperture',
    # what every node logged: arm goals and their results, faults, the policy's checks
    '/rosout',
)


def bags_dir() -> Path:
    """Return golem_sys_id's bags/ in the source tree, from core_ws/install/golem_sys_id."""
    return Path(get_package_prefix('golem_sys_id')).parents[1] / 'src' / 'golem_sys_id' / 'bags'


def _record(context) -> list:
    """Return the recorder of bags_dir()/<bag_name>, or nothing where bag_name is empty."""
    name = LaunchConfiguration('bag_name').perform(context)
    if not name:
        return []
    if name in ('.', '..') or Path(name).name != name:
        raise RuntimeError(f"not starting: bag_name '{name}' is a path; give a plain name")
    folder = bags_dir()
    if not folder.is_dir():
        raise RuntimeError(f'not starting: there is no {folder} to record the bag in')
    bag = folder / name
    if bag.exists():
        raise RuntimeError(f'not starting: the bag {bag} already exists; give another bag_name')
    sim = evaluate_condition_expression(context, [LaunchConfiguration('use_sim_time')])
    return [ExecuteProcess(
        cmd=['ros2', 'bag', 'record', '-o', str(bag), *BAG_TOPICS,
             *(['--use-sim-time'] if sim else [])],
        name='bag',
        output='screen',
        # s after Ctrl-C: the recorder writes what it holds, then metadata.yaml
        sigterm_timeout='15',
    )]


def record_named_bag() -> OpaqueFunction:
    """
    Record BAG_TOPICS to golem_sys_id's bags/<bag_name> until the launch ends.

    The caller declares bag_name (empty: no bag) and use_sim_time (true: stamped on /clock).
    A path for a name, or a bag that exists, ends the launch: put this before every node.
    """
    return OpaqueFunction(function=_record)
