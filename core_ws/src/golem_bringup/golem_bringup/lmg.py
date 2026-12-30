"""Share H1-2 whole-body policy arguments between simulation and hardware."""

import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument

# The arguments passed through to h12_locomanipulationgame.launch.py as they are.
GAME_ARGS = ('policy', 'start_position_verified', 'prepose_ramp_s', 'prepose_max_vel')
DEFAULT_POLICY = 'lmg_h12'
# What whole_body_control_node reads of a policy's folder in golem_control's policies/.
POLICY_FILES = ('h12.yaml', 'export.yaml', 'legs.pt', 'arms.pt')
# Nav2's velocity smoother publishes here, not on /cmd_vel, and whole_body_control_node walks on
# it only while the operator's /cmd_vel is quiet, so a Nav2 tail cannot walk the robot
# against the operator.
NAV_CMD_VEL_TOPIC = '/nav_cmd_vel'


def policies_dir():
    """Return golem_control's installed policies/."""
    return os.path.join(get_package_share_directory('golem_control'), 'policies')


def whole_body_policies():
    """Return the names of the installed H1-2 whole-body policies, sorted."""
    root = policies_dir()
    return sorted(name for name in os.listdir(root)
                  if all(os.path.isfile(os.path.join(root, name, file)) for file in POLICY_FILES))


def policy_argument():
    """
    Return a new declaration of the argument that names the whole-body policy.

    SAFETY: launch refuses a name that isn't installed where the argument is declared, so
    declare it before the first node.
    """
    return DeclareLaunchArgument('policy', default_value=DEFAULT_POLICY,
                                 choices=whole_body_policies(),
                                 description="the whole-body policy: a folder of golem_control's "
                                             'policies/')


def game_arguments(start_position_verified='false'):
    """
    Return new declarations of the game's arguments.

    SAFETY: start_position_verified is the default of the operator's check. Only a sim
    bringup, which refuses the real robot's domain, may pass 'true'.
    """
    return [
        policy_argument(),
        DeclareLaunchArgument('start_position_verified',
                              default_value=start_position_verified,
                              description='true only after checking the robot is in a '
                                          'safe start pose: starts whole_body_control_node'),
        DeclareLaunchArgument('prepose_ramp_s', default_value='6.0',
                              description='s, the shortest ramp into the default pose'),
        DeclareLaunchArgument('prepose_max_vel', default_value='0.25',
                              description='rad/s, the fastest joint target during that ramp; '
                                          'it lengthens the ramp'),
        DeclareLaunchArgument('safety_config', default_value='relax_safety_split.yaml',
                              description='golem_safety config: a name under its config/h12/, '
                                          'or a path'),
        DeclareLaunchArgument('use_slam', default_value='true',
                              description="true: start golem_slam's navigation, which drives "
                                          'the policy on NAV_CMD_VEL_TOPIC (/nav_cmd_vel) while '
                                          "the operator's /cmd_vel is quiet"),
    ]
