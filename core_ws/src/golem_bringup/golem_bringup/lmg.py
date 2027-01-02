"""Share H1-2 whole-body policy arguments between simulation and hardware, and pick the policy."""

import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
import yaml

# The arguments passed through to h12_locomanipulationgame.launch.py as they are.
GAME_ARGS = ('start_position_verified', 'prepose_ramp_s', 'prepose_max_vel', 'nav_format')
# golem_control's policies/<folder> for each nav_format
POLICY_FOLDERS = {'velocity': 'lmg_h12', 'pose': 'lmg_h12_pose'}
# SAFETY: what an operator must know of a pose policy on the real robot
NOT_GATED = ('the policy that walks to poses has not passed the deploy gate: on the real robot '
             'only with the gantry attached and the estop in hand')
# Nav2's velocity smoother publishes here, not on /cmd_vel, and whole_body_control_node walks on
# it only while the operator's /cmd_vel is quiet, so a Nav2 tail cannot walk the robot
# against the operator.
NAV_CMD_VEL_TOPIC = '/nav_cmd_vel'


def policy_path(nav_format, policies=None):
    """
    Return the folder of the policy for nav_format, 'velocity' or 'pose'.

    policies: the folder that holds the policies' folders; None: golem_control's. RuntimeError:
    there is no such policy, or its export.yaml is of the other kind: an export with a `waypoint`
    block walks to poses, one without walks on velocities.
    """
    if policies is None:
        policies = os.path.join(get_package_share_directory('golem_control'), 'policies')
    path = os.path.join(policies, POLICY_FOLDERS[nav_format])
    try:
        with open(os.path.join(path, 'export.yaml')) as source:
            export = yaml.safe_load(source) or {}
    except OSError as error:
        raise RuntimeError(f'nav_format:={nav_format}: there is no such policy in {path} '
                           f'({error.strerror}); put its export there and build again') from None
    kind = 'velocity' if export.get('waypoint') is None else 'pose'
    if kind != nav_format:
        raise RuntimeError(f'nav_format:={nav_format}, but {path} holds a {kind} policy')
    return path


def check_policy(real_robot=False):
    """
    Return the action that refuses a nav_format without a policy of its kind.

    Put it before every node. SAFETY: with real_robot it warns of a pose policy (NOT_GATED).
    """
    def check(context):
        """Raise RuntimeError to refuse the launch; return the warning, if one is due."""
        nav_format = LaunchConfiguration('nav_format').perform(context)
        policy_path(nav_format)
        if real_robot and nav_format == 'pose':
            return [LogInfo(msg=f'WARNING: nav_format:=pose: {NOT_GATED}')]
        return []

    return OpaqueFunction(function=check)


def nav_format_argument():
    """Return a new declaration of the argument that picks the policy."""
    return DeclareLaunchArgument(
        'nav_format', default_value='velocity', choices=list(POLICY_FOLDERS),
        description="which of golem_control's policies runs: velocity walks on velocities "
                    '(policies/lmg_h12), pose walks to poses (policies/lmg_h12_pose). The '
                    'launch refuses a folder whose export is of the other kind. SAFETY: '
                    f'{NOT_GATED}')


def game_arguments(start_position_verified='false'):
    """
    Return new declarations of the game's arguments.

    SAFETY: start_position_verified is the default of the operator's check. Only a sim
    bringup, which refuses the real robot's domain, may pass 'true'.
    """
    return [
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
        nav_format_argument(),
    ]
