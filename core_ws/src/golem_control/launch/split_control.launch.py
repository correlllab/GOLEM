"""
Start paired split control stack: upper_control_node + lower_control_node in separate processes.

Startup order:
1. The leg node's refusals (lower_control_check, and start_position_verified on a real robot).
2. upper_control.launch.py: its pairing check, then upper_control_node.
3. lower_control.launch.py: its refusals again, then lower_control_node.

Launch usage:
    ros2 launch golem_control split_control.launch.py robot:=h12 \
        upper_config:=safety_split safety_config:=default_safety_split \
        lower_config:=sim sim:=true use_sim_time:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from golem_control.lifecycle.launch_check import lower_control_check, verified_start_check
from golem_control.model.profile import known_robots
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description() -> LaunchDescription:
    """Run the leg refusals, then include upper_control.launch.py and lower_control.launch.py."""
    launch_dir = os.path.join(get_package_share_directory('golem_control'), 'launch')
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot',
            description='required: robot name, one of ' + ', '.join(known_robots()),
        ),
        DeclareLaunchArgument(
            'upper_config',
            description='required: upper IK config name or path',
        ),
        DeclareLaunchArgument(
            'safety_config',
            description='required: golem_safety config name or path, paired with upper_config',
        ),
        DeclareLaunchArgument(
            'lower_config',
            description='required: lower run config (sim, real, or path)',
        ),
        DeclareLaunchArgument(
            'policy',
            default_value='',
            description='lower-body policy name or path; empty for robot default',
        ),
        DeclareLaunchArgument(
            'sim',
            description='required, true|false: true for simulation, false for hardware',
        ),
        DeclareLaunchArgument(
            'start_position_verified',
            default_value='false',
            description='true|false: required true on hardware',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='true|false: follow simulator /clock',
        ),
        # SAFETY: first, so no arm node runs beside legs that are refused
        lower_control_check(
            LaunchConfiguration('robot'),
            LaunchConfiguration('lower_config'),
            LaunchConfiguration('policy'),
            LaunchConfiguration('sim'),
        ),
        verified_start_check(
            LaunchConfiguration('sim'), LaunchConfiguration('start_position_verified')
        ),
        # Split upper-body Pink QP IK controller
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, 'upper_control.launch.py')),
            launch_arguments={
                'robot': LaunchConfiguration('robot'),
                'config': LaunchConfiguration('upper_config'),
                'safety_config': LaunchConfiguration('safety_config'),
                'sim': LaunchConfiguration('sim'),
                'use_sim_time': LaunchConfiguration('use_sim_time'),
            }.items(),
        ),
        # Split lower-body locomotion controller
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, 'lower_control.launch.py')),
            launch_arguments={
                'robot': LaunchConfiguration('robot'),
                'config': LaunchConfiguration('lower_config'),
                'policy': LaunchConfiguration('policy'),
                'sim': LaunchConfiguration('sim'),
                'start_position_verified': LaunchConfiguration('start_position_verified'),
                'use_sim_time': LaunchConfiguration('use_sim_time'),
            }.items(),
        ),
    ])
