"""Start RViz on the H1-2's view, for the bringups that show it."""

import os

from ament_index_python.packages import get_package_share_directory
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def h12_rviz(sim_time_param):
    """Return the RViz node on rviz/h12/main.rviz, behind the caller's use_rviz argument."""
    return Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(get_package_share_directory('golem_bringup'),
                                      'rviz', 'h12', 'main.rviz')],
        parameters=[sim_time_param],
        output='screen',
        emulate_tty=True,
        condition=IfCondition(LaunchConfiguration('use_rviz')),
    )
