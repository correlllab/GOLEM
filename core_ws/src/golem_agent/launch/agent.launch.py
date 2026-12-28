"""
Start golem_agent's agent node.

The node alone: it reads and drives a simulator or robot bringup that already runs, and warns
about each stream it does not hear. It starts its MCP server with it, for the terminal agents
(scripts/golem_cli.sh), and moves nothing until one of them calls a tool. No bringup includes
this file.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Declare the node's arguments and start it."""
    arguments = [
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='true in the sim (robot time from /clock), false on the real robot'),
        DeclareLaunchArgument(
            'robot', default_value='h12', choices=['h12', 'g1'],
            description='robot the bringup runs: its cameras, hands and estop'),
        DeclareLaunchArgument(
            'require_workspace', default_value='true',
            description='true refuses direct Nav2 goals until an operator has confirmed the '
                        'workspace polygon; false lets them go anywhere on the map'),
        DeclareLaunchArgument(
            'report_interval_sec', default_value='5.0',
            description='s of wall time without a message that make a stream silent (> 0)'),
        DeclareLaunchArgument(
            'mcp', default_value='true',
            description='true: serve the robot as MCP tools on 127.0.0.1; false: no server'),
        DeclareLaunchArgument(
            'mcp_port', default_value='8765',
            description='TCP port of the MCP server; the start fails when it is taken'),
        DeclareLaunchArgument(
            'mcp_lease_sec', default_value='30.0',
            description='s of wall time without any tool call after which a motion that a tool '
                        'started is canceled (> 0)'),
    ]
    # the node: holds the robot's data and its action and service clients
    agent_node = Node(
        package='golem_agent',
        executable='agent',
        name='agent',
        output='screen',
        parameters=[{
            'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
            'robot': LaunchConfiguration('robot'),
            'require_workspace': ParameterValue(
                LaunchConfiguration('require_workspace'), value_type=bool),
            'report_interval_sec': ParameterValue(
                LaunchConfiguration('report_interval_sec'), value_type=float),
            'mcp': ParameterValue(LaunchConfiguration('mcp'), value_type=bool),
            'mcp_port': ParameterValue(LaunchConfiguration('mcp_port'), value_type=int),
            'mcp_lease_sec': ParameterValue(
                LaunchConfiguration('mcp_lease_sec'), value_type=float),
        }],
    )
    return LaunchDescription([*arguments, agent_node])
