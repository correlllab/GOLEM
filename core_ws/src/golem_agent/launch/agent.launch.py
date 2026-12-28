"""
Start golem_agent's agent node and, with agent:=claude, the chat that runs a terminal agent.

Both start at once. The agent node reads and drives a simulator or robot bringup that already
runs, and warns about each stream it does not hear. It starts its MCP server with it, for the
terminal agents (scripts/golem_cli.sh), and moves nothing until one of them calls a tool. The
chat takes the operator's text on /agent/prompt and starts the agent for each
(golem_agent/chat.py). Both run at a lower priority than the controllers (NICE), on the CPUs of
cpus.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import LaunchConfigurationNotEquals
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# nice(1)'s number for both nodes and the agent; the controllers run at 0
NICE = 10
# s ros2 launch waits before it kills the node: longer than node.py's EXIT_CANCEL_SEC, in which
# the node waits for its canceled motion
EXIT_SEC = '15'


def generate_launch_description():
    """Declare the node's arguments and start it."""
    arguments = [
        DeclareLaunchArgument(
            'agent', default_value='none', choices=['none', 'claude'],
            description='the terminal agent the chat runs; none: no chat, only the tools'),
        DeclareLaunchArgument(
            'cpus', default_value='',
            description="CPUs both nodes may use, as taskset's list ('4-7'); empty: all"),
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
    cpus = LaunchConfiguration('cpus')
    prefix = PythonExpression(["'nice -n ", str(NICE), "' + (' taskset -c ", cpus, "' if '",
                               cpus, "' else '')"])
    # the node: holds the robot's data and its action and service clients
    agent_node = Node(
        package='golem_agent',
        executable='agent',
        name='agent',
        output='screen',
        prefix=prefix,
        sigterm_timeout=EXIT_SEC,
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
    # the chat: runs the terminal agent for the operator's prompts
    chat_node = Node(
        package='golem_agent',
        executable='chat',
        name='agent_chat',
        output='screen',
        prefix=prefix,
        parameters=[{
            'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
            'agent': LaunchConfiguration('agent'),
            'mcp_port': ParameterValue(LaunchConfiguration('mcp_port'), value_type=int),
        }],
        condition=LaunchConfigurationNotEquals('agent', 'none'),
    )
    return LaunchDescription([*arguments, agent_node, chat_node])
