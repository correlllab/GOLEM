"""Start golem_agent beside the controllers, for the bringups that run on the robot."""

from golem_bringup.include import include
from launch.actions import DeclareLaunchArgument
from launch.conditions import LaunchConfigurationNotEquals
from launch.substitutions import LaunchConfiguration


def agent_arguments():
    """Return the declarations of the arguments agent_block reads."""
    return [
        DeclareLaunchArgument(
            'agent', default_value='claude', choices=['claude', 'none'],
            description='the terminal agent that RViz\'s chat talks to, with its tool server. '
                        'SAFETY: it moves the robot without asking; none: neither starts'),
        DeclareLaunchArgument(
            'agent_cpus', default_value='',
            description="CPUs the agent and its tool server may use, as taskset's list "
                        "('4-7'): keep them off the controllers'; empty: all"),
    ]


def agent_block(sim_time):
    """
    Return the include of golem_agent's agent.launch.py for the H1-2, unless agent is none.

    `sim_time` is the bringup's {'use_sim_time': ...}.
    """
    return include('golem_agent', 'agent.launch.py', {
        **sim_time,
        'robot': 'h12',
        'agent': LaunchConfiguration('agent'),
        'cpus': LaunchConfiguration('agent_cpus'),
    }, condition=LaunchConfigurationNotEquals('agent', 'none'))
