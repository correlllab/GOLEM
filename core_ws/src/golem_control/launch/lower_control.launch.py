"""
Start lower_control_node once its robot, run config, policy and real-robot gates pass.

Startup order:
1. lower_control_check: verifies robot, run config, sim match, non-zero domain for sim,
   confirm_engage & no band on real robots, and policy membership.
2. SAFETY: on real robots (sim false), requires start_position_verified:=true before
   starting the node (legs ramp to pre-pose on first safety heartbeat).
3. lower_control_node after start_delay s of wall time.

Launch usage:
    ros2 launch golem_control lower_control.launch.py robot:=h12 config:=sim sim:=true \
        use_sim_time:=true
"""

from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.conditions import evaluate_condition_expression
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from golem_control.lifecycle.launch_check import lower_control_check
from golem_control.model.profile import known_robots


def _text(context: LaunchContext, name: str) -> str:
    """Return launch argument name as text."""
    return LaunchConfiguration(name).perform(context)


def _flag(context: LaunchContext, name: str) -> bool:
    """Return launch argument name evaluated as a boolean."""
    return evaluate_condition_expression(context, [LaunchConfiguration(name)])


def _require_verified_start(context: LaunchContext) -> list:
    """Raise RuntimeError on a real robot without start_position_verified:=true."""
    if not _flag(context, 'sim') and not _flag(context, 'start_position_verified'):
        raise RuntimeError(
            'golem_control: not starting: on a real robot the legs move to the pre-pose as soon '
            'as golem_safety relays. Support the robot, check its start pose and pass '
            'start_position_verified:=true'
        )
    return []


def _start(context: LaunchContext) -> list:
    """Return lower_control_node behind a start_delay timer."""
    return [TimerAction(period=float(_text(context, 'start_delay')), actions=[
        # Lower-body locomotion policy node commanding /safety/lowcmd_lower_in
        Node(
            package='golem_control',
            executable='lower_control_node',
            name='lower_control_node',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'robot': ParameterValue(_text(context, 'robot'), value_type=str),
                'config': ParameterValue(_text(context, 'config'), value_type=str),
                'policy': ParameterValue(_text(context, 'policy'), value_type=str),
                'use_sim_time': _flag(context, 'use_sim_time'),
            }],
        ),
    ])]


def generate_launch_description() -> LaunchDescription:
    """Declare arguments, run safety checks, and start lower_control_node."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot',
            description='required: robot name, one of ' + ', '.join(known_robots()),
        ),
        DeclareLaunchArgument(
            'config',
            description='required: run config (sim, real, or path to .yaml); sim must match sim',
        ),
        DeclareLaunchArgument(
            'policy',
            default_value='',
            description="policy name from config/<robot>/robot.yaml or path; empty: default",
        ),
        DeclareLaunchArgument(
            'sim',
            description='required, true|false: true for simulation, false for real hardware',
        ),
        DeclareLaunchArgument(
            'start_position_verified',
            default_value='false',
            description='true|false: required true on real hardware after physical pose check',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='true|false: true to follow simulator /clock',
        ),
        DeclareLaunchArgument(
            'start_delay',
            default_value='0.0',
            description='s of wall time (>= 0) before launching lower_control_node',
        ),
        # Refuse misconfigured runs before launching any node
        lower_control_check(
            LaunchConfiguration('robot'),
            LaunchConfiguration('config'),
            LaunchConfiguration('policy'),
            LaunchConfiguration('sim'),
        ),
        OpaqueFunction(function=_require_verified_start),
        OpaqueFunction(function=_start),
    ])
