"""
Start upper_control_node after validating safety-to-controller pairing.

Launch usage:
    ros2 launch golem_control upper_control.launch.py robot:=h12 config:=safety_split \
        safety_config:=default_safety_split sim:=true use_sim_time:=true
"""

from golem_control.lifecycle.pairing import pairing_refusal
from golem_control.model.profile import known_robots
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.conditions import evaluate_condition_expression
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _start(context: LaunchContext) -> list:
    """Refuse a pair that must not run together, else return upper_control_node."""
    robot = LaunchConfiguration('robot').perform(context)
    config = LaunchConfiguration('config').perform(context)
    safety_config = LaunchConfiguration('safety_config').perform(context)
    use_sim_time = evaluate_condition_expression(context, [LaunchConfiguration('use_sim_time')])
    sim = evaluate_condition_expression(context, [LaunchConfiguration('sim')])

    # SAFETY: an unpaired controller writes an input golem_safety doesn't relay, or limits it
    # wasn't tuned with
    refusal = pairing_refusal(robot, config, safety_config, sim=sim)
    if refusal is not None:
        raise RuntimeError(f'golem_control: not starting upper_control_node: {refusal}')

    start_delay = float(LaunchConfiguration('start_delay').perform(context))
    node = Node(
        package='golem_control',
        executable='upper_control_node',
        name='upper_control_node',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'robot': ParameterValue(robot, value_type=str),
            'config': ParameterValue(config, value_type=str),
            'safety_config': ParameterValue(safety_config, value_type=str),
            'use_sim_time': use_sim_time,
        }],
    )
    if start_delay > 0.0:
        return [TimerAction(period=start_delay, actions=[node])]
    return [node]


def generate_launch_description() -> LaunchDescription:
    """Declare arguments and launch upper_control_node."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot',
            description='required: robot name, one of ' + ', '.join(known_robots()),
        ),
        DeclareLaunchArgument(
            'config',
            description='required: IK config name (config/<robot>/ik/<name>.yaml) or path',
        ),
        DeclareLaunchArgument(
            'safety_config',
            description='required: golem_safety config name or path, paired with config; its '
                        'torque limits bound the hold',
        ),
        DeclareLaunchArgument(
            'sim',
            description='required, true|false: true for simulation, false for hardware; a config '
                        'of the other one is refused',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='true|false: follow simulator /clock',
        ),
        DeclareLaunchArgument(
            'start_delay',
            default_value='0.0',
            description='s of wall time (>= 0) before launching upper_control_node',
        ),
        OpaqueFunction(function=_start),
    ])
