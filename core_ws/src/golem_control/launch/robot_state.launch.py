"""
Start joint_state_publisher and robot_state_publisher for one robot.

Launch usage:
    ros2 launch golem_control robot_state.launch.py robot:=h12 use_sim_time:=true
"""

from golem_control.model.profile import known_robots
from golem_ros2_models.paths import urdf_path
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import evaluate_condition_expression
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _start(context: LaunchContext) -> list:
    """Load the ROS URDF for robot (or urdf_file) and return both state publishers."""
    robot = LaunchConfiguration('robot').perform(context)
    use_sim_time = evaluate_condition_expression(context, [LaunchConfiguration('use_sim_time')])
    urdf_file = LaunchConfiguration('urdf_file').perform(context) or urdf_path(robot, ros=True)
    with open(urdf_file, encoding='utf-8') as handle:
        urdf_xml = handle.read()
    return [
        # Republish /lowstate body joint angles as /joint_states at 100 Hz
        Node(
            package='golem_control',
            executable='joint_state_publisher',
            name='joint_state_publisher',
            output='screen',
            parameters=[{
                'robot': ParameterValue(robot, value_type=str),
                'use_sim_time': use_sim_time,
            }],
        ),
        # Broadcast robot TF tree from the ROS URDF and /joint_states
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': ParameterValue(urdf_xml, value_type=str),
                'use_sim_time': use_sim_time,
            }],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    """Declare arguments and start robot state publishers."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot',
            description='required: robot name, one of ' + ', '.join(known_robots()),
        ),
        DeclareLaunchArgument(
            'urdf_file',
            default_value='',
            description='optional path to ROS URDF; empty defaults to golem_ros2_models ROS URDF',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='true|false: follow simulator /clock',
        ),
        OpaqueFunction(function=_start),
    ])
