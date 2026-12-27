"""
Start joint_state_publisher and robot_state_publisher for one robot.

Launch usage:
    ros2 launch golem_control robot_state.launch.py robot:=h12 use_sim_time:=true
"""

from golem_control.model.profile import known_robots, load_profile
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import evaluate_condition_expression
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _start(context: LaunchContext) -> list:
    """Load URDF for robot and return joint_state_publisher + robot_state_publisher."""
    robot = LaunchConfiguration('robot').perform(context)
    use_sim_time = evaluate_condition_expression(context, [LaunchConfiguration('use_sim_time')])
    low_state_topic = LaunchConfiguration('low_state_topic').perform(context)
    profile = load_profile(robot)
    with open(profile.urdf_path, encoding='utf-8') as handle:
        urdf_xml = handle.read()
    return [
        # Republish /lowstate body joint angles as /joint_states at 100 Hz
        Node(
            package='golem_control',
            executable='joint_state_publisher',
            name='joint_state_publisher',
            output='screen',
            parameters=[{
                'robot': robot,
                'low_state_topic': low_state_topic,
                'use_sim_time': use_sim_time,
            }],
        ),
        # Broadcast robot TF tree from URDF and /joint_states
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': urdf_xml,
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
            'low_state_topic',
            default_value='/lowstate',
            description='ROS topic publishing unitree_hg/LowState',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='true|false: follow simulator /clock',
        ),
        OpaqueFunction(function=_start),
    ])
