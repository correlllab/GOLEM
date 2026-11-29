"""
Start golem_object_memory's object_memory node.

The node alone: it needs model_server's embedding_server (/embed) running, the head
camera publishing, and TF from world_frame to robot_frame (golem_slam's map -> ... ->
pelvis). It captures nothing until /embed answers. No bringup includes this file yet.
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
            description='true in the sim (robot time from /clock: the capture interval and TF '
                        'stamps), false on the real robot'),
        DeclareLaunchArgument(
            'data_dir', default_value='',
            description='memory directory; empty opens a new one per start under '
                        '~/.ros/golem_object_memory/<UTC start time>, as the map starts anew '
                        'with each bringup; an existing directory is reopened and its unindexed '
                        'frames indexed'),
        DeclareLaunchArgument(
            'camera_topic', default_value='/realsense/head/color/image_raw/compressed',
            description='head camera colour frames (sensor_msgs/CompressedImage)'),
        DeclareLaunchArgument(
            'world_frame', default_value='map',
            description='TF frame the stored poses are in (x, y, yaw)'),
        DeclareLaunchArgument(
            'robot_frame', default_value='pelvis',
            description='TF frame whose pose is stored with each frame'),
        DeclareLaunchArgument(
            'capture_interval_sec', default_value='2.0',
            description='s of robot time between captures (> 0); a frame is stored only if new'),
        DeclareLaunchArgument(
            'capture_enabled', default_value='true',
            description='false serves queries over the stored frames without capturing'),
        DeclareLaunchArgument(
            'default_top_k', default_value='3',
            description='hits a goal with top_k 0 returns (>= 1)'),
        DeclareLaunchArgument(
            'embed_service', default_value='embed',
            description="model_server's embedding service (custom_ros_messages/srv/Embed)"),
        DeclareLaunchArgument(
            'embed_timeout_sec', default_value='10.0',
            description='s of wall time one /embed call may take before it fails'),
    ]
    # the node: captures frames and serves /skill/retrieve_memory
    memory_node = Node(
        package='golem_object_memory',
        executable='object_memory',
        name='object_memory',
        output='screen',
        parameters=[{
            'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
            'data_dir': LaunchConfiguration('data_dir'),
            'camera_topic': LaunchConfiguration('camera_topic'),
            'world_frame': LaunchConfiguration('world_frame'),
            'robot_frame': LaunchConfiguration('robot_frame'),
            'capture_interval_sec': ParameterValue(
                LaunchConfiguration('capture_interval_sec'), value_type=float),
            'capture_enabled': ParameterValue(
                LaunchConfiguration('capture_enabled'), value_type=bool),
            'default_top_k': ParameterValue(LaunchConfiguration('default_top_k'), value_type=int),
            'embed_service': LaunchConfiguration('embed_service'),
            'embed_timeout_sec': ParameterValue(
                LaunchConfiguration('embed_timeout_sec'), value_type=float),
        }],
    )
    return LaunchDescription([*arguments, memory_node])
