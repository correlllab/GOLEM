"""
Start lmg_deploy's marl_deploy_node, the loco-manipulation game's MARL policy, and its planner.

The policy commands all 27 joints through safety_node's split inputs, so frame_task_server
and the lower-body RL node must not run beside it. lmg_sim.launch.py and
lmg_real.launch.py include this file and start the state publishers, the safety layer
and SLAM. The node runs lmg_deploy's policies/h12/, the H1-2's one policy. It starts only
with start_position_verified:=true; it ramps the joints to the policy's default pose,
holds it until ~/confirm_engage (with engage_wait_for_confirm). imu_calibration_robot
picks the torso-IMU calibration the policy runs with: the real robot's (h12, the default)
or the sim's (h12_sim). nav_cmd_vel_topic names a second velocity input for Nav2's commands,
which the node walks on only while the operator's /cmd_vel is quiet ("": none, /cmd_vel alone).
With the policy starts golem_ompl's arm_planner_server, which plans its /grasp_frame_target
goals sent with plan true; without it those goals are refused.
"""
import os

from ament_index_python.packages import get_package_share_directory
from golem_bringup.include import include
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Declare the policy's arguments and start marl_deploy_node behind the interlock."""
    deploy_share = get_package_share_directory('lmg_deploy')
    # The H1-2's one policy (lmg_deploy's policies/README.md: one iteration per robot).
    policy_config = os.path.join(deploy_share, 'policies', 'h12', 'h12.yaml')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    policy_on = LaunchConfiguration('start_position_verified')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='true: the node runs on the simulator /clock'),
        DeclareLaunchArgument(
            'urdf_path',
            description='Required. Pinocchio URDF for the wrist kinematics (path of '
                        "golem_ros2_models' h1_2_magpie.urdf)"),
        # SAFETY: the interlock; the policy node starts only once the operator has
        # checked the robot is in a safe start pose.
        DeclareLaunchArgument('start_position_verified', default_value='false',
                              description='true only after checking the start pose: starts '
                                          'marl_deploy_node'),
        DeclareLaunchArgument('engage_wait_for_confirm', default_value='true',
                              description='true: hold the pre-pose until ~/confirm_engage'),
        DeclareLaunchArgument('prepose_ramp_s', default_value='6.0',
                              description='s, the shortest ramp into the default pose'),
        DeclareLaunchArgument('prepose_max_vel', default_value='0.25',
                              description='rad/s, the fastest joint target during that ramp; '
                                          'it lengthens the ramp'),
        DeclareLaunchArgument('disable_elastic_band', default_value='false',
                              description="true: release the sim's elastic band through "
                                          '/elastic_band/toggle once engaged (sim only)'),
        DeclareLaunchArgument('imu_calibration_robot', default_value='h12',
                              description="the entry of lmg_deploy's config/imu_calibration.yaml "
                                          "whose torso-IMU offset is removed: h12 (the real "
                                          "robot's) or h12_sim (none: the sim's IMU is exact)"),
        DeclareLaunchArgument('nav_cmd_vel_topic', default_value='',
                              description="topic of Nav2's velocity commands, walked on only "
                                          "while the operator's /cmd_vel is quiet; '' (default): "
                                          'none, /cmd_vel alone'),
        DeclareLaunchArgument('base_pose_topic', default_value='',
                              description='topic of the odometry pose of base_footprint, for a '
                                          'policy that sees how far its move still has to go '
                                          "(simulation only; it does not start without); '' "
                                          '(default): none'),
        DeclareLaunchArgument('walk_target_topic', default_value='',
                              description='topic of targets to walk to, base_footprint in odom '
                                          "(simulation only; needs base_pose_topic); '' "
                                          '(default): none'),
        DeclareLaunchArgument('walk_speed_limit', default_value='0.4',
                              description='m/s on the way to a target, .2 to .5'),
        DeclareLaunchArgument('walk_turn_limit', default_value='0.6',
                              description='rad/s on the way to a target, .3 to 1.0'),
        DeclareLaunchArgument('planner_obstacles', default_value='none',
                              description="golem_ompl's planner.launch.py obstacles, or 'none' "
                                          "(the robot's own body only)"),
        # The planner for the arm goals, at once: it builds its models in seconds, long
        # before the policy engages. The policy bounds every request to its own joint range.
        include('golem_ompl', 'planner.launch.py', {
            'robot': 'h12',
            'config': 'safety_split',
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'obstacles': LaunchConfiguration('planner_obstacles'),
        }, condition=IfCondition(policy_on)),
        # The policy on all 27 joints, through safety_node's split inputs.
        Node(
            package='lmg_deploy',
            executable='marl_deploy_node',
            name='marl_deploy_node',
            output='screen',
            emulate_tty=True,
            condition=IfCondition(policy_on),
            parameters=[{
                'use_sim_time': use_sim_time,
                'config': policy_config,
                'urdf_path': LaunchConfiguration('urdf_path'),
                'engage_wait_for_confirm': ParameterValue(
                    LaunchConfiguration('engage_wait_for_confirm'), value_type=bool),
                'disable_elastic_band': ParameterValue(
                    LaunchConfiguration('disable_elastic_band'), value_type=bool),
                'prepose_ramp_s': ParameterValue(
                    LaunchConfiguration('prepose_ramp_s'), value_type=float),
                'prepose_max_vel': ParameterValue(
                    LaunchConfiguration('prepose_max_vel'), value_type=float),
                'robot': ParameterValue(
                    LaunchConfiguration('imu_calibration_robot'), value_type=str),
                'nav_cmd_vel_topic': ParameterValue(
                    LaunchConfiguration('nav_cmd_vel_topic'), value_type=str),
                'base_pose_topic': ParameterValue(
                    LaunchConfiguration('base_pose_topic'), value_type=str),
                'walk_target_topic': ParameterValue(
                    LaunchConfiguration('walk_target_topic'), value_type=str),
                'walk_speed_limit': ParameterValue(
                    LaunchConfiguration('walk_speed_limit'), value_type=float),
                'walk_turn_limit': ParameterValue(
                    LaunchConfiguration('walk_turn_limit'), value_type=float),
            }],
        ),
    ])
