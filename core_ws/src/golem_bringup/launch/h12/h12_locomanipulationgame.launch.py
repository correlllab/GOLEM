"""
Start golem_control's whole_body_control_node, the loco-manipulation game's MARL policy.

The policy commands all 27 joints through safety_node's split inputs, so upper_control_node
and lower_control_node must not run beside it. lmg_sim.launch.py and lmg_real.launch.py
include this file and start the state publishers, the safety layer and SLAM. The node runs
golem_control's policies/lmg_h12/, the H1-2's whole-body policy, or policies/lmg_h12_pose/ with
nav_format:=pose, with GOLEM's single Pink QP IK solver. It starts only with
start_position_verified:=true; it ramps the joints to the policy's default pose, holds it until
/control/confirm_engage (with engage_wait_for_confirm).
imu_calibration_robot picks the torso-IMU calibration entry in golem_control's
config/imu_calibration.yaml: the real robot's (h12, the default) or the sim's (h12_sim).
"""
from golem_bringup.lmg import nav_format_argument, policy_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetLaunchConfiguration
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Declare the policy's arguments and start whole_body_control_node behind the interlock."""
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    policy_on = LaunchConfiguration('start_position_verified')

    def pick_policy(context):
        """Set policy_dir to nav_format's policy; RuntimeError when it is of another kind."""
        nav_format = LaunchConfiguration('nav_format').perform(context)
        return [SetLaunchConfiguration('policy_dir', policy_path(nav_format))]

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='true: the node runs on the simulator /clock'),
        # SAFETY: the interlock; the policy node starts only once the operator has
        # checked the robot is in a safe start pose.
        DeclareLaunchArgument('start_position_verified', default_value='false',
                              description='true only after checking the start pose: starts '
                                          'whole_body_control_node'),
        DeclareLaunchArgument('engage_wait_for_confirm', default_value='true',
                              description='true: hold the pre-pose until /control/confirm_engage'),
        DeclareLaunchArgument('prepose_ramp_s', default_value='6.0',
                              description='s, the shortest ramp into the default pose'),
        DeclareLaunchArgument('prepose_max_vel', default_value='0.25',
                              description='rad/s, the fastest joint target during that ramp; '
                                          'it lengthens the ramp'),
        DeclareLaunchArgument('disable_elastic_band', default_value='false',
                              description="true: release the sim's elastic band through "
                                          '/elastic_band/toggle once engaged (sim only)'),
        DeclareLaunchArgument('imu_calibration_robot', default_value='h12',
                              description="entry in golem_control's config/imu_calibration.yaml "
                                          'whose torso-IMU offset is removed: h12 (the real '
                                          "robot's) or h12_sim (none: the sim's IMU is exact)"),
        nav_format_argument(),
        OpaqueFunction(function=pick_policy),
        # The policy on all 27 joints, through safety_node's split inputs.
        Node(
            package='golem_control',
            executable='whole_body_control_node',
            name='whole_body_control_node',
            output='screen',
            emulate_tty=True,
            condition=IfCondition(policy_on),
            parameters=[{
                'use_sim_time': use_sim_time,
                'robot': 'h12',
                'policy_dir': LaunchConfiguration('policy_dir'),
                'wait_for_confirm': ParameterValue(
                    LaunchConfiguration('engage_wait_for_confirm'), value_type=bool),
                'disable_elastic_band': ParameterValue(
                    LaunchConfiguration('disable_elastic_band'), value_type=bool),
                'prepose_ramp_s': ParameterValue(
                    LaunchConfiguration('prepose_ramp_s'), value_type=float),
                'prepose_max_vel': ParameterValue(
                    LaunchConfiguration('prepose_max_vel'), value_type=float),
                'calibration_key': ParameterValue(
                    LaunchConfiguration('imu_calibration_robot'), value_type=str),
            }],
        ),
    ])
