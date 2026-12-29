"""
Start whole_body_control_node after enforcing domain-0 and hardware verification gates.

Never run alongside split_control.launch.py (both write /safety/lowcmd_{lower,upper}_in).

Launch usage:
    ros2 launch golem_control whole_body_control.launch.py robot:=h12 sim:=true \
        use_sim_time:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from golem_control.model.profile import known_robots
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import evaluate_condition_expression
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _start(context: LaunchContext) -> list:
    """Enforce hardware/domain safety checks and return whole_body_control_node."""
    robot = LaunchConfiguration('robot').perform(context)
    sim = evaluate_condition_expression(context, [LaunchConfiguration('sim')])
    verified = evaluate_condition_expression(
        context, [LaunchConfiguration('start_position_verified')]
    )
    use_sim_time = evaluate_condition_expression(context, [LaunchConfiguration('use_sim_time')])
    wait_for_confirm = evaluate_condition_expression(
        context, [LaunchConfiguration('wait_for_confirm')]
    )
    disable_band = evaluate_condition_expression(
        context, [LaunchConfiguration('disable_elastic_band')]
    )
    policy_dir = LaunchConfiguration('policy_dir').perform(context)
    cal_key = LaunchConfiguration('calibration_key').perform(context)
    domain = int(os.environ.get('ROS_DOMAIN_ID') or 0)

    if sim and domain == 0:
        raise RuntimeError(
            'golem_control: not starting whole_body_control_node: sim:=true is refused on '
            'ROS domain 0'
        )
    if not sim:
        if not verified:
            raise RuntimeError(
                'golem_control: not starting whole_body_control_node: real hardware requires '
                'start_position_verified:=true'
            )
        if not wait_for_confirm:
            raise RuntimeError(
                'golem_control: not starting whole_body_control_node: real hardware requires '
                'wait_for_confirm:=true'
            )
        if disable_band:
            raise RuntimeError(
                'golem_control: not starting whole_body_control_node: real hardware has no '
                'elastic band (disable_elastic_band must be false)'
            )

    share = get_package_share_directory('golem_control')
    if not policy_dir:
        policy_dir = os.path.join(share, 'policies', f'lmg_{robot}')
    if not cal_key:
        cal_key = f'{robot}_sim' if sim else robot
    if not sim and cal_key.endswith('_sim'):
        raise RuntimeError(
            'golem_control: not starting whole_body_control_node: calibration_key '
            f"{cal_key} is a simulator's, not real hardware's"
        )

    return [
        # Whole-body MARL + Pink QP IK controller owning all 27 body joints
        Node(
            package='golem_control',
            executable='whole_body_control_node',
            name='whole_body_control_node',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'robot': robot,
                'policy_dir': policy_dir,
                'calibration_key': cal_key,
                'wait_for_confirm': wait_for_confirm,
                'disable_elastic_band': disable_band,
                'use_sim_time': use_sim_time,
            }],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    """Declare arguments and launch whole_body_control_node."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot',
            description='required: robot name, one of ' + ', '.join(known_robots()),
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
            'wait_for_confirm',
            default_value='true',
            description='true|false: hold pre-pose until /control/confirm_engage',
        ),
        DeclareLaunchArgument(
            'disable_elastic_band',
            default_value='false',
            description='true|false: call /elastic_band/toggle once after engage (sim only)',
        ),
        DeclareLaunchArgument(
            'policy_dir',
            default_value='',
            description='whole-body policy directory; empty defaults to policies/lmg_<robot>',
        ),
        DeclareLaunchArgument(
            'calibration_key',
            default_value='',
            description='key in config/imu_calibration.yaml; empty selects <robot>_sim or <robot>',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='true|false: follow simulator /clock',
        ),
        OpaqueFunction(function=_start),
    ])
