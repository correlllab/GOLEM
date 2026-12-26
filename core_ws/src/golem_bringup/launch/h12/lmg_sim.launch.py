"""
Start the loco-manipulation game against the sim: lmg_deploy's MARL policy on all 27 joints.

    ros2 launch golem_bringup lmg_sim.launch.py start_position_verified:=true [use_skills:=true]
    ros2 service call /marl_deploy_node/confirm_engage std_srvs/srv/Trigger

Start the simulator first. Everything starts at once: the state publishers (h12_state),
the command path (h12_control without frame_task_server, with the sim's estop box and the
real robot's delay), the policy (h12_locomanipulationgame: lmg_deploy's policies/h12/),
navigation (use_slam; Nav2 publishes on /nav_cmd_vel, which the policy walks on only while the
operator's /cmd_vel is quiet),
golem_skills (use_skills: /skill/*, among them /skill/frontier_explore, which walks the
policy through Nav2) and RViz for Nav2 goals (use_rviz). golem_skills does not wait for
the perception and gripper services or frame_task_server, none of which run here, and
plans its frontier
goals with the H1-2's Nav2 footprint (golem_slam's config/h12/nav2.yaml).
safety_config defaults to the real robot's preset, relax_safety_split: the policy was
trained against its estops, and the sim is where to see that it does not trip them.
lmg_real.launch.py is the real-robot counterpart.

The operator gates are lmg_real's: start_position_verified:=true (default false) starts
marl_deploy_node, which ramps to the policy's default pose and holds it, under the sim's
elastic band, until ~/confirm_engage; the sim's estop box latches golem_safety as the real
one does (ENTER in the sim's terminal). The sim-only steps: once engaged the node releases
the band through /elastic_band/toggle, and it reads the torso IMU with the sim's calibration
(lmg_deploy's config/imu_calibration.yaml h12_sim: no offset, the sim's IMU being exact)
where lmg_real removes the real robot's (h12).

SAFETY: a sim bringup on the real robot's command bus would drive the robot (and the test
scripts confirm the engage themselves), so it refuses an unset or 0 ROS_DOMAIN_ID (domain
0, also the DDS default, is that bus) before any node starts.
"""
import os

from ament_index_python.packages import get_package_share_directory
from golem_bringup.h12_footprint import h12_footprint
from golem_bringup.include import include
from golem_bringup.lmg import GAME_ARGS, game_arguments, NAV_CMD_VEL_TOPIC
from golem_ros2_models.paths import urdf_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Refuse the real robot's domain, then declare the game's arguments and blocks."""
    if os.environ.get('ROS_DOMAIN_ID', '').strip() in ('', '0'):
        raise RuntimeError(
            'lmg_sim: ROS_DOMAIN_ID is unset or 0, the real robot\'s bus. '
            'Export a sim domain (e.g. ROS_DOMAIN_ID=42), or use lmg_real.launch.py '
            'on the robot.')

    bringup_share = get_package_share_directory('golem_bringup')
    sim_time = {'use_sim_time': LaunchConfiguration('use_sim_time')}

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description='true: every node runs on the simulator /clock; '
                                          'false: only the safety layer does'),
        *game_arguments(),
        # Sim only: lmg_real has no such argument.
        DeclareLaunchArgument('base_pose_topic', default_value='',
                              description="topic of base_footprint's odometry pose, for a policy "
                                          'that sees how far its move still has to go; '
                                          "'' (default): none"),
        DeclareLaunchArgument('walk_target_topic', default_value='',
                              description='topic of targets to walk to, base_footprint in odom '
                                          "(needs base_pose_topic); '' (default): none"),
        DeclareLaunchArgument('walk_speed_limit', default_value='0.4',
                              description='m/s on the way to a target, .2 to .5'),
        DeclareLaunchArgument('walk_turn_limit', default_value='0.6',
                              description='rad/s on the way to a target, .3 to 1.0'),
        DeclareLaunchArgument('use_skills', default_value='false',
                              description='true: start golem_skills (/skill/*, among them '
                                          '/skill/frontier_explore); needs use_slam'),
        DeclareLaunchArgument('use_rviz', default_value='true',
                              description='true: start RViz on rviz_config'),
        DeclareLaunchArgument(
            'rviz_config', default_value=os.path.join(bringup_share, 'rviz', 'h12', 'main.rviz'),
            description='RViz config file (path)'),

        # TF of the body from /lowstate.
        include('golem_bringup', 'h12/h12_state.launch.py', {
            **sim_time,
            'urdf_file': urdf_path('h12', ros=True),
        }),
        # safety_node alone: the policy owns both of its inputs, so no
        # frame_task_server runs.
        include('golem_bringup', 'h12/h12_control.launch.py', {
            **sim_time,
            'sim': 'true',
            'use_frame_task': 'false',
            'safety_config': LaunchConfiguration('safety_config'),
            # Empty for the sim's estop box, as estop_node reads the real one.
            'estop_serial_port': '',
        }),
        # The policy, on all 27 joints, behind lmg_real's operator gates.
        include('golem_bringup', 'h12/h12_locomanipulationgame.launch.py', {
            **sim_time,
            **{name: LaunchConfiguration(name) for name in GAME_ARGS},
            'urdf_path': urdf_path('h12'),
            'nav_cmd_vel_topic': NAV_CMD_VEL_TOPIC,
            'base_pose_topic': LaunchConfiguration('base_pose_topic'),
            'walk_target_topic': LaunchConfiguration('walk_target_topic'),
            'walk_speed_limit': LaunchConfiguration('walk_speed_limit'),
            'walk_turn_limit': LaunchConfiguration('walk_turn_limit'),
            # SAFETY: the operator's confirm, fixed as in lmg_real, not an argument.
            'engage_wait_for_confirm': 'true',
            # Sim only: release the elastic band once engaged.
            'disable_elastic_band': 'true',
            # Sim only: the sim's torso IMU is exact, so no offset is removed from it.
            'imu_calibration_robot': 'h12_sim',
        }),
        # SLAM and Nav2, driving the policy on NAV_CMD_VEL_TOPIC. The local costmap's
        # footprint is the body polygon alone (arm_footprint false), as the game has always
        # run: the arms widening it is off until someone turns it on for the game.
        include('golem_slam', 'navigation.launch.py',
                {**sim_time, 'robot': 'h12', 'arm_footprint': 'false',
                 'nav_cmd_vel_topic': NAV_CMD_VEL_TOPIC},
                condition=IfCondition(LaunchConfiguration('use_slam'))),
        # The /skill/* action servers, without waiting for the H1-2's perception and
        # gripper services or frame_task_server, which the game does not run. Its arm
        # moves go to /grasp_frame_target's server, the game here.
        Node(
            package='golem_skills',
            executable='skills',
            name='golem_skills',
            parameters=[{'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'),
                                                        value_type=bool),
                         'wait_for_services': False,
                         # the policy's own measured step settings; the defaults are ALMI's
                         'step_gait': 'lmg_deploy',
                         # steps wait for Nav2 to stop on the topic the policy takes it from
                         'step_nav_cmd_vel_topic': NAV_CMD_VEL_TOPIC,
                         'footprint': h12_footprint()}],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(LaunchConfiguration('use_skills')),
        ),

        # The operator's view, and where Nav2 goals are set.
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2_locomanipulationgame',
            arguments=['-d', LaunchConfiguration('rviz_config')],
            parameters=[{'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'),
                                                        value_type=bool)}],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(LaunchConfiguration('use_rviz')),
        ),
    ])
