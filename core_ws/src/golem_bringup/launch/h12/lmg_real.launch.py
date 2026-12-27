"""
Start the loco-manipulation game on the real H1-2's onboard PC.

    ros2 launch golem_bringup lmg_real.launch.py [use_hand_cameras:=false]

The policy reads the torso IMU as /lowstate reports it, with the real robot's calibration
removed (lmg_deploy's README, "IMU calibration").

What it starts, all at once (the hand cameras HAND_CAMERAS_DELAY later) and INSTEAD of
h12_real_robot.launch.py, never beside it: the drivers (h12_real_drivers: the MID-360, the
head camera and the grippers, each of which its use_* argument can turn off), the hand
cameras (use_hand_cameras, on by default; h12_real_desktop starts none that are not plugged
into the desktop), the state
publishers, the command path with the hardware estop but without frame_task_server, because
marl_deploy_node owns both safety inputs, the policy (h12_locomanipulationgame) and
navigation (use_slam). Keep the lower-body RL controller off.

SAFETY: nothing commands the robot until both operator gates pass:
  1. start_position_verified:=true starts marl_deploy_node; it ramps all 27 joints to
     the policy's default pose and holds there;
  2. ros2 service call /marl_deploy_node/confirm_engage std_srvs/srv/Trigger engages it.
The robot then walks on the operator's /cmd_vel, and on Nav2's /nav_cmd_vel while that is quiet.

SAFETY: marl_deploy_node has no fall check, and a stale /lowstate only
pauses its publishing; golem_safety then keeps relaying its last targets, which do not
balance the robot. The hardware estop is the stop: keep it in hand.

Every node joins the launching shell's ROS_DOMAIN_ID, which must be 0, the real robot's
command bus; ROS uses 0 when it is unset.
"""

from golem_bringup.include import include
from golem_bringup.lmg import GAME_ARGS, game_arguments, NAV_CMD_VEL_TOPIC
from golem_ros2_models.paths import urdf_path
from golem_safety.running_stack import one_stack_only
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

# Each camera node resets its camera as it starts, which drops it off USB while the other
# nodes scan for theirs: start the hand cameras this long after the head camera (seconds).
HAND_CAMERAS_DELAY = 15.0


def generate_launch_description():
    """Declare the game's arguments and blocks."""
    # The real robot runs on the wall clock: there is no /clock.
    wall_time = {'use_sim_time': 'false'}

    return LaunchDescription([
        # SAFETY: first, so that a second bringup on a driven robot starts no node.
        one_stack_only(),
        *game_arguments(),
        # The MID-360 is SLAM's lidar and IMU.
        DeclareLaunchArgument('use_lidar', default_value='true',
                              description='true: start the MID-360 driver'),
        # The head camera and the grippers are golem_skills' eyes and hands (/skill/grasp).
        DeclareLaunchArgument('use_head_camera', default_value='true',
                              description='true: start the head RealSense'),
        DeclareLaunchArgument('use_grippers', default_value='true',
                              description='true: start the left and right gripper nodes'),
        DeclareLaunchArgument('use_hand_cameras', default_value='true',
                              description='true: start both hand RealSense cameras and their '
                                          'static TFs here, where their USB cables end; '
                                          'false when those end at the desktop'),

        # The MID-360, the head camera and the grippers, each unless turned off.
        include('golem_bringup', 'h12/h12_real_drivers.launch.py', {
            name: LaunchConfiguration(name)
            for name in ('use_lidar', 'use_head_camera', 'use_grippers')}),
        # Both hand RealSense cameras and their camera -> link static TFs, for golem_skills'
        # visual_servo grasp, when their USB cables run to the onboard PC.
        TimerAction(period=HAND_CAMERAS_DELAY, actions=[
            include('cl_realsense', 'h12_hand_cameras.launch.py',
                    condition=IfCondition(LaunchConfiguration('use_hand_cameras')))]),
        # TF of the body from /lowstate.
        include('golem_bringup', 'h12/h12_state.launch.py', wall_time),
        # safety_node with the hardware estop; the policy owns both of its inputs,
        # so no frame_task_server runs.
        include('golem_bringup', 'h12/h12_control.launch.py', {
            **wall_time,
            'sim': 'false',
            'use_frame_task': 'false',
            'safety_config': LaunchConfiguration('safety_config'),
        }),
        # The arm planner for golem_skills (/plan_arm_trajectory), shared with the split stack.
        include('golem_ompl', 'planner.launch.py', {
            **wall_time,
            'robot': 'h12',
            'config': 'safety_split.yaml',
        }),
        # The policy, on all 27 joints, behind the operator gates.
        include('golem_bringup', 'h12/h12_locomanipulationgame.launch.py', {
            **wall_time,
            **{name: LaunchConfiguration(name) for name in GAME_ARGS},
            'urdf_path': urdf_path('h12'),
            'nav_cmd_vel_topic': NAV_CMD_VEL_TOPIC,
            # SAFETY: the operator gate is fixed on the real robot, not an argument;
            # the real robot has no elastic band to release.
            'engage_wait_for_confirm': 'true',
            'disable_elastic_band': 'false',
        }),
        # SLAM and Nav2, driving the policy on NAV_CMD_VEL_TOPIC. The local costmap's
        # footprint is the body polygon alone (arm_footprint false), as the game has always
        # run: the arms widening it is off until someone turns it on for the game.
        include('golem_slam', 'navigation.launch.py',
                {**wall_time, 'robot': 'h12', 'arm_footprint': 'false',
                 'nav_cmd_vel_topic': NAV_CMD_VEL_TOPIC},
                condition=IfCondition(LaunchConfiguration('use_slam'))),
    ])
