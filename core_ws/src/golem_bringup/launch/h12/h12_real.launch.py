"""
Start everything that runs on the real H1-2, with the split controllers, on the wall clock.

    ros2 launch golem_bringup h12_real.launch.py [start_position_verified:=true]

It runs on the onboard PC. h12_desktop.launch.py starts the rest on the companion computer:
SLAM and Nav2 (give it nav_cmd_vel_topic:=/cmd_vel, the only topic these legs walk on), the
model servers, golem_skills and RViz. use_slam:=true runs SLAM and Nav2 here instead; then start
h12_desktop with use_slam:=false. lmg_real.launch.py is the whole-body counterpart.

Put the robot in Unitree's debug mode first, so that nothing but this software commands it.

Every node joins the launching shell's ROS_DOMAIN_ID, which must be 0, the real robot's
command bus; ROS uses 0 when it is unset. The leg node's check
(golem_bringup.h12_legs.leg_check) runs first, where the leg node will start, so a refused
policy starts no node; then the includes start at once: the sensor drivers with the hand
cameras and the grippers (h12_real_drivers, each behind its use_* argument), the
state publishers (h12_state), the command path (h12_control with the hardware estop:
estop_node, then safety_node and upper_control_node after h12_control's default delays), the
leg controller (h12_lowerbody) and the agent with its tool server (agent).

SAFETY: a bare launch commands no joint. The legs and the arms are behind
start_position_verified:=true:
  1. it starts the policy:= policy, which ramps the legs to the policy's pre-pose crouch
     and holds there, and the arm controller (use_arms, which follows it), which about 5 s
     after the launch swings BOTH ARMS back, then forward to home, with no confirmation:
     keep clear of them, about 0.4 m behind to 0.6 m ahead of the pelvis;
  2. ros2 service call /control/confirm_engage std_srvs/srv/Trigger engages the policy.
     The leg node refuses it while no arm controller commands, so not with use_arms:=false.

Before the first real run, besides measuring the leg node's worst /lowstate gap
(golem_control's README), replay at least 3 recorded real-robot bags
(record_slam_bag recordings) through navigation.launch.py robot:=h12 and check
FAST-LIO, level_odom and the map. Their points were recorded with the driver's roll
180 and the IMU upright, so rotate both back to the raw frame (180 degrees about x)
first. Keep the MID-360 unsynced (no PTP: the driver then stamps with the host clock,
so lidar and joint-state stamps share one clock), or check that level_odom logs no
"waiting for body->pelvis".
"""

from golem_bringup.agent import agent_arguments, agent_block
from golem_bringup.cores import controller_cores, controller_cpus_argument
from golem_bringup.drivers import driver_arguments, driver_values
from golem_bringup.h12_legs import leg_check
from golem_bringup.include import include
from golem_bringup.maps import load_map_argument
from golem_bringup.navigation import navigation, one_navigation_only, use_slam_argument
from golem_safety.running_stack import one_stack_only
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Declare the real bringup's arguments and include its blocks."""
    # The real robot runs on the wall clock: there is no /clock.
    wall_time = {'use_sim_time': 'false'}
    # The legs, behind the operator gates.
    legs = {
        **wall_time,
        'start_position_verified': LaunchConfiguration('start_position_verified'),
        'policy': LaunchConfiguration('policy'),
        'sim': 'false',
        'lowerbody_config': 'real',
    }

    return LaunchDescription([
        # SAFETY: false by default, so a bare launch never commands the legs or the arms.
        DeclareLaunchArgument('start_position_verified', default_value='false',
                              description='true only after checking the robot is in a '
                                          'safe start pose: starts the leg controller '
                                          'and, unless use_arms is set, the arm controller'),
        # SAFETY: the arms move by themselves once their controller runs, so it starts only
        # with the operator's check of the start pose, as the legs do.
        DeclareLaunchArgument('use_arms',
                              default_value=LaunchConfiguration('start_position_verified'),
                              description='true: start the arm controller and its planner, '
                                          'which moves both arms to home about 5 s after the '
                                          'launch; false: the arms stay limp and the legs '
                                          'cannot engage. Follows start_position_verified '
                                          'unless set'),
        DeclareLaunchArgument('policy', default_value='almi',
                              description='The policy golem_control runs on the legs: '
                                          'almi, fame or walk; any other is refused'),
        *driver_arguments(),
        *agent_arguments(),
        controller_cpus_argument(),
        use_slam_argument('false'),
        load_map_argument(),

        # SAFETY: first, so a refused policy or run config starts no node: the leg
        # block, which checks them too, is included after the others. It checks only
        # where the leg node starts (start_position_verified).
        leg_check(legs),
        # SAFETY: before any node, so that a second bringup on a driven robot starts none.
        one_stack_only(),
        # SAFETY: before any node too, so that a second Nav2 never commands the legs.
        one_navigation_only(),
        # Before any node: the controllers get CPUs of their own, every other program the rest.
        controller_cores(),
        # The MID-360, the head and hand cameras and the grippers.
        include('golem_bringup', 'h12/h12_real_drivers.launch.py', driver_values()),
        # SLAM and Nav2, driving the legs on /cmd_vel, unless the desktop runs them.
        navigation(wall_time),
        # TF of the body from /lowstate.
        include('golem_bringup', 'h12/h12_state.launch.py', wall_time),
        # The command path, with the hardware estop; the arm controller only with use_arms.
        include('golem_bringup', 'h12/h12_control.launch.py', {
            **wall_time,
            'sim': 'false',
            'use_frame_task': LaunchConfiguration('use_arms'),
        }),
        # The legs.
        include('golem_bringup', 'h12/h12_lowerbody.launch.py', legs),
        # The agent and its tool server, unless agent is none; it moves nothing before the
        # operator's first prompt.
        agent_block(wall_time),
    ])
