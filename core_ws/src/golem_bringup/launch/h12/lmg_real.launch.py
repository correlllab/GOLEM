"""
Start the loco-manipulation game on the real H1-2's onboard PC.

    ros2 launch golem_bringup lmg_real.launch.py [start_position_verified:=true]

The policy reads the torso IMU as /lowstate reports it, with the real robot's calibration
removed (golem_control's config/imu_calibration.yaml).

What it starts, all at once and INSTEAD of h12_real.launch.py, never beside it: the drivers
(h12_real_drivers: the MID-360, the head and hand cameras and the grippers, each behind its
use_* argument), the state publishers, the command path with the hardware estop but without
upper_control_node, because whole_body_control_node owns both safety inputs, the arm planner,
the policy (h12_locomanipulationgame) and the agent with its tool server (agent). Keep the
lower-body RL controller off. h12_desktop.launch.py starts the rest on the companion computer:
SLAM and Nav2, the model servers, golem_skills and RViz. use_slam:=true runs SLAM and Nav2 here
instead; then start h12_desktop with use_slam:=false.

SAFETY: nothing commands the robot until both operator gates pass:
  1. start_position_verified:=true starts whole_body_control_node; it ramps all 27 joints to
     the policy's default pose and holds there;
  2. ros2 service call /control/confirm_engage std_srvs/srv/Trigger engages it.
The robot then walks on the operator's /cmd_vel, and on Nav2's /nav_cmd_vel while that is quiet.

SAFETY: nav_format:=pose runs a policy that walks to poses. It has not passed the deploy gate:
only with the gantry attached and the estop in hand. The launch says so at its start.

SAFETY: whole_body_control_node has no fall check, and a stale /lowstate only
pauses its publishing; golem_safety then keeps relaying its last targets, which do not
balance the robot. The hardware estop is the stop: keep it in hand.

Every node joins the launching shell's ROS_DOMAIN_ID, which must be 0, the real robot's
command bus; ROS uses 0 when it is unset.
"""

from golem_bringup.agent import agent_arguments, agent_block
from golem_bringup.cores import controller_cores, controller_cpus_argument
from golem_bringup.drivers import driver_arguments, driver_values
from golem_bringup.include import include
from golem_bringup.lmg import check_policy, GAME_ARGS, game_arguments, NAV_CMD_VEL_TOPIC
from golem_bringup.maps import load_map_argument
from golem_bringup.navigation import navigation, one_navigation_only, use_slam_argument
from golem_safety.running_stack import one_stack_only
from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Declare the game's arguments and blocks."""
    # The real robot runs on the wall clock: there is no /clock.
    wall_time = {'use_sim_time': 'false'}

    return LaunchDescription([
        # SAFETY: first, so that a second bringup on a driven robot starts no node.
        one_stack_only(),
        *game_arguments(),
        use_slam_argument('false'),
        *driver_arguments(),
        *agent_arguments(),
        controller_cpus_argument(),
        load_map_argument(),
        # SAFETY: before any node, refuse a policy of another kind than nav_format; warn of pose.
        check_policy(real_robot=True),
        # SAFETY: before any node, so that a second Nav2 never commands the policy.
        one_navigation_only(),
        # Before any node: the controllers get CPUs of their own, every other program the rest.
        controller_cores(),

        # The MID-360, the head and hand cameras and the grippers, each unless turned off.
        include('golem_bringup', 'h12/h12_real_drivers.launch.py', driver_values()),
        # TF of the body from /lowstate.
        include('golem_bringup', 'h12/h12_state.launch.py', wall_time),
        # safety_node with the hardware estop; the policy owns both of its inputs,
        # so no upper_control_node runs.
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
            # SAFETY: the operator gate is fixed on the real robot, not an argument;
            # the real robot has no elastic band to release.
            'engage_wait_for_confirm': 'true',
            'disable_elastic_band': 'false',
        }),
        # SLAM and Nav2, driving the policy on NAV_CMD_VEL_TOPIC, unless the desktop runs them.
        navigation({**wall_time, 'nav_cmd_vel_topic': NAV_CMD_VEL_TOPIC}),
        # The agent and its tool server, unless agent is none; it moves nothing before the
        # operator's first prompt.
        agent_block(wall_time),
    ])
