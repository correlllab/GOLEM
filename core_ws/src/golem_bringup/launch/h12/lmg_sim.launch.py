"""
Start the loco-manipulation game against the sim: golem_control's whole-body MARL policy.

    ros2 launch golem_bringup lmg_sim.launch.py
    ros2 service call /control/confirm_engage std_srvs/srv/Trigger

Start the simulator first. Everything starts at once: the state publishers (h12_state),
the command path (h12_control without upper_control_node, with the sim's estop box and the
real robot's delay), the policy (h12_locomanipulationgame: golem_control's policies/lmg_h12/),
the arm planner, navigation (use_slam; Nav2 publishes on /nav_cmd_vel, which the policy walks on
only while the operator's /cmd_vel is quiet) and the agent with its tool server (agent).
h12_desktop.launch.py starts the rest: the model servers, golem_skills and RViz.
safety_config defaults to the real robot's preset, relax_safety_split: the policy was
trained against its estops, and the sim is where to see that it does not trip them.
lmg_real.launch.py is the real-robot counterpart.

The sim needs no operator check of the start pose (start_position_verified, default true here
and false in lmg_real): whole_body_control_node starts at once, ramps to the policy's default
pose and holds it, under the sim's elastic band, until /control/confirm_engage, as on the real
robot; the sim's estop box latches golem_safety as the real one does (ENTER in the sim's
terminal). The sim-only steps: once engaged the node releases
the band through /elastic_band/toggle, and it reads the torso IMU with the sim's calibration
(golem_control's config/imu_calibration.yaml h12_sim: no offset, the sim's IMU being exact)
where lmg_real removes the real robot's (h12).

SAFETY: a sim bringup on the real robot's command bus would drive the robot (and the test
scripts confirm the engage themselves), so it refuses an unset or 0 ROS_DOMAIN_ID (domain
0, also the DDS default, is that bus) before any node starts.
"""
import os

from golem_bringup.agent import agent_arguments, agent_block
from golem_bringup.include import include
from golem_bringup.lmg import GAME_ARGS, game_arguments, NAV_CMD_VEL_TOPIC
from golem_bringup.maps import load_map_argument, load_map_value
from golem_ros2_models.paths import urdf_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Refuse the real robot's domain, then declare the game's arguments and blocks."""
    if os.environ.get('ROS_DOMAIN_ID', '').strip() in ('', '0'):
        raise RuntimeError(
            'lmg_sim: ROS_DOMAIN_ID is unset or 0, the real robot\'s bus. '
            'Export a sim domain (e.g. ROS_DOMAIN_ID=42), or use lmg_real.launch.py '
            'on the robot.')

    sim_time = {'use_sim_time': LaunchConfiguration('use_sim_time')}

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description='true: every node runs on the simulator /clock; '
                                          'false: only the safety layer does'),
        # The domain check above keeps this default off the real robot's bus.
        *game_arguments(start_position_verified='true'),
        *agent_arguments(),
        load_map_argument(),

        # TF of the body from /lowstate.
        include('golem_bringup', 'h12/h12_state.launch.py', {
            **sim_time,
            'urdf_file': urdf_path('h12', ros=True),
        }),
        # safety_node alone: the policy owns both of its inputs, so no
        # upper_control_node runs.
        include('golem_bringup', 'h12/h12_control.launch.py', {
            **sim_time,
            'sim': 'true',
            'use_frame_task': 'false',
            'safety_config': LaunchConfiguration('safety_config'),
            # Empty for the sim's estop box, as estop_node reads the real one.
            'estop_serial_port': '',
        }),
        # The arm planner for golem_skills (/plan_arm_trajectory), shared with the split stack.
        include('golem_ompl', 'planner.launch.py', {
            **sim_time,
            'robot': 'h12',
            'config': 'safety_split.yaml',
        }),
        # The policy, on all 27 joints, behind lmg_real's operator gates.
        include('golem_bringup', 'h12/h12_locomanipulationgame.launch.py', {
            **sim_time,
            **{name: LaunchConfiguration(name) for name in GAME_ARGS},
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
                 **load_map_value(),
                 'nav_cmd_vel_topic': NAV_CMD_VEL_TOPIC},
                condition=IfCondition(LaunchConfiguration('use_slam'))),
        # The agent and its tool server, unless agent is none; it moves nothing before the
        # operator's first prompt.
        agent_block(sim_time),
    ])
