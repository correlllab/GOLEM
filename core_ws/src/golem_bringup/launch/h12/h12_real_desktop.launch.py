"""
Start the real H1-2's companion-desktop half: model servers, skills, RViz, hand cameras.

    ros2 launch golem_bringup h12_real_desktop.launch.py

The same command serves h12_real_robot, lmg_real and h12_real_slam, before or after them:
start_checks names what the robot runs. step_gait:=whole_body chooses the step settings
measured in the sim for the whole-body policy (lmg_real).
After an estop restart this file too: golem_skills keeps its arm halt until then.
Start no golem_skills by hand beside this file: two nodes would serve the same actions.

All start at once: the hand RealSense cameras when they are plugged in here
(use_hand_cameras), the model servers with YOLO and golem_skills (use_skills), RViz
(use_rviz), and start_checks, whose `start check:` lines say what the robot runs and what
it is not delivering. The state publishers,
safety layer, upper_control_node and leg control run on the onboard PC
(h12_real_robot.launch.py). Export the robot's ROS_DOMAIN_ID (0) in the launching shell.
"""
import os

from ament_index_python.packages import get_package_share_directory
from golem_bringup.hand_cameras import start_here
from golem_bringup.include import include
from golem_bringup.lmg import NAV_CMD_VEL_TOPIC
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _hand_cameras(context):
    """Say whether the hand cameras' drivers start here, and start them if so."""
    start, why = start_here(LaunchConfiguration('use_hand_cameras').perform(context))
    return [LogInfo(msg=f'hand cameras {"started" if start else "not started"} here: {why}'),
            *([include('cl_realsense', 'h12_hand_cameras.launch.py')] if start else [])]


def generate_launch_description():
    """Declare the desktop bringup's arguments and start its nodes."""
    bringup_share = get_package_share_directory('golem_bringup')
    default_rviz = os.path.join(bringup_share, 'rviz', 'h12', 'main.rviz')

    sim_time = {'use_sim_time': LaunchConfiguration('use_sim_time')}
    sim_time_param = {'use_sim_time': ParameterValue(
        LaunchConfiguration('use_sim_time'), value_type=bool)}

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='true: every node but the camera drivers runs on /clock, to try this '
                        'file against a sim, which has the cameras itself; '
                        'false (default): on the wall clock, as the real robot'),
        DeclareLaunchArgument(
            'use_hand_cameras', default_value='auto',
            description='auto (default): start both hand RealSense cameras and their static '
                        "TFs when one is plugged into this computer; true or false: do or don't"),
        DeclareLaunchArgument('use_skills', default_value='true',
                              description='true: start graspgen_server and golem_skills '
                                          '(/skill/*)'),
        DeclareLaunchArgument('model_logging', default_value='true',
                              description="true: the model servers and golem_skills save "
                                          "each call's inputs and outputs (enable_logging)"),
        DeclareLaunchArgument('model_visualization', default_value='true',
                              description='true: the model servers and golem_skills save '
                                          'annotated overlay images (enable_visualization)'),
        DeclareLaunchArgument('model_clear_logs', default_value='false',
                              description="true: each model's log directory is wiped at "
                                          'start-up (clear_logs)'),
        DeclareLaunchArgument('record_runs', default_value='true',
                              description='true: golem_skills records each grasp and '
                                          'pick_place run under its logs/runs/<skill>/'),
        DeclareLaunchArgument('step_gait', default_value='',
                              description="'whole_body': golem_skills steps with the settings "
                                          'measured in the sim for the whole-body policy the '
                                          'robot runs (unmeasured on the real H1-2); empty '
                                          "(default): with the ALMI legs' settings"),
        DeclareLaunchArgument('step_nav_cmd_vel_topic', default_value=NAV_CMD_VEL_TOPIC,
                              description="Nav2's own velocity topic. With the whole-body policy "
                                          "a step sends its velocities there, so that an "
                                          "operator's /cmd_vel wins, and waits for silence on "
                                          'both. The policy must listen there: the default is '
                                          "lmg_real.launch.py's. With h12_real_robot.launch.py "
                                          'steps go out on /cmd_vel and it has no effect'),
        DeclareLaunchArgument('skills_params_file', default_value='',
                              description='Path of a ROS parameter file for golem_skills, which '
                                          'wins over every argument here; under any node name '
                                          'but golem_skills or /** ROS ignores it without a '
                                          'word; empty (default): none'),
        DeclareLaunchArgument('use_rviz', default_value='true',
                              description='true: start RViz on main.rviz'),

        # Both hand RealSense cameras and their camera -> link static TFs. They run where the
        # wrists' USB cables end: here, or on the onboard PC (lmg_real.launch.py), never both;
        # the head camera starts with the onboard drivers (h12_real_drivers.launch.py).
        OpaqueFunction(function=_hand_cameras),

        # Perception servers, YOLO and the LLM-callable skills.
        include('golem_bringup', 'h12/golem_vision_models.launch.py', {
            **sim_time,
            'use_yolo': 'true',
            'use_skills': LaunchConfiguration('use_skills'),
            'model_logging': LaunchConfiguration('model_logging'),
            'model_visualization': LaunchConfiguration('model_visualization'),
            'model_clear_logs': LaunchConfiguration('model_clear_logs'),
            'record_runs': LaunchConfiguration('record_runs'),
            'step_gait': LaunchConfiguration('step_gait'),
            'step_nav_cmd_vel_topic': LaunchConfiguration('step_nav_cmd_vel_topic'),
            'skills_params_file': LaunchConfiguration('skills_params_file'),
        }),

        # Says here what the robot runs, and when its clock is off, the arm planner is missing
        # or a camera is silent or slow; it only prints.
        Node(
            package='golem_bringup',
            executable='start_checks',
            name='start_checks',
            parameters=[sim_time_param, {'step_gait': ParameterValue(
                LaunchConfiguration('step_gait'), value_type=str)}],
            output='screen',
            emulate_tty=True,
        ),

        # The operator's view, and where Nav2 goals are set.
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', default_rviz],
            parameters=[sim_time_param],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(LaunchConfiguration('use_rviz')),
        ),
    ])
