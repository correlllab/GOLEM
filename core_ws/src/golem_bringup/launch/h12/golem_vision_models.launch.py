"""
Start the perception model servers and the /skill/* action servers.

All start at once: with use_model_servers gemini_server, sam_server, yolo_server, under
use_memory embedding_server and, under use_skills, graspgen_server; golem_skills with
use_skills. It waits up to 10 s in total for the perception and gripper services and the arm
actions (a missing one is not fatal), then serves goals. A skills_params_file that is not
there stops the launch.
"""
import os

from golem_bringup.h12_footprint import h12_footprint
from golem_bringup.lmg import NAV_CMD_VEL_TOPIC
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import AndSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _skills_node(context, parameters):
    """
    Return the golem_skills node with parameters, then those of skills_params_file.

    Raise FileNotFoundError when that file is missing: ROS would only warn and start the
    node without it.
    """
    path = LaunchConfiguration('skills_params_file').perform(context)
    if path and not os.path.isfile(path):
        raise FileNotFoundError(f'skills_params_file: no file {path!r}')
    return [Node(
        package='golem_skills',
        executable='skills',
        name='golem_skills',
        parameters=[*parameters, *([path] if path else [])],
        output='screen',
        emulate_tty=True,
    )]


def generate_launch_description():
    """Declare the model block's arguments and start its nodes."""
    args = [
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='true: every node runs on the simulator /clock'),
        DeclareLaunchArgument(
            'use_skills', default_value='true',
            description='true: start graspgen_server and the golem_skills action servers'),
        DeclareLaunchArgument(
            'use_memory', default_value='false',
            description='true: start embedding_server, which golem_object_memory needs'),
        DeclareLaunchArgument(
            'use_model_servers', default_value='true',
            description='false: start no model server, only golem_skills: for a test that '
                        'serves /gemini_query and /sam_segment itself'),
        # Each node's debug output lands in its package's logs/<model>/.
        DeclareLaunchArgument('model_logging', default_value='false',
                              description="true: every node saves each call's inputs and "
                                          'outputs (enable_logging)'),
        DeclareLaunchArgument('model_visualization', default_value='false',
                              description='true: every node saves annotated overlay images '
                                          '(enable_visualization)'),
        DeclareLaunchArgument('model_clear_logs', default_value='false',
                              description="true: each node wipes its log directory at "
                                          'start-up (clear_logs)'),
        DeclareLaunchArgument('record_runs', default_value='true',
                              description='true: golem_skills records each grasp run '
                                          '(base-sway telemetry) under its '
                                          'logs/runs/<skill>/<stamp>/'),
        DeclareLaunchArgument('skills_params_file', default_value='',
                              description='Path of a ROS parameter file for golem_skills, which '
                                          'wins over every argument here; under any node name '
                                          'but golem_skills or /** ROS ignores it without a '
                                          'word; empty (default): none'),
    ]

    sim_time_param = {'use_sim_time': ParameterValue(
        LaunchConfiguration('use_sim_time'), value_type=bool)}
    model_log_params = {
        'enable_logging': ParameterValue(
            LaunchConfiguration('model_logging'), value_type=bool),
        'enable_visualization': ParameterValue(
            LaunchConfiguration('model_visualization'), value_type=bool),
        'clear_logs': ParameterValue(
            LaunchConfiguration('model_clear_logs'), value_type=bool),
    }
    skills_params = {
        'record_runs': ParameterValue(
            LaunchConfiguration('record_runs'), value_type=bool),
        # the settings measured in the sim (unmeasured on the real H1-2) for the whole-body
        # policy the robot runs; under the split leg controller the node's own defaults
        'step_gait': 'whole_body',
        # SAFETY: with the whole-body policy a step sends its velocities on Nav2's topic, so
        # the operator's /cmd_vel wins; under the split leg controller it steps on /cmd_vel
        'step_nav_cmd_vel_topic': NAV_CMD_VEL_TOPIC,
        # exploring plans with Nav2's outline of the robot; the node's own default is the G1's
        'footprint': h12_footprint(),
    }
    servers = LaunchConfiguration('use_model_servers')

    return LaunchDescription(args + [
        # Gemini VLM queries (/gemini_query), which the skills use to find objects.
        Node(
            package='model_server',
            executable='gemini_server',
            name='gemini_server',
            parameters=[sim_time_param, model_log_params],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(servers),
        ),
        # SAM3 segmentation (/sam_segment) of what Gemini found.
        Node(
            package='model_server',
            executable='sam_server',
            name='sam_server',
            parameters=[sim_time_param, model_log_params],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(servers),
        ),

        # YOLO-World open-vocabulary detection on the head and hand cameras, each
        # on <image_topic>/detections; the vocabulary is its live `queries`
        # parameter (yolo_server's docstring).
        Node(
            package='model_server',
            executable='yolo_server',
            name='yolo_server',
            parameters=[sim_time_param, model_log_params],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(servers),
        ),

        # SigLIP embeddings (/embed), by which golem_object_memory finds its frames.
        Node(
            package='model_server',
            executable='embedding_server',
            name='embedding_server',
            parameters=[sim_time_param, model_log_params],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(AndSubstitution(servers, LaunchConfiguration('use_memory'))),
        ),

        # GraspGenX grasp planning loads a heavy GPU model, so it starts only with
        # the skills that use it; the grasp skill chains
        # gemini -> sam -> graspgen -> /grasp_frame_target.
        Node(
            package='model_server',
            executable='graspgen_server',
            name='graspgen_server',
            parameters=[sim_time_param, model_log_params],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(AndSubstitution(servers, LaunchConfiguration('use_skills'))),
        ),

        # The LLM-callable /skill/* action servers.
        OpaqueFunction(function=_skills_node,
                       args=[[sim_time_param, model_log_params, skills_params]],
                       condition=IfCondition(LaunchConfiguration('use_skills'))),
    ])
