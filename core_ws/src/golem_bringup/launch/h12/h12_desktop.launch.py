"""
Start the H1-2's desktop half, for the real robot and the sim: model servers, skills, RViz.

    ros2 launch golem_bringup h12_desktop.launch.py

The same command serves h12_real, lmg_real, h12_sim and lmg_sim, before or after them, in a
shell with the same ROS_DOMAIN_ID. The domain says which clock the nodes run on: 0 or unset is
the real robot, on the wall clock; any other is a sim, on its /clock (use_sim_time overrides it).
After an estop restart this file too: golem_skills keeps its arm halt until then.
Start no golem_skills by hand beside this file: two nodes would serve the same actions.

All start at once: the model servers (use_model_servers: SAM, YOLO and, with
use_skills, GraspGen), golem_skills (use_skills), the object memory with its embedding server
(use_memory, not without the model servers), RViz (use_rviz) and, on the real robot,
start_checks, whose `start check:` lines say what the robot runs and what it is not
delivering. Everything that commands, senses or navigates runs with the robot's launch file.

With bag_name, ros2 bag starts before them and records the robot's state, commands, motion and
log (golem_bringup/bag.py's BAG_TOPICS, no pictures or point clouds) to
golem_sys_id/bags/<bag_name> until Ctrl-C.
"""
import os

from golem_bringup.bag import record_named_bag
from golem_bringup.include import include
from golem_bringup.rviz import h12_rviz
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import AndSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# passed through to golem_vision_models.launch.py as they are
MODEL_ARGS = ('use_sim_time', 'use_model_servers', 'use_skills', 'use_memory',
              'model_logging', 'model_visualization', 'model_clear_logs', 'record_runs',
              'skills_params_file')


def generate_launch_description():
    """Declare the desktop bringup's arguments and start its nodes."""
    real = os.environ.get('ROS_DOMAIN_ID', '').strip() in ('', '0')
    sim_time_param = {'use_sim_time': ParameterValue(
        LaunchConfiguration('use_sim_time'), value_type=bool)}

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='false' if real else 'true',
            description='true: every node runs on the simulator /clock; false: on the wall '
                        'clock. Default: false on ROS_DOMAIN_ID 0 or unset, else true'),
        DeclareLaunchArgument('use_model_servers', default_value='true',
                              description='true: start the model servers; false: none'),
        DeclareLaunchArgument('use_skills', default_value='true',
                              description='true: start golem_skills (/skill/*) and, with the '
                                          'model servers, graspgen_server'),
        DeclareLaunchArgument('use_memory', default_value='true',
                              description='true: with the model servers, remember what the head '
                                          'camera saw and where (/skill/retrieve_memory): it '
                                          'loads one more model on the graphics card and keeps '
                                          'pictures under ~/.ros/golem_object_memory'),
        DeclareLaunchArgument('model_logging', default_value='false',
                              description="true: the model servers and golem_skills save each "
                                          "call's inputs and outputs (enable_logging); YOLO "
                                          'saves pictures several times a second, which nothing '
                                          'deletes'),
        DeclareLaunchArgument('model_visualization', default_value='false',
                              description='true: the model servers and golem_skills save '
                                          'annotated overlay images (enable_visualization), '
                                          'YOLO as often as with model_logging'),
        DeclareLaunchArgument('model_clear_logs', default_value='false',
                              description="true: each model's log directory is wiped at "
                                          'start-up (clear_logs)'),
        DeclareLaunchArgument('record_runs', default_value='true',
                              description='true: golem_skills records each grasp run '
                                          'under its logs/runs/<skill>/'),
        DeclareLaunchArgument('skills_params_file', default_value='',
                              description='Path of a ROS parameter file for golem_skills, which '
                                          'wins over every argument here; under any node name '
                                          'but golem_skills or /** ROS ignores it without a '
                                          'word; empty (default): none'),
        DeclareLaunchArgument('use_rviz', default_value='true',
                              description='true: start RViz on main.rviz'),
        DeclareLaunchArgument('bag_name', default_value='',
                              description='Name of a bag to record in golem_sys_id/bags, which '
                                          'must not exist yet, or nothing starts; empty '
                                          '(default): no bag'),

        # First: a bag_name that cannot be used ends the launch before anything runs.
        record_named_bag(),

        # The model servers and the LLM-callable skills.
        include('golem_bringup', 'h12/golem_vision_models.launch.py',
                {name: LaunchConfiguration(name) for name in MODEL_ARGS}),

        # Remembers where the head camera saw things, for the navigate skill and the agent.
        include('golem_object_memory', 'object_memory.launch.py',
                {'use_sim_time': LaunchConfiguration('use_sim_time')},
                condition=IfCondition(AndSubstitution(
                    LaunchConfiguration('use_model_servers'),
                    LaunchConfiguration('use_memory')))),

        # Says what the robot runs, and when its clock is off, the arm planner is missing or a
        # camera is silent or slow; it only prints. The rates it checks are the real cameras'.
        Node(
            package='golem_bringup',
            executable='start_checks',
            name='start_checks',
            parameters=[sim_time_param],
            output='screen',
            emulate_tty=True,
            condition=UnlessCondition(LaunchConfiguration('use_sim_time')),
        ),

        # The operator's view, and where Nav2 goals are set.
        h12_rviz(sim_time_param),
    ])
