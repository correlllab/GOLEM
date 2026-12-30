"""
Start the H1-2 against the Mac's RoboCasa sim: h12_sim with RViz.

    ros2 launch golem_bringup h12_mac_sim.launch.py [policy:=almi] [use_rviz:=false]

The Mac's golem_ros image has no model-server stack (docker/mac/RosDockerfile,
docs/MAC.md), so h12_desktop.launch.py does not run there, and this file starts RViz itself.
Everything else is h12_sim's, in its order: the leg node's check first, then the state
publishers, the command path (estop_node on the sim's estop box, safety_node,
upper_control_node), the legs, navigation (golem_slam on FAST-LIO, on the MID-360 the Mac
sim casts on the CPU); then, with use_rviz, RViz. The arm planner keeps its paths clear of
the SLAM OctoMap only: the Mac sim renders no cameras by default (GOLEM_CAMERAS=0).

SAFETY: the operator gates are h12_sim's: the sim's estop box (ENTER on the sim's
terminal; golem_safety then latches until restart), and the leg policy holds its
pre-pose until
    ros2 service call /control/confirm_engage std_srvs/srv/Trigger

Start the simulator first; every node joins the launching shell's ROS_DOMAIN_ID, which
must be a sim domain (safety_node refuses sim:=true on domain 0).
"""

from golem_bringup.include import include
from golem_bringup.maps import load_map_argument, load_map_value
from golem_bringup.rviz import h12_rviz
from golem_ompl.voxel_obstacles import OCTOMAP_CLOUD, obstacles_text
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Declare the Mac bringup's arguments and include h12_sim."""
    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true',
                              description='true: start RViz, on the Mac golem_ros display '
                                          '(http://localhost:6080/vnc.html); false: none'),
        DeclareLaunchArgument('policy', default_value='almi',
                              description='The policy golem_control runs on the legs: '
                                          'almi, fame or walk; any other is refused'),
        load_map_argument(),
        # Everything that runs on the robot, against the sim.
        include('golem_bringup', 'h12/h12_sim.launch.py', {
            'policy': LaunchConfiguration('policy'),
            **load_map_value(),
            # no skills and no camera images on the Mac sim for the agent to use
            'agent': 'none',
            # no head camera cloud on the Mac sim, so the planner does not wait for one
            'planner_obstacles': obstacles_text([OCTOMAP_CLOUD]),
        }),
        # The operator's view.
        h12_rviz({'use_sim_time': True}),
    ])
