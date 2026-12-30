"""
Start the real H1-2's sensors and SLAM/navigation only, on the wall clock.

    ros2 launch golem_bringup h12_real_slam.launch.py

The includes start at once: the sensor drivers and grippers (h12_real_drivers), the
state publishers (h12_state) and golem_slam's navigation. No estop, safety layer or IK
starts, so no joint is commanded. SLAM runs on this computer: start h12_desktop.launch.py beside
it with use_slam:=false. Export the robot's ROS_DOMAIN_ID (0) in the launching
shell. Record runs with ros2 run golem_slam record_slam_bag --name <name>.
"""

from golem_bringup.include import include
from golem_bringup.maps import load_map_argument
from golem_bringup.navigation import navigation, one_navigation_only, use_slam_argument
from launch import LaunchDescription


def generate_launch_description():
    """Include the drivers, the state publishers and navigation."""
    # The real robot runs on the wall clock: there is no /clock.
    wall_time = {'use_sim_time': 'false'}

    return LaunchDescription([
        use_slam_argument('true'),
        load_map_argument(),
        # SAFETY: before any node, so that a second navigation never starts.
        one_navigation_only(),

        # The MID-360, the head RealSense and the grippers.
        include('golem_bringup', 'h12/h12_real_drivers.launch.py'),
        # TF of the body from /lowstate, which golem_slam's body_to_pelvis needs.
        include('golem_bringup', 'h12/h12_state.launch.py', wall_time),
        # FAST-LIO, OctoMap, slam_toolbox and Nav2.
        navigation(wall_time),
    ])
