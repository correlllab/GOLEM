"""Share the real H1-2's sensor and gripper toggles between its bringups."""

from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

# argument -> what it starts; h12_real_drivers.launch.py takes them all
DRIVERS = {
    'use_lidar': "the MID-360 driver, SLAM's lidar and IMU",
    'use_head_camera': 'the head RealSense and its static TF',
    'use_hand_cameras': 'both hand RealSense cameras and their static TFs',
    'use_grippers': 'the left and right gripper nodes',
}


def driver_arguments():
    """Return the declarations of the DRIVERS toggles, all on by default."""
    return [DeclareLaunchArgument(name, default_value='true',
                                  description=f'true: start {what}')
            for name, what in DRIVERS.items()]


def driver_values():
    """Return the DRIVERS toggles as arguments for h12_real_drivers.launch.py."""
    return {name: LaunchConfiguration(name) for name in DRIVERS}
