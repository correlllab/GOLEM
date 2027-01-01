"""
Start the real H1-2's onboard sensor drivers and grippers.

Each is behind its argument (golem_bringup.drivers): at once the MID-360 driver (use_lidar),
the head RealSense and its static TF (use_head_camera) and both Magpie gripper nodes
(use_grippers), and HAND_CAMERAS_DELAY later both hand RealSense cameras (use_hand_cameras).

The MID-360 hangs upside down; the driver applies no extrinsic rotation
(golem_slam/config/h12/MID360_config.json), so the points (frame livox_frame) and the
IMU are both in the sensor's raw frame, the URDF's livox_link and livox_imu_link, which
golem_slam's H1-2 configs expect.
"""
import os

from ament_index_python.packages import get_package_share_directory
from golem_bringup.drivers import driver_arguments
from golem_bringup.include import include
from launch import LaunchDescription
from launch.actions import TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Each camera node resets its camera as it starts, which drops it off USB while the other
# nodes scan for theirs: start the hand cameras this long after the head camera (seconds).
HAND_CAMERAS_DELAY = 15.0


def generate_launch_description():
    """Declare the driver toggles and start the drivers."""
    mid360_config = os.path.join(
        get_package_share_directory('golem_slam'), 'config', 'h12', 'MID360_config.json')

    # livox_ros_driver2's msg_MID360_launch.py parameters, on the onboard network's
    # addresses in golem_slam/config/h12/MID360_config.json.
    livox_mid360_params = [
        {'xfer_format': 1},      # Livox CustomMsg, which FAST-LIO reads
        {'multi_topic': 0},      # one points topic and one IMU topic for every lidar
        {'data_src': 0},         # the lidar
        # Hz, scans. golem_slam's floor goes by their time (scan_time.py) and needs no other
        # change from 10 to 30; OctoMap and /converted_scan still take them one by one.
        {'publish_freq': 30.0},
        {'output_data_type': 0},
        {'frame_id': 'livox_frame'},
        {'user_config_path': mid360_config},
        {'cmdline_input_bd_code': 'livox0000000001'},
    ]

    # The MID-360's points and IMU.
    livox_mid360 = Node(
        package='livox_ros_driver2',
        executable='livox_ros_driver2_node',
        name='livox_lidar_publisher',
        output='screen',
        emulate_tty=True,
        parameters=livox_mid360_params,
        condition=IfCondition(LaunchConfiguration('use_lidar')),
    )

    # The head RealSense and its camera -> link static TF.
    realsense_cams = include('cl_realsense', 'h12_headcamera.launch.py',
                             condition=IfCondition(LaunchConfiguration('use_head_camera')))

    # Both hand RealSense cameras and their camera -> link static TFs, for golem_skills'
    # visual_servo grasp and the agent.
    hand_cameras = TimerAction(period=HAND_CAMERAS_DELAY, actions=[
        include('cl_realsense', 'h12_hand_cameras.launch.py',
                condition=IfCondition(LaunchConfiguration('use_hand_cameras')))])

    # Both Magpie grippers, from the file h12_safety_grippers.launch.py includes
    # too, so their ports and calibration live in one place.
    grippers = include('golem_bringup', 'h12/h12_grippers.launch.py',
                       condition=IfCondition(LaunchConfiguration('use_grippers')))

    return LaunchDescription([
        *driver_arguments(),
        livox_mid360,
        realsense_cams,
        hand_cameras,
        grippers,
    ])
