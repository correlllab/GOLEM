"""
Start what runs on the H1-2, with the split controllers, against the sim, on sim time.

    ros2 launch golem_bringup h12_sim.launch.py [policy:=almi]

The RoboCasa or Isaac sim serves the sensors and grippers. h12_desktop.launch.py starts the rest:
the model servers, golem_skills and RViz. lmg_sim.launch.py is the whole-body counterpart.

Start the simulator first: every node runs on its /clock. The leg node's check
(golem_bringup.h12_legs.leg_check) runs first, so a refused policy starts no node; then
everything starts at once: the state publishers (h12_state), the command path
(h12_control as on the real robot: the safety/controller pairing check before any node,
then estop_node on the sim's estop box, safety_node and upper_control_node with the real
robot's configs and delays), the leg controller (h12_lowerbody, with the start pose taken
as verified), navigation, the static camera_link -> camera_color_optical_frame TF and the agent
with its tool server (agent).

SAFETY: the sim runs the real robot's operator gates: the estop box the sim serves (ENTER
on the sim's terminal or viewer presses it; golem_safety then latches until restart), and
the leg policy holds its pre-pose until
    ros2 service call /control/confirm_engage std_srvs/srv/Trigger

Every node joins the launching shell's ROS_DOMAIN_ID; safety_node refuses sim:=true on
domain 0, the real robot's command bus, so export a sim domain first.
"""
from golem_bringup.agent import agent_arguments, agent_block
from golem_bringup.h12_legs import leg_check
from golem_bringup.include import include
from golem_bringup.maps import load_map_argument, load_map_value
from golem_ros2_models.paths import urdf_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Declare the sim bringup's arguments and include its blocks."""
    # The simulator publishes /clock; every node uses it so TF lookups and sensor
    # stamps agree with the simulation.
    sim_time = {'use_sim_time': 'true'}
    # The legs; the sim needs no operator check of the start pose, but its run config
    # waits for /control/confirm_engage as the real one does.
    legs = {
        **sim_time,
        'start_position_verified': 'true',
        'policy': LaunchConfiguration('policy'),
        'sim': 'true',
        'lowerbody_config': 'sim',
    }

    return LaunchDescription([
        DeclareLaunchArgument('policy', default_value='almi',
                              description='The policy golem_control runs on the legs: '
                                          'almi, fame or walk; any other is refused'),
        *agent_arguments(),
        load_map_argument(),

        # SAFETY: first, so a refused policy or run config starts no node: the leg
        # block, which checks them too, is included after the others.
        leg_check(legs),
        # TF of the body from /lowstate.
        include('golem_bringup', 'h12/h12_state.launch.py', {
            **sim_time,
            'urdf_file': urdf_path('h12', ros=True),
        }),
        # The command path: safety_node, the only writer of /lowcmd, and the arm IK.
        include('golem_bringup', 'h12/h12_control.launch.py', {
            **sim_time,
            'sim': 'true',
            # The real robot's configs and delays (h12_control's defaults); empty for
            # the sim's estop box in place of the USB one.
            'estop_serial_port': '',
        }),
        # The legs.
        include('golem_bringup', 'h12/h12_lowerbody.launch.py', legs),
        # SLAM and Nav2, driving the legs on /cmd_vel.
        include('golem_slam', 'navigation.launch.py',
                {**sim_time, 'robot': 'h12', **load_map_value()}),

        # For Isaac: its head camera's images are stamped
        # camera_color_optical_frame (CL_isaaclab_sim's ros_sensor_bridge.py,
        # REP-103 optical axes: +z forward, +x right, +y down) and it publishes
        # no TF, so this rotates that frame under camera_link (+x forward,
        # +z up). The URDF loaded here has no camera_link (its head camera is
        # head_camera_link), so the frame joins the robot's tree only where
        # something publishes camera_link. RoboCasa stamps
        # head_color_optical_frame and publishes its own camera TF.
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='camera_optical_frame_broadcaster',
            arguments=['0', '0', '0',
                       '-1.5707963267948966', '0', '-1.5707963267948966',
                       'camera_link', 'camera_color_optical_frame'],
            parameters=[{'use_sim_time': True}],
            output='screen',
            emulate_tty=True,
        ),
        # The agent and its tool server, unless agent is none; it moves nothing before the
        # operator's first prompt.
        agent_block(sim_time),
    ])
