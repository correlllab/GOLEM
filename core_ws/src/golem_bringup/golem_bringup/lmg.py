"""Share H1-2 whole-body policy arguments between simulation and hardware."""

from launch.actions import DeclareLaunchArgument

# The arguments passed through to h12_locomanipulationgame.launch.py as they are.
GAME_ARGS = ('start_position_verified', 'prepose_ramp_s', 'prepose_max_vel')
# Nav2's velocity smoother publishes here, not on /cmd_vel, and whole_body_control_node walks on
# it only while the operator's /cmd_vel is quiet, so a Nav2 tail cannot walk the robot
# against the operator.
NAV_CMD_VEL_TOPIC = '/nav_cmd_vel'


def game_arguments(start_position_verified='false'):
    """
    Return new declarations of the game's arguments.

    SAFETY: start_position_verified is the default of the operator's check. Only a sim
    bringup, which refuses the real robot's domain, may pass 'true'.
    """
    return [
        DeclareLaunchArgument('start_position_verified',
                              default_value=start_position_verified,
                              description='true only after checking the robot is in a '
                                          'safe start pose: starts whole_body_control_node'),
        DeclareLaunchArgument('prepose_ramp_s', default_value='6.0',
                              description='s, the shortest ramp into the default pose'),
        DeclareLaunchArgument('prepose_max_vel', default_value='0.25',
                              description='rad/s, the fastest joint target during that ramp; '
                                          'it lengthens the ramp'),
        DeclareLaunchArgument('safety_config', default_value='relax_safety_split.yaml',
                              description='golem_safety config: a name under its config/h12/, '
                                          'or a path'),
        DeclareLaunchArgument('use_slam', default_value='true',
                              description="true: start golem_slam's navigation, which drives "
                                          'the policy on NAV_CMD_VEL_TOPIC (/nav_cmd_vel) while '
                                          "the operator's /cmd_vel is quiet"),
    ]
