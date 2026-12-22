"""Share H1-2 whole-body policy arguments between simulation and hardware."""

from launch.actions import DeclareLaunchArgument

# The arguments passed through to h12_locomanipulationgame.launch.py as they are.
GAME_ARGS = ('start_position_verified', 'prepose_ramp_s', 'prepose_max_vel',
             'planner_obstacles')
# Nav2's velocity smoother publishes here, not on /cmd_vel, and marl_deploy_node walks on
# it only while the operator's /cmd_vel is quiet, so a Nav2 tail cannot walk the robot
# against the operator.
NAV_CMD_VEL_TOPIC = '/nav_cmd_vel'


def game_arguments():
    """Create new launch actions each time so simulation and hardware keep separate contexts."""
    return [
        # SAFETY: false by default, so a bare launch never commands the robot.
        DeclareLaunchArgument('start_position_verified', default_value='false',
                              description='true only after checking the robot is in a '
                                          'safe start pose: starts marl_deploy_node'),
        DeclareLaunchArgument('prepose_ramp_s', default_value='6.0',
                              description='s, the shortest ramp into the default pose'),
        DeclareLaunchArgument('prepose_max_vel', default_value='0.25',
                              description='rad/s, the fastest joint target during that ramp; '
                                          'it lengthens the ramp'),
        DeclareLaunchArgument('planner_obstacles', default_value='none',
                              description="the point clouds golem_ompl's planner keeps planned "
                                          "arm goals clear of (its planner.launch.py's "
                                          "obstacles: '<topic>=<m>,...'); 'none': the robot's "
                                          'own body only. A listed topic without a fresh cloud '
                                          'refuses every planned goal'),
        DeclareLaunchArgument('safety_config', default_value='relax_safety_split.yaml',
                              description='golem_safety config: a name under its config/h12/, '
                                          'or a path'),
        DeclareLaunchArgument('use_slam', default_value='true',
                              description="true: start golem_slam's navigation, which drives "
                                          'the policy on NAV_CMD_VEL_TOPIC (/nav_cmd_vel) while '
                                          "the operator's /cmd_vel is quiet"),
    ]
