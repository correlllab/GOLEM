"""
Step one wrist joint of the H1-2 sim and record the response: h12_wrist_step's dry run.

With the RoboCasa H1-2 sim up on a sim domain, in golem_ros:

    ros2 launch golem_sys_id h12_wrist_step_sim.launch.py joint:=right_wrist_pitch_joint

It starts what h12_wrist_step.launch.py starts (golem_sys_id.wrist_step_launch's docstring),
with safety_node's sim and every node's use_sim_time true, the bag on the sim's /clock, and
estop_node on the sim's estop box, socket://127.0.0.1:<15700 + ROS_DOMAIN_ID>.

SAFETY: safety_node refuses ROS domain 0, the real robot's bus (an unset ROS_DOMAIN_ID
included), before it publishes.
"""

from golem_sys_id.wrist_step_launch import wrist_step_description


def generate_launch_description():
    """Return the wrist step test in the sim."""
    return wrist_step_description(sim=True)
