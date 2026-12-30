"""
Refuse to start a second stack on a robot that already runs one.

SAFETY: a second bringup makes a standing robot go limp. Its estop_node cannot open the box the
first one holds, or finds none on its computer, and publishes "pressed" on the topics the
running safety_node listens to, which latches. Every launch file that drives a real robot
therefore looks for the running one before it starts any node.
"""

import time

from launch import LaunchContext
from launch.actions import OpaqueFunction
from launch.logging import get_logger
import rclpy
from rclpy.context import Context

__all__ = ['one_stack_only', 'other_writers', 'refuse_a_second_stack']

# written by a running safety layer alone: safety_node's output and estop_node's two topics
TOPICS = ('/lowcmd', '/estop/triggered', '/estop/plugged_in')
# s to look for publishers: several times what the nodes on one network take to find each other
LOOK_SECONDS = 2.0
NOT_ROS = 'a program that is no ROS node'
UNANNOUNCED = ('NODE_NAME_UNKNOWN', 'CREATED_BY_BARE_DDS_APP')
# the launch configuration that says this launch has looked already
LOOKED = 'golem_safety_looked_for_another_stack'


def other_writers(seconds: float = LOOK_SECONDS,
                  topics: tuple[str, ...] = TOPICS) -> dict[str, str]:
    """
    Return {topic: its publishers' node names} of the topics that are published on this domain.

    By default the topics are those of a running safety layer.

    Looks for `seconds` of wall time, or until it finds one, with a node of its own that
    publishes none of these topics. A program that is no ROS node, Unitree's own among them, is
    named NOT_ROS and does not end the look.
    """
    context = Context()
    rclpy.init(context=context)
    try:
        node = rclpy.create_node('look_for_a_running_stack', context=context,
                                 enable_rosout=False, start_parameter_services=False)
        end = time.monotonic() + seconds
        while True:
            found = {topic: _names(node.get_publishers_info_by_topic(topic)) for topic in topics}
            found = {topic: names for topic, names in found.items() if names}
            if any(names != NOT_ROS for names in found.values()) or time.monotonic() >= end:
                node.destroy_node()
                return found
            time.sleep(0.05)
    finally:
        rclpy.shutdown(context=context)


def _names(publishers: list) -> str:
    """Return the node names of a topic's publishers, '' for none."""
    names = {info.node_name for info in publishers}
    # rmw names a writer that no node announced _NODE_NAME_UNKNOWN_ or _CREATED_BY_BARE_DDS_APP_;
    # a ROS node's own writer has that name too until the node's announcement arrives
    known = sorted(name for name in names if name.strip('_') not in UNANNOUNCED)
    return ', '.join(known) or (NOT_ROS if names else '')


def refuse_a_second_stack(context: LaunchContext) -> None:
    """
    Raise RuntimeError, which ends the launch, if another safety layer runs; look once.

    A writer of /lowcmd that is no ROS node is no second stack of ours: it is warned about.
    """
    if context.launch_configurations.get(LOOKED):
        return
    found = other_writers()
    what = '; '.join(f'{topic} by {names}' for topic, names in found.items())
    if found and all(names == NOT_ROS for names in found.values()):
        get_logger('golem_safety').warning(
            f'WARNING: {what} is published already. If that program sends commands, the motors '
            "get two: check that Unitree's own controller is released (debug mode) and that no "
            'SDK program runs')
    elif found:
        raise RuntimeError(
            f'golem_safety: not starting: this robot is already being driven ({what}). A second '
            'bringup would make a standing robot go limp. Stop the running one first, with the '
            'hoist carrying the robot. After a crash its topics disappear within half a minute.')
    context.launch_configurations[LOOKED] = 'true'


def one_stack_only() -> OpaqueFunction:
    """Return the first action of a launch file that drives a real robot."""
    return OpaqueFunction(function=refuse_a_second_stack)
