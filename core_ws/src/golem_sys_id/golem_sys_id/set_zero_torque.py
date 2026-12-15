"""
Command every body motor to zero torque through golem_safety, so the joints move freely by hand.

    ros2 run golem_sys_id set_zero_torque --ros-args -p robot:=h12

The node publishes one LowCmd on golem_safety's full-body input (/safety/lowcmd_in) at
rate_hz of robot time: on every body slot of the robot's profile (golem_safety's
robots/<robot>.yaml) mode motor_mode and q, dq, tau, kp and kd all 0. golem_safety stamps
mode_machine, mode_pr and the CRC itself, so the node leaves them at 0.

SAFETY: the node never writes /lowcmd; it publishes only on a golem_safety input, so the
safety layer's clip, estop limits and hardware estop stay in force. On exit it stops
publishing, and golem_safety keeps relaying the last command (zero torque) as a quiet input.
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_hg.msg import LowCmd
import yaml

# SAFETY: the node publishes only on golem_safety's inputs, never /lowcmd.
SAFETY_INPUT_PREFIX = '/safety/'
# golem_safety reads its inputs keep-last 1, best effort (a reliable publisher matches it):
# only the newest command counts.
COMMAND_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE)
# unitree_hg motor modes: 0 off (the stack's limp command, as golem_safety's zero_command and
# frame_task_server's exit), 1 on (FOC with the commanded gains, here all 0). On the real H1-2
# a joint at mode 0 resists being moved by hand; at mode 1 with every gain and torque 0 it
# moves freely, so 1 is the default.
MOTOR_MODES = (0, 1)


def body_slots(robot: str) -> list:
    """Return the body joints' motor slots from golem_safety's robots/<robot>.yaml."""
    path = os.path.join(get_package_share_directory('golem_safety'), 'robots', f'{robot}.yaml')
    if not os.path.exists(path):
        raise ValueError(f"no golem_safety robot profile for robot '{robot}' ({path})")
    with open(path) as stream:
        profile = yaml.safe_load(stream)
    if profile.get('robot') != robot:
        raise ValueError(f"{path} names robot {profile.get('robot')!r}, not '{robot}'")
    return [int(joint['slot']) for joint in profile['joints']]


def zero_torque_command(slots: list, motor_mode: int) -> LowCmd:
    """Return a LowCmd with motor_mode and every value 0 on slots, and slots past them off."""
    if motor_mode not in MOTOR_MODES:
        raise ValueError(f'motor_mode must be one of {MOTOR_MODES}, not {motor_mode}')
    msg = LowCmd()
    for slot in slots:
        motor = msg.motor_cmd[slot]
        motor.mode = motor_mode
        motor.q = motor.dq = motor.tau = motor.kp = motor.kd = 0.0
    return msg


class SetZeroTorque(Node):
    """Publish the zero-torque command on a golem_safety input at a fixed rate."""

    def __init__(self):
        """Read the parameters, build the command and start the timer (robot time)."""
        super().__init__('set_zero_torque')
        robot = self.declare_parameter('robot', 'h12').value
        topic = self.declare_parameter('topic', '/safety/lowcmd_in').value
        rate_hz = float(self.declare_parameter('rate_hz', 100.0).value)
        motor_mode = int(self.declare_parameter('motor_mode', 1).value)

        if not str(topic).startswith(SAFETY_INPUT_PREFIX):
            raise ValueError(f"refusing to publish commands on '{topic}': this node writes "
                             f'only golem_safety inputs ({SAFETY_INPUT_PREFIX}...)')
        if not math.isfinite(rate_hz) or rate_hz <= 0.0:
            raise ValueError(f'rate_hz must be a positive rate, not {rate_hz}')

        slots = body_slots(robot)
        self._msg = zero_torque_command(slots, motor_mode)
        self._publisher = self.create_publisher(LowCmd, topic, COMMAND_QOS)
        # The node's clock: the sim's /clock under use_sim_time, as golem_safety counts.
        self._timer = self.create_timer(1.0 / rate_hz, self._publish)
        self.get_logger().info(
            f'zero torque on {len(slots)} body joints of the {robot} (mode {motor_mode}, '
            f'q dq tau kp kd 0) on {topic} at {rate_hz:g} Hz')

    def _publish(self):
        """Publish the zero-torque command once."""
        self._publisher.publish(self._msg)


def main(args=None):
    """Run the node until SIGINT or SIGTERM."""
    rclpy.init(args=args)
    node = None
    try:
        node = SetZeroTorque()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
