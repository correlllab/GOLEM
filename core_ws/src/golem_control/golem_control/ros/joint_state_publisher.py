"""
Publish /joint_states for body joints at 100 Hz from /lowstate.

    ros2 run golem_control joint_state_publisher --ros-args -p robot:=h12
"""

import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

from golem_control.lifecycle.timing import robot_timer  # noqa: E402
from golem_control.model.profile import load_profile  # noqa: E402
from golem_control.ros.ros_io import StateSubscriber  # noqa: E402
from golem_control.ros.utility import robot_parameter, run  # noqa: E402

__all__ = ['JointStatePublisher', 'LOW_STATE_TOPIC', 'PUBLISH_HZ', 'main']

PUBLISH_HZ = 100.0
LOW_STATE_TOPIC = '/lowstate'


class JointStatePublisher(Node):
    """Republish newest /lowstate body-joint positions as /joint_states."""

    def __init__(self, **node_kwargs):
        """Read parameters and profile; start() begins publishing."""
        super().__init__('joint_state_publisher', **node_kwargs)
        self.robot = robot_parameter(self)
        profile = load_profile(self.robot)
        topic = self.declare_parameter('low_state_topic', LOW_STATE_TOPIC).value
        self.summary = f'robot {self.robot}, state from {topic}'
        self._names = list(profile.body_joints)
        self._state = StateSubscriber(self, profile, topic=topic)
        self._publisher = None

    def start(self) -> None:
        """Start publishing /joint_states at PUBLISH_HZ."""
        self._publisher = self.create_publisher(JointState, 'joint_states', 10)
        self.timer = robot_timer(self, 1.0 / PUBLISH_HZ, self.publish_joint_states)
        self.get_logger().info(f'publishing /joint_states ({self.summary})')

    def publish_joint_states(self) -> None:
        """Publish newest measured body-joint positions (rad)."""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self._names
        msg.position = self._state.state['q'].tolist()
        self._publisher.publish(msg)

    def shutdown(self) -> None:
        """Stop receiving /lowstate samples."""
        self._state.shutdown()


def main(args=None) -> None:
    """Run joint_state_publisher until SIGINT/SIGTERM."""
    run('joint_state_publisher', JointStatePublisher, args=args)


if __name__ == '__main__':
    main()
