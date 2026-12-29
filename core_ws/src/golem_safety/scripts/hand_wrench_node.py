#!/usr/bin/env python3
"""
Publish the wrench the outside applies to each hand (golem_safety/hand_wrench.py).

    ros2 run golem_safety hand_wrench_node.py --ros-args -p robot:=h12

It reads /lowstate and publishes /safety/<side>_hand_wrench, custom_ros_messages/HandWrench, at
50 Hz of robot time. It logs when a hand starts and stops being loaded. It commands nothing and
stops nothing, and safety_node runs in a process of its own, which this one cannot hold up.
It takes the newest of the 500 states a second 100 times a second: decoding one in Python costs
more than everything else here.
Exits 1 on a robot without hand_wrench/<robot>.yaml.
"""

import os
from pathlib import Path
import sys
import time

# A report gives way to safety_node and the controllers, which run at 0. Linux keeps this number
# per thread, so it is set before the imports below start theirs.
NICE = 10
os.nice(NICE)

from ament_index_python.packages import get_package_share_directory  # noqa: E402
from custom_ros_messages.msg import HandWrench  # noqa: E402
from golem_ros2_models.paths import urdf_path  # noqa: E402
from golem_safety.console import never_wait_for_terminal  # noqa: E402
from golem_safety.hand_wrench import HandWrenches  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.clock import Clock, ClockType  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from unitree_hg.msg import LowState  # noqa: E402
import yaml  # noqa: E402

PERIOD_S = 0.02
SAMPLE_S = 0.01   # wall s between two looks at /lowstate; the filter needs far fewer than all
# at most this much waits at each look: a /lowstate, a /clock and the timer
WAITING = 3
TICK_S = 0.001     # LowState.tick's unit
STALE_S = 0.1      # wall s without /lowstate before the hands are published as not valid
# N: a hand counts as loaded over the first and as free again under the second
LOADED_N, FREE_N = 15.0, 8.0


class HandWrenchNode(Node):
    """Feed /lowstate to HandWrenches and publish what it tells."""

    def __init__(self):
        """Load the robot's model and config, then subscribe. Raises ValueError on a bad robot."""
        super().__init__('hand_wrench_node')
        robot = str(self.declare_parameter('robot', 'h12').value)
        share = Path(get_package_share_directory('golem_safety'))
        file = share / 'hand_wrench' / f'{robot}.yaml'
        if not file.is_file():
            raise ValueError(f'no {file}: this robot has no hand wrench')
        config = yaml.safe_load(file.read_text())
        profile = yaml.safe_load((share / 'robots' / f'{robot}.yaml').read_text())
        self._machine, self._count = profile['mode_machine'], len(profile['joints'])
        self._hands = HandWrenches(urdf_path(robot), profile['joints'], config)
        self._frames = {side: arm['frame'] for side, arm in config['arms'].items()}
        self._pubs = {side: self.create_publisher(HandWrench, f'/safety/{side}_hand_wrench', 10)
                      for side in self._frames}
        self._tick, self._since = None, 0.0
        self._seen = time.monotonic()
        self._loaded = {}   # side: (robot time it began, the largest force so far in N)
        self.create_subscription(
            LowState, '/lowstate', self._on_lowstate,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        # on a clock of its own: a paused simulation must not leave the last value standing
        self.create_timer(STALE_S, self._check_stale,
                          clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f'hand wrenches of the {robot}, {self._hands.delay * 1000:.0f} ms '
                               'late; a report that stops nothing')

    def _on_lowstate(self, msg: LowState) -> None:
        """Take one sample; publish once PERIOD_S has passed."""
        if msg.mode_machine != self._machine:
            return
        self._seen = time.monotonic()
        dt = 0.0 if self._tick is None else ((msg.tick - self._tick) % 2 ** 32) * TICK_S
        self._tick = msg.tick
        motors = msg.motor_state[:self._count]
        self._hands.add(dt, [m.q for m in motors], [m.dq for m in motors],
                        [m.tau_est for m in motors], msg.imu_state.accelerometer)
        self._since += dt
        if self._since > PERIOD_S - SAMPLE_S / 2:   # samples come up to some ms apart
            self._since = 0.0
            self._publish(self._hands.estimates())

    def _publish(self, estimates: dict) -> None:
        """Publish every hand's estimate with one stamp."""
        stamp = self.get_clock().now()
        for side, estimate in estimates.items():
            msg = HandWrench(valid=not estimate.reason, reason=estimate.reason)
            msg.header.stamp, msg.header.frame_id = stamp.to_msg(), self._frames[side]
            values = [float(v) for v in estimate.wrench]
            force, torque = msg.wrench.force, msg.wrench.torque
            force.x, force.y, force.z, torque.x, torque.y, torque.z = values
            msg.covariance = estimate.covariance.ravel()
            self._pubs[side].publish(msg)
            self._log(side, float(np.linalg.norm(estimate.wrench[:3])), estimate.reason,
                      stamp.nanoseconds * 1e-9)

    def _log(self, side: str, force: float, reason: str, now: float) -> None:
        """Log the start and the end of a load on a hand, not every value. force: N, or NaN."""
        if side not in self._loaded:
            if force > LOADED_N:
                self._loaded[side] = (now, force)
                self.get_logger().info(f'{side} hand: a load of {force:.0f} N')
            return
        began, most = self._loaded[side]
        if force >= FREE_N:
            self._loaded[side] = (began, max(most, force))
            return
        del self._loaded[side]
        self.get_logger().info(f'{side} hand: the load of up to {most:.0f} N ended after '
                               f'{now - began:.1f} s' + (f': {reason}' if reason else ''))

    def _check_stale(self) -> None:
        """Publish the hands as not valid while no /lowstate comes."""
        if time.monotonic() - self._seen > STALE_S:
            self._hands.restart()
            self._publish(self._hands.estimates())


def main() -> int:
    """Run the node until it is stopped; return the exit code."""
    never_wait_for_terminal()
    rclpy.init()
    try:
        node = HandWrenchNode()
    except ValueError as error:
        print(f'hand_wrench_node: not starting: {error}', file=sys.stderr)
        rclpy.shutdown()
        return 1
    try:
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        look = time.monotonic()
        while rclpy.ok():
            for _ in range(WAITING):
                executor.spin_once(timeout_sec=0.0)
            look = max(look + SAMPLE_S, time.monotonic())   # late once is not caught up on
            time.sleep(max(0.0, look - time.monotonic()))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # a signal in the middle of taking a message: rclpy raises this with the context gone
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
