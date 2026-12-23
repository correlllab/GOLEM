"""
Step one wrist joint around where it hangs, through golem_safety, to measure its inertia.

    ros2 run golem_sys_id wrist_step --ros-args -p joint:=right_wrist_pitch_joint

On the first /lowstate the node takes the joint's angle q0. Then, publishing on golem_safety's
full-body input (/safety/lowcmd_in) at rate_hz of robot time, it:

1. ramps the joint's kp and kd from 0 to kp and kd over ramp_s, with the target at q0 (the
   wrist does not move);
2. holds each target of cycles x [q0 + step, q0, q0 - step, q0] for hold_s;
3. ramps kp and kd back to 0 over ramp_s, sends the zero command and exits 0.

Every other body slot carries mode 0 and zeros. analysis/wrists.py step fits the response.

SAFETY: only the six wrist joints are accepted, with kp <= 30, kd <= 2 and |step| <= 0.2 rad,
and q0 +- step must stay 0.1 rad inside golem_safety's joint table; the node refuses
otherwise (exit 1) before it publishes anything. It never writes /lowcmd. On SIGINT do not
count on the zero command: rclpy may have shut the context down before it can be published.
When only this node stops, golem_safety then keeps relaying the last command and the joint
stays driven; in a launch golem_safety stops at the same moment. Use the estop box to stop
(golem_safety's README, "Silence" and "Estop and exit").
"""

import os
import sys

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_hg.msg import LowCmd, LowState
import yaml

WRISTS = ('left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
          'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint')
# SAFETY: the largest gains and step the node accepts.
KP_MAX = 30.0
KD_MAX = 2.0
STEP_MAX = 0.2
LIMIT_MARGIN = 0.1   # rad inside golem_safety's joint table
COMMAND_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.RELIABLE)
STATE_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                       reliability=ReliabilityPolicy.BEST_EFFORT)


def profile_joints(robot: str) -> list:
    """Return golem_safety's joint table for robot: dicts of name, slot, position."""
    path = os.path.join(get_package_share_directory('golem_safety'), 'robots', f'{robot}.yaml')
    with open(path) as stream:
        return yaml.safe_load(stream)['joints']


def check_request(joint: str, kp: float, kd: float, step: float, q0: float,
                  limits: list) -> str:
    """Return why the step test must not run, or '' when it may."""
    if joint not in WRISTS:
        return f'joint {joint} is not a wrist joint ({", ".join(WRISTS)})'
    if not (0.0 < kp <= KP_MAX) or not (0.0 <= kd <= KD_MAX):
        return f'kp {kp} must be in (0, {KP_MAX}] and kd {kd} in [0, {KD_MAX}]'
    if not (0.0 < abs(step) <= STEP_MAX):
        return f'|step| {abs(step)} must be in (0, {STEP_MAX}] rad'
    low, high = limits
    if q0 - abs(step) < low + LIMIT_MARGIN or q0 + abs(step) > high - LIMIT_MARGIN:
        return (f'q0 {q0:.3f} +- {abs(step)} leaves [{low + LIMIT_MARGIN:.3f}, '
                f'{high - LIMIT_MARGIN:.3f}] ({LIMIT_MARGIN} rad inside the joint table)')
    return ''


def schedule(q0: float, step: float, ramp_s: float, hold_s: float, cycles: int) -> list:
    """Return the phases as (duration s, gain scale start, gain scale end, target rad)."""
    phases = [(ramp_s, 0.0, 1.0, q0)]
    for _ in range(cycles):
        for target in (q0 + step, q0, q0 - step, q0):
            phases.append((hold_s, 1.0, 1.0, target))
    phases.append((ramp_s, 1.0, 0.0, q0))
    return phases


def command(slots: list, slot: int, target: float, kp: float, kd: float) -> LowCmd:
    """Return a LowCmd: slot at mode 1 with target, kp and kd; every other body slot off."""
    msg = LowCmd()
    for s in slots:
        m = msg.motor_cmd[s]
        m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    m = msg.motor_cmd[slot]
    m.mode, m.q, m.kp, m.kd = 1, float(target), float(kp), float(kd)
    return msg


class WristStep(Node):
    """Run the step schedule on one wrist joint, then stop."""

    def __init__(self):
        """Read the parameters and wait for the first /lowstate."""
        super().__init__('wrist_step')
        self.joint = self.declare_parameter('joint', '').value
        robot = self.declare_parameter('robot', 'h12').value
        self.kp = float(self.declare_parameter('kp', 20.0).value)
        self.kd = float(self.declare_parameter('kd', 0.5).value)
        self.step = float(self.declare_parameter('step', 0.1).value)
        self.ramp_s = float(self.declare_parameter('ramp_s', 1.0).value)
        self.hold_s = float(self.declare_parameter('hold_s', 1.5).value)
        self.cycles = int(self.declare_parameter('cycles', 3).value)
        rate_hz = float(self.declare_parameter('rate_hz', 500.0).value)
        joints = profile_joints(robot)
        by_name = {j['name']: j for j in joints}
        if self.joint not in by_name:
            raise ValueError(f'joint {self.joint!r} is not in the {robot} profile')
        self.slot = by_name[self.joint]['slot']
        self.limits = by_name[self.joint]['position']
        self.slots = [j['slot'] for j in joints]
        self.phases = None
        self.done = False
        self.exit_code = 0
        self._publisher = self.create_publisher(LowCmd, '/safety/lowcmd_in', COMMAND_QOS)
        self.create_subscription(LowState, '/lowstate', self._on_state, STATE_QOS)
        self._timer = self.create_timer(1.0 / rate_hz, self._tick)
        self.get_logger().info(f'wrist_step: {self.joint} (slot {self.slot}), waiting for '
                               '/lowstate')

    def _on_state(self, msg: LowState):
        """Take q0 from the first /lowstate and check the request against it."""
        if self.phases is not None or self.done:
            return
        q0 = float(msg.motor_state[self.slot].q)
        reason = check_request(self.joint, self.kp, self.kd, self.step, q0, self.limits)
        if reason:
            self.get_logger().error(f'wrist_step refuses to start: {reason}')
            self.exit_code, self.done = 1, True
            return
        self.phases = schedule(q0, self.step, self.ramp_s, self.hold_s, self.cycles)
        self.start = self.get_clock().now()
        self.get_logger().info(f'wrist_step: q0 {q0:+.4f}, step {self.step}, kp {self.kp}, '
                               f'kd {self.kd}, {len(self.phases)} phases')

    def _tick(self):
        """Publish the schedule's command for now; stop after the last phase."""
        if self.phases is None or self.done:
            return
        t = (self.get_clock().now() - self.start).nanoseconds / 1e9
        for duration, scale0, scale1, target in self.phases:
            if t < duration:
                scale = scale0 + (scale1 - scale0) * t / duration
                self._publisher.publish(
                    command(self.slots, self.slot, target, self.kp * scale, self.kd * scale))
                return
            t -= duration
        self.stop()

    def stop(self):
        """Try to send the zero command once and mark the run done; log whether it was sent."""
        outcome = 'done'
        if self.phases is not None and not self.done:
            try:
                self._publisher.publish(command(self.slots, self.slot, 0.0, 0.0, 0.0))
                outcome = 'done, zero command sent'
            except Exception as error:   # the context is gone after rclpy's SIGINT handler
                self.get_logger().warn(f'wrist_step: zero command not sent: {error}')
        self.done = True
        self.get_logger().info(f'wrist_step: {outcome}')


def main(args=None):
    """Run the step test until it ends, is refused or is interrupted."""
    rclpy.init(args=args)
    node = WristStep()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        node.stop()
    code = node.exit_code
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
