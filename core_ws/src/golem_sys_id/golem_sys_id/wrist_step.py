"""
Step one wrist joint around where it hangs, through golem_safety, to measure its inertia.

    ros2 run golem_sys_id wrist_step --ros-args -p joint:=right_wrist_pitch_joint

Publishing on golem_safety's full-body input (/safety/lowcmd_in) at rate_hz of robot time,
it runs three stages, the first and last only with hold_arms:

1. arms in: from the first /lowstate, the eight shoulder and elbow joints (ARM_JOINTS) ramp
   from 0 to arm_kp and arm_kd over ramp_s at the angles they hang at, move to 0 (upper
   arms down, forearms forward and level) over arm_move_s on a smooth (cubic) path, and hold
   there for settle_s;
2. the step: the joint's angle q0 is taken from the latest /lowstate (with the forearm
   level, where the limp wrist now hangs), then the joint's kp and kd ramp from 0 over
   ramp_s with the target at q0, each target of cycles x [q0 + step, q0, q0 - step, q0] is
   held for hold_s, and kp and kd ramp back to 0 over ramp_s; held arms stay at 0;
3. arms out: the arms move back to the angles they hung at over arm_move_s and their gains ramp
   to 0 over ramp_s.

It then sends the zero command and exits 0. Every other body slot carries mode 0 and zeros.
analysis/wrists.py step fits the response.

SAFETY: only the six wrist joints are accepted, with kp <= 30, kd <= 2 and |step| <= 0.2 rad,
and q0 +- step must stay 0.1 rad inside golem_safety's joint table. With hold_arms, the
hold is checked by golem_sys_id.arm_hold (gains, hanging angles, move speed, targets). A
refused arm request exits 1 before anything is published; a refused step after the arms are
in moves them back out first, then exits 1. It never writes /lowcmd. On SIGINT it sends the
zero command once and exits, and golem_safety keeps relaying that (every motor off: held
forearms drop to hanging).
"""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from golem_sys_id.arm_hold import ARM_JOINTS, arm_phases, check_arms, check_targets, phase_at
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


def command(slots: list, slot, target: float, kp: float, kd: float, holds=None) -> LowCmd:
    """Return a LowCmd: slot (None: none) and holds' {slot: (q, kp, kd)} on; the rest off."""
    msg = LowCmd()
    for s in slots:
        m = msg.motor_cmd[s]
        m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    for s, (q, hold_kp, hold_kd) in (holds or {}).items():
        m = msg.motor_cmd[s]
        m.mode, m.q, m.kp, m.kd = 1, float(q), float(hold_kp), float(hold_kd)
    if slot is not None:
        m = msg.motor_cmd[slot]
        m.mode, m.q, m.kp, m.kd = 1, float(target), float(kp), float(kd)
    return msg


class WristStep(Node):
    """Run the arms-in, step and arms-out stages, then stop."""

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
        self.hold_arms = bool(self.declare_parameter('hold_arms', False).value)
        self.arm_kp = float(self.declare_parameter('arm_kp', 60.0).value)
        self.arm_kd = float(self.declare_parameter('arm_kd', 2.0).value)
        self.arm_move_s = float(self.declare_parameter('arm_move_s', 4.0).value)
        self.settle_s = float(self.declare_parameter('settle_s', 1.0).value)
        rate_hz = float(self.declare_parameter('rate_hz', 500.0).value)
        joints = profile_joints(robot)
        by_name = {j['name']: j for j in joints}
        if self.joint not in by_name:
            raise ValueError(f'joint {self.joint!r} is not in the {robot} profile')
        self.slot = by_name[self.joint]['slot']
        self.limits = by_name[self.joint]['position']
        self.slots = [j['slot'] for j in joints]
        self.arm_slots = [by_name[name]['slot'] for name in ARM_JOINTS]
        # SAFETY: the hold target, 0, must sit inside every arm joint's table.
        reason = check_targets(by_name, LIMIT_MARGIN)
        if reason:
            raise ValueError(reason)
        self.state = None
        self.arm_start = None
        self.stage = None       # 'in', 'step', 'out'
        self.phases = None
        self.done = False
        self.exit_code = 0
        self._publisher = self.create_publisher(LowCmd, '/safety/lowcmd_in', COMMAND_QOS)
        self.create_subscription(LowState, '/lowstate', self._on_state, STATE_QOS)
        self._timer = self.create_timer(1.0 / rate_hz, self._tick)
        self.get_logger().info(f'wrist_step: {self.joint} (slot {self.slot}), hold_arms '
                               f'{self.hold_arms}, waiting for /lowstate')

    def _on_state(self, msg: LowState):
        """Keep the latest /lowstate; on the first, start the first stage."""
        self.state = msg
        if self.stage is not None or self.done:
            return
        if not self.hold_arms:
            self._start_step()
            return
        self.arm_start = [float(msg.motor_state[s].q) for s in self.arm_slots]
        reason = check_arms(self.arm_kp, self.arm_kd, self.arm_move_s, self.arm_start)
        if reason:
            self.get_logger().error(f'wrist_step refuses to start: {reason}')
            self.exit_code, self.done = 1, True
            return
        self.get_logger().info('wrist_step: arms in, from ' + ', '.join(
            f'{q:+.3f}' for q in self.arm_start) + f' to 0 over {self.arm_move_s} s')
        self._begin('in', arm_phases(self.arm_start, self.ramp_s, self.arm_move_s, self.settle_s,
                                     out=False))

    def _begin(self, stage: str, phases: list):
        """Start stage with its phases at the current robot time."""
        self.stage, self.phases, self.start = stage, phases, self.get_clock().now()

    def _start_step(self):
        """Take q0 from the latest /lowstate, check the request and start the step."""
        q0 = float(self.state.motor_state[self.slot].q)
        reason = check_request(self.joint, self.kp, self.kd, self.step, q0, self.limits)
        if reason:
            self.get_logger().error(f'wrist_step refuses to start: {reason}')
            self.exit_code = 1
            self._end_step()
            return
        self._begin('step', schedule(q0, self.step, self.ramp_s, self.hold_s, self.cycles))
        self.get_logger().info(f'wrist_step: q0 {q0:+.4f}, step {self.step}, kp {self.kp}, '
                               f'kd {self.kd}, {len(self.phases)} phases')

    def _end_step(self):
        """Move held arms back out, or stop when none are held."""
        if self.hold_arms and self.arm_start is not None:
            self.get_logger().info('wrist_step: arms out')
            self._begin('out', arm_phases(self.arm_start, self.ramp_s, self.arm_move_s,
                                          self.settle_s, out=True))
        else:
            self.stop()

    def _arm_holds(self, scale: float, targets: list) -> dict:
        """Return the arms' holds at targets with the gains times scale."""
        return {s: (q, self.arm_kp * scale, self.arm_kd * scale)
                for s, q in zip(self.arm_slots, targets)}

    def _tick(self):
        """Publish the current stage's command for now; go on after its last phase."""
        if self.phases is None or self.done:
            return
        t = (self.get_clock().now() - self.start).nanoseconds / 1e9
        if self.stage == 'step':
            for duration, scale0, scale1, target in self.phases:
                if t < duration:
                    scale = scale0 + (scale1 - scale0) * t / duration
                    holds = self._arm_holds(1.0, [0.0] * len(self.arm_slots)) \
                        if self.hold_arms else None
                    self._publisher.publish(command(self.slots, self.slot, target,
                                                    self.kp * scale, self.kd * scale, holds))
                    return
                t -= duration
            self._end_step()
            return
        now = phase_at(self.phases, t)
        if now is not None:
            self._publisher.publish(command(self.slots, None, 0.0, 0.0, 0.0,
                                            self._arm_holds(*now)))
        elif self.stage == 'in':
            self._start_step()
        else:
            self.stop()

    def stop(self):
        """Send the zero command once and mark the run done."""
        if self.stage is not None and not self.done:
            try:
                self._publisher.publish(command(self.slots, self.slot, 0.0, 0.0, 0.0))
            except Exception as error:   # the context is gone after rclpy's SIGINT handler
                self.get_logger().warn(f'wrist_step: zero command not sent: {error}')
        self.done = True
        self.get_logger().info('wrist_step: done, zero command sent')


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
