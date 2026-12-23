"""
Excite one joint of the hanging H1-2 through golem_safety: steps, a chirp or a slow sweep.

    ros2 run golem_sys_id joint_excite --ros-args -p joint:=right_elbow_joint -p mode:=step

On the first /lowstate the node takes the joint's angle q0 and checks the request against the
joint's group caps (GROUPS). Publishing on golem_safety's full-body input (/safety/lowcmd_in)
at rate_hz of robot time, it then:

1. ramps the joint's kp and kd from 0 over ramp_s with the target at q0, and moves the target
   to the centre (q0 + center_offset) over move_s;
2. runs the mode about the centre:
   - step: cycles x [centre + amplitude, centre, centre - amplitude, centre], hold_s each
     (inertia, damping, friction; analysis/excite.py step);
   - chirp: amplitude * sin, its frequency rising linearly from f0 to f1 over duration_s
     (frequency response, actuation delay, the hip roll's series drive; excite.py chirp);
   - sweep: a triangle wave of +-amplitude at constant speed, cycles times (at each angle
     gravity is the same up and down, so the torque difference is 2 (friction + damping v);
     excite.py sweep);
3. moves the target back to q0 over move_s, ramps the gains out, sends the zero command and
   exits 0.

Every other body slot carries mode 0 and zeros.

SAFETY: only joints in GROUPS are accepted, each with its own kp, kd, amplitude, chirp
frequency and sweep speed caps, and the whole excursion (centre +- amplitude) must stay
LIMIT_MARGIN inside golem_safety's joint table; the node refuses otherwise (exit 1) before it
publishes. It never writes /lowcmd. On SIGINT do not count on the zero command: rclpy may have
shut the context down before it can be published. When only this node stops, golem_safety then
keeps relaying the last command and the joint stays driven; in a launch golem_safety stops at
the same moment. Use the estop box to stop (golem_safety's README, "Silence" and "Estop and
exit"). config/h12/joint_excite_full.yaml bounds every joint's total torque independently of
this node.
"""

import math
import os
import sys

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_hg.msg import LowCmd, LowState
import yaml

# SAFETY: per joint group, the largest kp (N*m/rad), kd (N*m*s/rad), amplitude (rad), chirp
# frequency (Hz) and sweep speed (rad/s) the node accepts. A group matches a joint name ending.
GROUPS = {
    'wrist': {'match': ('_wrist_roll_joint', '_wrist_pitch_joint', '_wrist_yaw_joint'),
              'kp': 30.0, 'kd': 2.0, 'amplitude': 0.2, 'f_max': 10.0, 'speed': 0.5},
    'arm': {'match': ('_shoulder_pitch_joint', '_shoulder_roll_joint', '_shoulder_yaw_joint',
                      '_elbow_joint'),
            'kp': 60.0, 'kd': 3.0, 'amplitude': 0.2, 'f_max': 8.0, 'speed': 0.5},
    'torso': {'match': ('torso_joint',),
              'kp': 100.0, 'kd': 5.0, 'amplitude': 0.1, 'f_max': 5.0, 'speed': 0.3},
    'hip': {'match': ('_hip_yaw_joint', '_hip_pitch_joint', '_hip_roll_joint'),
            'kp': 200.0, 'kd': 5.0, 'amplitude': 0.15, 'f_max': 30.0, 'speed': 0.5},
    'knee': {'match': ('_knee_joint',),
             'kp': 150.0, 'kd': 5.0, 'amplitude': 0.15, 'f_max': 10.0, 'speed': 0.5},
    'ankle': {'match': ('_ankle_pitch_joint', '_ankle_roll_joint'),
              'kp': 40.0, 'kd': 2.0, 'amplitude': 0.1, 'f_max': 10.0, 'speed': 0.3},
}
# SAFETY: a chirp's peak target speed (2 pi f1 amplitude) may not exceed this, rad/s.
CHIRP_SPEED_MAX = 3.0
LIMIT_MARGIN = 0.1      # rad inside golem_safety's joint table
MODES = ('step', 'chirp', 'sweep')
COMMAND_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.RELIABLE)
STATE_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                       reliability=ReliabilityPolicy.BEST_EFFORT)


def group_of(joint: str):
    """Return the joint's group name and caps, or (None, None) for a joint not allowed."""
    for name, caps in GROUPS.items():
        if joint.endswith(caps['match']):
            return name, caps
    return None, None


def check_request(joint: str, mode: str, p: dict, q0: float, limits: list) -> str:
    """Return why the excitation must not run, or '' when it may; p holds the parameters."""
    group, caps = group_of(joint)
    if group is None:
        return f'joint {joint} is in no excitation group'
    if mode not in MODES:
        return f'mode {mode} is not one of {MODES}'
    if not (0.0 < p['kp'] <= caps['kp']) or not (0.0 <= p['kd'] <= caps['kd']):
        return (f'kp {p["kp"]} must be in (0, {caps["kp"]}] and kd {p["kd"]} in '
                f'[0, {caps["kd"]}] for the {group} group')
    if not (0.0 < p['amplitude'] <= caps['amplitude']):
        return f'amplitude {p["amplitude"]} must be in (0, {caps["amplitude"]}] rad'
    if mode == 'chirp':
        if not (0.0 < p['f0'] < p['f1'] <= caps['f_max']):
            return f'chirp f0 {p["f0"]} < f1 {p["f1"]} <= {caps["f_max"]} Hz is required'
        if 2.0 * math.pi * p['f1'] * p['amplitude'] > CHIRP_SPEED_MAX:
            return (f'chirp peak speed 2 pi f1 amplitude = '
                    f'{2.0 * math.pi * p["f1"] * p["amplitude"]:.2f} rad/s exceeds '
                    f'{CHIRP_SPEED_MAX}')
    if mode == 'sweep' and not (0.0 < p['speed'] <= caps['speed']):
        return f'sweep speed {p["speed"]} must be in (0, {caps["speed"]}] rad/s'
    centre = q0 + p['center_offset']
    low, high = limits
    if (min(q0, centre - p['amplitude']) < low + LIMIT_MARGIN
            or max(q0, centre + p['amplitude']) > high - LIMIT_MARGIN):
        return (f'the excursion {centre - p["amplitude"]:.3f}..{centre + p["amplitude"]:.3f} '
                f'(q0 {q0:.3f}) leaves [{low + LIMIT_MARGIN:.3f}, {high - LIMIT_MARGIN:.3f}] '
                f'({LIMIT_MARGIN} rad inside the joint table)')
    return ''


def target_at(t: float, mode: str, p: dict, q0: float) -> tuple:
    """Return (target rad, gain scale, finished) at t s from the start of the schedule."""
    centre = q0 + p['center_offset']
    ramp, move = p['ramp_s'], p['move_s']
    if t < ramp:
        return q0, t / ramp, False
    t -= ramp
    if t < move:
        return q0 + (centre - q0) * smoothstep(t / move), 1.0, False
    t -= move
    run = run_length(mode, p)
    if t < run:
        return centre + offset_in_mode(t, mode, p), 1.0, False
    t -= run
    if t < move:
        return centre + (q0 - centre) * smoothstep(t / move), 1.0, False
    t -= move
    if t < ramp:
        return q0, 1.0 - t / ramp, False
    return q0, 0.0, True


def smoothstep(x: float) -> float:
    """Return a 0-to-1 ease with zero slope at both ends."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def run_length(mode: str, p: dict) -> float:
    """Return the mode's own duration, s."""
    if mode == 'step':
        return 4 * p['cycles'] * p['hold_s']
    if mode == 'chirp':
        return p['duration_s']
    return p['cycles'] * 4.0 * p['amplitude'] / p['speed']


def offset_in_mode(t: float, mode: str, p: dict) -> float:
    """Return the target's offset from the centre at t s into the mode, rad."""
    a = p['amplitude']
    if mode == 'step':
        return (a, 0.0, -a, 0.0)[int(t // p['hold_s']) % 4]
    if mode == 'chirp':
        rate = (p['f1'] - p['f0']) / p['duration_s']
        return a * math.sin(2.0 * math.pi * (p['f0'] * t + 0.5 * rate * t * t))
    period = 4.0 * a / p['speed']
    phase = (t % period) / period            # triangle: 0 -> +a -> 0 -> -a -> 0
    return a * (4 * phase if phase < 0.25 else 2 - 4 * phase if phase < 0.75 else 4 * phase - 4)


def command(slots: list, slot: int, target: float, kp: float, kd: float) -> LowCmd:
    """Return a LowCmd: slot at mode 1 with target, kp and kd; every other body slot off."""
    msg = LowCmd()
    for s in slots:
        m = msg.motor_cmd[s]
        m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    m = msg.motor_cmd[slot]
    m.mode, m.q, m.kp, m.kd = 1, float(target), float(kp), float(kd)
    return msg


class JointExcite(Node):
    """Run one excitation on one joint, then stop."""

    PARAMETERS = {'kp': 20.0, 'kd': 0.5, 'amplitude': 0.1, 'center_offset': 0.0,
                  'ramp_s': 1.0, 'move_s': 1.0, 'hold_s': 1.5, 'cycles': 3,
                  'f0': 0.5, 'f1': 5.0, 'duration_s': 20.0, 'speed': 0.2}

    def __init__(self):
        """Read the parameters and wait for the first /lowstate."""
        super().__init__('joint_excite')
        self.joint = self.declare_parameter('joint', '').value
        self.mode = self.declare_parameter('mode', 'step').value
        robot = self.declare_parameter('robot', 'h12').value
        rate_hz = float(self.declare_parameter('rate_hz', 500.0).value)
        self.p = {k: type(v)(self.declare_parameter(k, v).value)
                  for k, v in self.PARAMETERS.items()}
        path = os.path.join(get_package_share_directory('golem_safety'), 'robots',
                            f'{robot}.yaml')
        with open(path) as stream:
            joints = yaml.safe_load(stream)['joints']
        by_name = {j['name']: j for j in joints}
        if self.joint not in by_name:
            raise ValueError(f'joint {self.joint!r} is not in the {robot} profile')
        self.slot = by_name[self.joint]['slot']
        self.limits = by_name[self.joint]['position']
        self.slots = [j['slot'] for j in joints]
        self.q0 = None
        self.done = False
        self.exit_code = 0
        self._publisher = self.create_publisher(LowCmd, '/safety/lowcmd_in', COMMAND_QOS)
        self.create_subscription(LowState, '/lowstate', self._on_state, STATE_QOS)
        self._timer = self.create_timer(1.0 / rate_hz, self._tick)
        self.get_logger().info(f'joint_excite: {self.joint} (slot {self.slot}) {self.mode}, '
                               'waiting for /lowstate')

    def _on_state(self, msg: LowState):
        """Take q0 from the first /lowstate and check the request against it."""
        if self.q0 is not None or self.done:
            return
        q0 = float(msg.motor_state[self.slot].q)
        reason = check_request(self.joint, self.mode, self.p, q0, self.limits)
        if reason:
            self.get_logger().error(f'joint_excite refuses to start: {reason}')
            self.exit_code, self.done = 1, True
            return
        self.q0 = q0
        self.start = self.get_clock().now()
        total = (2 * (self.p['ramp_s'] + self.p['move_s'])
                 + run_length(self.mode, self.p))
        self.get_logger().info(f'joint_excite: q0 {q0:+.4f}, {self.mode} {self.p}, '
                               f'{total:.1f} s')

    def _tick(self):
        """Publish the schedule's command for now; stop at its end."""
        if self.q0 is None or self.done:
            return
        t = (self.get_clock().now() - self.start).nanoseconds / 1e9
        target, scale, finished = target_at(t, self.mode, self.p, self.q0)
        if finished:
            self.stop()
            return
        self._publisher.publish(command(self.slots, self.slot, target,
                                        self.p['kp'] * scale, self.p['kd'] * scale))

    def stop(self):
        """Try to send the zero command once and mark the run done; log whether it was sent."""
        outcome = 'done'
        if self.q0 is not None and not self.done:
            try:
                self._publisher.publish(command(self.slots, self.slot, 0.0, 0.0, 0.0))
                outcome = 'done, zero command sent'
            except Exception as error:   # the context is gone after rclpy's SIGINT handler
                self.get_logger().warn(f'joint_excite: zero command not sent: {error}')
        self.done = True
        self.get_logger().info(f'joint_excite: {outcome}')


def main(args=None):
    """Run the excitation until it ends, is refused or is interrupted."""
    rclpy.init(args=args)
    node = JointExcite()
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
