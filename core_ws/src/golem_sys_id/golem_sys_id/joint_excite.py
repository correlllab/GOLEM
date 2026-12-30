"""
Excite one joint of the hanging H1-2 through golem_safety: steps, a chirp or a slow sweep.

    ros2 run golem_sys_id joint_excite --ros-args -p joint:=right_elbow_joint -p mode:=step

The node takes the joint's angle q0 and checks the request against the joint's group caps
(GROUPS): from the first /lowstate, or with hold_arms once the arms are in (below).
Publishing on golem_safety's full-body input (/safety/lowcmd_in) at rate_hz of robot time, it
then:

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

Every other body slot carries mode 0 and zeros, except with hold_arms
(golem_sys_id.arm_hold): before step 1 the eight shoulder and elbow joints ramp their gains
(arm_kp, arm_kd) in at the angles they hang at over ramp_s, move to 0 over arm_move_s and
settle for settle_s; q0 is then read; through steps 1-3 every arm joint but the one under
test stays held at 0; after step 3 the arms move back to where they hung over arm_move_s and
their gains ramp out over ramp_s, then the zero command. An arm joint under test moves to 0
with the others, so its q0 is about 0, and its gains blend between the hold's and the
request's during the ramps of steps 1 and 3.

SAFETY: only joints in GROUPS are accepted, each with its own kp, kd, amplitude, chirp
frequency and sweep speed caps, and the whole excursion (centre +- amplitude) must stay
LIMIT_MARGIN inside golem_safety's joint table; the node refuses otherwise (exit 1) before it
publishes. It never writes /lowcmd. On SIGINT do not count on the zero command: rclpy may have
shut the context down before it can be published. When only this node stops, golem_safety then
keeps relaying the last command and the joint stays driven; in a launch golem_safety stops at
the same moment. Use the estop box to stop (golem_safety's README, "Silence" and "Estop and
exit"). config/h12/joint_excite_full.yaml bounds every joint's total torque independently of
this node.

SAFETY: with hold_arms, golem_sys_id.arm_hold checks the hold before anything is published, and
a request refused after the arms are in moves them back out first, then exits 1. The arms start
only once /safety/heartbeat is true, which golem_safety sends when it can relay (the estop box
has reported): a relay that began in the middle of the arm move would jump the arms to it. When
the heartbeat turns false or is silent for HEARTBEAT_TIMEOUT_SEC, the run ends for good, exit 1.
Eight arm joints then stay driven, or fall, wherever the paragraph above says so of one.
"""

import math
import os
import sys
import time

from ament_index_python.packages import get_package_share_directory
from golem_sys_id.arm_hold import ARM_JOINTS, arm_phases, check_arms, check_targets, phase_at
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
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
# s of steady time without /safety/heartbeat (10 Hz) after which held arms are let go
HEARTBEAT_TIMEOUT_SEC = 0.5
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


class JointExcite(Node):
    """Run one excitation on one joint, with the arms optionally held at 0, then stop."""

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
        self.hold_arms = bool(self.declare_parameter('hold_arms', False).value)
        self.arm_kp = float(self.declare_parameter('arm_kp', 60.0).value)
        self.arm_kd = float(self.declare_parameter('arm_kd', 2.0).value)
        self.arm_move_s = float(self.declare_parameter('arm_move_s', 4.0).value)
        self.settle_s = float(self.declare_parameter('settle_s', 1.0).value)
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
        # Every arm joint moves in and out; the one under test is not held during the test.
        self.arm_slots = [by_name[name]['slot'] for name in ARM_JOINTS]
        # SAFETY: the hold target, 0, must sit inside every arm joint's table.
        reason = check_targets(by_name, LIMIT_MARGIN)
        if reason:
            raise ValueError(reason)
        self.state = None
        self.arm_start = None
        self.stage = None       # 'in', 'excite', 'out'
        self.q0 = None
        self.beat = None        # steady time of the last true heartbeat, s
        self.done = False
        self.exit_code = 0
        self._publisher = self.create_publisher(LowCmd, '/safety/lowcmd_in', COMMAND_QOS)
        self.create_subscription(LowState, '/lowstate', self._on_state, STATE_QOS)
        if self.hold_arms:
            self.create_subscription(Bool, '/safety/heartbeat', self._on_beat, 10)
        self._timer = self.create_timer(1.0 / rate_hz, self._tick)
        self.get_logger().info(f'joint_excite: {self.joint} (slot {self.slot}) {self.mode}, '
                               f'hold_arms {self.hold_arms}, waiting for /lowstate'
                               + (' and /safety/heartbeat' if self.hold_arms else ''))

    def _on_state(self, msg: LowState):
        """Keep the latest /lowstate; start the first stage, held arms not before a heartbeat."""
        self.state = msg
        if self.stage is not None or self.done:
            return
        if not self.hold_arms:
            self._start_excite()
            return
        if self.beat is None:
            return
        self.arm_start = [float(msg.motor_state[s].q) for s in self.arm_slots]
        reason = check_arms(self.arm_kp, self.arm_kd, self.arm_move_s, self.arm_start)
        if reason:
            self.get_logger().error(f'joint_excite refuses to start: {reason}')
            self.exit_code, self.done = 1, True
            return
        self.get_logger().info('joint_excite: arms in, from ' + ', '.join(
            f'{q:+.3f}' for q in self.arm_start) + f' to 0 over {self.arm_move_s} s')
        self._begin('in', arm_phases(self.arm_start, self.p['ramp_s'], self.arm_move_s,
                                     self.settle_s, out=False))

    def _on_beat(self, msg: Bool):
        """Keep the time of a true heartbeat; end the run on a false one."""
        if msg.data:
            self.beat = time.monotonic()
        elif not self.done:
            self._relay_lost('golem_safety has latched its estop')

    def _relay_lost(self, reason: str):
        """End the run: a relay that resumed later would jump the arms to a far target."""
        self.get_logger().error(f'joint_excite stops: {reason}; the held arms fall')
        self.exit_code = 1
        self.stop()

    def _begin(self, stage: str, phases):
        """Start stage (with its arm phases, if any) at the current robot time."""
        self.stage, self.phases, self.start = stage, phases, self.get_clock().now()

    def _start_excite(self):
        """Take q0 from the latest /lowstate, check the request and start the excitation."""
        q0 = float(self.state.motor_state[self.slot].q)
        reason = check_request(self.joint, self.mode, self.p, q0, self.limits)
        if reason:
            self.get_logger().error(f'joint_excite refuses to start: {reason}')
            self.exit_code = 1
            self._end_excite()
            return
        self.q0 = q0
        self._begin('excite', None)
        total = (2 * (self.p['ramp_s'] + self.p['move_s'])
                 + run_length(self.mode, self.p))
        self.get_logger().info(f'joint_excite: q0 {q0:+.4f}, {self.mode} {self.p}, '
                               f'{total:.1f} s')

    def _end_excite(self):
        """Move held arms back out, or stop when none are held."""
        if self.hold_arms and self.arm_start is not None:
            # An arm joint under test starts back from its own q0, the others from 0.
            begin = [self.q0 if s == self.slot and self.q0 is not None else 0.0
                     for s in self.arm_slots]
            self.get_logger().info('joint_excite: arms out')
            self._begin('out', arm_phases(self.arm_start, self.p['ramp_s'], self.arm_move_s,
                                          self.settle_s, out=True, begin=begin))
        else:
            self.stop()

    def _arm_holds(self, scale: float, targets: list, skip=None) -> dict:
        """Return the arms' holds at targets with the gains times scale, less slot skip."""
        return {s: (q, self.arm_kp * scale, self.arm_kd * scale)
                for s, q in zip(self.arm_slots, targets) if s != skip}

    def _tick(self):
        """Publish the current stage's command for now; go on at the stage's end."""
        if self.stage is None or self.done:
            return
        if self.hold_arms and time.monotonic() - self.beat > HEARTBEAT_TIMEOUT_SEC:
            self._relay_lost(f'no /safety/heartbeat for {HEARTBEAT_TIMEOUT_SEC} s')
            return
        t = (self.get_clock().now() - self.start).nanoseconds / 1e9
        if self.stage == 'excite':
            target, scale, finished = target_at(t, self.mode, self.p, self.q0)
            if finished:
                self._end_excite()
                return
            kp, kd = self.p['kp'] * scale, self.p['kd'] * scale
            holds = None
            if self.hold_arms:
                holds = self._arm_holds(1.0, [0.0] * len(self.arm_slots), skip=self.slot)
                if self.slot in self.arm_slots:
                    # The hold hands the arm joint under test over to the request's gains.
                    kp += self.arm_kp * (1.0 - scale)
                    kd += self.arm_kd * (1.0 - scale)
            self._publisher.publish(command(self.slots, self.slot, target, kp, kd, holds))
            return
        now = phase_at(self.phases, t)
        if now is not None:
            self._publisher.publish(command(self.slots, None, 0.0, 0.0, 0.0,
                                            self._arm_holds(*now)))
        elif self.stage == 'in':
            self._start_excite()
        else:
            self.stop()

    def stop(self):
        """Try to send the zero command once and mark the run done; log whether it was sent."""
        outcome = 'done'
        if self.stage is not None and not self.done:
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
