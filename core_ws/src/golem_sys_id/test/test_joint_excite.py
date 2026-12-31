"""Test joint_excite's group caps, schedule and launch files, and its safety config."""

import importlib.util
import json
import os
import subprocess

from ament_index_python.packages import get_package_prefix
from golem_sys_id.arm_hold import ARM_JOINTS, check_targets
from golem_sys_id.joint_excite import check_request, command, group_of, GROUPS, JointExcite
from golem_sys_id.joint_excite import HEARTBEAT_TIMEOUT_SEC, target_at
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
import numpy as np
import pytest
import rclpy
from rclpy.serialization import serialize_message
from std_msgs.msg import Bool
from unitree_hg.msg import LowState

HERE = os.path.dirname(__file__)
CONFIG = os.path.join(HERE, '..', 'config', 'h12', 'joint_excite_full.yaml')
LAUNCH_DIR = os.path.join(HERE, '..', 'launch')
KNEE = [-0.12, 2.19]


def params(**overrides) -> dict:
    """Return joint_excite's default parameters with overrides."""
    p = dict(JointExcite.PARAMETERS)
    p.update(overrides)
    return p


@pytest.mark.parametrize('joint, group', [
    ('left_wrist_yaw_joint', 'wrist'), ('right_elbow_joint', 'arm'), ('torso_joint', 'torso'),
    ('left_hip_roll_joint', 'hip'), ('right_knee_joint', 'knee'),
    ('left_ankle_pitch_joint', 'ankle'),
])
def test_every_body_joint_family_has_a_group(joint, group):
    """Each joint family maps to its group."""
    assert group_of(joint)[0] == group


def test_a_request_inside_the_caps_is_accepted():
    """A knee step about a centre moved off its stop, within the caps, may run."""
    p = params(kp=100.0, kd=3.0, amplitude=0.1, center_offset=0.3)
    assert check_request('right_knee_joint', 'step', p, 0.0, KNEE) == ''


@pytest.mark.parametrize('joint, mode, overrides, q0, words', [
    ('right_hand_joint', 'step', {}, 0.0, 'no excitation group'),
    ('right_knee_joint', 'spin', {'center_offset': 0.3}, 0.0, 'mode'),
    ('right_elbow_joint', 'step', {'kp': 61.0}, 1.0, 'kp'),
    ('left_wrist_pitch_joint', 'step', {'kd': 2.5}, 0.0, 'kd'),
    ('torso_joint', 'step', {'amplitude': 0.15}, 0.0, 'amplitude'),
    ('left_hip_roll_joint', 'chirp', {'kp': 200.0, 'amplitude': 0.05, 'f0': 1.0, 'f1': 25.0},
     0.0, 'peak speed'),
    ('left_hip_roll_joint', 'chirp', {'kp': 200.0, 'amplitude': 0.01, 'f0': 1.0, 'f1': 40.0},
     0.0, 'f1'),
    ('right_shoulder_pitch_joint', 'sweep', {'speed': 0.8}, 0.0, 'sweep speed'),
    ('right_knee_joint', 'step', {'kp': 100.0}, 0.0, 'inside the joint table'),
])
def test_requests_outside_the_caps_are_refused(joint, mode, overrides, q0, words):
    """Unknown joints or modes, gains, amplitudes, speeds or excursions past the caps refuse."""
    limits = KNEE if 'knee' in joint else [-3.0, 3.0]
    assert words in check_request(joint, mode, params(**overrides), q0, limits)


@pytest.mark.parametrize('mode', ['step', 'chirp', 'sweep'])
def test_schedule_is_continuous_and_bounded(mode):
    """The target never jumps but at a step, stays within amplitude, ends at q0 at 0 gain."""
    p = params(amplitude=0.1, center_offset=0.2, f0=0.5, f1=3.0, duration_s=6.0, speed=0.2,
               cycles=2)
    q0 = 0.05
    times = np.arange(0.0, 120.0, 0.002)
    out = [target_at(t, mode, p, q0) for t in times]
    targets = np.array([o[0] for o in out if not o[2]])
    assert targets.min() >= q0 + 0.2 - 0.1 - 1e-9 or targets.min() >= q0 - 1e-9
    assert targets.max() <= q0 + 0.2 + 0.1 + 1e-9
    jumps = np.abs(np.diff(targets))
    assert (jumps < 0.01).mean() > 0.99         # only the step mode's own steps jump
    assert out[-1][2] and out[-1][0] == q0
    finished = next(i for i, o in enumerate(out) if o[2])
    assert out[finished - 1][1] < 0.01          # the gains have ramped out


def test_safety_config_bounds_torque_per_group():
    """golem_safety loads the config: kp <= 200, no tau, the bound per group, the hold's room."""
    tool = os.path.join(get_package_prefix('golem_safety'), 'lib', 'golem_safety',
                        'golem_safety_dump_config')
    out = subprocess.run([tool, 'h12', os.path.abspath(CONFIG)], check=True,
                         capture_output=True, text=True).stdout
    limits = json.loads(out)['limits']
    assert (limits['kp_max'], limits['kd_max']) == (200.0, 5.0)
    assert all(tau == 0.0 for tau in limits['tau_clip'])
    assert limits['tau_total'][2] == pytest.approx(0.15 * 200.0)   # left hip roll
    assert limits['tau_total'][16] == pytest.approx(0.50 * 18.0)   # left elbow
    assert limits['tau_total'][15] == pytest.approx(0.50 * 18.0)   # left shoulder yaw
    assert limits['tau_total'][20] == pytest.approx(0.30 * 40.0)   # right shoulder pitch
    assert limits['tau_total'][17] == pytest.approx(0.30 * 19.0)   # left wrist roll
    assert limits['kp_max'] >= 60.0                                 # the arm hold's kp


def test_every_group_cap_is_within_the_config():
    """No group's kp or kd cap exceeds what the safety config relays."""
    assert max(c['kp'] for c in GROUPS.values()) <= 200.0
    assert max(c['kd'] for c in GROUPS.values()) <= 5.0


def load(name):
    """Return the launch file `name`'s LaunchDescription."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(LAUNCH_DIR, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description()


def run(description, **overrides):
    """Return the actions the description starts with its defaults and overrides."""
    context = LaunchContext()
    for entity in description.entities:
        if type(entity).__name__ == 'DeclareLaunchArgument':
            default = entity.default_value
            context.launch_configurations[entity.name] = default[0].text if default else ''
    context.launch_configurations.update(overrides)
    return description.entities[-1].execute(context)


@pytest.mark.parametrize('name, layer', [
    ('h12_joint_excite.launch.py', 'safety_real.launch.py'),
    ('h12_joint_excite_sim.launch.py', 'safety_sim.launch.py'),
])
def test_launch_runs_safety_with_the_excite_config(name, layer, tmp_path):
    """SAFETY: each file runs its own platform's safety layer, on the excite config."""
    started = run(load(name), joint='right_elbow_joint', bag_dir=str(tmp_path))
    include = next(a for a in started if isinstance(a, IncludeLaunchDescription))
    context = LaunchContext()

    def text(value):
        """Return a launch argument's key or value as text."""
        return perform_substitutions(context, normalize_to_list_of_substitutions(value))

    arguments = {text(k): text(v) for k, v in include.launch_arguments}
    include.launch_description_source.get_launch_description(context)
    assert include.launch_description_source.location.endswith(f'/launch/{layer}')
    assert arguments['robot'] == 'h12'
    assert arguments['config'].endswith('config/h12/joint_excite_full.yaml')


def test_launch_requires_a_joint(tmp_path):
    """Without joint:= the launch stops before any node starts."""
    with pytest.raises(RuntimeError, match='joint:= is required'):
        run(load('h12_joint_excite.launch.py'), bag_dir=str(tmp_path))


ARM_START = [0.1, 0.2, 0.0, 1.4, 0.1, -0.2, 0.0, 1.4]     # rad, ARM_JOINTS hanging


class FakeClock:
    """A clock the test advances by hand, in s."""

    def __init__(self):
        """Start at 0."""
        self.t = 0.0

    def now(self):
        """Return the time as an rclpy Time."""
        return rclpy.time.Time(nanoseconds=int(self.t * 1e9))


def drive(arguments, hanging, level, until=200.0, beat=lambda t: True):
    """
    Run JointExcite on a fake clock from hanging, then level; return (node, [(stage, msg)]).

    beat(t) is the heartbeat at t s: True, False or None (silent, longer than the timeout).
    """
    rclpy.init(args=['--ros-args'] + [a for k, v in arguments.items()
                                      for a in ('-p', f'{k}:={v}')])
    try:
        node = JointExcite()
        clock = FakeClock()
        node.get_clock = lambda: clock
        sent = []
        node._publisher.publish = lambda msg: sent.append((node.stage, msg))
        while not node.done and clock.t < until:
            now = beat(clock.t)
            if now is not None:
                node._on_beat(Bool(data=now))
            elif node.beat is not None:
                node.beat -= HEARTBEAT_TIMEOUT_SEC
            node._on_state(hanging if node.stage is None else level)
            clock.t += 0.01
            node._tick()
        node.destroy_node()
        if sent and node.done:
            sent[-1] = ('zero', sent[-1][1])       # stop()'s zero command
        return node, sent
    finally:
        rclpy.shutdown()


def lowstate(**slots):
    """Return a LowState with motor_state[slot].q set from slot=q pairs (keys s<slot>)."""
    msg = LowState()
    for key, q in slots.items():
        msg.motor_state[int(key[1:])].q = q
    return msg


def hanging_state(**extra):
    """Return the hanging /lowstate: the arms at ARM_START, extra slots as given."""
    slots = {f's{s}': q for s, q in zip((13, 14, 15, 16, 20, 21, 22, 23), ARM_START)}
    slots.update(extra)
    return lowstate(**slots)


def test_hold_off_sends_exactly_the_schedule():
    """hold_arms false: every command is the schedule's own, byte for byte; the arms stay off."""
    arguments = {'joint': 'left_hip_yaw_joint', 'mode': 'step', 'kp': 100.0, 'kd': 3.0,
                 'cycles': 1, 'hold_s': 0.3}
    state = hanging_state(s0=0.05)
    node, sent = drive(arguments, state, state)
    assert node.done and node.exit_code == 0
    slots = node.slots
    p = node.p
    clock_t = 0.01
    for stage, msg in sent[:-1]:
        target, scale, _ = target_at(int(clock_t * 1e9) / 1e9, 'step', p, 0.05)
        assert serialize_message(msg) == serialize_message(
            command(slots, 0, target, p['kp'] * scale, p['kd'] * scale))
        clock_t += 0.01
    assert serialize_message(sent[-1][1]) == serialize_message(command(slots, 0, 0.0, 0.0, 0.0))
    assert all(m.motor_cmd[23].mode == 0 for _, m in sent)


def test_hold_on_holds_the_arms_around_a_leg_run():
    """A leg joint: arms to 0, q0 read there, the run with all 8 held, arms back, zero."""
    arguments = {'joint': 'left_hip_yaw_joint', 'mode': 'step', 'kp': 100.0, 'kd': 3.0,
                 'cycles': 1, 'hold_s': 0.3, 'hold_arms': 'true'}
    node, sent = drive(arguments, hanging_state(s0=0.05), lowstate(s0=-0.02))
    assert node.done and node.exit_code == 0
    stages = [s for s, _ in sent]
    assert stages[0] == 'in' and 'excite' in stages and stages[-2:] == ['out', 'zero']
    moving_in = [m for s, m in sent if s == 'in']
    assert moving_in[0].motor_cmd[23].q == pytest.approx(1.4)
    assert moving_in[-1].motor_cmd[23].q == pytest.approx(0.0, abs=1e-3)
    assert all(m.motor_cmd[0].mode == 0 for m in moving_in)      # the leg waits, off
    exciting = [m for s, m in sent if s == 'excite']
    assert exciting[0].motor_cmd[0].q == pytest.approx(-0.02)    # q0 after the lift
    for slot in (13, 14, 15, 16, 20, 21, 22, 23):
        assert all((m.motor_cmd[slot].mode, m.motor_cmd[slot].q, m.motor_cmd[slot].kp,
                    m.motor_cmd[slot].kd) == (1, 0.0, 60.0, 2.0) for m in exciting)
    moving_out = [m for s, m in sent if s == 'out']
    assert moving_out[-1].motor_cmd[23].q == pytest.approx(1.4, abs=1e-3)
    assert moving_out[-1].motor_cmd[23].kp == pytest.approx(0.0, abs=1.0)
    assert all(m.kp == 0.0 and m.kd == 0.0 for m in sent[-1][1].motor_cmd)


def test_hold_on_with_an_arm_joint_under_test():
    """An arm joint: lifted with the others, run about q0 ~ 0 at its own gains, 7 held."""
    arguments = {'joint': 'right_shoulder_roll_joint', 'mode': 'step', 'kp': 40.0, 'kd': 1.0,
                 'center_offset': -0.3, 'cycles': 1, 'hold_s': 0.3, 'hold_arms': 'true'}
    node, sent = drive(arguments, hanging_state(), lowstate(s21=-0.01))
    assert node.done and node.exit_code == 0
    moving_in = [m for s, m in sent if s == 'in']
    assert moving_in[0].motor_cmd[21].q == pytest.approx(-0.2)   # it lifts with the others
    assert moving_in[-1].motor_cmd[21].q == pytest.approx(0.0, abs=1e-3)
    exciting = [m for s, m in sent if s == 'excite']
    assert exciting[0].motor_cmd[21].kp == pytest.approx(60.0, abs=1.0)   # handed over
    assert any(m.motor_cmd[21].kp == pytest.approx(40.0) for m in exciting)   # its own
    assert max(m.motor_cmd[21].kp for m in exciting) <= 60.0
    assert min(m.motor_cmd[21].q for m in exciting) == pytest.approx(-0.01 - 0.3 - 0.1)
    for slot in (13, 14, 15, 16, 20, 22, 23):
        assert all((m.motor_cmd[slot].q, m.motor_cmd[slot].kp) == (0.0, 60.0)
                   for m in exciting)
    moving_out = [m for s, m in sent if s == 'out']
    assert moving_out[0].motor_cmd[21].q == pytest.approx(-0.01, abs=1e-3)  # from its q0
    assert moving_out[-1].motor_cmd[21].q == pytest.approx(-0.2, abs=1e-3)


def test_a_request_refused_after_the_lift_moves_the_arms_back_out():
    """q0 after the lift fails the limit rule: no excitation, arms back out, exit 1."""
    arguments = {'joint': 'right_shoulder_roll_joint', 'mode': 'step', 'kp': 40.0,
                 'center_offset': 0.3, 'hold_arms': 'true'}
    node, sent = drive(arguments, hanging_state(), lowstate())
    assert node.done and node.exit_code == 1
    stages = {s for s, _ in sent}
    assert 'excite' not in stages and 'out' in stages
    assert [m for s, m in sent if s == 'out'][-1].motor_cmd[21].q == pytest.approx(
        -0.2, abs=1e-3)


def test_a_bad_hold_is_refused_before_anything_is_published():
    """arm_kp over its cap publishes nothing and exits 1."""
    arguments = {'joint': 'left_hip_yaw_joint', 'hold_arms': 'true', 'arm_kp': 61.0}
    node, sent = drive(arguments, hanging_state(), lowstate())
    assert node.done and node.exit_code == 1 and sent == []


def test_held_arms_wait_for_the_relay():
    """No heartbeat, as before the estop box reports: nothing is sent; then they start at rest."""
    arguments = {'joint': 'left_hip_yaw_joint', 'hold_arms': 'true', 'cycles': 1, 'hold_s': 0.3}
    node, sent = drive(arguments, hanging_state(), lowstate(), until=20.0, beat=lambda t: None)
    assert not node.done and node.stage is None and sent == []
    node, sent = drive(arguments, hanging_state(), lowstate(),
                       beat=lambda t: True if t > 10.0 else None)
    assert node.done and node.exit_code == 0
    first = sent[0][1].motor_cmd[23]
    assert first.q == pytest.approx(1.4) and first.kp == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize('beat', [False, None])
@pytest.mark.parametrize('lost_at, stage', [(3.0, 'in'), (7.0, 'excite'), (12.0, 'out')])
def test_a_lost_relay_ends_the_run_for_good(beat, lost_at, stage):
    """A false or silent heartbeat in any stage: one zero command, exit 1, no restart."""
    arguments = {'joint': 'left_hip_yaw_joint', 'hold_arms': 'true', 'cycles': 1, 'hold_s': 0.3}
    node, sent = drive(arguments, hanging_state(), lowstate(),
                       beat=lambda t: True if t < lost_at else beat)
    assert node.done and node.exit_code == 1
    assert sent[-2][0] == stage
    assert all(m.kp == 0.0 and m.kd == 0.0 and m.mode in (0, 1) for m in sent[-1][1].motor_cmd)
    before = len(sent)
    node._on_beat(Bool(data=True))
    node._on_state(hanging_state())
    node._tick()
    assert len(sent) == before


def test_a_run_without_the_hold_needs_no_heartbeat():
    """hold_arms false: the schedule runs to its end while the heartbeat is silent."""
    state = hanging_state()
    node, sent = drive({'joint': 'left_hip_yaw_joint', 'cycles': 1, 'hold_s': 0.3}, state, state,
                       beat=lambda t: None)
    assert node.done and node.exit_code == 0 and len(sent) > 100


def test_a_hold_target_outside_the_table_is_refused():
    """0 less than the margin inside an arm joint's table refuses the hold."""
    table = {name: {'position': [-1.0, 1.0]} for name in ARM_JOINTS}
    assert check_targets(table, 0.1) == ''
    table['right_shoulder_roll_joint'] = {'position': [-3.4, 0.05]}
    assert 'right_shoulder_roll_joint' in check_targets(table, 0.1)


@pytest.mark.parametrize('name', ['h12_joint_excite.launch.py', 'h12_joint_excite_sim.launch.py'])
def test_launch_leaves_the_arms_off_by_default(name):
    """Both files default to hold_arms false; a hold is at kp 60, kd 2 with a 4 s move."""
    defaults = {e.name: e.default_value[0].text for e in load(name).entities
                if type(e).__name__ == 'DeclareLaunchArgument' and e.default_value}
    assert (defaults['hold_arms'], defaults['arm_kp'], defaults['arm_kd'],
            defaults['arm_move_s']) == ('false', '60.0', '2.0', '4.0')
