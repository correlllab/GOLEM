"""Test wrist_step's refusals, schedule and command, its safety config and its launch files."""

import importlib.util
import json
import os
import subprocess

from ament_index_python.packages import get_package_prefix
from golem_sys_id import wrist_step
from golem_sys_id.arm_hold import arm_phases, blend, check_arms
from golem_sys_id.wrist_step import check_request, command, schedule
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
import pytest
import rclpy
from rclpy.serialization import serialize_message
from unitree_hg.msg import LowState

HERE = os.path.dirname(__file__)
CONFIG = os.path.join(HERE, '..', 'config', 'h12', 'wrist_step_full.yaml')
LAUNCH_DIR = os.path.join(HERE, '..', 'launch')
PITCH_LIMITS = [-0.4625, 0.4625]


def test_a_wrist_step_inside_the_limits_is_accepted():
    """A wrist joint at the default gains and step, away from its limits, may run."""
    assert check_request('right_wrist_pitch_joint', 20.0, 0.5, 0.1, 0.0, PITCH_LIMITS) == ''


@pytest.mark.parametrize('joint, kp, kd, step, q0, words', [
    ('right_elbow_joint', 20.0, 0.5, 0.1, 0.0, 'not a wrist joint'),
    ('right_wrist_pitch_joint', 31.0, 0.5, 0.1, 0.0, 'kp'),
    ('right_wrist_pitch_joint', 0.0, 0.5, 0.1, 0.0, 'kp'),
    ('right_wrist_pitch_joint', 20.0, 2.5, 0.1, 0.0, 'kd'),
    ('right_wrist_pitch_joint', 20.0, 0.5, 0.25, 0.0, 'step'),
    ('right_wrist_pitch_joint', 20.0, 0.5, 0.1, 0.30, 'inside the joint table'),
])
def test_unsafe_requests_are_refused(joint, kp, kd, step, q0, words):
    """A non-wrist joint, gains or a step too large, or a step near a limit is refused."""
    assert words in check_request(joint, kp, kd, step, q0, PITCH_LIMITS)


def test_schedule_ramps_in_steps_both_ways_and_ramps_out():
    """The schedule ramps the gains in at q0, steps each way per cycle, and ramps out at q0."""
    phases = schedule(0.05, 0.1, 1.0, 1.5, 2)
    assert phases[0] == (1.0, 0.0, 1.0, 0.05)
    assert phases[-1] == (1.0, 1.0, 0.0, 0.05)
    targets = [p[3] for p in phases[1:-1]]
    assert targets == pytest.approx([0.15, 0.05, -0.05, 0.05] * 2)


def test_command_drives_only_the_joint_under_test():
    """Only the tested slot is on (mode 1, its target and gains); every other slot is off."""
    msg = command(list(range(27)), 25, 0.12, 20.0, 0.5)
    for slot, m in enumerate(msg.motor_cmd):
        if slot == 25:
            assert (m.mode, m.kp, m.kd) == (1, 20.0, 0.5)
            assert m.q == pytest.approx(0.12)
        else:
            assert (m.mode, m.q, m.dq, m.tau, m.kp, m.kd) == (0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_command_holds_the_arms_beside_the_joint_under_test():
    """Each held slot is on at its target and gains, beside the tested slot; the rest off."""
    msg = command(list(range(27)), 25, 0.12, 20.0, 0.5, {20: (0.3, 60.0, 2.0)})
    assert (msg.motor_cmd[20].mode, msg.motor_cmd[20].kp, msg.motor_cmd[20].kd) == (1, 60.0, 2.0)
    assert msg.motor_cmd[20].q == pytest.approx(0.3)
    assert (msg.motor_cmd[25].mode, msg.motor_cmd[25].kp) == (1, 20.0)
    assert (msg.motor_cmd[24].mode, msg.motor_cmd[24].kp) == (0, 0.0)
    assert command(list(range(27)), None, 0.0, 0.0, 0.0).motor_cmd[25].mode == 0


@pytest.mark.parametrize('kp, kd, move_s, start, words', [
    (61.0, 2.0, 4.0, [0.0] * 8, 'arm_kp'),
    (60.0, 2.5, 4.0, [0.0] * 8, 'arm_kd'),
    (60.0, 2.0, 4.0, [float('nan')] + [0.0] * 7, 'not finite'),
    (60.0, 2.0, 2.0, [1.5] + [0.0] * 7, 'faster'),
])
def test_unsafe_arm_holds_are_refused(kp, kd, move_s, start, words):
    """Arm gains too large, a non-finite hanging angle or a move too fast is refused."""
    assert check_arms(60.0, 2.0, 4.0, [1.5] + [0.0] * 7) == ''
    assert words in check_arms(kp, kd, move_s, start)


def test_arm_phases_move_in_to_zero_and_back_out():
    """In: ramp at the start, move to 0, settle; out: move back, ramp out at the start."""
    start = [0.4, -1.0]
    assert arm_phases(start, 1.0, 4.0, 0.5, out=False) == [
        (1.0, 0.0, 1.0, start, start), (4.0, 1.0, 1.0, start, [0.0, 0.0]),
        (0.5, 1.0, 1.0, [0.0, 0.0], [0.0, 0.0])]
    assert arm_phases(start, 1.0, 4.0, 0.5, out=True) == [
        (4.0, 1.0, 1.0, [0.0, 0.0], start), (1.0, 1.0, 0.0, start, start)]
    assert blend([0.0], [1.0], 0.5) == pytest.approx([0.5])
    assert blend([0.0], [1.0], 0.0) == [0.0] and blend([0.0], [1.0], 1.0) == [1.0]


class FakeClock:
    """A clock the test advances by hand, in s."""

    def __init__(self):
        """Start at 0."""
        self.t = 0.0

    def now(self):
        """Return the time as an rclpy Time."""
        return rclpy.time.Time(nanoseconds=int(self.t * 1e9))


def test_node_holds_the_arms_through_the_step_and_returns_them():
    """hold_arms: arms to 0, q0 taken there, the step with the arms held, arms back, zero."""
    rclpy.init(args=['--ros-args', '-p', 'joint:=right_wrist_pitch_joint',
                     '-p', 'hold_arms:=true', '-p', 'cycles:=1'])
    try:
        node = wrist_step.WristStep()
        clock = FakeClock()
        node.get_clock = lambda: clock
        sent = []
        node._publisher.publish = sent.append
        arms = node.arm_slots
        hanging = LowState()
        for slot, q in zip(arms, [0.1, -0.2, 0.0, 1.4, 0.1, 0.2, 0.0, 1.4]):
            hanging.motor_state[slot].q = q
        hanging.motor_state[25].q = 0.05            # the wrist, forearm down
        node._on_state(hanging)
        assert node.stage == 'in'

        def run_until(stage_done, level=None):
            """Tick in 10 ms steps until the stage changes; return the commands sent."""
            stage, first = node.stage, len(sent)
            while node.stage == stage and not node.done:
                if level is not None:
                    node._on_state(level)
                clock.t += 0.01
                node._tick()
            return sent[first:]

        level = LowState()
        level.motor_state[25].q = -0.12             # the wrist, forearm level
        moving_in = run_until('in', level)
        assert moving_in[0].motor_cmd[23].kp == pytest.approx(0.0, abs=1.0)
        assert moving_in[0].motor_cmd[23].q == pytest.approx(1.4)
        assert moving_in[-1].motor_cmd[23].q == pytest.approx(0.0, abs=1e-3)
        assert all(m.motor_cmd[25].mode == 0 for m in moving_in)
        assert node.stage == 'step'
        stepping = run_until('step')
        targets = {round(m.motor_cmd[25].q, 3) for m in stepping}
        assert targets == {-0.12, -0.02, -0.22}      # q0 from the level forearm
        assert all((m.motor_cmd[23].q, m.motor_cmd[23].kp) == (0.0, 60.0) for m in stepping)
        assert node.stage == 'out'
        moving_out = run_until('out')
        assert moving_out[-2].motor_cmd[23].q == pytest.approx(1.4, abs=1e-3)
        assert moving_out[-2].motor_cmd[23].kp == pytest.approx(0.0, abs=1.0)
        assert node.done and node.exit_code == 0
        assert all(m.kp == 0.0 and m.kd == 0.0 for m in moving_out[-1].motor_cmd)
        node.destroy_node()
    finally:
        rclpy.shutdown()


def test_safety_config_allows_the_arm_hold_and_no_feed_forward():
    """golem_safety loads the config: kp <= 60, kd <= 2, no tau, the bound low on the legs."""
    tool = os.path.join(get_package_prefix('golem_safety'), 'lib', 'golem_safety',
                        'golem_safety_dump_config')
    out = subprocess.run([tool, 'h12', os.path.abspath(CONFIG)], check=True,
                         capture_output=True, text=True).stdout
    limits = json.loads(out)['limits']
    assert (limits['kp_max'], limits['kd_max']) == (60.0, 2.0)
    assert all(tau == 0.0 for tau in limits['tau_clip'])
    total = limits['tau_total']
    assert total[25] == pytest.approx(0.30 * 19.0)    # right wrist pitch
    assert total[3] == pytest.approx(0.05 * 300.0)    # left knee
    assert total[20] == pytest.approx(0.25 * 40.0)    # right shoulder pitch
    assert total[23] == pytest.approx(0.50 * 18.0)    # right elbow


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


@pytest.mark.parametrize('name, sim', [
    ('h12_wrist_step.launch.py', 'false'),
    ('h12_wrist_step_sim.launch.py', 'true'),
])
def test_launch_runs_safety_with_the_step_config(name, sim, tmp_path):
    """The real file runs safety_node with sim false, the sim file true, on the step config."""
    started = run(load(name), joint='right_wrist_pitch_joint', bag_dir=str(tmp_path))
    include = next(a for a in started if isinstance(a, IncludeLaunchDescription))
    context = LaunchContext()

    def text(value):
        """Return a launch argument's key or value as text."""
        return perform_substitutions(context, normalize_to_list_of_substitutions(value))

    arguments = {text(k): text(v) for k, v in include.launch_arguments}
    assert arguments['sim'] == sim and arguments['use_sim_time'] == sim
    assert arguments['config'].endswith('config/h12/wrist_step_full.yaml')
    assert arguments['use_estop'] == 'true'
    assert any(isinstance(a, TimerAction) for a in started)


def test_launch_requires_a_joint(tmp_path):
    """Without joint:= the launch stops before any node starts."""
    with pytest.raises(RuntimeError, match='joint:= is required'):
        run(load('h12_wrist_step.launch.py'), bag_dir=str(tmp_path))


@pytest.mark.parametrize('name', ['h12_wrist_step.launch.py', 'h12_wrist_step_sim.launch.py'])
def test_launch_holds_the_arms_by_default(name):
    """Both files default to hold_arms true at kp 60, kd 2 and a 4 s move."""
    defaults = {e.name: e.default_value[0].text for e in load(name).entities
                if type(e).__name__ == 'DeclareLaunchArgument' and e.default_value}
    assert (defaults['hold_arms'], defaults['arm_kp'], defaults['arm_kd'],
            defaults['arm_move_s']) == ('true', '60.0', '2.0', '4.0')


def test_hold_off_sends_exactly_the_schedule():
    """hold_arms false: every command is the schedule's own, byte for byte; the arms stay off."""
    rclpy.init(args=['--ros-args', '-p', 'joint:=right_wrist_pitch_joint',
                     '-p', 'cycles:=1', '-p', 'hold_s:=0.3'])
    try:
        node = wrist_step.WristStep()
        clock = FakeClock()
        node.get_clock = lambda: clock
        sent = []
        node._publisher.publish = sent.append
        state = LowState()
        state.motor_state[25].q = 0.05
        node._on_state(state)
        times = []
        while not node.done:
            clock.t += 0.01
            times.append(int(clock.t * 1e9) / 1e9)
            node._tick()
        node.destroy_node()
    finally:
        rclpy.shutdown()
    expected = []
    for t in times[:-1]:
        for duration, scale0, scale1, target in schedule(0.05, 0.1, 1.0, 0.3, 1):
            if t < duration:
                scale = scale0 + (scale1 - scale0) * t / duration
                expected.append(command(node.slots, 25, target, 20.0 * scale, 0.5 * scale))
                break
            t -= duration
    expected.append(command(node.slots, 25, 0.0, 0.0, 0.0))
    assert [serialize_message(m) for m in sent] == [serialize_message(m) for m in expected]
    assert all(m.motor_cmd[23].mode == 0 for m in sent)
