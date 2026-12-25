"""Test wrist_step's refusals, schedule and command, its safety config and its launch files."""

import importlib.util
import json
import os
import subprocess

from ament_index_python.packages import get_package_prefix
from golem_sys_id.wrist_step import check_request, command, schedule
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
import pytest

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


def test_safety_config_allows_wrist_gains_and_no_feed_forward():
    """golem_safety loads the config: kp <= 30, kd <= 2, no tau, the bound low off the wrists."""
    tool = os.path.join(get_package_prefix('golem_safety'), 'lib', 'golem_safety',
                        'golem_safety_dump_config')
    out = subprocess.run([tool, 'h12', os.path.abspath(CONFIG)], check=True,
                         capture_output=True, text=True).stdout
    limits = json.loads(out)['limits']
    assert (limits['kp_max'], limits['kd_max']) == (30.0, 2.0)
    assert all(tau == 0.0 for tau in limits['tau_clip'])
    total = limits['tau_total']
    assert total[25] == pytest.approx(0.30 * 19.0)    # right wrist pitch
    assert total[3] == pytest.approx(0.05 * 300.0)    # left knee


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
    ('h12_wrist_step.launch.py', 'safety_real.launch.py'),
    ('h12_wrist_step_sim.launch.py', 'safety_sim.launch.py'),
])
def test_launch_runs_safety_with_the_step_config(name, layer, tmp_path):
    """SAFETY: each file runs its own platform's safety layer, on the step config."""
    started = run(load(name), joint='right_wrist_pitch_joint', bag_dir=str(tmp_path))
    include = next(a for a in started if isinstance(a, IncludeLaunchDescription))
    context = LaunchContext()

    def text(value):
        """Return a launch argument's key or value as text."""
        return perform_substitutions(context, normalize_to_list_of_substitutions(value))

    arguments = {text(k): text(v) for k, v in include.launch_arguments}
    include.launch_description_source.get_launch_description(context)
    assert include.launch_description_source.location.endswith(f'/launch/{layer}')
    assert arguments['robot'] == 'h12'
    assert arguments['config'].endswith('config/h12/wrist_step_full.yaml')
    assert any(isinstance(a, TimerAction) for a in started)


def test_launch_requires_a_joint(tmp_path):
    """Without joint:= the launch stops before any node starts."""
    with pytest.raises(RuntimeError, match='joint:= is required'):
        run(load('h12_wrist_step.launch.py'), bag_dir=str(tmp_path))
