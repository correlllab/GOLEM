"""Test joint_excite's group caps, schedule and launch files, and its safety config."""

import importlib.util
import json
import os
import subprocess

from ament_index_python.packages import get_package_prefix
from golem_sys_id.joint_excite import check_request, group_of, GROUPS, JointExcite, target_at
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
import numpy as np
import pytest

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
    """golem_safety loads the config: kp <= 200, no tau, the bound 0.15 legs and 0.30 arms."""
    tool = os.path.join(get_package_prefix('golem_safety'), 'lib', 'golem_safety',
                        'golem_safety_dump_config')
    out = subprocess.run([tool, 'h12', os.path.abspath(CONFIG)], check=True,
                         capture_output=True, text=True).stdout
    limits = json.loads(out)['limits']
    assert (limits['kp_max'], limits['kd_max']) == (200.0, 5.0)
    assert all(tau == 0.0 for tau in limits['tau_clip'])
    assert limits['tau_total'][2] == pytest.approx(0.15 * 200.0)   # left hip roll
    assert limits['tau_total'][16] == pytest.approx(0.30 * 18.0)   # left elbow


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
