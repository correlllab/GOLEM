"""Check which safety and controller configs may run together, and what the pairs agree on.

The pairs' topics and gain limits are read from golem_safety's installed configs.
"""
import inspect
from pathlib import Path

import numpy as np
import pytest

from golem_upper_ik.pairing import default_controller_config, pairing_refusal
from golem_upper_ik.profile import known_robots

SIMS = (None, False, True)


def pairs_of(robot):
    """Return robot's safety config -> controller config pairs, from its installed pairing.yaml."""
    from ament_index_python.packages import get_package_share_directory
    import yaml
    share = Path(get_package_share_directory('golem_upper_ik'))
    return yaml.safe_load((share / 'config' / robot / 'pairing.yaml').read_text())['pairs']


def test_pairing_yaml_is_the_pair_table():
    """Each robot's pairing.yaml holds exactly its expected pairs."""
    assert pairs_of('g1') == {'split': 'g1_split', 'sim_split': 'sim_split'}
    assert pairs_of('h12') == {
        'relax_safety_split': 'safety_split',
        'default_safety_split': 'safety_split',
        'tight_safety_split': 'safety_split',
        'relax_safety_full': 'safety_full',
        'default_safety_full': 'safety_full',
        'tight_safety_full': 'safety_full',
        'locomotion_safety_full': 'safety_full',
    }


def test_the_pairing_functions_are_robot_independent():
    """The pairing functions take the robot as an argument; no per-robot names are defined."""
    from golem_upper_ik import pairing
    assert list(inspect.signature(pairing_refusal).parameters) == [
        'robot', 'controller_config', 'safety_config', 'sim']
    assert list(inspect.signature(default_controller_config).parameters) == [
        'robot', 'safety_config']
    assert [name for name in vars(pairing) if name.startswith(('H12_', 'G1_'))] == []


@pytest.mark.parametrize('robot, safety, controller, sim, expected', [
    ('g1', 'split', 'g1_split', False, None),
    ('g1', 'split', 'g1_split', None, None),
    ('g1', 'sim_split', 'sim_split', True, None),
    ('g1', 'full', 'g1_split', False, 'safety config "full" is not one of the G1 pairs'),
    ('g1', 'sim_split', 'sim_split', False,
     'safety config "sim_split" is a sim config; the real robot never runs one'),
    ('g1', 'split', 'sim_split', None,
     'safety config "split" runs with controller config "g1_split", not "sim_split"'),
    ('g1', 'sim_split', 'g1_split', None,
     'safety config "sim_split" runs with controller config "sim_split", not "g1_split"'),
    ('g1', 'split', 'g1_split', True, 'safety config "split" is for the real robot, not the sim'),
    ('h12', 'relax_safety_split', 'safety_split', False, None),
    ('h12', 'relax_safety_split', 'safety_full', None,
     'safety config "relax_safety_split" runs with controller config "safety_split", not '
     '"safety_full"'),
    ('h12', 'debug_unknown', 'safety_split', None,
     'safety config "debug_unknown" is not one of the H1-2 pairs'),
    # The H1-2 pairs no sim config, so its sim runs the real ones.
    ('h12', 'relax_safety_split', 'safety_split', True, None),
    ('h12', 'default_safety_full', 'safety_full', True, None),
])
def test_pairing_one_rule(robot, safety, controller, sim, expected):
    """One rule decides every robot: in the pairs, the paired controller, the right platform."""
    refusal = pairing_refusal(robot, controller, safety, sim=sim)
    if expected is None:
        assert refusal is None
    else:
        assert refusal is not None and refusal.startswith(expected), refusal


@pytest.mark.parametrize('robot', known_robots())
def test_pairs_run_together_by_name_or_path(robot):
    """Every pair runs together by name, with .yaml or as a path, with sim known or not."""
    for safety, controller in pairs_of(robot).items():
        sim = safety.startswith('sim')
        for known in (None, sim):
            for safety_name, controller_name in (
                    (safety, controller),
                    (f'{safety}.yaml', f'{controller}.yaml'),
                    (f'/opt/configs/{safety}.yaml', f'config/{controller}.yaml')):
                assert pairing_refusal(robot, controller_name, safety_name,
                                       sim=known) is None
        assert default_controller_config(robot, safety) == controller
        assert default_controller_config(robot, f'/opt/{safety}.yaml') == controller


@pytest.mark.parametrize('robot', known_robots())
def test_mismatched_controllers_are_refused(robot):
    """A controller config other than the paired one is refused, naming both."""
    pairs = pairs_of(robot)
    for safety, paired in pairs.items():
        for controller in set(pairs.values()) | {'custom'}:
            if controller == paired:
                continue
            for sim in SIMS:
                refusal = pairing_refusal(robot, controller, safety, sim=sim)
                assert refusal is not None, (safety, controller, sim)
                assert f'"{safety}"' in refusal and f'"{paired}"' in refusal, refusal


@pytest.mark.parametrize('robot', known_robots())
def test_default_controller_config_of_an_unpaired_safety_config_raises(robot):
    """An unpaired safety config has no default controller config."""
    with pytest.raises(ValueError, match='"custom" is not one of'):
        default_controller_config(robot, 'custom')


def test_unknown_robot_raises():
    """An unknown robot is refused."""
    with pytest.raises(ValueError, match="unknown robot 'h1'"):
        pairing_refusal('h1', 'safety_split', 'relax_safety_split')
    with pytest.raises(ValueError, match="unknown robot 'h1'"):
        default_controller_config('h1', 'relax_safety_split')


def safety_config(robot, name):
    """Return golem_safety's config name of robot, as its YAML."""
    from ament_index_python.packages import get_package_share_directory
    import yaml
    share = Path(get_package_share_directory('golem_safety'))
    return yaml.safe_load((share / 'config' / robot / f'{name}.yaml').read_text())


@pytest.mark.parametrize('robot', known_robots())
def test_paired_configs_agree_on_the_topics(robot):
    """Each pair's controller writes an input its safety config reads, and the gate its output."""
    from golem_upper_ik.config import SAFETY_OUTPUT_TOPIC, load_controller_config
    for safety, controller in pairs_of(robot).items():
        topics = safety_config(robot, safety)['topics']
        config = load_controller_config(robot, controller)
        # the follow gate reads the topic the safety config writes
        assert SAFETY_OUTPUT_TOPIC == topics['low_cmd_out'], (safety, controller)
        # and the controller writes an input the safety config reads
        inputs = [topic for key, topic in topics.items() if key.startswith('low_cmd_') and
                  key != 'low_cmd_out']
        assert config['topics']['low_cmd'] in inputs, (safety, controller)


@pytest.mark.parametrize('robot', known_robots())
def test_paired_safety_configs_do_not_clip_the_gains(robot):
    """No pair's safety config clips its controller config's kp or kd."""
    from golem_upper_ik.config import load_controller_config
    for safety, controller in pairs_of(robot).items():
        clip = safety_config(robot, safety)['limits']['clip']
        gains = load_controller_config(robot, controller)['gains']
        assert np.all(gains['kp'] <= clip['kp_max']), (safety, controller)
        assert np.all(gains['kd'] <= clip['kd_max']), (safety, controller)


@pytest.mark.parametrize('robot', known_robots())
def test_example_pairing_yaml_loads_as_a_pairing_yaml(monkeypatch, tmp_path, robot):
    """Each robot's example.pairing.yaml loads as pairing.yaml, each pair resolving."""
    import shutil
    from golem_upper_ik import pairing
    import yaml
    example = Path(__file__).resolve().parents[1] / 'config' / robot / 'example.pairing.yaml'
    path = tmp_path / 'config' / robot / 'pairing.yaml'
    path.parent.mkdir(parents=True)
    shutil.copy(example, path)
    monkeypatch.setattr(pairing, 'get_package_share_directory', lambda package: str(tmp_path))
    pairs = yaml.safe_load(example.read_text())['pairs']
    assert pairs
    for safety, controller in pairs.items():
        assert pairing.default_controller_config(robot, safety) == controller


@pytest.mark.parametrize('robot', known_robots())
def test_safety_torque_limits_follow_the_safety_configs_bound(tmp_path, robot):
    """The motors saturate at the effort, or at golem_safety's total-torque bound below it.

    A config without total_torque_ratio leaves the joint table's effort; a scalar or per-joint
    ratio lowers each joint to effort times its ratio where that is below the effort, and a
    bound above the effort leaves the effort. A bad ratio is refused.
    """
    from golem_upper_ik.pairing import safety_torque_limits
    from golem_upper_ik.profile import load_profile
    import yaml
    from ament_index_python.packages import get_package_share_directory
    effort = np.asarray(load_profile(robot).tau_max, dtype=np.float64)
    # an installed config by name: its own ratio, or the effort without one
    name = 'relax_safety_split' if robot == 'h12' else 'sim_split'
    installed = yaml.safe_load((Path(get_package_share_directory('golem_safety')) / 'config'
                                / robot / f'{name}.yaml').read_text())
    ratio = installed['limits']['clip'].get('total_torque_ratio')
    np.testing.assert_allclose(
        safety_torque_limits(robot, name),
        effort if ratio is None else np.minimum(effort, effort * np.asarray(ratio, dtype=float)))

    def written(ratio):
        """Return the path of a config holding only limits.clip.total_torque_ratio: ratio."""
        path = tmp_path / robot / f'case{len(list(tmp_path.glob("**/*.yaml")))}.yaml'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump({'limits': {'clip': {'total_torque_ratio': ratio}}}))
        return str(path)

    np.testing.assert_allclose(safety_torque_limits(robot, written(0.9)), 0.9 * effort)
    ratios = [0.5 + 0.05 * (i % 12) for i in range(effort.size)]
    np.testing.assert_allclose(safety_torque_limits(robot, written(ratios)),
                               np.minimum(effort, effort * np.asarray(ratios)))
    for bad in (0.0, -1.0, [0.9] * (effort.size - 1), 'high'):
        with pytest.raises(ValueError, match='total_torque_ratio'):
            safety_torque_limits(robot, written(bad))
