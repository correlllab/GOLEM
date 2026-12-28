"""Verify installed run configs, policy specs, and example.*.yaml schema files."""

from pathlib import Path

from golem_control.lifecycle.policy_spec import load_policy_spec
from golem_control.lifecycle.run_config import RUN_NAMES, load_run_config
from golem_control.model.profile import known_robots, load_profile
import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'config'


@pytest.mark.parametrize('robot', known_robots())
def test_all_installed_run_configs_and_policies_load(robot):
    """Every installed run config and policy spec for every known robot validates cleanly."""
    profile = load_profile(robot)
    for run_name in RUN_NAMES:
        run = load_run_config(robot, run_name)
        assert run.sim == (run_name == 'sim')
    for policy_name in profile.policies:
        spec = load_policy_spec(robot, policy_name)
        assert spec.name == policy_name


def test_example_configs_match_loaders():
    """Annotated example.*.yaml files stay valid against the actual schema loaders."""
    profile = load_profile('h12', robot_yaml=str(CONFIG_DIR / 'example.robot.yaml'))
    assert profile.robot == 'h12'
    run = load_run_config('h12', str(CONFIG_DIR / 'example.run.yaml'))
    assert run.sim is True
    spec = load_policy_spec('h12', str(CONFIG_DIR / 'example.policy.yaml'))
    assert spec.rate_hz == 50.0
    pairing = yaml.safe_load((CONFIG_DIR / 'example.pairing.yaml').read_text())
    assert list(pairing) == ['pairs'] and isinstance(pairing['pairs'], dict)


def test_run_config_enforces_safety_invariants(tmp_path):
    """Run config rejects sim with max_latency and release_before_policy with confirm."""
    raw = yaml.safe_load((CONFIG_DIR / 'h12' / 'sim.yaml').read_text())
    raw['faults']['max_latency'] = 0.05
    bad = tmp_path / 'bad_sim.yaml'
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match='faults.max_latency must be null'):
        load_run_config('h12', str(bad))

    raw2 = yaml.safe_load((CONFIG_DIR / 'h12' / 'sim.yaml').read_text())
    raw2['band']['release_before_policy'] = True
    bad2 = tmp_path / 'bad_band.yaml'
    bad2.write_text(yaml.safe_dump(raw2))
    with pytest.raises(ValueError, match='startup.wait_for_confirm false'):
        load_run_config('h12', str(bad2))
