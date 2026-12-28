"""Verify IK controller config loading, schema example, and safety topic restrictions."""

from pathlib import Path

from golem_control.lifecycle.ik_config import load_ik_config
import numpy as np
import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'config'


@pytest.mark.parametrize('robot, name', [
    ('h12', 'safety_split'),
    ('h12', 'safety_full'),
    ('g1', 'sim_split'),
    ('g1', 'g1_split'),
])
def test_installed_ik_configs_load(robot, name):
    """Verify every installed IK config validates and builds per-slot arrays."""
    cfg = load_ik_config(robot, name)
    assert cfg['robot'] == robot
    assert cfg['topics']['low_cmd'].startswith('/safety/')
    n = 27 if robot == 'h12' else 29
    assert cfg['gains']['kp'].shape == (n,)
    assert cfg['limits']['q_clip_limits'].shape == (n, 2)
    assert np.all(cfg['limits']['q_clip_limits'][:, 0] < cfg['limits']['q_clip_limits'][:, 1])


def test_example_ik_config_and_refusals(tmp_path):
    """Verify example.ik.yaml loads and invalid low_cmd topics or unknown keys are refused."""
    cfg = load_ik_config('h12', str(CONFIG_DIR / 'example.ik.yaml'))
    assert cfg['robot'] == 'h12'

    bad = yaml.safe_load((CONFIG_DIR / 'example.ik.yaml').read_text())
    bad['topics']['low_cmd'] = '/lowcmd'
    p1 = tmp_path / 'bad_topic.yaml'
    p1.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match='not a golem_safety input'):
        load_ik_config('h12', str(p1))

    bad2 = yaml.safe_load((CONFIG_DIR / 'example.ik.yaml').read_text())
    bad2['topics']['low_cmd'] = 'rt/lowcmd'
    p2 = tmp_path / 'dds_topic.yaml'
    p2.write_text(yaml.safe_dump(bad2))
    with pytest.raises(ValueError, match='DDS name'):
        load_ik_config('h12', str(p2))

    # Cross-robot config is refused
    with pytest.raises(ValueError, match='config directory of robot g1'):
        load_ik_config('h12', str(CONFIG_DIR / 'g1' / 'ik' / 'sim_split.yaml'))
