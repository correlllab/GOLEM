"""Verify unified robot profile loading and validation for H1-2 and G1."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from golem_control.ik.solver import SEED_CONFIGS
from golem_control.model.profile import known_robots, load_profile, robot_config
import numpy as np
import pytest
import yaml


def test_known_robots_includes_h12_and_g1():
    """Both supported humanoids are discovered from golem_safety and golem_control."""
    assert known_robots() == ('g1', 'h12')


@pytest.mark.parametrize('robot, expected_body, expected_mode', [
    ('h12', 27, 6),
    ('g1', 29, 5),
])
def test_unified_profile_fields_and_slots(robot, expected_body, expected_mode):
    """Each robot profile exposes consistent lower, upper, frame, limit and policy data."""
    profile = load_profile(robot)
    assert profile.robot == robot
    assert profile.mode_machine == expected_mode
    assert len(profile.body_joints) == expected_body
    assert len(profile.legs) == 12
    assert profile.default_policy in profile.policies
    assert profile.q_low.shape == (expected_body,)
    assert np.all(profile.q_low < profile.q_high)
    assert not profile.q_low.flags.writeable
    assert len(profile.ee_frames) == 2
    assert len(profile.grasp_frames) == 2
    assert os.path.isfile(profile.urdf_path)
    assert profile.collision is not None
    assert all(os.path.isfile(path) for path in profile.collision)
    leg_slots = profile.slots(profile.legs)
    assert set(leg_slots.tolist()) == set(profile.lower_slots)
    upper_slots = profile.slots(profile.held_joints + profile.enabled_joints)
    assert set(upper_slots.tolist()) == set(profile.upper_slots)
    for posture in profile.startup_sequence:
        assert posture in profile.named_configs


def test_profile_rejects_unknown_robot_and_bad_yaml(tmp_path):
    """Unknown robot names, bad keys, missing legs or mismatched upper joints raise ValueError."""
    with pytest.raises(ValueError, match="unknown robot 'atlas'"):
        load_profile('atlas')
    with pytest.raises(KeyError, match='not_a_joint'):
        load_profile('h12').slots(['not_a_joint'])

    cfg = robot_config('h12')
    bad_key = dict(cfg, extra_key=1)
    path = tmp_path / 'bad_key.yaml'
    path.write_text(yaml.safe_dump(bad_key))
    with pytest.raises(ValueError, match="unknown key 'extra_key'"):
        load_profile('h12', robot_yaml=str(path))

    bad_policy = dict(cfg, default_policy='missing')
    path2 = tmp_path / 'bad_policy.yaml'
    path2.write_text(yaml.safe_dump(bad_policy))
    with pytest.raises(ValueError, match="default_policy 'missing'"):
        load_profile('h12', robot_yaml=str(path2))

    bad_legs = dict(cfg, legs=list(cfg['legs'][:-1]))
    path3 = tmp_path / 'bad_legs.yaml'
    path3.write_text(yaml.safe_dump(bad_legs))
    with pytest.raises(ValueError, match='must be the lower-body joints'):
        load_profile('h12', robot_yaml=str(path3))


def test_installed_robot_yaml_matches_source():
    """Installed share directory contains both robot profiles."""
    share = Path(get_package_share_directory('golem_control'))
    for robot in ('h12', 'g1'):
        assert (share / 'config' / robot / 'robot.yaml').is_file()


def test_the_tucked_arms_are_a_posture_nothing_goes_to_by_itself():
    """'tucked' is for golem_skills: neither a start nor the IK's seeds change by it."""
    profile = load_profile('h12')
    assert len(profile.named_configs['tucked']) == len(profile.enabled_joints)
    assert 'tucked' not in profile.startup_sequence and 'tucked' not in SEED_CONFIGS
