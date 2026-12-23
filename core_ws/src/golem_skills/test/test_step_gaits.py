"""Check the per-policy step settings: the key, the values' checks and the shipped files."""

import glob
import os

from golem_skills.skills.step import STEP_PARAMS
from golem_skills.step_gaits import gait_values, load, policy_key, SHIPPED
import pytest
import yaml

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config')
DEFAULTS = {name: default for name, (default, _) in STEP_PARAMS.items()}


def test_the_key_is_the_run_and_the_checkpoint():
    """The key names the run and the agent; another path is refused, not guessed at."""
    assert policy_key('/x/PPO-1_Run/checkpoints/agent_5.pt') == 'PPO-1_Run/agent_5'
    with pytest.raises(ValueError):
        policy_key('/x/agent_5.pt')


def test_an_unmeasured_policy_is_refused():
    """A policy with no entry never falls back to another policy's values."""
    with pytest.raises(ValueError, match='step-sweep'):
        gait_values({'a/1': {}}, 'b/2', DEFAULTS)


@pytest.mark.parametrize('entry', [{'step_nonsense': 1.0}, {'step_lmg_stop_lag': 'fast'},
                                   {'step_lmg_stop_lag': True}, {'step_profile': 1.0},
                                   {'step_lmg_coast_back': [0.1, 0.2]},
                                   {'step_lmg_coast_back': [0.1, 'x', 0.0]},
                                   {'step_lmg_coast_back': [0.1, float('nan'), 0.0]},
                                   {'step_lmg_stop_lag': float('inf')}, None, 3])
def test_a_wrong_name_or_kind_of_value_is_refused(entry):
    """A typo or a value of another type raises instead of being dropped."""
    with pytest.raises(ValueError):
        gait_values({'a/1': entry}, 'a/1', DEFAULTS)


def test_whole_numbers_become_floats():
    """ROS refuses an int for a double parameter, so 1 is read as 1.0."""
    out = gait_values({'a/1': {'step_lmg_stop_lag': 1}}, 'a/1', DEFAULTS)
    assert out == {'step_lmg_stop_lag': 1.0}
    assert isinstance(out['step_lmg_stop_lag'], float)


@pytest.mark.parametrize('path', sorted(glob.glob(os.path.join(CONFIG, '**', '*step_gaits.yaml'),
                                                  recursive=True)))
def test_every_shipped_entry_loads(path):
    """Each entry in the package's files names real parameters with values of their type."""
    with open(path) as f:
        gaits = yaml.safe_load(f)
    assert gaits
    for key in gaits:
        assert gait_values(gaits, key, DEFAULTS)['step_profile'] == 'lmg'


def test_an_empty_file_names_the_unmeasured_policy():
    """A gait file with no entries is refused like a policy without one."""
    with pytest.raises(ValueError, match='step-sweep'):
        gait_values(None, 'a/1', DEFAULTS)


def test_the_policy_lmg_deploy_ships_has_a_measured_gait():
    """A new H1-2 export without step settings fails here, not when lmg_sim starts the skills."""
    key, values = load(SHIPPED, 'h12', DEFAULTS)
    assert '/' in key and any(values['step_lmg_coast_forward'])
