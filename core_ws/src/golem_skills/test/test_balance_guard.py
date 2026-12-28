"""Test the balance guard's lean checks."""

import glob
import json
import os
import re
import subprocess

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from golem_skills import balance_guard
from golem_skills.balance_guard import (ESTOP_CONFIG, ESTOP_DEFAULT_OFFSET_RAD,
                                        LEG_TREND_RATE_RAD_S, LEG_WARN_MARGIN_RAD, LeanTrend,
                                        estop_offsets, lean_warning, load_estop_limits,
                                        load_leg_limits, worst_margin)
import pytest

# a leg range, rad, for the tests of the rule itself
LIMITS = {'left_ankle_roll_joint': (-0.261799, 0.261799),
          'right_ankle_roll_joint': (-0.261799, 0.261799)}
HI = LIMITS['left_ankle_roll_joint'][1]


def _warn(q, rate=None):
    """Return lean_warning for a left ankle roll at `q` rad and a shrink `rate`."""
    return lean_warning(worst_margin({'left_ankle_roll_joint': q,
                                      'right_ankle_roll_joint': 0.0}, LIMITS), rate)


def test_clean_reach_passes():
    """The deepest clean reach measured (margin 0.155 rad) leaves the arms moving."""
    assert _warn(HI - 0.155) is None
    assert _warn(HI - 0.155, rate=0.021) is None


def test_inside_the_warn_margin_stops():
    """SAFETY: a margin under LEG_WARN_MARGIN_RAD stops the arm, naming the joint and remedy."""
    reason = _warn(HI - LEG_WARN_MARGIN_RAD + 1e-3)
    assert 'left_ankle_roll_joint' in reason and 'the stance is marginal' in reason
    assert re.search(r'step dx=([-+0-9.]+) dy=([-+0-9.]+)', reason).groups() == ('-0.12', '+0.00')


def test_the_fall_cases_stop():
    """The two falls' trip points (0.162 and 0.172 rad) are well inside the warn margin."""
    assert _warn(0.162) is not None
    assert _warn(-0.172) is not None


def test_fast_shrink_stops_earlier():
    """SAFETY: inside the trend margin a margin shrinking fast stops the arm."""
    q = HI - 0.15
    assert _warn(q, rate=0.02) is None
    assert 'closing at' in _warn(q, rate=LEG_TREND_RATE_RAD_S + 0.01)


def test_fast_shrink_far_from_the_limit_passes():
    """A fast change far from the limit is no lean."""
    assert _warn(0.0, rate=1.0) is None


def test_worst_margin_names_the_nearest_joint():
    """worst_margin picks the joint with the least margin and ignores unlimited joints."""
    w = worst_margin({'left_ankle_roll_joint': 0.19, 'right_ankle_roll_joint': -0.25,
                      'right_elbow_joint': 5.0}, LIMITS)
    assert w[0] == 'right_ankle_roll_joint'


def test_trend_rate():
    """The trend reports the shrink rate over its window, None before it has one."""
    trend = LeanTrend()
    trend.add(10.0, 0.20)
    assert trend.shrink_rate() is None
    trend.add(10.5, 0.15)
    assert abs(trend.shrink_rate() - 0.1) < 1e-9


def test_trend_restarts_when_time_goes_back():
    """A clock that goes back (a sim restart) clears the history."""
    trend = LeanTrend()
    trend.add(10.0, 0.20)
    trend.add(1.0, 0.10)
    assert trend.shrink_rate() is None


def test_profile_legs():
    """The H1-2 profile, when installed, gives the 12 leg joints with the ankle roll range."""
    limits = load_leg_limits('h12')
    assert len(limits) == 12
    # the measured stops (golem_safety robots/h12.yaml, GOLEM #106)
    assert limits['left_ankle_roll_joint'] == (-0.3113, 0.296)
    assert 'torso_joint' not in limits


def _golem_safety_estop(robot, config):
    """Return {leg joint: (lower, upper)} [rad] where golem_safety itself puts `config`'s estop."""
    tool = os.path.join(get_package_prefix('golem_safety'), 'lib', 'golem_safety',
                        'golem_safety_dump_config')
    got = json.loads(subprocess.run([tool, robot, config], check=True, capture_output=True,
                                    text=True).stdout)['limits']
    # both lists are in the profile's order, whose first 12 joints are the legs
    return dict(zip(load_leg_limits(robot), zip(got['q_estop_low'], got['q_estop_high'])))


@pytest.mark.parametrize('robot', sorted(ESTOP_CONFIG))
def test_the_guard_measures_to_the_estop_of_every_installed_config(robot):
    """SAFETY: the guard's limits are golem_safety's own estop angles, never past the end stops."""
    limits, problem = load_estop_limits(robot)
    assert problem is None and len(limits) == 12
    stops = load_leg_limits(robot)
    configs = glob.glob(os.path.join(get_package_share_directory('golem_safety'), 'config',
                                     robot, '*.yaml'))
    assert f'{ESTOP_CONFIG[robot]}.yaml' in [os.path.basename(c) for c in configs]
    for config in configs:
        estop = _golem_safety_estop(robot, os.path.basename(config))
        for name, (lo, hi) in limits.items():
            assert lo == pytest.approx(max(estop[name][0], stops[name][0])), (config, name)
            assert hi == pytest.approx(min(estop[name][1], stops[name][1])), (config, name)


@pytest.mark.parametrize('ankle', ['left_ankle_roll_joint', 'right_ankle_roll_joint'])
@pytest.mark.parametrize('q', [0.162, -0.172])
def test_the_fall_cases_stop_on_the_robots_own_limits(ankle, q):
    """SAFETY: at the two falls' trip points the guard stops the arm on either foot."""
    limits, _ = load_estop_limits('h12')
    assert lean_warning(worst_margin({ankle: q}, limits), None) is not None


def test_an_offset_is_read_as_golem_safety_reads_it():
    """One number counts for every joint, a list joint by joint, no key as the default."""
    def read(**estop):
        """Return the offsets of a 2-joint config with this limits.estop section."""
        return estop_offsets({'limits': {'estop': estop}}, 2)
    assert read(position_offset=0.03) == [0.03, 0.03]
    assert read(position_offset=[0.01, 0.02]) == [0.01, 0.02]
    assert read(velocity_ratio=0.5) == [ESTOP_DEFAULT_OFFSET_RAD] * 2


def test_an_estop_past_the_end_stops_does_not_loosen_the_guard():
    """SAFETY: a negative offset counts as 0."""
    config = {'limits': {'estop': {'position_offset': [-0.1, 0.02]}}}
    assert estop_offsets(config, 2) == [0.0, 0.02]


@pytest.mark.parametrize('config', [
    None, {}, {'limits': None}, {'limits': {'estop': {'position_offset': [0.01]}}},
    {'limits': {'estop': {'position_offset': 'wide'}}},
    {'limits': {'estop': {'position_offset': float('nan')}}}])
def test_an_unreadable_estop_leaves_the_guard_on_the_end_stops(monkeypatch, config):
    """SAFETY: with offsets that cannot be read the guard stays on, measured to the end stops."""
    real = balance_guard._load_safety_yaml
    monkeypatch.setattr(balance_guard, '_load_safety_yaml',
                        lambda *path: config if path[0] == 'config' else real(*path))
    limits, problem = load_estop_limits('h12')
    assert limits == load_leg_limits('h12') and len(limits) == 12
    assert problem


def test_a_robot_without_a_named_config_is_measured_to_the_end_stops(monkeypatch):
    """SAFETY: a robot ESTOP_CONFIG does not name, or a missing file, keeps the guard on."""
    for name in ({}, {'h12': 'no_such_config'}):
        monkeypatch.setattr(balance_guard, 'ESTOP_CONFIG', name)
        limits, problem = load_estop_limits('h12')
        assert limits == load_leg_limits('h12') and problem


def test_without_golem_safety_there_are_no_limits(monkeypatch):
    """Without golem_safety both limits are empty, and that is no fault of a config."""
    def missing(*_path):
        """Raise as ament does for a package that is not installed."""
        raise LookupError('golem_safety')
    monkeypatch.setattr(balance_guard, '_load_safety_yaml', missing)
    assert load_leg_limits('h12') == {}
    assert load_estop_limits('h12') == ({}, None)
