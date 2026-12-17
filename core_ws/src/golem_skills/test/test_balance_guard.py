"""Test the balance guard's lean checks."""

import re

from golem_skills.balance_guard import (LEG_TREND_RATE_RAD_S, LEG_WARN_MARGIN_RAD, LeanTrend,
                                        lean_warning, load_leg_limits, worst_margin)

# the H1-2's ankle roll range, rad (golem_safety robots/h12.yaml)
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
    if not limits:
        return
    assert len(limits) == 12
    # the measured stops (golem_safety robots/h12.yaml, GOLEM #106)
    assert limits['left_ankle_roll_joint'] == (-0.3113, 0.296)
    assert 'torso_joint' not in limits
