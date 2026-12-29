"""Verify uint32 tick differences, TickGrid cadence, and TickLag drift tracking."""

from golem_control.lifecycle.timing import (
    GaitTime,
    is_catch_up,
    MAX_ADVANCE,
    TICK_MODULO,
    tick_delta,
    tick_summary,
    TickGrid,
    TickLag,
)
import numpy as np
import pytest

PERIOD, GAP = 0.010, 0.005   # s: 100 Hz; a tick this soon after a late command is a catch-up
AT_ONCE = 0.020              # s: policy ticks up to this long are followed by one at once


def test_tick_delta_handles_uint32_wrap():
    """tick_delta computes signed differences across the 2**32 wrap."""
    assert tick_delta(100, 120) == 20
    assert tick_delta(120, 100) == -20
    assert tick_delta(TICK_MODULO - 5, 15) == 20
    assert tick_delta(15, TICK_MODULO - 5) == -20


def test_tick_grid_period_and_late_step_spacing():
    """Verify TickGrid fires on period ticks and avoids bunching after a late sample."""
    grid = TickGrid(0.02)
    fired = [t for t in range(0, 101, 2) if grid.due(t)]
    assert fired == [0, 20, 40, 60, 80, 100]
    # Late sample at 135 fires and pushes next due to 160 (not 140)
    assert grid.due(135) is True
    assert grid.due(140) is False
    assert grid.due(160) is True
    with pytest.raises(ValueError, match='whole number'):
        TickGrid(0.0015)


def test_tick_lag_baseline_and_wrap():
    """Verify TickLag starts at 0 ms, measures delay, and survives uint32 wrap."""
    lag = TickLag()
    assert lag.update(1000, 10.0) == pytest.approx(0.0)
    assert lag.update(1020, 10.02) == pytest.approx(0.0)
    assert lag.update(1040, 10.06) == pytest.approx(20.0, abs=0.1)
    # Wrap near 2**32 stays consistent
    lag2 = TickLag()
    assert lag2.update(TICK_MODULO - 10, 1.0) == pytest.approx(0.0)
    assert lag2.update(10, 1.02) == pytest.approx(0.0, abs=0.1)


def test_is_catch_up_names_only_the_tick_right_after_an_overrun():
    """Verify that only a tick run at once after a late command is a catch-up."""
    assert not is_catch_up(1.0, None, None, PERIOD, GAP)
    assert not is_catch_up(1.010, 1.000, 1.008, PERIOD, GAP)
    assert is_catch_up(1.0152, 1.000, 1.015, PERIOD, GAP)
    assert not is_catch_up(1.020, 1.000, 1.015, PERIOD, GAP)
    assert not is_catch_up(1.0102, 1.010, 1.008, PERIOD, GAP)
    assert not is_catch_up(1.0152, 1.000, 1.015, AT_ONCE, GAP)
    assert is_catch_up(1.0272, 1.000, 1.027, AT_ONCE, GAP)


def test_tick_summary_gives_the_share_of_late_ticks():
    """One tick of 20 ms among 200 of a 10 ms period is the longest and 0.5 % late."""
    text = tick_summary([0.004] * 199 + [0.020], PERIOD)
    assert text == (
        '4.0 ms median, 4.0 ms 99 %, 20.0 ms longest, 0.5 % over 10 ms (200 ticks)')


def _starts(seconds, took):
    """
    Return the policy steps' (start, end) in s as rclpy's timer and the node's guard make them.

    took(start): s the tick that starts then runs. The timer is due on a 10 ms grid; an overdue
    call runs at once and the timer's next is the first grid point after it.
    """
    now, last, out, skipped = 0.0, None, [], False
    while now < seconds:
        end = now
        skipped = last is not None and not skipped and is_catch_up(now, *last, AT_ONCE, GAP)
        if not skipped:
            end = now + took(now)
            last = (now, end)
            out.append(last)
        now = max(end, (np.floor(now / PERIOD + 1e-6) + 1) * PERIOD)
    return out


def _clock(steps):
    """Return the gait clock (periods) at each of the steps ((start, end), s)."""
    gait, clock, ended = GaitTime(PERIOD), [], None
    for start, end in steps:
        periods = gait.advance(start, 0.0 if ended is None else ended[1] - ended[0])
        clock.append(clock[-1] + periods if clock else 0.0)
        ended = (start, end)
    return np.array(clock)


def test_on_time_steps_move_the_gait_clock_by_exactly_one_period():
    """The timer's jitter, up to 3 ms here, never reaches the policy."""
    rng = np.random.default_rng(0)
    starts = PERIOD * np.arange(20000) + rng.uniform(0.0, 0.003, 20000) + 1234.5
    clock = _clock([(start, start + 0.005) for start in starts])
    assert np.array_equal(clock, np.arange(20000.0))


@pytest.mark.parametrize('tick', [0.011, 0.012, 0.013, 0.018, 0.022, 0.027])
def test_the_gait_clock_follows_real_time_when_every_tick_is_late(tick):
    """SAFETY: every step sees the phase of the time it starts at."""
    steps = _starts(20.0, lambda _: tick)
    np.testing.assert_allclose(_clock(steps), [start / PERIOD for start, _ in steps], atol=1e-6)


def test_the_gait_clock_follows_real_time_through_single_late_ticks():
    """SAFETY: with 27 ms and 12 ms ticks between ticks of 4 ms the clock is right at each step."""
    late = {0: 0.027, 70: 0.012}
    steps = _starts(20.0, lambda start: late.get(int(start / PERIOD + 1e-6) % 200, 0.004))
    np.testing.assert_allclose(_clock(steps), [start / PERIOD for start, _ in steps], atol=1e-6)


def test_steps_that_start_a_little_late_each_time_do_not_slow_the_gait():
    """SAFETY: with steps 11 ms apart the clock stays within half a period of real time."""
    starts = 0.011 * np.arange(2000)
    clock = _clock([(start, start + 0.009) for start in starts])
    assert np.abs(clock - starts / PERIOD).max() <= 0.5 + 1e-6


@pytest.mark.parametrize('stall', [0.05, 0.12, 0.30])
def test_a_long_stall_moves_the_gait_clock_by_its_bound_only(stall):
    """After a stall, in a tick or between two, the clock moves on by MAX_ADVANCE once."""
    for took in (stall, 0.004):
        gait = GaitTime(PERIOD)
        gait.advance(0.0, 0.0)
        assert gait.advance(PERIOD, 0.004) == 1.0
        assert gait.advance(PERIOD + stall, took) == MAX_ADVANCE
        after = [gait.advance(PERIOD * (2 + n) + stall, 0.004) for n in range(5)]
        np.testing.assert_allclose(after, 1.0, atol=1e-6)


def test_an_episode_starts_without_a_jump_and_a_time_that_goes_back_counts_one_period():
    """After a reset the time since the last episode does not count, nor a clock's restart."""
    gait = GaitTime(PERIOD)
    assert not gait.running and gait.advance(5.0, 0.0) == 1.0 and gait.running
    gait.reset()
    assert not gait.running and gait.advance(9.0, 0.3) == 1.0
    assert gait.advance(0.0, 0.004) == 1.0 and gait.advance(PERIOD, 0.004) == 1.0
