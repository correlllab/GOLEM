"""Test tick_timing: marl_deploy_node's guard against rclpy's catch-up tick, its gait clock and its lost ticks."""

import numpy as np
import pytest

from lmg_deploy.tick_timing import MAX_ADVANCE, GaitTime, TickMeter, is_catch_up

PERIOD, GAP = 0.010, 0.005   # s: 100 Hz, MIN_COMMAND_GAP 0.5
AT_ONCE = 0.020              # s: STEP_AT_ONCE 2 periods, between policy steps


def test_the_first_tick_is_not_a_catch_up():
    """With no command sent yet, a tick steps."""
    assert not is_catch_up(1.0, None, None, PERIOD, GAP)


def test_a_long_tick_that_did_not_overrun_skips_nothing():
    """A tick that published 8 ms after its start: the next one on the grid, 2 ms after that command, steps."""
    assert not is_catch_up(1.010, 1.000, 1.008, PERIOD, GAP)


def test_the_tick_right_after_an_overrun_is_skipped():
    """A tick that ran 15 ms: rclpy's missed tick, run at once after its command, is skipped."""
    assert is_catch_up(1.0152, 1.000, 1.015, PERIOD, GAP)


def test_the_grid_tick_after_a_skipped_catch_up_steps():
    """After the skip, the next tick on the grid, 5 ms after the late command, steps."""
    assert not is_catch_up(1.020, 1.000, 1.015, PERIOD, GAP)


def test_a_tick_after_a_tick_that_sent_nothing_steps():
    """A tick that passed the guard but sent nothing (its start newer than the last command) skips nothing after it."""
    assert not is_catch_up(1.0102, 1.010, 1.008, PERIOD, GAP)


def test_a_policy_step_follows_a_tick_of_up_to_two_periods_at_once():
    """Between policy steps the catch-up after a 15 ms tick steps, and the one after a 27 ms tick is skipped."""
    assert not is_catch_up(1.0152, 1.000, 1.015, AT_ONCE, GAP)
    assert is_catch_up(1.0272, 1.000, 1.027, AT_ONCE, GAP)


def _starts(seconds, took):
    """Return the policy steps' starts and ends (s) as rclpy's timer and the node's guard make them.

    took(start): s the tick that starts then runs. The timer is due on a 10 ms grid; an overdue call runs at once and
    the timer's next is the first grid point after it.
    """
    now, last, out, skipped = 0.0, None, [], False
    while now < seconds:
        end = now
        skipped = last is not None and not skipped and is_catch_up(now, *last, AT_ONCE, GAP)
        if not skipped:
            end = now + took(now)
            last = (now, end)
            out.append(last)
        due = (np.floor(now / PERIOD + 1e-6) + 1) * PERIOD
        now = max(end, due)
    return out


def _run(meter, seconds, tick):
    """Step the meter as the node does with ticks of a constant length (s); return the lines and the steps made."""
    steps = _starts(seconds, lambda _: tick)
    return [line for start, end in steps for line in meter.step(start, end)], len(steps)


def _clock(steps):
    """Return the gait clock (periods) at each of the steps ((start, end), s)."""
    gait, clock, ended = GaitTime(PERIOD), [], None
    for start, end in steps:
        periods = gait.advance(start, 0.0 if ended is None else ended[1] - ended[0])
        clock.append(clock[-1] + periods if clock else 0.0)
        ended = (start, end)
    return np.array(clock)


def test_on_time_steps_move_the_gait_clock_by_exactly_one_period():
    """The timer's jitter, up to 3 ms here, never reaches the policy: the clock is the step count, bit for bit."""
    rng = np.random.default_rng(0)
    starts = PERIOD * np.arange(20000) + rng.uniform(0.0, 0.003, 20000) + 1234.5
    clock = _clock([(start, start + 0.005) for start in starts])
    assert np.array_equal(clock, np.arange(20000.0))


@pytest.mark.parametrize("tick", [0.011, 0.012, 0.013, 0.018, 0.022, 0.027])
def test_the_gait_clock_follows_real_time_when_every_tick_is_late(tick):
    """Steady late ticks: every step sees the phase of the time it starts at."""
    steps = _starts(20.0, lambda _: tick)
    np.testing.assert_allclose(_clock(steps), [start / PERIOD for start, _ in steps], atol=1e-6)


def test_the_gait_clock_follows_real_time_through_single_late_ticks():
    """27 ms and 12 ms ticks between ticks of 4 ms: the clock is right again at every step."""
    steps = _starts(20.0, lambda start: {0: 0.027, 70: 0.012}.get(int(start / PERIOD + 1e-6) % 200, 0.004))
    np.testing.assert_allclose(_clock(steps), [start / PERIOD for start, _ in steps], atol=1e-6)


def test_steps_that_start_a_little_late_each_time_do_not_slow_the_gait():
    """Steps 11 ms apart whose commands went out in time: the clock stays within half a period of real time."""
    starts = 0.011 * np.arange(2000)
    clock = _clock([(start, start + 0.009) for start in starts])
    assert np.abs(clock - starts / PERIOD).max() <= 0.5 + 1e-6


@pytest.mark.parametrize("stall", [0.05, 0.12, 0.30])
def test_a_long_stall_moves_the_gait_clock_by_its_bound_only(stall):
    """After a stall, in a tick or between two, the clock moves on by MAX_ADVANCE once, says what it left out, and goes
    on by one period a step."""
    for took in (stall, 0.004):
        gait = GaitTime(PERIOD)
        gait.advance(0.0, 0.0)
        assert gait.advance(PERIOD, 0.004) == 1.0
        assert gait.advance(PERIOD + stall, took) == MAX_ADVANCE
        assert gait.left_out == pytest.approx(stall - MAX_ADVANCE * PERIOD)
        after = [gait.advance(PERIOD * (2 + n) + stall, 0.004) for n in range(5)]
        np.testing.assert_allclose(after, 1.0, atol=1e-6)
        assert gait.left_out == 0.0


def test_an_episode_starts_without_a_jump_and_a_time_that_goes_back_counts_one_period():
    """After a reset the time since the last episode does not count; nor does a sim clock that restarts."""
    gait = GaitTime(PERIOD)
    assert not gait.running and gait.advance(5.0, 0.0) == 1.0 and gait.running
    gait.reset()
    assert not gait.running and gait.advance(9.0, 0.3) == 1.0
    assert gait.advance(0.0, 0.004) == 1.0 and gait.advance(PERIOD, 0.004) == 1.0


def test_an_on_time_node_reports_only_its_summary():
    """Ticks of 5 ms lose nothing: one line after 30 s."""
    lines, steps = _run(TickMeter(PERIOD), 40.0, 0.005)
    assert steps == 4000
    assert len(lines) == 1 and lines[0].startswith("control ticks, first 30 s: 0 of ") and "5.0 ms (median)" in lines[0]


@pytest.mark.parametrize("tick, share", [(0.012, 100 / 6), (0.018, 100 * 8 / 18), (0.022, 100 * 2 / 3)])
def test_a_node_too_slow_is_reported_with_the_share_of_steps_it_loses(tick, share):
    """Ticks of 12 and 18 ms follow each other at once, ticks of 22 ms start every 30 ms: each second's line says how
    many of the 100 steps a second were not made."""
    lines, steps = _run(TickMeter(PERIOD), 10.0, tick)
    assert steps == pytest.approx(1000 * (1.0 - share / 100), abs=2)
    assert len(lines) >= 9
    for line in lines:
        assert float(line.split("(")[1].split(" %")[0]) == pytest.approx(share, abs=1.5)


def test_a_slow_tick_that_loses_nothing_is_reported():
    """A tick of 8.5 ms loses no step but leaves little room: it is named with its time."""
    meter = TickMeter(PERIOD)
    lines = []
    for tick in range(110):
        lines += meter.step(tick * PERIOD, tick * PERIOD + (0.0085 if tick == 50 else 0.004))
    assert len(lines) == 1 and "0 of" in lines[0] and "8.5 ms at worst" in lines[0]


def test_a_pause_counts_as_the_steps_it_lost():
    """A gap of 120 ms between two steps is eleven steps lost."""
    meter = TickMeter(PERIOD)
    lines = []
    for tick in [*range(50), *range(61, 120)]:
        lines += meter.step(tick * PERIOD, tick * PERIOD + 0.004)
    assert len(lines) == 1 and lines[0].split(": ")[1].startswith("11 of ")
