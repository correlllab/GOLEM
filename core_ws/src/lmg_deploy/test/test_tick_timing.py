"""Test tick_timing: marl_deploy_node's guard against rclpy's catch-up tick, and its count of the ticks lost."""

from lmg_deploy.tick_timing import TickMeter, is_catch_up

PERIOD, GAP = 0.010, 0.005   # s: 100 Hz, MIN_COMMAND_GAP 0.5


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


def _run(meter, seconds, tick, start=0.0):
    """Step the meter as the node does with ticks of a constant length (s); return the lines and the steps made."""
    now, slot, lines, steps, last = start, 0, [], 0, None
    while now < start + seconds:
        if last is not None and is_catch_up(now, *last, PERIOD, GAP):
            end = now
        else:
            end = now + tick
            lines += meter.step(now, end)
            last, steps = (now, end), steps + 1
        slot += 1
        now = end if end > start + slot * PERIOD else start + slot * PERIOD
    return lines, steps


def test_an_on_time_node_reports_only_its_summary():
    """Ticks of 5 ms lose nothing: one line after 30 s."""
    lines, steps = _run(TickMeter(PERIOD), 40.0, 0.005)
    assert steps == 4000
    assert len(lines) == 1 and lines[0].startswith("control ticks, first 30 s: 0 of ") and "5.0 ms (median)" in lines[0]


def test_a_node_just_too_slow_is_reported_as_losing_half_its_steps():
    """Ticks of 11 ms make the node drop every other one; each second's line says so, not just that one was late."""
    lines, steps = _run(TickMeter(PERIOD), 10.0, 0.011)
    assert 490 <= steps <= 510
    assert len(lines) >= 9
    for line in lines:
        assert "(50.0 %)" in line or "(49." in line or "(50." in line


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
