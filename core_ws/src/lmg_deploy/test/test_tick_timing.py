"""Test tick_timing.is_catch_up, marl_deploy_node's guard against rclpy's catch-up tick."""

from lmg_deploy.tick_timing import is_catch_up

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
