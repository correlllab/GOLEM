"""Verify uint32 tick differences, TickGrid cadence, and TickLag drift tracking."""

from golem_control.lifecycle.timing import TICK_MODULO, TickGrid, TickLag, tick_delta
import pytest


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
