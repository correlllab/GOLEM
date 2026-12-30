"""
Test the grip hold: it clears a gripper's overloads and leaves an open by somebody else alone.

A stand-in for magpie_control's gripper node keeps what its servos keep: the last position
ordered and whether they have torque. An overload takes the torque; reset_overload gives it back.
"""

import threading
from types import SimpleNamespace

from golem_skills.base import SkillsBase
import pytest

TICKS = 5


class Gripper:
    """Keep the servos' last ordered position and torque, and answer the driver's services."""

    def __init__(self, serves_reset=True):
        """Start open, with torque."""
        self.goal, self.torque, self.resets = 'open', True, 0
        self.fails = False
        self.serves_reset = serves_reset

    def client(self, action):
        """Return a service client whose call runs `action` at once."""
        def call_async(_request):
            return SimpleNamespace(success=action())
        return SimpleNamespace(service_is_ready=lambda: self.serves_reset, call_async=call_async)

    def close(self):
        """Order the closed position, as /close does; a goal also gives the torque back."""
        self.goal, self.torque = 'closed', True
        return True

    def open(self):
        """Order the open position, as /open does."""
        self.goal, self.torque = 'open', True
        return True

    def reset(self):
        """Give the torque back and order no position, as /reset_overload does."""
        self.resets += 1
        if self.fails:
            return False
        self.torque = True
        return True


def node_with(gripper, before_tick=lambda tick: None):
    """Return the part of a SkillsBase the hold uses; the loop ends after TICKS periods."""
    ticks, warnings = [0], []

    def sleep(_period, stop):
        """Count a period, run `before_tick` of the next one, and tell whether to end."""
        ticks[0] += 1
        before_tick(ticks[0])
        return stop.is_set() or ticks[0] >= TICKS

    logger = SimpleNamespace(info=lambda _text: None, warn=warnings.append)
    node = SimpleNamespace(
        gripper_reset_clis={'left': gripper.client(gripper.reset)},
        gripper_close_clis={'left': gripper.client(gripper.close)},
        _grip_hold={}, _wait_future=lambda future, _timeout: future, _sleep_robot=sleep,
        get_logger=lambda: logger, warnings=warnings)
    node._stop_grip_hold = lambda arm: SkillsBase._stop_grip_hold(node, arm)
    node._grip_hold_loop = lambda arm, stop: SkillsBase._grip_hold_loop(node, arm, stop)
    return node


@pytest.mark.parametrize('opened_before', range(1, TICKS))
def test_a_gripper_opened_by_somebody_else_stays_open(opened_before):
    """An open sent to the driver itself is not undone by any later tick of the hold."""
    gripper = Gripper()
    gripper.close()
    node = node_with(gripper, lambda tick: tick == opened_before and gripper.open())
    SkillsBase._grip_hold_loop(node, 'left', threading.Event())
    assert gripper.goal == 'open'
    assert gripper.resets == TICKS


def test_an_overloaded_gripper_grips_again():
    """Every overload is cleared at the next tick, and the fingers still go toward closed."""
    gripper = Gripper()
    gripper.close()
    seen = []

    def overload(_tick):
        """Note what the last tick left, then take the torque as an overload does."""
        seen.append((gripper.goal, gripper.torque))
        gripper.torque = False

    SkillsBase._grip_hold_loop(node_with(gripper, overload), 'left', threading.Event())
    assert seen == [('closed', True)] * TICKS


def test_a_failing_reset_is_said_once_and_tried_again():
    """A failed tick ends nothing and does not fill the log."""
    gripper = Gripper()
    gripper.fails = True
    node = node_with(gripper)
    SkillsBase._grip_hold_loop(node, 'left', threading.Event())
    assert gripper.resets == TICKS
    assert len(node.warnings) == 1


def test_a_driver_without_overloads_gets_no_hold():
    """Without a reset_overload service there is nothing to clear, and the log says so."""
    node = node_with(Gripper(serves_reset=False))
    SkillsBase._start_grip_hold(node, 'left')
    assert node._grip_hold == {}
    assert len(node.warnings) == 1


def test_a_hold_runs_on_its_own_until_it_is_stopped():
    """A started hold keeps ticking on its thread and ends when it is told to."""
    gripper = Gripper()
    node = node_with(gripper)
    ticked = threading.Event()

    def sleep(_period, stop):
        """Say that a tick has passed, then wait for the stop."""
        ticked.set()
        return stop.wait(5.0)

    node._sleep_robot = sleep
    SkillsBase._start_grip_hold(node, 'left')
    thread, _ = node._grip_hold['left']
    assert ticked.wait(5.0)
    SkillsBase._stop_grip_hold(node, 'left')
    assert not thread.is_alive() and node._grip_hold == {}
