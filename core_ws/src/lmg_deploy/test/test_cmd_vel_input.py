"""Test what marl_deploy_node walks on: /cmd_vel through its deadband and its staleness timeout.

    ROS_DOMAIN_ID=<not 0> python -m pytest test/test_cmd_vel_input.py

The VelocityInput tests need no ROS. The node tests run test_heartbeat_gate's rig (a real node on the
shipped H1-2 policy) and are skipped on domain 0, the real robots' bus.
"""

import os
import time

import numpy as np
import pytest
from geometry_msgs.msg import Twist

from lmg_deploy.velocity_input import VelocityInput
from test_heartbeat_gate import Rig

WALK = np.array([0.3, 0.0, 0.0])


def _twist(vx=0.0, vy=0.0, wz=0.0):
    """Return a /cmd_vel message."""
    msg = Twist()
    msg.linear.x, msg.linear.y, msg.angular.z = float(vx), float(vy), float(wz)
    return msg


def test_a_command_at_or_over_the_deadband_passes_unchanged():
    """A command whose norm reaches the deadband is the command to walk on."""
    gate = VelocityInput(timeout=0.5, deadband=0.05)
    np.testing.assert_array_equal(gate.receive(WALK, 0.0), WALK)
    np.testing.assert_array_equal(gate.receive([0.0, 0.0, 0.05], 0.0), [0.0, 0.0, 0.05])
    np.testing.assert_array_equal(gate.receive([0.03, -0.04, 0.0], 0.0), [0.03, -0.04, 0.0])


@pytest.mark.parametrize("cmd", [[0.04, 0.0, 0.0], [0.0, -0.03, 0.03], [0.0, 0.0, 0.0]])
def test_a_command_under_the_deadband_is_zero(cmd):
    """A residue too small to walk on is zero velocity, so the legs stand."""
    gate = VelocityInput(timeout=0.5, deadband=0.05)
    np.testing.assert_array_equal(gate.receive(cmd, 0.0), np.zeros(3))


def test_without_a_deadband_every_finite_command_passes():
    """A deadband of 0 changes no command."""
    gate = VelocityInput(timeout=0.5, deadband=0.0)
    np.testing.assert_array_equal(gate.receive([1e-4, 0.0, 0.0], 0.0), [1e-4, 0.0, 0.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_command_is_zero(bad):
    """SAFETY: a /cmd_vel with a non-finite value is zero velocity, never a command to walk on."""
    gate = VelocityInput(timeout=0.5, deadband=0.05)
    np.testing.assert_array_equal(gate.receive([0.2, bad, 0.0], 0.0), np.zeros(3))
    assert not gate.went_stale(10.0)


def test_the_last_command_goes_stale_once_after_the_timeout():
    """SAFETY: a walking command with no successor for the timeout is reported stale, once."""
    gate = VelocityInput(timeout=0.5, deadband=0.05)
    gate.receive(WALK, 10.0)
    assert not gate.went_stale(10.5)
    assert gate.went_stale(10.51)
    assert not gate.went_stale(11.0)


def test_a_streamed_command_never_goes_stale():
    """Each new message restarts the timeout, as a 10 Hz publisher does."""
    gate = VelocityInput(timeout=0.5, deadband=0.05)
    for k in range(20):
        gate.receive(WALK, 0.1 * k)
        assert not gate.went_stale(0.1 * k + 0.09)


@pytest.mark.parametrize("last", [[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]])
def test_a_zero_command_has_nothing_to_go_stale(last):
    """After a zero (or a deadbanded) command the robot already stands: nothing is reported."""
    gate = VelocityInput(timeout=0.5, deadband=0.05)
    gate.receive(WALK, 0.0)
    gate.receive(last, 0.1)
    assert not gate.went_stale(5.0)


def test_a_cleared_command_does_not_go_stale():
    """A caller that zeroed the command itself hears nothing more about it."""
    gate = VelocityInput(timeout=0.5, deadband=0.05)
    gate.receive(WALK, 0.0)
    gate.clear()
    assert not gate.went_stale(5.0)


@pytest.mark.parametrize("timeout, deadband", [(0.0, 0.05), (-1.0, 0.05), (np.nan, 0.05), (0.5, -0.01), (0.5, np.nan)])
def test_a_bad_limit_is_refused(timeout, deadband):
    """SAFETY: there is no way to turn the timeout off, and a negative or NaN limit is refused."""
    with pytest.raises(ValueError):
        VelocityInput(timeout=timeout, deadband=deadband)


@pytest.fixture
def rig():
    """Yield test_heartbeat_gate's Rig, skipped on domain 0 (the real robots' bus)."""
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        pytest.skip("publishes /lowstate and /safety/heartbeat: set ROS_DOMAIN_ID to a non-zero domain")
    r = Rig()
    try:
        yield r
    finally:
        r.close()


def test_the_node_walks_on_cmd_vel_and_stands_on_a_residue(rig):
    """The node hands the controller a /cmd_vel over its deadband, and zero for one under it."""
    node = rig.node
    node._on_cmd_vel(_twist(vx=0.3))
    np.testing.assert_allclose(node.controller.velocity_command(), WALK)
    node._on_cmd_vel(_twist(vx=0.04))
    np.testing.assert_array_equal(node.controller.velocity_command(), np.zeros(3))


def test_the_node_zeroes_a_cmd_vel_its_publisher_stopped_sending(rig):
    """SAFETY: with no new /cmd_vel for cmd_vel_timeout, the next tick zeroes the velocity command."""
    node = rig.node
    timeout = node.get_parameter("cmd_vel_timeout").value
    node._on_cmd_vel(_twist(vx=0.3))
    node._tick()
    np.testing.assert_allclose(node.controller.velocity_command(), WALK)
    time.sleep(timeout + 0.1)   # not spinning: no tick and no /cmd_vel in between
    node._tick()
    np.testing.assert_array_equal(node.controller.velocity_command(), np.zeros(3))
