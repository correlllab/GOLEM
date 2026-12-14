"""Test what marl_deploy_node walks on: the operator's /cmd_vel and Nav2's commands through their deadband, staleness
timeout and priority.

    ROS_DOMAIN_ID=<not 0> python -m pytest test/test_cmd_vel_input.py

The VelocityInput and VelocitySources tests need no ROS. The node tests run test_heartbeat_gate's rig (a real node on
the shipped H1-2 policy) and are skipped on domain 0, the real robots' bus.
"""

import os
import time

import numpy as np
import pytest
from geometry_msgs.msg import Twist

from lmg_deploy.velocity_input import VelocityInput, VelocitySources
from test_heartbeat_gate import Rig

WALK = np.array([0.3, 0.0, 0.0])
NAV = np.array([0.2, 0.0, 0.1])
OPERATOR, NAV_SOURCE = VelocitySources.OPERATOR, VelocitySources.NAV


def _twist(vx=0.0, vy=0.0, wz=0.0):
    """Return a /cmd_vel message."""
    msg = Twist()
    msg.linear.x, msg.linear.y, msg.angular.z = float(vx), float(vy), float(wz)
    return msg


def test_a_command_at_or_over_the_deadband_passes_unchanged():
    """A command whose norm reaches the deadband is the command to walk on."""
    gate = VelocityInput(deadband=0.05)
    np.testing.assert_array_equal(gate.receive(WALK), WALK)
    np.testing.assert_array_equal(gate.receive([0.0, 0.0, 0.05]), [0.0, 0.0, 0.05])
    np.testing.assert_array_equal(gate.receive([0.03, -0.04, 0.0]), [0.03, -0.04, 0.0])


@pytest.mark.parametrize("cmd", [[0.04, 0.0, 0.0], [0.0, -0.03, 0.03], [0.0, 0.0, 0.0]])
def test_a_command_under_the_deadband_is_zero(cmd):
    """A residue too small to walk on is zero velocity, so the legs stand."""
    np.testing.assert_array_equal(VelocityInput(deadband=0.05).receive(cmd), np.zeros(3))


def test_without_a_deadband_every_finite_command_passes():
    """A deadband of 0 changes no command."""
    np.testing.assert_array_equal(VelocityInput(deadband=0.0).receive([1e-4, 0.0, 0.0]), [1e-4, 0.0, 0.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_command_is_zero(bad):
    """SAFETY: a command with a non-finite value is zero velocity, never a command to walk on."""
    np.testing.assert_array_equal(VelocityInput(deadband=0.05).receive([0.2, bad, 0.0]), np.zeros(3))
    sources = VelocitySources(timeout=0.5, deadband=0.05)
    sources.receive(NAV_SOURCE, [0.2, bad, 0.0], 0.0)
    np.testing.assert_array_equal(sources.update(0.1)[0], np.zeros(3))


def test_the_last_command_goes_stale_after_the_timeout():
    """SAFETY: a walking command with no successor for the timeout is zero velocity, reported once."""
    sources = VelocitySources(timeout=0.5, deadband=0.05)
    sources.receive(OPERATOR, WALK, 10.0)
    cmd, note = sources.update(10.0)
    np.testing.assert_array_equal(cmd, WALK)
    assert note == OPERATOR
    np.testing.assert_array_equal(sources.update(10.5)[0], WALK)
    cmd, note = sources.update(10.51)
    np.testing.assert_array_equal(cmd, np.zeros(3))
    assert note == "none"
    assert sources.update(11.0)[1] is None


def test_a_streamed_command_never_goes_stale():
    """Each new message restarts the timeout, as a 10 Hz publisher does."""
    sources = VelocitySources(timeout=0.5, deadband=0.05)
    for k in range(20):
        sources.receive(OPERATOR, WALK, 0.1 * k)
        np.testing.assert_array_equal(sources.update(0.1 * k + 0.09)[0], WALK)


def test_a_live_operator_beats_a_nav2_tail():
    """SAFETY: while the operator's commands are live, Nav2's (its smoother's tail included) are not walked on,
    and a live operator zero stops the robot against a moving Nav2 command."""
    sources = VelocitySources(timeout=0.5, deadband=0.05)
    for k in range(10):   # 0.45 s of Nav2 at 20 Hz, the operator streaming at 10 Hz from 0.2 s
        t = 0.05 * k
        sources.receive(NAV_SOURCE, NAV, t)
        if k % 2 == 0 and t >= 0.2:
            sources.receive(OPERATOR, WALK, t)
        expect = WALK if t >= 0.2 else NAV
        np.testing.assert_array_equal(sources.update(t)[0], expect)
    sources.receive(OPERATOR, [0.0, 0.0, 0.0], 0.5)
    sources.receive(NAV_SOURCE, NAV, 0.55)
    np.testing.assert_array_equal(sources.update(0.55)[0], np.zeros(3))
    assert sources.source(0.55) == OPERATOR


def test_nav2_drives_only_while_the_operator_is_quiet():
    """Nav2's command is walked on once the operator's last command is older than the timeout, and the operator
    takes over again on its next command."""
    sources = VelocitySources(timeout=0.5, deadband=0.05)
    sources.receive(OPERATOR, WALK, 0.0)
    sources.receive(NAV_SOURCE, NAV, 0.4)
    np.testing.assert_array_equal(sources.update(0.4)[0], WALK)
    sources.receive(NAV_SOURCE, NAV, 0.55)
    cmd, note = sources.update(0.55)
    np.testing.assert_array_equal(cmd, NAV)
    assert note == NAV_SOURCE
    sources.receive(OPERATOR, WALK, 0.6)
    cmd, note = sources.update(0.6)
    np.testing.assert_array_equal(cmd, WALK)
    assert note == OPERATOR


def test_a_nav2_command_goes_stale_like_the_operators():
    """SAFETY: with the operator quiet, Nav2's last command is zero velocity once it is older than the timeout."""
    sources = VelocitySources(timeout=0.5, deadband=0.05)
    sources.receive(NAV_SOURCE, NAV, 0.0)
    np.testing.assert_array_equal(sources.update(0.5)[0], NAV)
    np.testing.assert_array_equal(sources.update(0.51)[0], np.zeros(3))


def test_cleared_commands_are_forgotten():
    """A caller that zeroed the command itself walks on neither input's earlier command."""
    sources = VelocitySources(timeout=0.5, deadband=0.05)
    sources.receive(OPERATOR, WALK, 0.0)
    sources.receive(NAV_SOURCE, NAV, 0.0)
    sources.clear()
    cmd, note = sources.update(0.1)
    np.testing.assert_array_equal(cmd, np.zeros(3))
    assert note is None and sources.source(0.1) is None


@pytest.mark.parametrize("timeout, deadband", [(0.0, 0.05), (-1.0, 0.05), (np.nan, 0.05), (0.5, -0.01), (0.5, np.nan)])
def test_a_bad_limit_is_refused(timeout, deadband):
    """SAFETY: there is no way to turn the timeout off, and a negative or NaN limit is refused."""
    with pytest.raises(ValueError):
        VelocitySources(timeout=timeout, deadband=deadband)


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


def test_the_node_prefers_the_operator_over_nav2(rig):
    """The node walks on Nav2's command alone, and on the operator's once one comes."""
    node = rig.node
    node._on_nav_cmd_vel(_twist(vx=0.2, wz=0.1))
    np.testing.assert_allclose(node.controller.velocity_command(), NAV)
    node._on_cmd_vel(_twist(vx=0.3))
    node._on_nav_cmd_vel(_twist(vx=0.2, wz=0.1))
    np.testing.assert_allclose(node.controller.velocity_command(), WALK)
