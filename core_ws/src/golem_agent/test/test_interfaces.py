"""Test the tables of what the agent can reach."""

from golem_agent.interfaces import actions, ROBOTS, services, streams
from golem_agent import node
from golem_skills import base
from golem_skills.skills import grasp
import pytest


def test_every_skill_is_listed():
    """Each of golem_skills' actions is there under its name, topic and type, as a motion."""
    for robot in ROBOTS:
        table = actions(robot)
        # golem_skills drops pick_place: a caller grasps, reads the result, then places
        assert 'pick_place' not in table
        for name, (kind, topic) in base.SKILL_ACTIONS.items():
            if name == 'pick_place':
                continue
            assert (table[name].kind, table[name].name, table[name].moves) == (kind, topic, True)


@pytest.mark.parametrize('robot', ROBOTS)
def test_no_low_level_or_operator_interface(robot):
    """No joint or velocity command, operator gate or simulator truth is within reach."""
    names = [s.topic for s in streams(robot).values()]
    names += [e.name for e in (*actions(robot).values(), *services(robot).values())]
    for word in ('lowcmd', 'cmd_vel', 'confirm', 'elastic_band', '/workspace/clear', '/sim/',
                 '/robocasa/success', '/robocasa/reward'):
        assert not [name for name in names if word in name]


def test_listens_to_golem_control():
    """The controller's state and policy come from golem_control's latched topics."""
    for robot in ROBOTS:
        table = streams(robot)
        assert table['control_state'].topic == '/control/state'
        assert table['control_policy'].topic == '/control/active_policy'
        assert table['control_state'].latched and table['control_policy'].latched


def test_g1_has_its_own_hands_and_one_camera():
    """The G1 gets the Dex3 services and the head camera, and no Magpie gripper or estop box."""
    assert 'left_hand_set_pose' in services('g1')
    assert not [n for n in (*services('g1'), *actions('g1')) if 'gripper' in n or 'deli' in n]
    assert not [n for n in streams('g1') if n.startswith(('left_hand_color', 'estop'))]
    assert 'left_gripper_open' in services('h12') and 'left_hand_color' in streams('h12')


def test_limits_are_the_skills():
    """The heartbeat timeout, the hand's step and an empty gripper are golem_skills' own."""
    assert node.HEARTBEAT_TIMEOUT_SEC == base.HEARTBEAT_TIMEOUT_SEC
    assert (node.HAND_STEP_MAX_M, node.HAND_STEP_MAX_RAD) == (
        base.DIRECT_GOAL_MAX_M, base.DIRECT_GOAL_MAX_RAD)
    assert grasp.grip_failure(node.GRIPPER_SHUT_MM) and grasp.grip_failure(node.GRIPPER_OPEN_MM)
    assert grasp.grip_failure(node.GRIPPER_SHUT_MM + 0.1) is None
    assert grasp.grip_failure(node.GRIPPER_OPEN_MM - 0.1) is None
