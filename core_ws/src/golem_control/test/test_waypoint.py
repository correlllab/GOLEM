"""Verify the command of whole-body policies that walk to poses, and that others are unchanged."""

import time

from golem_control.controllers.waypoint import check_waypoint, way_left, WaypointCommand
from golem_control.controllers.whole_body_export import check_export
import numpy as np
import pytest
from whole_body_harness import (
    Actor,
    make_controller,
    SharedSearch,
    shipped_cfg,
    state_at,
    term_slice,
    wait_for,
)

BLOCK = {'cap': 1.0, 'speed_gain': 2.0, 'turn_gain': 2.0, 'max_speed': 0.5,
         'max_turn_rate': 0.8, 'arrive_pos': 0.015, 'arrive_yaw': 0.04,
         'restart_pos': 0.05, 'restart_yaw': 0.12}
EPS, SHARE = 0.03, 1.0 - np.exp(-0.01 / 0.25)


def pose_policy(**overrides):
    """Return the changes that make the shipped export one of a policy that walks to poses."""
    cfg = shipped_cfg()

    def named(terms, name):
        """Return terms with the velocity command replaced by name."""
        return [name if term == 'velocity_commands' else term for term in terms]

    return {'waypoint': dict(BLOCK), 'command_filter_tau': 0.25,
            'legs_obs_terms': named(cfg['legs_obs_terms'], 'waypoint'),
            'arms_obs_terms': named(cfg['arms_obs_terms'], 'waypoint_velocity'), **overrides}


def seen(controller, actor, term):
    """Return what actor ('legs', 'arms') saw as term in the last step."""
    return controller.last_obs[actor][term_slice(controller.cfg, actor, term)]


def command():
    """Return a command with the training's numbers, standing."""
    return WaypointCommand(BLOCK, EPS, SHARE)


def test_way_left_is_in_the_heading_frame_with_an_unwrapped_turn():
    """A goal ahead in the world is beside a robot that looks left; a turn keeps its direction."""
    left = way_left(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, np.pi / 2]))
    np.testing.assert_allclose(left, [0.0, -1.0, -np.pi / 2], atol=1e-12)
    assert way_left(np.array([0, 0, 3.5]), np.zeros(3))[2] == np.pi


def test_a_far_goal_is_shown_at_the_cap_on_its_line():
    """A goal 5 m away is shown 1 m away in the same direction."""
    waypoint = command()
    waypoint.go_to(np.array([3.0, 4.0, 0.2]), np.zeros(3))
    np.testing.assert_allclose(waypoint.left, [0.6, 0.8, 0.2])
    np.testing.assert_allclose(waypoint.reference, [0.3, 0.4, 0.4])


def test_arrival_has_the_trainings_memory():
    """The robot arrives within 1.5 cm and 0.04 rad and walks again past 5 cm or 0.12 rad."""
    waypoint, goal = command(), np.zeros(3)
    states = []
    for x, yaw in ((0.2, 0), (0.02, 0), (0.01, 0.05), (0.01, 0.03), (0.04, 0.1), (0.06, 0),
                   (0.04, 0), (0.0, 0), (0.0, 0.13)):
        waypoint.go_to(goal, np.array([x, 0.0, yaw]))
        states.append(waypoint.arrived)
    assert states == [False, False, False, True, True, False, False, True, False]


def test_a_new_goal_is_walked_to_however_near():
    """A goal 3 cm away is no rest of the last one: the robot walks to it, after a stand too."""
    waypoint, here = command(), np.zeros(3)
    for goal in ((0.0, 0.0, 0.0), (0.03, 0.0, 0.0)):
        waypoint.go_to(np.array(goal), here)
    assert not waypoint.arrived
    waypoint.stand()
    waypoint.go_to(np.array([0.03, 0.0, 0.0]), here)
    assert not waypoint.arrived


def test_resume_sets_the_memory_for_any_next_goal():
    """A robot resumed as arrived stands 3 cm from a goal it has not seen, and then goes on."""
    waypoint = command()
    for arrived in (True, False):
        waypoint.resume(arrived)
        waypoint.go_to(np.array([0.03, 0.0, 0.0]), np.zeros(3))
        assert waypoint.arrived is arrived


def test_the_reference_never_asks_to_stand_before_the_goal():
    """With 2 cm left the speed is under the gait's gate, so a small turn keeps the gait going."""
    waypoint = command()
    waypoint.go_to(np.array([1.0, 0.0, 0.0]), np.zeros(3))
    for turn, sign in ((0.0, 1.0), (-0.01, -1.0)):
        waypoint.go_to(np.array([0.02, 0.0, turn]), np.zeros(3))
        np.testing.assert_allclose(waypoint.reference, [0.04, 0.0, sign * 2 * EPS])


@pytest.mark.parametrize('order', [
    (0.3, 0.0, 0.0), (0.0, -0.2, 0.0), (0.0, 0.0, 0.5), (0.1, 0.1, -0.2), (0.05, 0.0, 0.0)])
def test_a_velocity_gives_a_goal_that_asks_for_it(order):
    """A velocity puts the goal velocity / gain ahead, slow ones from standing included."""
    waypoint = command()
    waypoint.drive(np.array(order))
    np.testing.assert_allclose(waypoint.left, np.array(order) / 2.0)
    assert not waypoint.arrived
    np.testing.assert_allclose(waypoint.reference, order)


def test_a_velocity_over_the_trained_speed_keeps_its_direction():
    """A diagonal order is shortened to 0.5 m/s as a whole, the turn to 0.8 rad/s."""
    waypoint = command()
    waypoint.drive(np.array([0.9, 0.9, -2.0]))
    np.testing.assert_allclose(waypoint.reference, [0.5 / 2**0.5, 0.5 / 2**0.5, -0.8])


def test_low_pass_rises_slowly_and_falls_at_once():
    """The gait's velocity grows with its time constant and is never over the reference."""
    waypoint, slow = command(), np.zeros(3)
    waypoint.drive(np.array([0.4, 0.0, -0.4]))
    slow = waypoint.low_passed(slow)
    np.testing.assert_allclose(slow, SHARE * np.array([0.4, 0.0, -0.4]))
    waypoint.drive(np.array([0.1, 0.0, 0.0]))
    np.testing.assert_allclose(waypoint.low_passed(np.array([0.4, 0.0, -0.4])), [0.1, 0.0, 0.0])
    waypoint.stand()
    assert not waypoint.low_passed(np.array([0.4, 0.0, -0.4])).any()


@pytest.mark.parametrize('change', [
    {'cap': None}, {'cap': 0.0}, {'max_speed': float('nan')}, {'speed_gain': True},
    {'arrive_pos': 0.06}, {'arrive_yaw': 0.2}, {'surprise': 1.0}, {'speed_gain': 0.4},
    {'turn_gain': 0.2}])
def test_a_wrong_block_is_refused(change):
    """A block with a missing, unknown or senseless value is refused."""
    with pytest.raises(ValueError, match='waypoint'):
        check_waypoint({**BLOCK, **change})
    with pytest.raises(ValueError, match='waypoint'):
        check_waypoint({key: BLOCK[key] for key in list(BLOCK)[1:]})


def test_block_and_terms_must_come_together():
    """An export is refused when its block and what its actors see are of two kinds."""
    whole = pose_policy()
    check_export(shipped_cfg(**whole), 27, 12, 15)
    with pytest.raises(ValueError, match='without a waypoint block'):
        check_export(shipped_cfg(**{**whole, 'waypoint': None}), 27, 12, 15)
    for actor in ('legs', 'arms'):
        key = f'{actor}_obs_terms'
        with pytest.raises(ValueError, match=f'{key}: an export with a waypoint block'):
            check_export(shipped_cfg(**{**whole, key: shipped_cfg()[key]}), 27, 12, 15)


def test_each_actor_sees_its_part_of_a_velocity():
    """The legs see the way left at once, the arms the velocity, and the gait clock starts."""
    controller = make_controller(**pose_policy())
    state = state_at(controller.default)
    controller.reset(state)
    controller.step(state)
    assert not seen(controller, 'legs', 'waypoint').any()
    controller.set_velocity_command(0.2, 0.0, 0.1)
    for _ in range(30):
        controller.step(state)
        np.testing.assert_allclose(seen(controller, 'legs', 'waypoint'), [0.1, 0.0, 0.05])
        np.testing.assert_allclose(seen(controller, 'arms', 'waypoint_velocity'), [0.2, 0, 0.1])
    assert seen(controller, 'legs', 'gait_phase').any()
    controller.set_velocity_command(0.0, 0.0, 0.0)
    controller.step(state)
    for actor, term in (('legs', 'waypoint'), ('arms', 'waypoint_velocity')):
        assert not seen(controller, actor, term).any()
    np.testing.assert_allclose(seen(controller, 'legs', 'gait_phase_cos'), 1.0)


def test_set_waypoint_walks_to_a_pose_and_reset_forgets_it():
    """A goal shows the legs its way left; a reset stands still, and so does a zero velocity."""
    controller = make_controller(**pose_policy())
    state = state_at(controller.default)
    controller.reset(state)
    for forget in (lambda: controller.reset(state),
                   lambda: controller.set_velocity_command(0.0, 0.0, 0.0)):
        controller.set_waypoint((0.3, 0.0, 0.0), (0.1, 0.0, 0.0))
        controller.step(state)
        np.testing.assert_allclose(seen(controller, 'legs', 'waypoint'), [0.2, 0.0, 0.0])
        np.testing.assert_allclose(seen(controller, 'arms', 'waypoint_velocity'), [0.4, 0, 0])
        assert not controller.arrived
        forget()
        controller.step(state)
        assert controller.arrived
        assert not controller.gait_command.any()
        assert not seen(controller, 'legs', 'waypoint').any()


def test_set_waypoint_refuses_what_is_not_finite():
    """SAFETY: a pose that is no number stops the walk, and no old way left stays."""
    controller = make_controller(**pose_policy())
    state = state_at(controller.default)
    controller.reset(state)
    for goal, pose in (((np.nan, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, np.inf, 0)), ((0, 0), (0, 0))):
        controller.set_waypoint((1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        with pytest.raises(ValueError, match='finite'):
            controller.set_waypoint(goal, pose)
        controller.step(state)
        assert controller.arrived
        assert not seen(controller, 'legs', 'waypoint').any()


def test_a_velocity_policy_takes_no_waypoint():
    """The shipped policy refuses a waypoint and sees its low-passed velocity."""
    legs = Actor(np.zeros(12))
    controller = make_controller(legs)
    controller.reset(state_at(controller.default))
    with pytest.raises(ValueError, match='follows velocities'):
        controller.set_waypoint(np.zeros(3), np.zeros(3))
    controller.set_velocity_command(0.3, 0.0, 0.0)
    controller.step(state_at(controller.default))
    share = 1.0 - np.exp(-controller.dt / controller.command_filter_tau)
    for actor in ('legs', 'arms'):
        np.testing.assert_allclose(seen(controller, actor, 'velocity_commands'),
                                   [0.3 * share, 0.0, 0.0])


def test_operator_and_nav2_drive_a_pose_policy_with_velocities(whole_body):
    """SAFETY: both topics walk it as they walk others, the operator first; silence stands it."""
    rig = whole_body(make_controller(make_search=SharedSearch, **pose_policy()))
    rig.engage()
    assert not rig.seen('waypoint').any()
    time.sleep(0.6)   # the topics count after a silence
    rig.walk[rig.nav_cmd_vel] = 0.2
    assert wait_for(lambda: abs(rig.seen('waypoint')[0, 0] - 0.1) < 1e-6, 4.0)
    rig.walk[rig.cmd_vel] = -0.3
    assert wait_for(lambda: abs(rig.seen('waypoint')[0, 0] + 0.15) < 1e-6, 4.0)
    rig.walk[rig.cmd_vel] = 0.0
    assert wait_for(lambda: not rig.seen('waypoint').any(), 4.0)
    rig.walk[rig.cmd_vel] = 0.3
    assert wait_for(lambda: rig.seen('waypoint').any(), 4.0)
    rig.walk.clear()
    assert wait_for(lambda: not rig.seen('waypoint').any(), 4.0)
    assert not wait_for(lambda: rig.seen('waypoint').any(), 1.0), 'it walks again by itself'
