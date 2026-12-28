"""
Test how whole_body_control_node starts, stops and stays silent, over its topics only.

Ported from lmg_deploy's test_heartbeat_gate.py, test_cmd_vel_input.py and test_arm_guard.py.
whole_body_harness.Rig plays the robot and golem_safety's heartbeat; the actors are stand-ins.
"""

import gc
import math
import time
import weakref

import numpy as np
import pytest
from whole_body_harness import Actor, make_controller, Result, SharedSearch, UPPER, wait_for

from golem_control.ik.goal_search import SearchResult
from golem_control.model.profile import load_profile

LOWSTATE_TIMEOUT_S = 0.1     # s: no command on an older /lowstate
MARGIN_S = 0.04              # s for a message under way
SETTLE_S = load_profile('h12').grasp_tolerance.settle_s
# rad and rad/s: the H1-2's upper body 0.2 s before its right wrist met its head, torso, left
# and right arm
APPROACH_Q = [-0.761, -0.761, 0.039, 0.612, -0.428, 0.846, -0.014, 0.122,
              -0.189, -2.318, -0.626, -0.381, 2.022, -0.311, -0.174]
APPROACH_DQ = [-0.624, -0.909, 0.372, 0.614, -0.692, 0.876, -0.819, 0.164,
               -0.199, -2.145, -0.723, -0.591, 2.218, -0.178, -0.133]


def shifted_goal(rig, arm, shift):
    """Return arm's grasp pose at the rig's joints moved by shift (m, pelvis frame)."""
    pos, quat = rig.grasp_pose(arm)
    return pos + np.array(shift), quat


def outcome(future, timeout):
    """Return the result behind a goal's future within timeout (s)."""
    assert wait_for(future.done, timeout), 'the goal never ended'
    return future.result().result


# -- the start: heartbeat, pre-pose, confirm -----------------------------------------------

def test_silent_until_the_first_heartbeat_then_from_the_pose_at_the_beat(whole_body):
    """SAFETY: nothing is sent before golem_safety beats; the ramp starts where the robot is."""
    rig = whole_body(prepose_ramp_s=5.0)
    time.sleep(0.6)
    assert not rig.lower and not rig.upper
    assert rig.states[-1] == 'waiting_heartbeat'
    rig.q[0] += 0.3
    time.sleep(0.2)
    assert not rig.lower and not rig.upper
    rig.beating = True
    assert wait_for(lambda: rig.lower and rig.upper, 3.0)
    assert rig.lower[0].msg.motor_cmd[0].q == pytest.approx(rig.q[0], abs=1e-3)
    assert rig.lower[0].msg.mode_machine == rig.upper[0].msg.mode_machine == 6


def test_a_confirm_before_the_pre_pose_is_held_is_refused_and_forgotten(whole_body):
    """SAFETY: a confirm before the beat or on the ramp engages nothing, then or later."""
    rig = whole_body(prepose_ramp_s=1.0)
    assert not rig.confirm()[0]
    rig.beating = True
    assert rig.reaches('prepose')
    assert not rig.confirm()[0]
    assert rig.reaches('waiting_confirm')
    time.sleep(0.5)
    assert rig.states[-1] == 'waiting_confirm' and not rig.engaged
    assert rig.confirm()[0]
    assert wait_for(lambda: rig.engaged, 2.0)


def test_a_joint_out_of_place_is_never_taken_over(whole_body):
    """SAFETY: with a joint past its range the node holds the pre-pose and refuses."""
    rig = whole_body()
    rig.q[4] -= 0.33           # left_ankle_pitch_joint: -0.3 to 0.15 rad is in place
    rig.beating = True
    assert rig.reaches('not_settled')
    taken, _ = rig.confirm()
    assert not taken
    assert rig.sent_during(0.5), 'it must go on holding'
    assert rig.lower[-1].msg.motor_cmd[4].q == pytest.approx(rig.ctrl.default[4], abs=1e-6)
    rig.q[4] += 0.05           # -0.28 rad: a loaded ankle as the policy trained with
    assert rig.reaches('waiting_confirm')
    rig.q[4] -= 0.05
    assert rig.reaches('not_settled')
    assert not rig.confirm()[0] and not rig.engaged


def test_the_pre_pose_is_slow_unless_told_otherwise(whole_body):
    """SAFETY: started without its launch file the node ramps for 6 s, at most .25 rad/s."""
    rig = whole_body(prepose_ramp_s=None)
    assert rig.node.get_parameter('prepose_ramp_s').value == 6.0
    assert rig.node.get_parameter('prepose_max_vel').value == 0.25


def test_no_joint_target_is_faster_than_the_limit_on_the_ramp(whole_body):
    """SAFETY: the ramp grows with the way, so that its fastest moment keeps prepose_max_vel."""
    rig = whole_body(prepose_ramp_s=0.05, prepose_max_vel=0.25)
    rig.q[3] += 0.4
    rig.beating = True
    assert wait_for(lambda: rig.lower and abs(
        rig.lower[-1].msg.motor_cmd[3].q - rig.ctrl.default[3]) < 1e-6, 6.0)
    targets = np.array([c.msg.motor_cmd[3].q for c in rig.lower])
    fastest = np.abs(np.diff(targets)).max() / rig.ctrl.dt
    assert 0.2 < fastest < 0.26


# -- the torso IMU -------------------------------------------------------------------------

def test_a_simulators_calibration_is_refused_on_the_robots_domain():
    """SAFETY: h12_sim removes no offset, so it is refused on domain 0 and only there."""
    from golem_control.ros.whole_body_node import check_calibration_key
    check_calibration_key('h12', 0)
    check_calibration_key('h12_sim', 1)
    with pytest.raises(ValueError, match='h12_sim'):
        check_calibration_key('h12_sim', 0)


@pytest.mark.parametrize('pitch_deg, warned', [(0.0, False), (2.0, True)])
def test_a_tilt_unlike_the_soles_is_warned_about_once(whole_body, monkeypatch, pitch_deg, warned):
    """SAFETY: standing still on both feet, an IMU more than 1 deg off the soles is reported."""
    from golem_control.ros import whole_body_node as module
    monkeypatch.setattr(module, 'TILT_CHECK_HOLD_S', 0.3)
    rig = whole_body()
    ankle = rig.ctrl.default[[1, 3, 4]].sum()     # rad: the soles' pitch in the pelvis
    half = 0.5 * (math.radians(pitch_deg) - ankle)
    rig.quat = [math.cos(half), 0.0, math.sin(half), 0.0]
    rig.engage()
    time.sleep(0.6)
    lines = [line for line in rig.log if line.startswith('IMU tilt')]
    assert not lines, 'the knees carry nothing yet'
    rig.tau[[3, 9]] = -20.0
    assert wait_for(lambda: any(line.startswith('IMU tilt') for line in rig.log), 3.0)
    time.sleep(0.6)
    lines = [line for line in rig.log if line.startswith('IMU tilt')]
    assert len(lines) == 1 and ('more than 1 deg' in lines[0]) is warned, lines


# -- the heartbeat ------------------------------------------------------------------------

@pytest.mark.parametrize('how', ['false', 'silent'])
@pytest.mark.parametrize('phase', ['pre-pose', 'engaged'])
def test_a_lost_heartbeat_silences_the_node_for_good(whole_body, how, phase):
    """SAFETY: after a false beat, or none for over 0.5 s, nothing is sent until a restart."""
    rig = whole_body()
    rig.hold() if phase == 'pre-pose' else rig.engage()
    if how == 'false':
        rig.false_beat()
    else:
        rig.beating = False
        time.sleep(0.6)
    time.sleep(0.3)
    rig.beating = True
    assert not rig.sent_during(0.6)
    assert rig.states[-1].startswith('fault')
    assert not rig.confirm()[0]
    assert not rig.sent_during(0.3) and rig.alive()


# -- point 4: numbers that are none --------------------------------------------------------

@pytest.mark.parametrize('what', ['q', 'dq', 'quat', 'gyro', 'legs', 'arms'])
def test_a_non_finite_number_silences_the_node(whole_body, what):
    """SAFETY: a NaN measured, observed or asked for is never sent; the node lives, silent."""
    legs, arms = Actor(np.zeros(12)), Actor(np.zeros(15))
    rig = whole_body(make_controller(legs=legs, arms=arms, make_search=SharedSearch))
    rig.engage()
    if what in ('legs', 'arms'):
        {'legs': legs, 'arms': arms}[what].out = np.full(12 if what == 'legs' else 15, np.nan)
    elif what == 'quat':
        rig.quat = [math.nan] * 4
    else:
        getattr(rig, what)[1] = math.nan
    time.sleep(0.4)
    sent = rig.sent_during(0.4)
    assert all(c.finite(rig.LEGS) for c in rig.lower) and all(c.finite(UPPER) for c in rig.upper)
    assert rig.alive(), f'the node died: {rig.error!r}'
    assert not sent
    assert rig.states[-1].startswith('fault')


def test_an_imu_that_reports_zeros_does_not_end_the_node(whole_body):
    """SAFETY: an all-zero quaternion sends nothing non-finite and does not end the process."""
    rig = whole_body()
    rig.engage()
    rig.quat = [0.0] * 4
    time.sleep(0.5)
    assert rig.alive(), f'the node died: {rig.error!r}'
    assert all(c.finite(rig.LEGS) for c in rig.lower) and all(c.finite(UPPER) for c in rig.upper)


def test_a_non_finite_start_pose_is_never_sent(whole_body):
    """SAFETY: a NaN joint at the first beat does not reach a command."""
    rig = whole_body()
    rig.q[3] = math.nan
    time.sleep(0.1)
    rig.beating = True
    time.sleep(0.6)
    assert all(c.finite(rig.LEGS) for c in rig.lower) and all(c.finite(UPPER) for c in rig.upper)
    assert rig.alive()


# -- point 5: an old /lowstate -------------------------------------------------------------

@pytest.mark.parametrize('phase', ['pre-pose', 'engaged'])
def test_an_old_state_sends_nothing_and_goes_on_when_it_returns(whole_body, phase):
    """SAFETY: no command on a /lowstate over 0.1 s old, and no latch: a gap is not a fault."""
    rig = whole_body()
    rig.hold() if phase == 'pre-pose' else rig.engage()
    rig.stated = False
    stopped = time.monotonic()
    time.sleep(0.7)
    late = [c.t - stopped for c in rig.lower if c.t > stopped + LOWSTATE_TIMEOUT_S + MARGIN_S]
    rig.stated = True
    time.sleep(0.3)
    back = rig.sent_during(0.3)
    assert not late, f'sent up to {max(late):.2f} s after the last /lowstate'
    assert back, f'silent after the state came back: {rig.states[-1]}'
    assert not rig.states[-1].startswith('fault')


def test_an_arm_goal_ends_when_the_state_stays_away(whole_body):
    """SAFETY: a goal fails once /lowstate is over 1 s old, and not at a short gap."""
    rig = whole_body()
    rig.engage()
    _, result = rig.send_goal(0, *shifted_goal(rig, 0, [0.2, 0.0, 0.2]), timeout=20.0)
    time.sleep(0.2)
    rig.stated = False
    time.sleep(0.5)
    ended_early = result.done()
    assert outcome(result, 1.5).outcome == Result.FAILED
    assert not ended_early, 'ended at a gap of 0.5 s'
    rig.stated = True
    time.sleep(0.3)
    assert rig.sent_during(0.3)


# -- point 2: the tick ---------------------------------------------------------------------

def test_a_goal_out_of_reach_does_not_hold_up_the_legs(whole_body):
    """SAFETY: a solve that does not converge leaves no gap in the legs' commands."""
    rig = whole_body()
    rig.engage()
    time.sleep(0.3)
    first = len(rig.lower)
    rig.send_goal(0, *shifted_goal(rig, 0, [1.5, 0.0, 0.0]))
    time.sleep(1.5)
    gaps = np.diff([c.t for c in rig.lower[first:]] + [time.monotonic()])
    assert gaps.max() < 0.1, f'{gaps.max():.2f} s without a command'


def test_a_goal_out_of_reach_while_walking_ends_and_the_next_one_works(whole_body):
    """SAFETY: the legs walk through a goal out of reach, which fails; the next is reached."""
    rig = whole_body()
    rig.engage()
    time.sleep(0.6)
    rig.walk[rig.cmd_vel] = 0.3
    assert wait_for(lambda: rig.seen('velocity_commands')[0, 0] > 0.27, 4.0)
    rig.follow = True
    first = len(rig.lower)
    sent = time.monotonic()
    _, far = rig.send_goal(0, *shifted_goal(rig, 0, [1.5, 0.0, 0.0]), timeout=20.0)
    result = outcome(far, 20.0)
    assert result.outcome == Result.REFUSED and 'out of reach' in result.message, result.message
    _, near = rig.send_goal(0, *shifted_goal(rig, 0, [0.0, 0.0, 0.04]), timeout=10.0)
    result = outcome(near, 12.0)
    assert result.outcome == Result.REACHED, result.message
    times = [c.t for c in rig.lower[first:]]
    assert max(np.diff([sent, *times, time.monotonic()])) < LOWSTATE_TIMEOUT_S
    assert rig.states[-1] == 'engaged'
    assert rig.seen('velocity_commands')[0, 0] > 0.27


# -- point 11: an arm solve that fails -----------------------------------------------------

def test_a_goal_without_an_ik_solution_fails_and_the_legs_go_on(whole_body):
    """SAFETY: a QP without a solution ends the arm goal alone; the next goal works."""
    rig = whole_body()
    rig.engage()
    rig.follow = True
    time.sleep(0.3)
    first = len(rig.lower)
    sent = time.monotonic()
    poll = rig.ctrl.search.poll
    rig.ctrl.search.poll = lambda: poll() and SearchResult(None, 'NoSolutionFound')
    _, failed = rig.send_goal(0, *shifted_goal(rig, 0, [0.1, 0.0, 0.1]), timeout=10.0)
    result = outcome(failed, 5.0)
    rig.ctrl.search.poll = poll
    assert result.outcome == Result.REFUSED and 'NoSolutionFound' in result.message, result.message
    ended = rig.upper[-1].q(UPPER)
    time.sleep(1.0)      # to brake
    held = rig.upper[-1].q(UPPER)
    np.testing.assert_allclose(held, ended, atol=0.1)
    time.sleep(0.5)
    np.testing.assert_allclose(rig.upper[-1].q(UPPER), held, atol=0.005)
    _, near = rig.send_goal(0, *shifted_goal(rig, 0, [0.0, 0.0, 0.04]), timeout=10.0)
    result = outcome(near, 12.0)
    assert result.outcome == Result.REACHED, result.message
    times = [c.t for c in rig.lower[first:]]
    assert max(np.diff([sent, *times, time.monotonic()])) < LOWSTATE_TIMEOUT_S
    assert rig.states[-1] == 'engaged'


# -- point 7: the clock of the gait --------------------------------------------------------

def test_the_gait_follows_real_time_and_each_step_uses_a_new_state(whole_body):
    """SAFETY: steps that are all late neither slow the gait nor reuse the last /lowstate."""
    starts = []

    def slow(_):
        """Take 14 ms, more than the 10 ms period."""
        starts.append(time.monotonic())
        time.sleep(0.014)
        return np.zeros(12)

    rig = whole_body(make_controller(legs=Actor(slow), make_search=SharedSearch))
    rig.engage()
    rig.mark = 26
    time.sleep(0.6)
    rig.walk[rig.cmd_vel] = 0.3
    time.sleep(1.0)
    first = len(starts)
    time.sleep(2.0)
    steps = len(starts) - first - 1
    sines, cosines = rig.seen('gait_phase', steps), rig.seen('gait_phase_cos', steps)
    phase = np.unwrap(np.arctan2(sines[:, 0], cosines[:, 0])) / (2.0 * np.pi)
    states = rig.seen('joint_vel', steps)[:, 26]
    elapsed = starts[-1] - starts[-steps]
    walked = (phase[-1] - phase[0]) * rig.ctrl.gait_period
    assert np.all(np.diff(states) > 0), 'a step reused the last /lowstate'
    assert walked == pytest.approx(elapsed, abs=0.06)


def test_ticks_that_all_come_late_leave_the_inputs_heard(whole_body):
    """SAFETY: late ticks starve neither the heartbeat, true or false, nor the operator."""
    def slow(_):
        """Take 14 ms, more than the 10 ms period."""
        time.sleep(0.014)
        return np.zeros(12)

    rig = whole_body(make_controller(legs=Actor(slow), make_search=SharedSearch))
    rig.engage()
    time.sleep(0.6)
    rig.walk[rig.cmd_vel] = 0.3
    assert wait_for(lambda: rig.seen('velocity_commands')[0, 0] > 0.27, 4.0)
    time.sleep(1.5)
    assert rig.states[-1] == 'engaged'
    rig.false_beat()
    assert rig.reaches('faulted', 0.3)
    time.sleep(MARGIN_S)
    assert not rig.sent_during(0.3)


def test_the_tick_times_are_logged(whole_body, monkeypatch):
    """The node says how long its ticks take, those that search a goal apart."""
    from golem_control.ros import whole_body_node as module
    monkeypatch.setattr(module, 'TICK_REPORT_S', 0.5)
    rig = whole_body()
    rig.engage()
    time.sleep(0.6)
    rig.send_goal(0, *shifted_goal(rig, 0, [1.5, 0.0, 0.0]))
    for name in ('control ticks: ', 'ticks searching an arm goal: '):
        assert wait_for(lambda: any(line.startswith(name) for line in rig.log), 3.0), rig.log


# -- point 16: garbage collection ----------------------------------------------------------

def test_the_start_is_left_out_of_later_garbage_collections(monkeypatch):
    """SAFETY: before the first tick the start's garbage is gone and its objects are frozen."""
    from golem_control.ros import whole_body_node as module
    seen = {}

    class Loaded:
        """Stand in for the node: many objects and one reference cycle."""

        def __init__(self):
            """Make the objects."""
            self.kept = [[i] for i in range(100000)]
            cycle = Garbage()
            cycle.itself = cycle
            seen['cycle'] = weakref.ref(cycle)

        def shutdown(self):
            """Do nothing."""

        destroy_node = shutdown

    class Garbage:
        """Hold a reference to itself."""

    class Executor:
        """Look at the collector where the node would run."""

        def spin(self):
            """Record what the collector holds."""
            seen['gone'], seen['frozen'] = seen['cycle']() is None, gc.get_freeze_count()

        def shutdown(self):
            """Do nothing."""

    monkeypatch.setattr(module, 'WholeBodyControlNode', Loaded)
    monkeypatch.setattr(module, 'make_executor', lambda node: Executor())
    monkeypatch.setattr(module, 'never_wait_for_terminal', lambda: None)
    monkeypatch.setattr(module.rclpy, 'init', lambda args=None: None)
    monkeypatch.setattr(module.rclpy, 'try_shutdown', lambda: None)
    gc.disable()
    try:
        assert module.main() == 0
    finally:
        gc.unfreeze()
        gc.enable()
    assert seen['gone']
    assert seen['frozen'] > 100000


# -- the velocity command ------------------------------------------------------------------

def test_an_operator_command_goes_before_nav2s(whole_body):
    """SAFETY: the robot walks on Nav2's command alone, on the operator's once one comes."""
    rig = whole_body()
    rig.engage()
    time.sleep(0.6)
    rig.walk[rig.nav_cmd_vel] = 0.2
    assert wait_for(lambda: rig.seen('velocity_commands')[0, 0] > 0.18, 4.0)
    rig.walk[rig.cmd_vel] = -0.3
    assert wait_for(lambda: rig.seen('velocity_commands')[0, 0] < -0.27, 5.0)


def test_a_command_that_is_no_longer_sent_is_zeroed(whole_body):
    """SAFETY: 0.5 s after the last velocity command the robot stands; a residue is zero."""
    rig = whole_body()
    rig.engage()
    time.sleep(0.6)
    rig.walk[rig.cmd_vel] = 0.3
    assert wait_for(lambda: rig.seen('velocity_commands')[0, 0] > 0.27, 4.0)
    rig.walk.clear()
    assert wait_for(lambda: abs(rig.seen('velocity_commands')[0, 0]) < 0.01, 4.0)
    rig.walk[rig.cmd_vel] = 0.04      # under the deadband
    time.sleep(1.5)
    assert abs(rig.seen('velocity_commands')[0, 0]) < 0.01


@pytest.mark.parametrize('topic', ['cmd_vel', 'nav_cmd_vel'])
def test_a_velocity_held_through_the_confirm_does_not_walk_the_robot(whole_body, topic):
    """SAFETY: an input streaming at the engage counts only after a zero or a silence."""
    rig = whole_body()
    publisher = getattr(rig, topic)
    rig.walk[publisher] = 0.3
    rig.engage()
    time.sleep(1.5)
    assert np.all(rig.seen('velocity_commands', len(rig.ctrl.legs_net.inputs)) == 0.0)
    rig.walk.clear()
    time.sleep(0.7)
    rig.walk[publisher] = 0.3
    assert wait_for(lambda: rig.seen('velocity_commands')[0, 0] > 0.27, 4.0)


# -- the arm goals: points 8 and 15 --------------------------------------------------------

def test_a_goal_before_the_engage_is_refused(whole_body):
    """SAFETY: a goal fails with the reason while the policy is not engaged, moving nothing."""
    rig = whole_body()
    rig.hold()
    _, result = rig.send_goal(0, *shifted_goal(rig, 0, [0.1, 0.0, 0.1]))
    end = outcome(result, 3.0)
    assert end.outcome == Result.FAILED and 'engage' in end.message
    np.testing.assert_allclose(rig.upper[-1].q(UPPER), rig.ctrl.default[UPPER], atol=1e-6)


# -- points 13 and 14: the torso IMU -------------------------------------------------------


# -- the arm guard and the end of a goal ---------------------------------------------------

def test_the_arm_guard_stops_the_arms_and_the_legs_go_on(whole_body):
    """SAFETY: an arm about to touch the head is held, its goal ends with `arm guard: `."""
    rig = whole_body()
    rig.engage()
    _, result = rig.send_goal(1, *shifted_goal(rig, 1, [0.2, 0.0, 0.2]), timeout=20.0)
    time.sleep(0.2)
    rig.q[UPPER], rig.dq[UPPER] = APPROACH_Q, APPROACH_DQ
    end = outcome(result, 1.0)
    assert end.outcome == Result.FAILED and end.message.startswith('arm guard: '), end.message
    rig.dq[UPPER] = 0.0
    time.sleep(0.5)
    assert rig.sent_during(0.3)
    # the measured joints and the gravity offset, at most
    assert np.abs(rig.upper[-1].q(UPPER) - APPROACH_Q).max() < 0.15


def test_a_hand_20_mm_off_has_not_reached_its_goal(whole_body):
    """Reached means within 15 mm and 0.1 rad, as the skills count on (point 15)."""
    rig = whole_body()
    rig.engage()
    _, result = rig.send_goal(0, *shifted_goal(rig, 0, [0.0, 0.0, 0.02]), timeout=1.5)
    assert outcome(result, 4.0).outcome == Result.NOT_REACHED


def test_a_reached_goal_has_been_held_for_the_settling_time(whole_body):
    """A hand that only swings through its goal has not reached it (point 15)."""
    rig = whole_body()
    rig.engage()
    sent = time.monotonic()
    _, result = rig.send_goal(0, *shifted_goal(rig, 0, [0.0, 0.0, 0.0]))
    assert outcome(result, 4.0).outcome == Result.REACHED
    assert time.monotonic() - sent >= SETTLE_S


@pytest.mark.parametrize('how', ['cancel', 'timeout'])
def test_a_canceled_or_late_goal_stops_the_arm_where_it_is_measured(whole_body, how):
    """SAFETY: a hand something holds back is no longer pushed on after a cancel or timeout."""
    rig = whole_body()
    rig.engage()
    pose = shifted_goal(rig, 0, [0.15, 0.0, 0.15])
    handle, result = rig.send_goal(0, *pose, timeout=20.0 if how == 'cancel' else 1.5)
    time.sleep(1.5)                   # the joints do not follow: the arm is blocked
    if how == 'cancel':
        handle.cancel_goal_async()
    want = Result.CANCELED if how == 'cancel' else Result.NOT_REACHED
    assert outcome(result, 3.0).outcome == want
    time.sleep(0.5)
    # the measured joints and the gravity offset, at most; the right arm keeps its command
    stopped = slice(12, 20)           # the torso and the left arm
    assert np.abs(rig.upper[-1].q(stopped) - rig.q[stopped]).max() < 0.1
