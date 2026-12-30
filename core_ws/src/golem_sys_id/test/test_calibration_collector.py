"""
Test the hand calibration's ROS node: its refusals, watchdogs, goals and looks.

SAFETY: calibration_robot sets the ROS domain to 61, localhost only.
"""

from importlib.util import find_spec
import math
import os
import pty
import re
import subprocess
import sys
import threading
import time

from calibration_robot import (  # sets the ROS domain; keep it before rclpy
    CAMERA, CAMERAS, CONFIG, JOINTS, OPTICAL, pose, Result, Rig, T_MOUNT_OPTICAL, World)
from golem_sys_id.hand_calibration import collector
from golem_sys_id.hand_calibration.collector import (
    checked_domain, HeartbeatWatch, JointHistory, Operator, outcome_of, Refused, Settled,
    StateWatch)
from golem_sys_id.hand_calibration.reach import board_scene, translation
from golem_sys_id.hand_calibration.session import (
    FAILED, GO, NOT_REACHED, ODOM_FROZEN, ODOM_NONE, ODOM_OK, REACHED, REFUSED, SKIP, STOP,
    Stop, STOPPED, Watch)
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from std_msgs.msg import String


# -- without a robot ------------------------------------------------------------------

BOARD = ('--cols', '8', '--rows', '5', '--square-mm', '40', '--config', CONFIG)


@pytest.mark.parametrize('text', [None, '', '0', '00', '000', '0x0', '01', ' 1', '-1', '+1', '233',
                                  '1.0', 'one', '1\n0'])
def test_the_real_robots_domain_is_refused(text):
    """SAFETY: domain 0, unset, and whatever could be read as 0 do not pass."""
    with pytest.raises(Refused, match='Domain 0 is the real robot'):
        checked_domain(text)


def test_a_simulators_domain_passes():
    """Every simulator domain is accepted."""
    assert [checked_domain(str(n)) for n in (1, 61, 232)] == [1, 61, 232]


def test_the_real_robots_domain_passes_only_with_its_option():
    """SAFETY: --real-robot lets a plain 0 through, and nothing that merely means 0."""
    assert checked_domain('0', real_robot=True) == 0
    assert checked_domain('62', real_robot=True) == 62
    for text in (None, '', '00', '0x0', ' 0', '0\n', '-0', '233'):
        with pytest.raises(Refused, match='Domain 0 is the real robot'):
            checked_domain(text, real_robot=True)


@pytest.mark.parametrize('more, words', [
    (['--real-robot', '--auto'], 'neither --auto nor --move-board'),
    (['--real-robot', '--move-board'], 'neither --auto nor --move-board'),
    (['--real'], 'unrecognized arguments: --real')])
def test_the_real_robots_option_is_whole_and_alone(more, words, capsys):
    """SAFETY: it goes with no option that moves unasked or needs a person near, nor in part."""
    with pytest.raises(SystemExit):
        collector.parse_arguments([*BOARD, '--no-surface', *more])
    assert words in capsys.readouterr().err


def test_one_fault_ends_a_run_on_the_real_robot():
    """SAFETY: the option sets the limit of failed goals to one."""
    limits = [collector.make_settings(collector.parse_arguments(
        [*BOARD, '--no-surface', *more])).limits.faults_in_a_row
        for more in ([], ['--real-robot'])]
    assert limits == [3, 1]


@pytest.mark.parametrize('domain, stdin, more, words', [
    ('0', 'terminal', [], 'Domain 0 is the real robot'),
    ('0', 'null', ['--real-robot'], 'no move could be confirmed'),
    ('61', 'null', [], 'no move could be confirmed'),
    ('61', 'null', ['--auto', '--move-board'], 'the board was moved to the other hand'),
    ('61', 'null', ['--move-board'], 'the board was moved to the other hand')])
def test_the_program_refuses_before_it_makes_a_node(domain, stdin, more, words):
    """SAFETY: with domain 0, or nobody to confirm what has to be, it exits 2 without ROS."""
    code = ('import rclpy, sys\n'
            'rclpy.init = lambda *a, **k: sys.exit("made a context")\n'
            'from golem_sys_id.hand_calibration.collector import main\n'
            f'main(["--cols", "8", "--rows", "5", "--square-mm", "10", *{more}])\n')
    ends = pty.openpty() if stdin == 'terminal' else ()
    try:
        done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                              stdin=ends[1] if ends else subprocess.DEVNULL, timeout=60,
                              env=dict(os.environ, ROS_DOMAIN_ID=domain))
    finally:
        for end in ends:
            os.close(end)
    assert done.returncode == 2 and words in done.stdout, done.stderr


@pytest.mark.parametrize('more', [
    ['--auto'], ['--auto', '--move-board', '--arms', 'left']])
def test_without_a_board_to_move_auto_needs_no_terminal(more):
    """With a board that stays, or one arm, nothing is left to confirm: it goes on to ROS."""
    code = ('import rclpy, sys\n'
            'rclpy.init = lambda *a, **k: sys.exit("made a context")\n'
            'from golem_sys_id.hand_calibration.collector import main\n'
            'main(["--cols", "8", "--rows", "5", "--square-mm", "10", "--no-surface", '
            f'"--out", "/tmp", "--config", {CONFIG!r}, *{more}])\n')
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, timeout=60, env=dict(os.environ))
    assert 'made a context' in done.stderr, done.stdout + done.stderr


@pytest.mark.parametrize('surface, words', [
    ([], 'not known whether a table'),
    (['--surface-extent-mm=400'], 'not known whether a table'),
    (['--surface-below-mm=250'], 'needs scene.surface_extent_m'),
    *[([f'--surface-below-mm={below}', '--surface-extent-mm=900'], 'surface_below_m must be')
      for below in ('nan', 'inf', '-100', '250000')],
    *[(['--surface-below-mm=250', f'--surface-extent-mm={extent}'], 'surface_extent_m must be')
      for extent in ('nan', 'inf', '-1', '0', '0.9')]])
def test_a_surface_that_would_not_be_checked_is_refused(surface, words):
    """SAFETY: a surface not or half stated, out of reach or in the wrong unit ends the run."""
    with pytest.raises((collector.Refused, ValueError), match=words):
        collector.make_settings(collector.parse_arguments([*BOARD, *surface]))


def test_a_stated_surface_reaches_the_clearance_check():
    """The command line's surface is an obstacle up to its edge; --no-surface leaves none."""
    def scene(*surface):
        """Return the obstacles of a board with the command line's `surface`."""
        settings = collector.make_settings(collector.parse_arguments([*BOARD, *surface]))
        return collector.reach.board_scene(np.eye(4), 8, 5, 0.04, settings.scene)
    table = scene('--surface-below-mm=250', '--surface-extent-mm=900')
    inside, beside = (table.clearance([(x, 0.0, -0.26)])[0] for x in (-0.89, -0.91))
    assert inside < 0.0 < beside
    assert 'surface' not in scene('--no-surface').names


def test_no_surface_contradicting_a_stated_one_is_refused(tmp_path, capsys):
    """--no-surface never switches off a surface given beside it or in the settings file."""
    for surface in ('--surface-below-mm=250', '--surface-extent-mm=900'):
        with pytest.raises(SystemExit):
            collector.parse_arguments([*BOARD, '--no-surface', surface])
        assert '--no-surface goes with neither' in capsys.readouterr().err
    path = tmp_path / 'table.yaml'
    with open(CONFIG, encoding='utf-8') as stream:
        path.write_text(stream.read().replace('surface_below_m: null', 'surface_below_m: 0.25')
                        .replace('surface_extent_m: null', 'surface_extent_m: 0.9'))
    options = collector.parse_arguments([*BOARD, '--config', str(path), '--no-surface'])
    with pytest.raises(collector.Refused, match='has scene.surface_below_m'):
        collector.make_settings(options)


def test_a_false_beat_latches_and_silence_is_noticed():
    """A true beat after a false one does not clear it; a late beat is no beat."""
    watch = HeartbeatWatch()
    assert 'no /safety/heartbeat yet' in watch.problem(0.0)
    watch.beat(True, 1.0)
    assert watch.problem(1.4) is None
    assert 'silent' in watch.problem(1.6)
    watch.beat(False, 2.0)
    watch.beat(True, 2.1)
    assert 'latched' in watch.problem(2.1)


def test_a_state_whose_tick_stands_still_is_frozen():
    """Messages alone do not make a live robot, and a new tick may be any other number."""
    watch = StateWatch()
    assert 'no /lowstate yet' in watch.problem(0.0)
    # Isaac's tick counts publishes, the robot's ms, and either may wrap or restart
    for now, tick in ((1.0, 1), (1.1, 2), (1.2, 2 ** 32 - 1), (1.3, 0)):
        watch.add(tick, now)
        assert watch.problem(now) is None
    assert 'silent' in watch.problem(1.9)
    for now in (1.4, 1.6, 1.8, 1.9):
        watch.add(0, now)
    assert 'frozen' in watch.problem(1.9)


def test_joints_are_read_at_a_stamp_not_at_the_newest():
    """A frame's joints lie between the samples around it; outside them there are none."""
    joints = JointHistory()
    for k in range(5):
        joints.add(k * 1.0, ['a', 'b'], [k * 0.1, 0.0])
    assert joints.at(2.5) == {'a': pytest.approx(0.25), 'b': 0.0}
    assert joints.at(4.5) == {} and joints.latest('a')[0] == 4.0
    assert joints.travel(['a'], 1.0, 3.0) == pytest.approx(0.2)
    assert joints.travel(['b'], 1.0, 3.0) == 0.0
    # not covered, or not known, is not still
    assert joints.travel(['b'], 3.0, 5.0) == np.inf and joints.travel(['c'], 1.0, 3.0) == np.inf


def test_a_goal_is_settled_once_its_errors_stop_changing():
    """Only a whole second (robot time) without a change counts."""
    settled = Settled()
    assert not settled.add(0.0, 0.10, 0.1)
    assert not settled.add(0.9, 0.05, 0.1)
    assert not settled.add(1.8, 0.05, 0.1)
    assert settled.add(1.95, 0.0502, 0.1)


def test_the_arm_servers_outcomes_are_told_apart():
    """Refusals before motion are not faults, and their texts are golem_control's own."""
    # read, not imported: the modules need the whole controller
    texts = {}
    for name in ('controllers.arm_guard', 'controllers.whole_body', 'ik.goal_search'):
        with open(find_spec(f'golem_control.{name}').origin, encoding='utf-8') as stream:
            texts[name] = stream.read()
    assert f'ABORT_PREFIX = {collector.ARM_GUARD_PREFIX!r}\n' in texts['controllers.arm_guard']
    assert f"f'{collector.NO_SOLUTION_PREFIX} (" in texts['controllers.whole_body']
    assert f"'{{}}{collector.WOULD_TOUCH}{{}}'" in texts['ik.goal_search']
    assert outcome_of(Result.REACHED, '') == REACHED
    assert outcome_of(Result.NOT_REACHED, '') == NOT_REACHED
    held = '; arms hold where they are'
    assert outcome_of(
        Result.FAILED, f'the arm IK has no solution (out of reach, at best 30 mm off){held}'
    ) == REFUSED
    assert outcome_of(Result.FAILED, f'arm guard: a would touch b{held}') == REFUSED
    # this one ended a goal under way
    assert outcome_of(
        Result.FAILED, 'arm guard: a is closing on b: 9 mm apart at 0.20 m/s; the arms hold'
    ) == FAILED
    assert outcome_of(Result.NOT_REACHED, 'replaced by a newer goal') == NOT_REACHED
    assert outcome_of(Result.FAILED, 'the arm lost its state') == FAILED
    assert outcome_of(Result.CANCELED, '') == FAILED


def ask(typed, auto=False, check=lambda: None, early=b'', always=False):
    """Return (Operator.ask's answer, what was said) with `typed` on a terminal."""
    controller, terminal = pty.openpty()
    said = []

    def say(text):
        """Type the answer once the choices are shown."""
        said.append(text)
        if 'go / skip / stop' in text and typed:
            os.write(controller, typed)

    try:
        os.write(controller, early)
        with os.fdopen(terminal, 'rb', buffering=0, closefd=False) as stream:
            return Operator(auto, check, say, stream).ask('left arm moves', always), said
    finally:
        os.close(controller)
        os.close(terminal)


@pytest.mark.parametrize('typed, answer', [(b'go\n', GO), (b'skip\n', SKIP), (b' STOP \n', STOP),
                                           (b'g\nyes\n\nskip\n', SKIP)])
def test_only_a_whole_word_answers(typed, answer):
    """Anything but go, skip or stop is asked again."""
    assert ask(typed)[0] == answer


def test_what_was_typed_before_the_question_is_not_its_answer():
    """SAFETY: a go left over from before does not move the arm."""
    assert ask(b'stop\n', early=b'go\n')[0] == STOP


def test_auto_shows_the_move_and_goes():
    """Without questions the move is still told."""
    assert ask(b'', auto=True) == (GO, ['left arm moves'])


def test_what_must_be_confirmed_is_asked_with_auto_too():
    """SAFETY: --auto does not answer for the operator who moves the board."""
    answer, said = ask(b'skip\n', auto=True, always=True)
    assert answer == SKIP and any('go / skip / stop' in text for text in said)


def test_a_lost_heartbeat_ends_the_question():
    """The operator's silence does not hide a stop."""
    calls = []

    def check():
        """Lose the heartbeat while the question waits."""
        calls.append(1)
        if len(calls) > 2:
            raise Stop('heartbeat', 'lost')
    with pytest.raises(Stop):
        ask(b'', check=check)


# -- with a simulated robot -----------------------------------------------------------


@pytest.fixture
def make_rig(monkeypatch):
    """Return a function that makes a Rig, closed after the test."""
    rigs = []

    def build(prepare=True, **changes):
        """Return a Rig, its robot prepared."""
        rigs.append(Rig(monkeypatch, **changes))
        if prepare:
            rigs[-1].robot.prepare()
        return rigs[-1]
    yield build
    for rig in rigs:
        rig.close()


def test_only_the_policy_the_moves_are_predicted_for_is_accepted(make_rig):
    """SAFETY: another policy's name, or none, refuses the run before anything moves."""
    rig = make_rig()
    with pytest.raises(Refused, match='no /control/active_policy'):
        rig.robot.need_policy('best')
    rig.fake.policy.publish(String(data='best'))
    rig.robot.need_policy('best')
    with pytest.raises(Refused, match='the policy best is running'):
        rig.robot.need_policy('other')


def test_the_robots_state_and_camera_are_read(make_rig):
    """The poses, the intrinsics with their distortion and both static publishers arrive."""
    rig = make_rig()
    world, camera = rig.fake.world, rig.robot.camera('left')
    K, D, size = CAMERAS['left']
    assert camera.size == size and camera.info['d'] == list(D)
    np.testing.assert_allclose(camera.K, K)
    assert camera.info['image_topic'] == f'{CAMERA}/image_rect_raw/compressed'
    state = rig.robot.arm_state('left')
    T_pelvis_grasp = pose((0, 0, 0), (0.4, 0.2, 0.1))
    np.testing.assert_allclose(state.T_fixed_pelvis @ T_pelvis_grasp, state.T_fixed_grasp,
                               atol=1e-6)
    np.testing.assert_allclose(T_pelvis_grasp @ state.T_grasp_cam, world.pelvis_optical(),
                               atol=1e-6)
    # the sway goes on while it is read
    np.testing.assert_allclose(state.T_fixed_pelvis[:3, 3], (0, -0.1, 0.95), atol=0.02)
    statics = {child: T for _, child, T in rig.robot.static_transforms()}
    assert set(statics) == {'lg_mount', OPTICAL}
    np.testing.assert_allclose(statics[OPTICAL], T_MOUNT_OPTICAL, atol=1e-6)


@pytest.mark.parametrize('changes, words', [
    ({'camera': False}, '/realsense/left_hand/color/image_rect_raw/compressed'),
    ({'color': 'image_raw/compressed'}, '/realsense/left_hand/color/image_rect_raw/compressed'),
    ({'state': False}, '/lowstate'), ({'foot': False}, 'left_ankle_roll_link')])
def test_what_is_missing_at_the_start_is_named(make_rig, changes, words):
    """No publisher on the colour topic, or no fixed frame: refused, and no goal sent."""
    rig = make_rig(prepare=False, **changes)
    with pytest.raises(Refused, match=words):
        rig.robot.prepare()
    assert not rig.fake.goals


@pytest.mark.parametrize('beating, beat, words', [
    (False, True, 'no /safety/heartbeat'), (True, False, 'latched')])
def test_it_does_not_start_without_a_true_heartbeat(make_rig, beating, beat, words):
    """SAFETY: a missing and a false heartbeat both refuse the start."""
    rig = make_rig(prepare=False)
    rig.fake.beating, rig.fake.beat = beating, beat
    # a beat sent before the change
    time.sleep(0.2)
    rig.robot._heartbeat = HeartbeatWatch()
    with pytest.raises(Refused, match=words):
        rig.robot.prepare()


def test_a_goal_moves_one_arm(make_rig):
    """The goal is in the pelvis frame and leaves the other arm's frame empty."""
    rig = make_rig()
    moved = rig.goes()
    assert (moved.outcome, moved.message) == (REACHED, 'ok')
    goal, = rig.fake.goals
    assert goal.left.header.frame_id == 'pelvis'
    assert goal.right.header.frame_id == '' and goal.timeout.sec == 5
    assert goal.left.pose.position.x == pytest.approx(0.45)


def test_a_refused_goal_is_not_sent_again(make_rig):
    """SAFETY: every try on the real robot is confirmed, so a refusal ends the move."""
    rig = make_rig()
    rig.fake.behaviour = (Result.FAILED, 'the arm IK has no solution (stuck)')
    assert rig.goes().outcome == REFUSED and len(rig.fake.goals) == 1


@pytest.mark.parametrize('offset_s, fine', [(0.0, True), (0.6, False), (-0.6, False)])
def test_clocks_that_differ_are_refused_on_the_real_robot(make_rig, offset_s, fine):
    """Images stamped by a clock ahead of or behind the robot's end the start."""
    rig = make_rig(prepare=False, real_robot=True, image_offset_s=offset_s)
    if fine:
        rig.robot.prepare()
    else:
        with pytest.raises(Refused, match='compare the clocks'):
            rig.robot.prepare()
    assert not rig.fake.goals


def test_a_goal_has_the_targets_own_orientation(make_rig):
    """A turned target arrives as the same rotation: no swapped quaternion, no transpose."""
    rig, target = make_rig(), pose((0.4, -0.9, 0.3), (0.45, 0.2, 0.1))
    rig.goes(target=target)
    goal, = rig.fake.goals
    q = goal.left.pose.orientation
    np.testing.assert_allclose(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                               target[:3, :3], atol=1e-9)


# -- stopping a goal ------------------------------------------------------------------


@pytest.mark.parametrize('kind, change', [
    ('heartbeat', {'beat': False}), ('heartbeat', {'beating': False}),
    ('robot_state', {'state': False}), ('robot_state', {'ticking': False}),
    ('robot_state', {'joints_on': False}), ('robot_state', {'tf_on': False}),
    ('interrupted', None)])
def test_a_stop_cancels_the_goal_and_waits_for_its_end(make_rig, kind, change):
    """SAFETY: a bad beat, a silent or frozen robot and a Ctrl-C all cancel the goal under way."""
    rig = make_rig()
    rig.fake.behaviour = 'hang'
    # far from the hand: only what a test changes stops the goal
    scene = board_scene(pose((0, 0, 0), (9.0, 0.0, 0.0)), 8, 5, 0.01, rig.robot.settings.scene)
    rig.later(0.4, rig.interrupted.set if change is None else
              lambda: vars(rig.fake).update(change))
    # so that a missing stop fails the test instead of hanging it
    rig.later(6.0, rig.fake.release.set)
    started = time.monotonic()
    with pytest.raises(Stop) as stop:
        rig.goes(Watch('left', scene, 0.05), timeout_s=30.0)
    assert stop.value.kind == kind and time.monotonic() - started < 2.5
    assert rig.fake.canceled.is_set() and rig.fake.ended.is_set() and rig.robot.goals_ended
    assert not rig.warnings()


def test_joint_states_that_go_on_do_not_hide_a_frozen_robot(make_rig):
    """The frozen /lowstate is named, with /joint_states and TF as lively as before."""
    rig = make_rig()
    rig.fake.ticking = False
    time.sleep(0.8)
    with pytest.raises(Stop, match='tick does not advance'):
        rig.robot.check()


def test_transforms_that_lag_the_joints_stop_the_run(make_rig):
    """SAFETY: a hand's old pose is not taken for where it is now."""
    rig = make_rig()
    rig.robot.arm_state('left')
    rig.fake.tf_on = False
    time.sleep(0.8)
    with pytest.raises(Stop, match='lags the joints'):
        rig.robot.arm_state('left')


@pytest.mark.parametrize('error', [RuntimeError('odd'), KeyboardInterrupt()])
def test_any_error_after_the_goal_was_taken_cancels_it(make_rig, error):
    """SAFETY: not only a Stop: no exception leaves a goal running."""
    rig = make_rig()
    rig.fake.behaviour = 'hang'
    calls = []

    def clearance(watch):
        """Fail on the tenth look."""
        calls.append(1)
        if len(calls) > 10:
            raise error
        return 1.0, ''
    rig.robot.clearance = clearance
    with pytest.raises(type(error)):
        rig.goes(Watch('left', None, 0.05))
    assert rig.fake.canceled.is_set() and rig.fake.ended.is_set() and rig.robot.goals_ended


def test_a_result_that_cannot_be_asked_for_still_cancels(make_rig, monkeypatch):
    """SAFETY: the cancel goes out before the result is asked for again."""
    rig = make_rig()
    rig.fake.behaviour = 'hang'
    original, order = rig.robot._on_ros_thread, []

    def call(what, *timeout):
        """Fail the first request for the result."""
        name = getattr(what, '__name__', '')
        if name in ('get_result_async', 'cancel_goal_async'):
            order.append(name)
        if order == ['get_result_async']:
            raise RuntimeError('odd')
        return original(what, *timeout)
    monkeypatch.setattr(rig.robot, '_on_ros_thread', call)
    with pytest.raises(RuntimeError):
        rig.goes()
    assert order[:3] == ['get_result_async', 'cancel_goal_async', 'get_result_async']
    assert rig.fake.canceled.is_set() and rig.robot.goals_ended


def test_an_unacknowledged_cancel_is_told_again_and_again(make_rig):
    """SAFETY: a deaf server: the operator is told to use the estop, and that nothing holds."""
    rig = make_rig()
    rig.fake.behaviour = 'deaf'
    rig.later(0.3, rig.interrupted.set)
    with pytest.raises(Stop):
        rig.goes()
    assert not rig.robot.goals_ended
    assert len(rig.warnings()) >= 3 and 'NOT ACKNOWLEDGED' in rig.warnings()[0]


def test_a_server_that_hears_the_second_cancel_is_canceled(make_rig):
    """A cancel that was refused is sent again, and the end is told."""
    rig = make_rig()
    rig.fake.behaviour = 'deaf'
    rig.later(0.2, rig.interrupted.set)
    rig.later(1.2, lambda: setattr(rig.fake, 'behaviour', 'hang'))
    with pytest.raises(Stop):
        rig.goes()
    assert rig.robot.goals_ended and rig.fake.ended.is_set()
    assert rig.warnings() and rig.said[-1] == 'The goal has ended.'


def test_a_goal_accepted_after_the_stop_is_canceled_before_the_program_ends(make_rig):
    """SAFETY: the ROS thread lives until the late answer came and its goal has ended."""
    rig = make_rig()
    rig.fake.behaviour, rig.fake.answer_after = 'hang', 1.2
    rig.later(0.2, rig.interrupted.set)
    with pytest.raises(Stop):
        rig.goes()
    rig.leave()
    assert rig.warnings() and rig.fake.goals
    assert rig.fake.canceled.is_set() and rig.fake.ended.is_set() and rig.robot.goals_ended


def test_a_late_answer_without_a_stop_is_a_fault_only_once_the_goal_has_ended(
        make_rig, monkeypatch):
    """The run may go on after a goal that is known to have ended."""
    monkeypatch.setattr(collector, 'ACCEPT_WAIT_S', 0.4)
    rig = make_rig()
    rig.fake.behaviour, rig.fake.answer_after = 'hang', 1.2
    assert rig.goes().outcome == FAILED
    assert rig.fake.ended.is_set() and rig.robot.goals_ended


def test_a_goal_that_is_never_answered_stops_the_run(make_rig, monkeypatch):
    """SAFETY: no other move follows a goal that may still start."""
    monkeypatch.setattr(collector, 'ACCEPT_WAIT_S', 0.3)
    rig = make_rig()
    rig.fake.answer_after = 4.0
    with pytest.raises(Stop) as stop:
        rig.goes()
    assert stop.value.kind == 'fault' and 'not seen to end' in stop.value.reason
    assert not rig.robot.goals_ended and 'NOT ANSWERED' in rig.warnings()[0]
    # nothing is left behind that the fake would still have to answer
    time.sleep(2.0)


def test_a_send_that_was_given_up_never_goes_out(make_rig):
    """SAFETY: a call that waits in a busy ROS thread is dropped once its caller has left."""
    rig, busy, called = make_rig(), threading.Event(), []
    rig.robot._executor.create_task(lambda: busy.wait(1.0) and None)
    time.sleep(0.1)
    with pytest.raises(Stop, match='does not answer'):
        rig.robot._on_ros_thread(lambda: called.append(1), 0.2)
    busy.set()
    time.sleep(0.5)
    assert not called
    assert rig.robot._on_ros_thread(lambda: 5) == 5


def test_a_send_that_waited_checks_again_before_it_goes_out(make_rig):
    """SAFETY: a heartbeat lost while the ROS thread was busy keeps the goal back."""
    rig = make_rig()
    rig.robot._executor.create_task(lambda: time.sleep(0.6))
    rig.later(0.2, rig.interrupted.set)
    with pytest.raises(Stop, match='interrupted'):
        rig.goes()
    time.sleep(0.3)
    assert not rig.fake.goals


def test_an_error_in_a_callback_stops_the_run_but_not_the_cancel(make_rig):
    """SAFETY: the ROS thread survives it, since the goal in flight has to be canceled."""
    rig = make_rig()
    rig.fake.behaviour = 'hang'

    def broken(message):
        """Fail on every joint state."""
        raise ValueError('odd message')
    rig.later(0.4, lambda: setattr(rig.robot._joints, 'add', broken))
    with pytest.raises(Stop, match='ROS thread failed'):
        rig.goes()
    assert rig.fake.canceled.is_set() and rig.robot.goals_ended


def test_a_hand_that_leaves_the_checked_way_is_stopped(make_rig):
    """SAFETY: under way the measured hand is held against the scene, not only the plan."""
    rig = make_rig()
    rig.fake.behaviour = 'hang'
    # a board ahead of the hand, in the fixed frame
    T = translation((0.7, 0.1, 1.05))
    T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    scene = board_scene(T, 8, 5, 0.01, rig.robot.settings.scene)
    watch = Watch('left', scene, 0.05)
    before = rig.robot.clearance(watch)[0]
    assert before > 0.2
    rig.later(0.3, lambda: setattr(rig.fake.world, 'hand_x', 0.62))
    moved = rig.goes(watch)
    assert moved.outcome == STOPPED and 'board' in moved.message
    assert rig.fake.canceled.is_set()


def test_a_hand_that_settles_near_its_target_ends_the_goal(make_rig):
    """A goal that will not come within the server's tolerance does not wait for its timeout."""
    rig = make_rig()
    rig.fake.behaviour, rig.fake.errors = 'hang', (0.01, 0.02)
    started = time.monotonic()
    assert rig.goes(timeout_s=60.0).outcome == NOT_REACHED
    assert 0.9 < time.monotonic() - started < 5.0


def swaying_by(amplitude_m):
    """Return World.foot_pelvis of a pelvis that shifts to both sides by `amplitude_m`."""
    return lambda t: pose((0.0, 0.0, 0.0), (
        amplitude_m * math.sin(2.0 * math.pi * 0.7 * t), -0.1, 0.95))


def test_the_bodys_sway_is_measured_end_to_end(make_rig):
    """The size is told and compared with the limit, and a quiet spell is waited for."""
    rig = make_rig()
    vars(rig.robot.settings.sway)['timeout_s'] = 0.3
    rig.fake.world.foot_pelvis = swaying_by(0.03)
    time.sleep(3.3)
    why = rig.robot.quiet()
    moved, turned = map(float, re.search(r'moved (\S+) cm and (\S+) deg', why).groups())
    assert moved == pytest.approx(6.0, abs=0.3) and turned == 0.0
    vars(rig.robot.settings.sway)['timeout_s'] = 10.0
    rig.fake.world.foot_pelvis = swaying_by(0.005)
    started = time.monotonic()
    assert rig.robot.quiet() is None and 2.0 < time.monotonic() - started < 5.0


def test_a_sole_that_rocks_shows_in_the_odometry(make_rig):
    """The leg joints stand still while the foot tilts under them, so only odometry tells."""
    class Rocking(World):
        """Tilt the left foot by 2 deg to both sides."""

        @property
        def T_odom_foot(self):
            """Return the foot now."""
            return pose((math.radians(2.0) * math.sin(4.4 * time.monotonic()), 0.0, 0.0),
                        (1.0, 2.0, 0.05))

        @T_odom_foot.setter
        def T_odom_foot(self, _):
            """Keep it rocking."""
    rig = make_rig()
    rig.fake.world = Rocking()
    rig.fake.world.foot_pelvis = swaying_by(0.0)
    time.sleep(3.3)
    assert rig.robot.swaying() is None
    rig.fake.odometry = True
    time.sleep(3.3)
    turned = float(re.search(r'and (\S+) deg end', rig.robot.swaying()).group(1))
    assert turned == pytest.approx(4.0, abs=0.3)


def test_a_look_takes_new_frames_with_the_poses_of_their_own_stamp(make_rig):
    """Every frame is newer than the moment the joints came to rest."""
    rig = make_rig()
    rig.fake.moving = True
    time.sleep(0.6)
    rig.fake.world.hand_x = 0.47
    rig.fake.moving = False
    rest = rig.fake.now()[1]
    look = rig.robot.look('left')
    assert look.problem is None and len(look.frames) == 5 and not look.dropped
    for frame in look.frames:
        assert frame.stamp[0] + frame.stamp[1] * 1e-9 > rest
        assert frame.image == b'\xff\xd8jpeg' and frame.extension == 'jpg'
        np.testing.assert_allclose(frame.T_pelvis_mount, rig.fake.world.pelvis_mount(),
                                   atol=1e-6)
        np.testing.assert_allclose(frame.T_mount_optical, T_MOUNT_OPTICAL, atol=1e-6)
        assert frame.T_odom_pelvis is None and set(frame.joints) == set(JOINTS)


def test_a_moving_arm_gives_no_frames(make_rig, monkeypatch):
    """Nothing is captured while the joints move."""
    rig = make_rig()
    vars(rig.robot.settings.capture)['still_timeout_s'] = 0.6
    rig.fake.moving = True
    time.sleep(0.5)
    look = rig.robot.look('left')
    assert not look.frames and 'did not come to rest' in look.problem


def test_a_frame_without_its_transforms_is_dropped(make_rig):
    """When TF stops, the newest pose never stands in for the missing one."""
    rig = make_rig()
    capture = vars(rig.robot.settings.capture)
    capture['tf_wait_s'], capture['frames'] = 0.2, 2
    time.sleep(0.6)
    rig.fake.tf_on = False
    time.sleep(0.2)
    look = rig.robot.look('left')
    assert not look.frames and len(look.dropped) == 2
    assert 'no transforms at its stamp' in look.dropped[0]


def test_odometry_that_stops_is_frozen_not_still(make_rig, monkeypatch):
    """Its last pose is not taken for a foot that has not slipped, however long ago it was."""
    monkeypatch.setattr(collector, 'ODOM_LAG_S', 0.3)
    rig = make_rig()
    assert rig.robot.foot_in_odom() == (None, ODOM_NONE)
    rig.fake.odometry = True
    time.sleep(0.4)
    T, state = rig.robot.foot_in_odom()
    assert state == ODOM_OK
    np.testing.assert_allclose(T, rig.fake.world.T_odom_foot, atol=1e-6)
    rig.fake.odometry = False
    time.sleep(0.6)
    assert rig.robot.foot_in_odom() == (None, ODOM_FROZEN)
    # long after, TF has forgotten it
    rig.robot._tf.clear()
    assert rig.robot.foot_in_odom() == (None, ODOM_FROZEN)


def test_the_collector_publishes_no_command(make_rig):
    """SAFETY: its node has no publisher but ROS's own and the action client's requests."""
    rig = make_rig()
    topics = {topic for topic, _ in rig.fake.node.get_publisher_names_and_types_by_node(
        'collect_hand_calibration', '/')}
    assert topics <= {'/rosout', '/parameter_events'}
