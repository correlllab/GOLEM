"""Check the controller's closed loop over ROS on domain 92, on both robots.

The robots are kinematic fakes in this process, each controller sharing the session's robot
model. A FollowingRobot executes every command at once and relays it on golem_safety's
output, as an engaged golem_safety would: the start-up, the held joints' hold, an
end-effector target, the zero-gain shutdown, and a start-up move cut short by
controller.startup_move_timeout. Without /lowstate the controller commands nothing and
stops with an error. With nothing relaying its commands, they stay near the swaying robot,
and the start-up stops with an error at controller.startup_timeout, well before
controller.startup_move_timeout.

The others sit behind golem_safety's safety_node, run as a subprocess (RelayedRobot). The
controller waits for /lowstate and, unless follow_tolerance turns the gate off, never
commands far from the measured pose before and at engagement, until golem_safety's zero
stream gives way to the upper input, on both robots with no leg input; when the relay
starts late, the start-up moves still finish, though the start-up outlasts
controller.startup_move_timeout. Once engaged, the controller holds against a push instead
of following it.

Under use_sim_time the start-up's waits count the sim's /clock (SimClock): its timeouts are s
of sim time, whether the sim runs faster or slower than the wall clock.

A planned goal's request to golem_ompl carries the measured state, the last command and the
clip range; without a self-collision model nothing is requested.

The acceleration limit: its stop step, step bounds and per-arm factor, and over whole IK-stepped
moves (a start-up move, a direct goal, a goal into a position limit) every command's change of
step on both robots.

The hold's torque bias near a position clip, against a robot that settles where a PD would
(ros_harness.Spring): the bias toward the clip stops at its bound per joint while a joint away
from the limits integrates on, and a bias carried into a move or a stop onto the clip is cut
to the bound.
"""
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from golem_upper_ik.profile import known_robots

from ros_harness import (
    G1_LIMP_ARMS, CommandRecorder, FollowingRobot, RelayedRobot, SafetyNode, SimClock, Spring,
    body_pose, profile_of, shared_model, slots_of, wait_for,
)

ROBOTS = known_robots()
# the controller config, and the golem_safety config it pairs with, of each test setting
CONFIGS = {'h12': 'safety_split', 'g1': 'g1_split'}
SPLIT = {'h12': ('safety_split', 'relax_safety_split'), 'g1': ('g1_split', 'split')}
LATE = {'h12': ('safety_split', 'relax_safety_split'), 'g1': ('sim_split', 'sim_split')}
# the ROS delivery, and the robot's motion since the controller's sample (rad)
SLACK = 0.025
# a robot standing under its own controller: arms hanging forward, elbows bent, the first
# held joint turned a little (one value per IK joint, then per held joint)
STANDING = {
    'h12': ([0.35, 0.175, 0.0, 0.65, 0.0, 0.0, 0.0, 0.35, -0.175, 0.0, 0.65, 0.0, 0.0, 0.0],
            [0.04]),
    'g1': ([0.3, 0.25, 0.0, 0.8, 0.0, 0.0, 0.0, 0.3, -0.25, 0.0, 0.8, 0.0, 0.0, 0.0],
           [0.04, 0.0, 0.0]),
}
# where a push moves joints past the follow tolerance once engaged, rad
PUSH = {
    'h12': {'torso_joint': 0.2, 'left_elbow_joint': 0.15},
    'g1': {'waist_roll_joint': 0.2, 'waist_pitch_joint': -0.1, 'left_elbow_joint': 0.15},
}


def config_of(robot, name, **controller):
    """Return robot's controller config name with controller keys replaced."""
    from golem_upper_ik.config import load_controller_config
    config = load_controller_config(robot, name)
    config['controller'].update(controller)
    return config


def build(ros, model, config, init=True, sim_time=False):
    """Return a FrameController built (with init, its start-up run) on a new node.

    sim_time: the node runs with use_sim_time.
    """
    from golem_upper_ik.core.controller.frame_controller import FrameController
    controller = FrameController(ros.node('controller', sim_time=sim_time), model.profile,
                                 config, robot_model=model, init=init)
    ros.on_close(controller.shutdown)
    return controller


def build_in_thread(ros, model, config):
    """Start building a controller (init=True) in a thread; return the thread and its result.

    At the test's end the build is waited for and the controller shut down.
    """
    built = {}
    node = ros.node('controller')

    def run():
        """Build the controller, keeping it or the error."""
        from golem_upper_ik.core.controller.frame_controller import FrameController
        try:
            built['controller'] = FrameController(node, model.profile, config,
                                                  robot_model=model)
        except BaseException as error:  # reported by the test's thread
            built['error'] = error
    builder = threading.Thread(target=run, daemon=True)

    def close():
        """Wait for the build, then shut the controller down."""
        builder.join(45.0)
        if 'controller' in built:
            built['controller'].shutdown()
    ros.on_close(close)
    builder.start()
    return builder, built


def watch_gate_opening(monkeypatch):
    """Return the times of the golem_safety output samples that open a follow gate."""
    from golem_upper_ik.core import low_cmd_handler
    opened = []
    relays_commands = low_cmd_handler.relays_commands

    def relays_and_note(*args):
        """Call relays_commands, noting the time when it says relayed."""
        relays = relays_commands(*args)
        if relays:
            opened.append(time.monotonic())
        return relays
    monkeypatch.setattr(low_cmd_handler, 'relays_commands', relays_and_note)
    return opened


def watch_startup(monkeypatch):
    """Return the start-up routine's start and end times, and an event set once it starts."""
    from golem_upper_ik.core.controller.upper_controller import UpperController
    times = {'started': threading.Event()}
    startup_routine = UpperController._startup_routine

    def startup_and_time(self, *args, **kwargs):
        """Run the start-up routine, noting when it starts and ends."""
        times['start'] = time.monotonic()
        times['started'].set()
        try:
            startup_routine(self, *args, **kwargs)
        finally:
            times['end'] = time.monotonic()
    monkeypatch.setattr(UpperController, '_startup_routine', startup_and_time)
    return times


def final_pose(profile, config):
    """Return the upper-slot q the start-up ends at: its last posture, the hold targets."""
    targets = config['controller']['hold_targets']
    q = body_pose(profile, profile.startup_sequence[-1],
                  [targets[joint] for joint in profile.held_joints])
    return q[list(profile.upper_slots)]


def settles(robot, upper_q, tolerance=0.01, timeout=5.0):
    """Return True once the robot's upper-slot q is within tolerance of upper_q."""
    upper = list(robot.profile.upper_slots)
    return wait_for(lambda: np.max(np.abs(robot.measured()[upper] - upper_q)) < tolerance,
                    timeout, period=0.02)


def ee_transformations(controller):
    """Return the left and right end effectors' 4x4 placements in the pelvis frame.

    From the reduced model at the measured state, on data of their own.
    """
    model = controller.robot_model
    q_reduced = model.state_reduced['q']
    return tuple(model.get_frame_transformation_reduced(name, q_reduced)
                 for name in (controller.left_ee_name, controller.right_ee_name))


def ee_position(controller, side):
    """Return an end effector's position (0 left, 1 right) in the pelvis frame, m."""
    return ee_transformations(controller)[side][:3, 3].copy()


def push_and_check_the_hold(controller, robot, recorders):
    """Check that an engaged hold resists a push past the follow tolerance.

    Every command stays where it was, and the joints move by the push and no further.
    """
    profile = robot.profile
    upper = list(profile.upper_slots)
    push = np.zeros(len(profile.body_joints))
    for joint, rad in PUSH[profile.robot].items():
        push[profile.body_joints.index(joint)] = rad
    held = controller.low_cmd_handler.q_cmd[upper].astype(np.float64)
    # the held joints hold their targets themselves (as float32 on the wire)
    held_in_upper = [upper.index(slot) for slot in slots_of(profile, profile.held_joints)]
    np.testing.assert_allclose(held[held_in_upper], controller.hold_targets, atol=1e-6)
    # every recorder has caught up with the held command
    assert wait_for(lambda: all(np.array_equal(r.samples[-1].q, held) for r in recorders), 2.0)
    start = time.monotonic()
    robot.set_push(push)
    # the joints move by the push and no further, and stay there
    assert settles(robot, held + push[upper])
    time.sleep(1.0)
    pushed = robot.measured()
    robot.set_push(np.zeros(len(profile.body_joints)))
    end = time.monotonic()
    assert np.max(np.abs(pushed[upper] - (held + push[upper]))) < 0.01
    # and back to the hold once let go
    assert settles(robot, held)
    for recorder in recorders:
        during = np.array([s.q for s in recorder.samples if start <= s.t <= end])
        assert len(during) > 100
        assert np.max(np.abs(during - held)) < 1e-6, 'a held command followed the push'


@pytest.mark.parametrize('robot', ROBOTS)
def test_startup_home_ee_target_and_zero_gain_shutdown(ros, models, robot):
    """The start-up ends at its pose, a 5 cm target is reached, and shutdown goes zero-gain."""
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    upper = list(profile.upper_slots)
    held = slots_of(profile, profile.held_joints)
    # a standing robot: arms hanging, the first held joint turned a little
    arms = G1_LIMP_ARMS if robot == 'g1' else 'home'
    q0 = body_pose(profile, arms, [0.05] + [0.0] * (len(held) - 1))
    model = shared_model(ros, models, robot)
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    controller = build(ros, model, config)

    # start-up: the arms through the start-up postures to the last, the held joints eased to
    # their targets, never a zero-gain command
    np.testing.assert_allclose(robot_.measured()[upper], final_pose(profile, config), atol=0.02)
    assert robot_.commands > 0 and robot_.zero_gain_commands == 0
    # the commands were relayed: the gate is open
    assert controller.low_cmd_handler.following

    # a target 5 cm forward of the left end effector is reached; the right one stays put
    controller.update_ik_solver()
    left = ee_transformations(controller)[0]
    right_start = ee_position(controller, 1)
    target = left.copy()
    target[0, 3] += 0.05
    controller.add_frame_task('left_task', profile.ee_frames[0], target)
    for _ in range(150):
        controller.control_step_reduced()
        if np.linalg.norm(ee_position(controller, 0) - target[:3, 3]) < 0.002:
            break
        time.sleep(controller.dt)
    assert np.linalg.norm(ee_position(controller, 0) - target[:3, 3]) < 0.005
    assert np.linalg.norm(ee_position(controller, 1) - right_start) < 0.005

    # shutdown: one command, then silence. Mode 0 and zero gains and torque on the upper
    # slots, except the held joints of a profile that keeps them (the G1's waist),
    # which stay at their hold
    controller.shutdown()
    stopped = time.monotonic()
    time.sleep(0.3)
    received, last = robot_.last_command
    assert received < stopped + 0.05
    keeps_held = profile.shutdown_keeps_held_joints
    if not keeps_held:
        assert robot_.zero_gain_commands >= 1
    for slot in upper:
        motor = last.motor_cmd[slot]
        if keeps_held and slot in held:
            assert motor.mode == 1 and motor.kp > 0.0, slot
        else:
            assert (motor.mode, motor.kp, motor.kd, motor.tau) == (0, 0.0, 0.0, 0.0), slot


@pytest.mark.parametrize('raising', ['handler', 'planner'])
def test_shutdown_stops_the_planner_and_detaches_the_state_whatever_raises(raising):
    """A handler or plan client whose shutdown raises still leaves nothing behind.

    The plan client is still shut down, the state source detached and the robot clock
    closed, and the error propagates.
    """
    from golem_upper_ik.core.controller.upper_controller import UpperController
    calls = []

    def part(name, method='shutdown'):
        """Return a part whose method is noted, raising for the part under test."""
        def stop():
            """Note the call; raise for the part under test."""
            calls.append(name)
            if name == raising:
                raise RuntimeError(f'the {name} failed')
        return type(name, (), {method: staticmethod(stop)})()

    controller = UpperController.__new__(UpperController)
    controller.low_cmd_handler = part('handler')
    controller.planner = part('planner')
    controller.robot_model = part('state')
    controller.clock = part('clock', 'close')
    with pytest.raises(RuntimeError, match=f'the {raising} failed'):
        controller.shutdown()
    assert calls == ['handler', 'planner', 'state', 'clock']


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_planned_goals_request_carries_the_controllers_state(ros, models, robot):
    """The plan request carries what the planner needs to continue from the last command.

    The measured state (every body joint), the start at the last command where the arm sags
    below it, the clip range, each target in the pelvis frame, the control period, the
    planner section's speed and budget, and the acceleration limit.
    """
    from golem_upper_ik.core.controller.frame_controller import FrameController
    from golem_upper_ik.core.controller.upper_controller import ACCEL_LIMIT
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    robot_ = FollowingRobot(ros, profile, body_pose(profile, 'prep' if robot == 'h12' else 'home'),
                            '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = FrameController(ros.node('controller'), profile, config, robot_model=model,
                                 init=False)
    ros.on_close(controller.shutdown)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    sag = np.zeros(len(profile.body_joints))
    sag[model.reduced_mask] = 0.01
    robot_.set_sag(sag)
    controller._apply_joint_position(controller.low_cmd_handler.q_cmd.astype(np.float64))
    assert wait_for(lambda: np.max(np.abs(model.state['q'] + sag
                                          - controller.low_cmd_handler.q_cmd)) < 1e-5, 2.0)
    target = np.eye(4)
    target[:3, 3] = (0.3, 0.2, 0.1)
    request = controller._plan_request({'left': target}, 3.0)

    assert list(request.measured.name) == list(profile.body_joints)
    np.testing.assert_allclose(request.measured.position, model.state['q'], atol=1e-6)
    ik_joints = [name for name, kept in zip(profile.body_joints, model.reduced_mask) if kept]
    assert list(request.start.name) == ik_joints
    np.testing.assert_allclose(request.start.position,
                               controller.low_cmd_handler.q_cmd[model.reduced_mask], atol=1e-6)
    clip = config['limits']['q_clip_limits']
    np.testing.assert_array_equal(request.position_lower, clip[:, 0])
    np.testing.assert_array_equal(request.position_upper, clip[:, 1])
    assert request.left_pose.header.frame_id == 'pelvis'
    assert request.right_pose.header.frame_id == ''
    position = request.left_pose.pose.position
    assert (position.x, position.y, position.z) == (0.3, 0.2, 0.1)
    assert request.left_pose.pose.orientation.w == pytest.approx(1.0)
    assert list(request.goal_joints.name) == []
    assert request.dt == pytest.approx(controller.dt)
    # 0 where the config leaves the key out: the planner's own setting, from the same config
    assert request.frame_speed == config['planner'].get('moving_speed', 0.0)
    assert request.plan_timeout == config['planner'].get('timeout', 0.0)
    assert request.max_acceleration == ACCEL_LIMIT
    assert request.ik_timeout == 3.0


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_robot_without_a_self_collision_model_does_not_plan(robot):
    """Without a self-collision model, a planned goal is refused before any request."""
    from dataclasses import replace
    from golem_upper_ik.core.controller.upper_controller import UpperController
    from golem_upper_ik.core.plan_client import PlannerUnavailableError
    from golem_upper_ik.profile import robot_config
    controller = UpperController.__new__(UpperController)
    controller.profile = replace(profile_of(robot), collision=None)
    controller.config = {'planner': {'enabled': True}, 'source': 'test'}
    controller.planner = None  # a request would fail on it
    display = robot_config(robot)['display_name']
    with pytest.raises(PlannerUnavailableError) as error:
        controller.plan_to_targets({'left': np.eye(4)}, 1.0)
    assert str(error.value) == (
        f'Planning is unavailable: the {display} has no self-collision model (its profile, '
        f'golem_upper_ik/config/{robot}/robot.yaml, names no sphere URDF and SRDF); send the '
        'goal with plan=false')


@pytest.mark.parametrize('robot', ROBOTS)
def test_no_lowstate_means_no_command_and_a_clear_error(ros, models, robot):
    """Without /lowstate nothing is commanded, and the start-up stops with a clear error."""
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot], state_timeout=0.5)
    recorder = CommandRecorder(ros, config['topics']['low_cmd'], profile)
    model = shared_model(ros, models, robot)
    with pytest.raises(RuntimeError, match=r'No fresh /lowstate with finite joint positions '
                                           r'within 0.5 s .*not enabling any motor'):
        build(ros, model, config)
    time.sleep(0.2)
    assert recorder.count == 0, 'nothing may be commanded without /lowstate'
    assert model.state_subscriber is None


@pytest.mark.parametrize('robot', ROBOTS)
def test_startup_stops_with_an_error_when_the_safety_layer_never_engages(
        ros, models, robot, monkeypatch):
    """Unrelayed, commands stay near the robot and the start-up stops at startup_timeout."""
    from golem_upper_ik.core.low_cmd_handler import LowCmdHandler
    from golem_upper_ik.core.robot_model import RobotModel
    # the publisher stops before the state source goes: the robot model's all-zero rest
    # pose must never reach the follow gate while commands go out
    order = []
    for cls, name in ((LowCmdHandler, 'publisher'), (RobotModel, 'state')):
        def shutdown_and_note(self, _shutdown=cls.shutdown, _name=name):
            """Note the shutdown, then run it."""
            order.append(_name)
            _shutdown(self)
        monkeypatch.setattr(cls, 'shutdown', shutdown_and_note)
    profile = profile_of(robot)
    # nothing relays the commands: the gate stays shut, the commands stay near the swaying
    # robot, and the start-up gives up after its own 2 s wait, not after the moves' 10 s
    config = config_of(robot, CONFIGS[robot], startup_timeout=2.0, startup_move_timeout=10.0)
    lowcmd = '/lowcmd'
    q0 = np.zeros(len(profile.body_joints))
    q0[slots_of(profile, ('left_elbow_joint', 'right_elbow_joint'))] = 0.8
    robot_ = RelayedRobot(ros, profile, q0, lowcmd)
    robot_.start()
    recorder = CommandRecorder(ros, config['topics']['low_cmd'], profile, robot_)
    startup = watch_startup(monkeypatch)
    model = shared_model(ros, models, robot)
    with pytest.raises(RuntimeError, match=re.escape(
            'golem_safety did not relay the commands within controller.startup_timeout '
            f'(2 s): no {lowcmd} sample carried them')) as raised:
        build(ros, model, config)
    stopped = time.monotonic()
    # golem_safety engages each input on its own: no cause waits for another input
    message = str(raised.value)
    assert 'engage gate' not in message and 'walking node' not in message, message
    # its limit checks run from boot, so the latch may be this start-up's, not only an
    # earlier run's
    assert 'at this start-up' in message and 'or in an earlier run' in message, message
    time.sleep(0.3)
    assert 2.0 <= startup['end'] - startup['start'] < 3.0
    tolerance = config['controller']['follow_tolerance']
    samples = recorder.samples
    assert len(samples) > 100
    assert max(np.max(np.abs(s.q - s.measured)) for s in samples) <= tolerance + SLACK
    assert all(s.t < stopped + 0.05 for s in samples), 'still publishing'
    assert order == ['publisher', 'state']


@pytest.mark.parametrize('rate', [0.5, 2.0])
def test_startup_timeout_counts_sim_time(ros, models, rate, monkeypatch):
    """Under use_sim_time, startup_timeout is s of sim time at any sim speed."""
    profile = profile_of('h12')
    sim = SimClock(ros, rate=rate)
    sim.start()
    config = config_of('h12', CONFIGS['h12'], startup_timeout=1.0, startup_move_timeout=10.0)
    q0 = np.zeros(len(profile.body_joints))
    q0[slots_of(profile, ('left_elbow_joint', 'right_elbow_joint'))] = 0.8
    # nothing relays the commands, so the start-up waits out startup_timeout
    robot_ = RelayedRobot(ros, profile, q0, '/lowcmd')
    robot_.start()
    startup = watch_startup(monkeypatch)
    model = shared_model(ros, models, 'h12')
    with pytest.raises(RuntimeError, match=re.escape(
            'golem_safety did not relay the commands within controller.startup_timeout (1 s)')):
        build(ros, model, config, sim_time=True)
    # 1 s of sim time: 2 s of wall time at half speed, 0.5 s at twice
    wall = startup['end'] - startup['start']
    assert 1.0 / rate - 0.1 <= wall < 1.0 / rate + 0.4, wall


@pytest.mark.parametrize('rate', [0.5, 2.0])
def test_startup_moves_count_sim_time(ros, models, rate):
    """Under use_sim_time the start-up moves step in s of sim time and finish at any speed.

    Each step sleeps one control period of sim time after its work, so the arms move at
    dq_lim per s of sim time; the moves finish within startup_move_timeout of sim time at
    twice the wall clock's speed, where the IK's work takes more sim time per step.
    """
    profile = profile_of('h12')
    sim = SimClock(ros, rate=rate)
    sim.start()
    config = config_of('h12', CONFIGS['h12'])
    FollowingRobot(ros, profile, body_pose(profile, 'home', [0.0]), '/lowcmd')
    model = shared_model(ros, models, 'h12')
    sim_start = sim.now
    controller = build(ros, model, config, sim_time=True)
    sim_seconds = sim.now - sim_start
    assert controller.clock._ros_clock is not None
    # the H1-2's start-up postures take at least 4 s of sim time at 1 rad/s per s of it;
    # stepped on the wall clock, they would take 2 s of sim time at half speed
    assert 4.0 <= sim_seconds < config['controller']['startup_move_timeout'], sim_seconds


def test_without_sim_time_the_start_up_waits_on_the_steady_clock(ros, models, monkeypatch):
    """Without use_sim_time a /clock does not reach the start-up: it waits on the steady clock."""
    profile = profile_of('h12')
    # a sim at a quarter of the wall clock's speed would stretch a sim-time timeout fourfold
    SimClock(ros, rate=0.25).start()
    config = config_of('h12', CONFIGS['h12'], startup_timeout=1.0, startup_move_timeout=10.0)
    q0 = np.zeros(len(profile.body_joints))
    robot_ = RelayedRobot(ros, profile, q0, '/lowcmd')
    robot_.start()
    startup = watch_startup(monkeypatch)
    model = shared_model(ros, models, 'h12')
    with pytest.raises(RuntimeError, match=re.escape('controller.startup_timeout (1 s)')):
        build(ros, model, config)
    assert 1.0 <= startup['end'] - startup['start'] < 1.4


def test_without_clock_the_sim_time_start_up_stops_after_state_timeout(ros, models):
    """Under use_sim_time with no /clock, the start-up stops after state_timeout of steady time."""
    profile = profile_of('h12')
    config = config_of('h12', CONFIGS['h12'], state_timeout=0.5)
    FollowingRobot(ros, profile, body_pose(profile, 'home', [0.0]), '/lowcmd')
    recorder = CommandRecorder(ros, config['topics']['low_cmd'], profile)
    model = shared_model(ros, models, 'h12')
    start = time.monotonic()
    with pytest.raises(RuntimeError, match=r'No /clock within 0.5 s'):
        build(ros, model, config, sim_time=True)
    assert 0.5 <= time.monotonic() - start < 1.5
    time.sleep(0.2)
    assert recorder.count == 0, 'nothing may be commanded before the first /clock'


@pytest.mark.parametrize('robot', ROBOTS)
def test_startup_move_stops_with_an_error_after_its_own_timeout(ros, models, robot):
    """A start-up move longer than startup_move_timeout stops mid-move, then silence."""
    profile = profile_of(robot)
    upper = list(profile.upper_slots)
    # relayed at once, so the gate opens at the first command. The G1 moves its elbows 1.25
    # rad from hanging to home (at least 4.2 s at 0.3 rad/s); the H1-2 starts at home and
    # moves through its start-up postures back to it (at least 4 s at 1 rad/s)
    q0 = body_pose(profile, G1_LIMP_ARMS if robot == 'g1' else 'home')
    config = config_of(robot, CONFIGS[robot], startup_move_timeout=2.0)
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    recorder = CommandRecorder(ros, config['topics']['low_cmd'], profile)
    model = shared_model(ros, models, robot)
    with pytest.raises(RuntimeError, match=r'Moving \w+: not done within '
                                           r'controller.startup_move_timeout \(2 s\) of the '
                                           r'follow gate opening'):
        build(ros, model, config)
    stopped = time.monotonic()
    time.sleep(0.3)
    # stopped mid-move, and silent since
    assert np.max(np.abs(robot_.measured()[upper] - final_pose(profile, config))) > 0.1
    if robot == 'g1':
        elbow = robot_.measured()[profile.body_joints.index('left_elbow_joint')]
        assert 0.1 < elbow < G1_LIMP_ARMS[3] - 0.1, elbow
    assert recorder.count > 50
    assert all(s.t < stopped + 0.05 for s in recorder.samples), 'still publishing'


@pytest.mark.parametrize('robot', ROBOTS)
def test_every_command_holds_the_hold_targets_while_the_held_joints_sag(ros, models, robot):
    """Every command holds the hold targets, goal after goal, though the held joint sags."""
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    upper = list(profile.upper_slots)
    held = slots_of(profile, profile.held_joints)
    held_in_upper = [upper.index(slot) for slot in held]
    targets = [config['controller']['hold_targets'][joint] for joint in profile.held_joints]
    # the last held joint sags 0.02 rad below every command; each goal re-seeds the IK from
    # the measured pose, which must not drag the held joint's command down
    sag = np.zeros(len(profile.body_joints))
    sag[held[-1]] = 0.02
    q0 = body_pose(profile, 'home', targets)
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd', sag=sag)
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    recorder = CommandRecorder(ros, config['topics']['low_cmd'], profile)
    for _ in range(3):
        controller.clear_frame_tasks()
        controller.update_ik_solver()
        target = ee_transformations(controller)[0]
        target[0, 3] += 0.02
        controller.add_frame_task('left_task', profile.ee_frames[0], target)
        for _ in range(30):
            controller.control_step_reduced()
            time.sleep(controller.dt)
    commanded = np.array([s.q[held_in_upper] for s in recorder.samples])
    assert len(commanded) > 100
    assert np.max(np.abs(commanded - targets)) < 1e-6
    # the measured held joint sags once, it does not drift goal after goal
    assert abs(robot_.measured()[held[-1]] - (targets[-1] - 0.02)) < 1e-3


@pytest.mark.parametrize('robot, follow_tolerance', [
    ('h12', 0.05), ('h12', 0.0), ('g1', 0.05), ('g1', 0.0)],
    ids=['h12-gate', 'h12-no_gate', 'g1-gate', 'g1-no_gate'])
def test_waits_for_state_and_tracks_the_robot_through_engagement(
        ros, models, robot, follow_tolerance, monkeypatch, tmp_path):
    """Behind safety_node, commands wait for /lowstate and stay near the robot as it engages."""
    profile = profile_of(robot)
    controller_config, safety_config = SPLIT[robot]
    config = config_of(robot, controller_config, follow_tolerance=follow_tolerance)
    lowcmd = '/lowcmd'
    arms, held = STANDING[robot]
    q0 = body_pose(profile, arms, held)
    robot_ = RelayedRobot(ros, profile, q0, lowcmd)
    upper_in = CommandRecorder(ros, config['topics']['low_cmd'], profile, robot_)
    output = CommandRecorder(ros, lowcmd, profile, robot_)
    layer = SafetyNode(robot, safety_config, tmp_path)
    ros.on_close(layer.stop)
    opened = watch_gate_opening(monkeypatch)
    model = shared_model(ros, models, robot)
    probe = ros.node('probe')

    builder, built = build_in_thread(ros, model, config)
    # know when the controller listens, so /lowstate starts only after that
    assert wait_for(lambda: probe.count_subscribers('/lowstate') > 0, 30.0)
    time.sleep(0.5)
    assert upper_in.count == 0, 'nothing may be commanded before /lowstate'
    robot_.start()
    # nothing relays the commands yet: the robot does not follow for 2 s
    time.sleep(2.0)
    layer.start()
    # before golem_safety runs, from the controller's commands alone
    before = [s for s in upper_in.samples if s.t < layer.started]
    assert before[0].t >= robot_.started
    assert len(before) > 30
    gap_before = max(np.max(np.abs(s.q - s.measured)) for s in before)
    if follow_tolerance == 0.0:
        # without the gate the start-up runs open loop, far from the robot that is not
        # following: the jump the gate prevents (more than 0.3 rad on the H1-2; on the G1,
        # whose g1_split palm speed limit, 0.15 m/s, slows the move, more than 0.2 rad)
        assert gap_before > {'h12': 0.3, 'g1': 0.2}[robot]
        return

    builder.join(45.0)
    assert not builder.is_alive() and 'error' not in built, built.get('error')
    controller = built['controller']
    bound = follow_tolerance + SLACK
    # the measured pose swayed more than a command standing still could cover
    sway = [list(profile.upper_slots).index(slot) for slot in robot_.sway_slots]
    assert np.all(np.ptp(np.array([s.measured[sway] for s in before]), axis=0) > 2 * bound)
    assert gap_before <= bound
    # until golem_safety relays the upper input (its zero stream gives way to it), and with no
    # jump at engagement
    relaying = [s for s in output.samples if s.kp > 0.0]
    through = [s for s in upper_in.samples if s.t <= relaying[0].t]
    assert max(np.max(np.abs(s.q - s.measured)) for s in through) <= bound
    assert np.max(np.abs(relaying[0].q - relaying[0].measured)) <= bound, 'jump at engagement'

    # the gate opened on one golem_safety output sample
    assert controller.low_cmd_handler.following
    assert len(opened) == 1
    # then the start-up moves: the arms to their last start-up posture, the held joints at
    # their targets
    assert settles(robot_, final_pose(profile, config), 0.02)
    assert not layer.estopped(), layer.output()

    # engaged: the hold resists a push instead of following it
    push_and_check_the_hold(controller, robot_, [upper_in, output])


@pytest.mark.parametrize('robot', ROBOTS)
def test_split_mode_engages_then_holds_against_a_push(ros, models, robot, monkeypatch,
                                                      tmp_path):
    """In split mode safety_node engages the arms alone, and the hold resists a push."""
    profile = profile_of(robot)
    controller_config, safety_config = SPLIT[robot]
    config = config_of(robot, controller_config)
    # hanging on the gantry at the start-up's end pose: on the G1 the start-up has nothing
    # to move, and only golem_safety's /lowcmd can tell the controller it engaged
    q0 = np.zeros(len(profile.body_joints))
    q0[list(profile.upper_slots)] = final_pose(profile, config)
    robot_ = RelayedRobot(ros, profile, q0, '/lowcmd', sway=0.0)
    robot_.start()
    upper_in = CommandRecorder(ros, config['topics']['low_cmd'], profile, robot_)
    lowcmd = CommandRecorder(ros, '/lowcmd', profile, robot_)
    layer = SafetyNode(robot, safety_config, tmp_path)
    ros.on_close(layer.stop)
    opened = watch_gate_opening(monkeypatch)
    model = shared_model(ros, models, robot)

    layer.start()
    builder, built = build_in_thread(ros, model, config)
    assert wait_for(lambda: upper_in.count >= 100, 30.0)
    # golem_safety's zero stream engages each input on its own: the arms without the legs
    assert wait_for(lambda: opened, 5.0)
    builder.join(30.0)
    assert not builder.is_alive() and 'error' not in built, built.get('error')
    controller = built['controller']
    first = next(s for s in lowcmd.samples if s.kp > 0.0)
    # opened on one /lowcmd sample
    assert len(opened) == 1
    assert controller.low_cmd_handler.following
    assert np.max(np.abs(first.q - first.measured)) <= config['controller']['follow_tolerance']
    assert settles(robot_, final_pose(profile, config), 0.02)

    # engaged at its pose, the held joints pushed past the tolerance must not drag their
    # commands along
    push_and_check_the_hold(controller, robot_, [upper_in, lowcmd])
    assert not layer.estopped(), layer.output()


def test_start_up_steps_sleep_a_whole_period_after_their_work(ros, models, monkeypatch):
    """Each start-up step sleeps a whole control period after its work."""
    from golem_upper_ik.core.controller.upper_controller import UpperController
    from golem_upper_ik.core.low_cmd_handler import LowCmdHandler
    profile = profile_of('g1')
    config = config_of('g1', 'sim_split')
    # every step of both start-up moves takes 10 ms of work more
    steps = {'posture': [], 'hold': []}
    for cls, name, kind in ((UpperController, 'goto_reduced_configuration', 'posture'),
                            (LowCmdHandler, 'set_hold', 'hold')):
        def slow(self, *args, _call=getattr(cls, name), _kind=kind, **kwargs):
            """Note the step's time, add 10 ms of work, then step."""
            steps[_kind].append(time.monotonic())
            time.sleep(0.01)
            return _call(self, *args, **kwargs)
        monkeypatch.setattr(cls, name, slow)
    # the elbows 0.5 rad from home and the waist yaw 0.1 rad from its target
    q0 = body_pose(profile, 'home', [0.1, 0.0, 0.0])
    q0[slots_of(profile, ('left_elbow_joint', 'right_elbow_joint'))] = 0.5
    FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, 'g1')
    controller = build(ros, model, config)
    dt = controller.dt
    for kind in ('posture', 'hold'):
        times = steps[kind]
        assert len(times) > 8, (kind, len(times))
        # a step's period is its work and then a whole period, not the period less the work;
        # the work is the added 10 ms and the step's own, under 20 ms (a posture step's IK
        # with its self-collision barrier takes about 5 ms); a doubled period would not pass
        periods = np.diff(times)
        assert np.min(periods) >= dt + 0.01 - 1e-3, (kind, np.min(periods))
        assert np.median(periods) < dt + 0.03, (kind, np.median(periods))


@pytest.mark.parametrize('robot', ROBOTS)
def test_relay_starting_late_still_gets_the_whole_start_up_move(ros, models, robot,
                                                               monkeypatch, tmp_path):
    """A relay starting late still gets the whole start-up move budget, counted from engagement."""
    profile = profile_of(robot)
    controller_config, safety_config = LATE[robot]
    q0 = np.zeros(len(profile.body_joints))
    # Each start-up step moves a joint at most dq_lim x dt and then sleeps a whole control
    # period dt, so a move of d rad takes at least d / dq_lim s, plus the steps' work
    if robot == 'g1':
        # golem_safety starts 5 s into a 7 s wait for the engagement. The limp elbows hang
        # 1.25 rad from home: at sim_split's 1 rad/s the move takes at least 1.25 s, so the
        # start-up ends over 6.25 s after it began, and a 6 s move budget suffices only if
        # it counts from the gate opening
        q0[slots_of(profile, profile.enabled_joints)] = G1_LIMP_ARMS
        late, timeouts = 5.0, {'startup_timeout': 7.0, 'startup_move_timeout': 6.0}
    else:
        # golem_safety starts 5 s into a 7 s wait. From home the start-up postures move
        # 1.3 + 0.7 + 1.3 + 0.7 rad at 1 rad/s: at least 4 s (about 6 s here, the IK's work
        # added to each step), so the start-up ends over 9 s after it began; an 8.5 s budget
        late, timeouts = 5.0, {'startup_timeout': 7.0, 'startup_move_timeout': 8.5}
    config = config_of(robot, controller_config, **timeouts)
    robot_ = RelayedRobot(ros, profile, q0, '/lowcmd', sway=0.0)
    robot_.start()
    layer = SafetyNode(robot, safety_config, tmp_path, sim=robot == 'g1')
    ros.on_close(layer.stop)
    startup = watch_startup(monkeypatch)
    opened = watch_gate_opening(monkeypatch)
    model = shared_model(ros, models, robot)

    builder, built = build_in_thread(ros, model, config)
    assert startup['started'].wait(30.0)
    time.sleep(late)
    layer.start()
    builder.join(45.0)
    assert not builder.is_alive() and 'error' not in built, built.get('error')
    # engaged late, then moved to the end pose past the end of the wait for it and past the
    # move budget counted from the start of the start-up
    assert len(opened) == 1 and opened[0] - startup['start'] >= late
    assert startup['end'] - startup['start'] > config['controller']['startup_move_timeout']
    assert settles(robot_, final_pose(profile, config), 0.02)
    # the controller kept commanding: golem_safety never latched its estop
    assert not layer.estopped(), layer.output()


def covered(step, change):
    """Return the distance a joint covers from step (rad), its steps then shrinking by change."""
    steps = step - change * np.arange(int(step / change) + 2)
    return float(np.sum(steps[steps > 0.0]))


def test_stop_step_is_the_largest_step_that_stops_within_the_distance_left():
    """stop_step's step and the shrinking steps after it cover the distance left; longer, more."""
    from golem_upper_ik.core.controller.upper_controller import stop_step
    change = 5.0 / 30.0 ** 2
    for remaining in np.linspace(0.0, 0.5, 1001):
        step = float(stop_step(remaining, change))
        assert covered(step, change) <= remaining + 1e-12
        assert covered(step + 1e-6, change) > remaining
    # elementwise, and a distance left of 0 or less gives 0
    np.testing.assert_array_equal(stop_step(np.array([0.0, -0.1]), change), [0.0, 0.0])


def test_step_bounds_keep_the_change_and_brake_into_the_goal():
    """Each joint's bounds lie within change of its last step and stop within its distance left.

    A joint too fast to stop within it still keeps the change: the bounds are never empty.
    """
    from golem_upper_ik.core.controller.upper_controller import step_bounds, stop_step
    change = 5.0 / 30.0 ** 2
    rng = np.random.default_rng(0)
    for _ in range(200):
        remaining = rng.uniform(-0.1, 0.1, 14)
        last = rng.uniform(-0.035, 0.035, 14)
        low, high = step_bounds(remaining, last, change)
        assert np.all(low <= high)
        assert np.all(low >= last - change - 1e-15) and np.all(high <= last + change + 1e-15)
        stop = stop_step(np.abs(remaining), change)
        toward = np.where(remaining > 0.0, high, -low)
        can_stop = np.where(remaining > 0.0, stop >= last - change, stop >= -last - change)
        assert np.all(toward[can_stop] <= stop[can_stop] + 1e-15)


def test_accel_scale_speeds_up_along_the_step_and_brakes_win():
    """From rest the arm's step grows by change along the IK's step; a harder brake wins.

    The factor keeps the step's direction; when the IK's step needs a joint to slow by more
    than change, the factor is the braking one and the joint slows as the IK says.
    """
    from golem_upper_ik.core.controller.upper_controller import accel_scale
    change = 5.0 / 30.0 ** 2
    step = np.array([0.0333, -0.01, 0.0, 0.002])
    remaining = step * 10.0
    factor = accel_scale(step, remaining, np.zeros(4), change)
    assert np.max(np.abs(factor * step)) == pytest.approx(change)
    # the IK's step shrinks to a quarter of the last one, in a joint 1 mm from its goal
    last = np.array([0.03, 0.0, 0.0, 0.0])
    factor = accel_scale(np.array([0.001, 0.0, 0.0, 0.0]), np.array([0.001, 0.0, 0.0, 0.0]),
                         last, change)
    assert factor == pytest.approx(1.0)


def segment_changes(commands):
    """Return the largest change of step (rad) in a command sequence from rest to rest."""
    commands = np.asarray(commands, dtype=np.float64)
    rest = np.vstack([commands[:1], commands, commands[-1:]])
    return float(np.max(np.abs(np.diff(rest, n=2, axis=0))))


@pytest.mark.parametrize('robot, config_name', [
    ('h12', 'safety_split'), ('g1', 'sim_split'), ('g1', 'g1_split')])
def test_ik_steps_keep_the_acceleration_limit(ros, models, robot, config_name):
    """Every IK-stepped command changes each IK joint's step by at most ACCEL_LIMIT * dt^2.

    And no IK joint moves faster than controller.dq_lim (on the start-up moves, nor than
    ik_solver.JOINT_SPEED_CAP), and the grasp frames keep controller.v_lim and w_lim.

    Each move starts and ends at rest: the start-up postures (on the G1 from where its limp
    arms hang, the self-collision barrier near), a direct goal 10 cm forward and 5 cm up until
    the IK converges, and a start-up move toward a configuration past the left elbow's
    position limit, which the limit's brake stops at it.
    """
    from golem_upper_ik.core.controller.upper_controller import ACCEL_LIMIT
    profile = profile_of(robot)
    config = config_of(robot, config_name)
    model = shared_model(ros, models, robot)
    arms = G1_LIMP_ARMS if robot == 'g1' else 'home'
    robot_ = FollowingRobot(ros, profile, body_pose(profile, arms), '/lowcmd')
    controller = build(ros, model, config, init=False)
    ik_slots = slots_of(profile, profile.enabled_joints)
    change = ACCEL_LIMIT * controller.dt ** 2
    threshold = config['controller']['threshold_ik']
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)

    def commanded():
        """Return the IK joints' command."""
        return controller.low_cmd_handler.q_cmd[ik_slots].astype(np.float64)

    def start_goal():
        """Wait for the robot to reach the command, then start a goal from it."""
        command = commanded()
        assert wait_for(lambda: np.max(np.abs(robot_.measured()[ik_slots] - command)) < 1e-6,
                        2.0)
        controller.clear_frame_tasks()
        controller.update_ik_solver()
        return [commanded()]

    moves = {}
    sequence = start_goal()
    for name in profile.startup_sequence:
        posture = np.asarray(profile.named_configs[name], dtype=np.float64)
        for _ in range(600):
            controller.goto_reduced_configuration(posture)
            sequence.append(commanded())
            if np.max(np.abs(controller.ik_solver.q_reduced - posture)) < 1e-3:
                break
    moves['start-up'] = sequence

    left = ee_transformations(controller)[0]
    target = left.copy()
    target[:3, 3] += [0.10, 0.0, 0.05]
    sequence = start_goal()
    controller.add_frame_task('left_task', profile.ee_frames[0], target)
    for _ in range(600):
        converged = np.max(np.abs(controller.control_step_reduced())) < threshold
        sequence.append(commanded())
        if converged:
            break
    assert converged
    moves['direct'] = sequence

    # a move toward a configuration 0.15 rad past the left elbow's upper limit (from the direct
    # goal's end, the G1's lower limit lies behind the self-collision barrier)
    elbow = list(profile.enabled_joints).index('left_elbow_joint')
    reduced = model.model_body_reduced
    beyond = controller.ik_solver.q_reduced
    limit = reduced.upperPositionLimit[elbow]
    beyond[elbow] = limit + 0.15
    sequence = start_goal()
    for _ in range(300):
        controller.goto_reduced_configuration(beyond)
        sequence.append(commanded())
    # the brake took the elbow onto its limit
    assert abs(sequence[-1][elbow] - limit) < 0.005
    moves['into a limit'] = sequence

    from golem_upper_ik.core.ik_solver import JOINT_SPEED_CAP
    v_lim, w_lim = config['controller']['v_lim'], config['controller']['w_lim']
    dq_lim = config['controller']['dq_lim']
    for name, sequence in moves.items():
        assert len(sequence) > 10, name
        # float32 on the wire
        assert segment_changes(sequence) <= change + 1e-5, name
        # no joint faster than dq_lim; the start-up moves no faster than JOINT_SPEED_CAP either
        top = dq_lim if name == 'direct' else min(dq_lim, JOINT_SPEED_CAP)
        speed = np.max(np.abs(np.diff(np.asarray(sequence), axis=0))) / controller.dt
        assert speed <= top + 1e-4, (name, speed)
        # the speed limits still hold, measured between the commands' grasp-frame poses (the
        # controller takes them by the Jacobian at the measured pose, hence the 3 %)
        for frame in profile.ee_frames:
            poses = [model.get_frame_transformation_reduced(frame, q) for q in sequence]
            for before, after in zip(poses, poses[1:]):
                linear = np.linalg.norm(after[:3, 3] - before[:3, 3]) / controller.dt
                cosine = (np.trace(before[:3, :3].T @ after[:3, :3]) - 1.0) / 2.0
                angular = np.arccos(np.clip(cosine, -1.0, 1.0)) / controller.dt
                assert linear <= 1.03 * v_lim and angular <= 1.03 * w_lim, (name, frame)


def toward(bias, clip_side):
    """Return a bias (N*m) along the direction of clip_side (+1 the upper limit, -1 the lower)."""
    return clip_side * bias


@pytest.mark.parametrize('robot', ROBOTS)
def test_hold_bias_toward_a_clip_stops_at_its_bound(ros, models, robot):
    """A joint held on its clip integrates its bias toward it only up to kp * BIAS_PAST_CLIP.

    The left elbow's command sits on its nearer clip limit and a load pulls it 3 * BIAS_PAST_CLIP
    off it: its bias stops at the bound, BIAS_PAST_CLIP over kp short of the load, so the
    elbow rests short of its clip, neither converged nor pinned. The left shoulder roll, far
    from its limits under the same load over kp, integrates past that bound: the bound is
    per joint and freezes nothing else.
    """
    from golem_upper_ik.core.controller.upper_controller import BIAS_PAST_CLIP
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    clip = config['limits']['q_clip_limits']
    elbow = profile.body_joints.index('left_elbow_joint')
    roll = profile.body_joints.index('left_shoulder_roll_joint')
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    side = 1.0 if clip[elbow, 1] - q0[elbow] < q0[elbow] - clip[elbow, 0] else -1.0
    q = controller.low_cmd_handler.q_cmd.astype(np.float64)
    q[elbow] = clip[elbow, 1] if side > 0 else clip[elbow, 0]
    controller._apply_joint_position(q)
    # the load each joint's hold must cancel, N*m, pulling the elbow off its clip
    load = np.zeros(len(profile.body_joints))
    load[elbow] = side * 3.0 * BIAS_PAST_CLIP * kp[elbow]
    load[roll] = 3.0 * BIAS_PAST_CLIP * kp[roll]
    Spring(ros, robot_, controller, [elbow, roll], load, kp)
    # the robot settles under the load first: a hold started on the move's stale state would
    # see the motor saturated (kp times the 60 mrad jump) and bleed the bias (back_calculation)
    controller._apply_joint_position(q)
    settled = q[elbow] - load[elbow] / kp[elbow]
    assert wait_for(lambda: abs(controller.robot_model.state['q'][elbow] - settled) < 1e-4, 2.0)
    controller.init_steady_state()
    bound = BIAS_PAST_CLIP * kp[elbow]
    # the command is float32 on the wire: within 1 urad of the clip
    slack = 1e-6 * kp[elbow]
    for _ in range(120):
        controller.steady_state_step()
        assert toward(controller._tau_bias[elbow], side) <= bound + slack
        time.sleep(controller.dt)
    assert toward(controller._tau_bias[elbow], side) == pytest.approx(bound, abs=slack)
    assert controller._tau_bias[roll] > 1.5 * BIAS_PAST_CLIP * kp[roll]
    assert controller.steady_state_limited_joints == []
    # the elbow rests the load's excess over the bound short of its clip
    excess = (abs(load[elbow]) - bound) / kp[elbow]
    assert wait_for(lambda: abs(robot_.measured()[elbow] - (q[elbow] - side * excess)) < 1e-3,
                    2.0)


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_carried_bias_is_cut_as_the_command_reaches_the_clip(ros, models, robot):
    """A bias carried into a move is cut to kp * (distance inside the clip + BIAS_PAST_CLIP).

    The left elbow carries a bias toward its nearer clip limit worth 50 mrad over kp while its
    command steps from 60 mrad inside that limit onto it: after every command the bias is
    within the bound of that command, and once there, a stop (stop_joints) keeps it there.
    """
    from golem_upper_ik.core.controller.upper_controller import BIAS_PAST_CLIP
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    clip = config['limits']['q_clip_limits']
    elbow = profile.body_joints.index('left_elbow_joint')
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    side = 1.0 if clip[elbow, 1] - q0[elbow] < q0[elbow] - clip[elbow, 0] else -1.0
    limit = clip[elbow, 1] if side > 0 else clip[elbow, 0]
    controller._tau_bias[elbow] = side * 0.05 * kp[elbow]
    q = controller.low_cmd_handler.q_cmd.astype(np.float64)
    for inside in np.linspace(0.06, 0.0, 13):
        q[elbow] = limit - side * inside
        controller._apply_joint_position(q)
        assert toward(controller._tau_bias[elbow], side) <= (
            kp[elbow] * (inside + BIAS_PAST_CLIP + 1e-9))
    elbow_ids = [elbow]
    controller.stop_joints(elbow_ids, (np.zeros(1), np.array([side * 0.05 * kp[elbow]])))
    command = controller.low_cmd_handler.q_cmd.astype(np.float64)[elbow]
    assert clip[elbow, 0] - 1e-6 <= command <= clip[elbow, 1] + 1e-6
    inside = abs(limit - command)
    # float32 on the wire
    assert toward(controller._tau_bias[elbow], side) <= (
        kp[elbow] * (inside + BIAS_PAST_CLIP + 1e-6))


class Obstacle:
    """Hold some of a FollowingRobot's slots where an obstacle stops them, and load others.

    Each blocked slot stays at its q when this starts, whatever its command and torque bias;
    each loaded slot rests its load (N*m) over its kp below its command, less the controller's
    torque bias over kp, as Spring's do. A thread updates the robot's sag every 4 ms until the
    test's end.
    """

    def __init__(self, ros, robot, controller, blocked, loaded, load, kp):
        """Start holding blocked at their measured q and loading loaded."""
        self._stop = threading.Event()
        count = len(robot.profile.body_joints)
        blocked, loaded = list(blocked), list(loaded)
        load = np.asarray(load, dtype=np.float64)
        kp = np.asarray(kp, dtype=np.float64)
        self.q_blocked = robot.measured()[blocked]

        def run():
            """Set the sag from the commands and the bias until stopped."""
            while not self._stop.is_set():
                sag = np.zeros(count)
                q_cmd = controller.low_cmd_handler.q_cmd.astype(np.float64)
                sag[blocked] = q_cmd[blocked] - self.q_blocked
                sag[loaded] = (load[loaded] - controller._tau_bias[loaded]) / kp[loaded]
                robot.set_sag(sag)
                time.sleep(0.004)
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        ros.on_close(self.stop)

    def stop(self):
        """Stop updating the sag."""
        self._stop.set()
        self._thread.join(1.0)


def blocked_hold(ros, models, robot, push=0.02, load_over_kp=None, ticks=90):
    """Run a hold whose left shoulder pitch an obstacle stops push rad short of its command.

    The left elbow carries a load its bias must cancel (load_over_kp rad over kp, default three
    times BLOCK_BIAS): a free joint the hold has to integrate past the blocked-joint gate's
    budget. Returns (controller, robot, obstacle, ids, kp, ki, bias at the hold's start).
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_BIAS
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    ki = np.asarray(config['gains']['ki'], dtype=np.float64)
    pitch = profile.body_joints.index('left_shoulder_pitch_joint')
    elbow = profile.body_joints.index('left_elbow_joint')
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    q = controller.low_cmd_handler.q_cmd.astype(np.float64)
    # the command runs push past where the obstacle holds the joint, as a hand pressed into a
    # table holds its arm's joints off their commands
    q[pitch] += push
    controller._apply_joint_position(q)
    load = np.zeros(len(profile.body_joints))
    load[elbow] = (3.0 * BLOCK_BIAS if load_over_kp is None else load_over_kp) * kp[elbow]
    obstacle = Obstacle(ros, robot_, controller, [pitch], [elbow], load, kp)
    assert wait_for(lambda: abs(robot_.measured()[pitch] - obstacle.q_blocked[0]) < 1e-9, 1.0)
    controller.bias_joints = controller.arm_joint_ids(['left'])
    controller.init_steady_state()
    start = controller._tau_bias.copy()
    for _ in range(ticks):
        controller.steady_state_step()
        time.sleep(controller.dt)
    return controller, robot_, obstacle, (pitch, elbow), kp, ki, start


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_blocked_joint_stops_integrating_and_a_free_one_converges(ros, models, robot):
    """A joint an obstacle holds stops integrating near kp * BLOCK_BIAS; a free one converges.

    The left shoulder pitch, its command 20 mrad past where an obstacle holds it, would wind
    its bias toward the torque clip; it stops within one tick's increment of BLOCK_BIAS over kp
    and stays there, the hold neither converged nor pinned. The left elbow, under a load three
    times that budget, answers its bias, so the gate leaves it to integrate the whole load and
    reach its command.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_BIAS
    controller, robot_, _, (pitch, elbow), kp, ki, start = blocked_hold(ros, models, robot)
    pushed = controller._tau_bias[pitch] - start[pitch]
    # one control tick's increment (two, for a late tick the clock owed) past the budget
    tick = ki[pitch] * 0.02 * controller.dt
    assert kp[pitch] * BLOCK_BIAS < pushed <= kp[pitch] * BLOCK_BIAS + 2.0 * tick
    assert controller._steady['blocked'][pitch]
    assert not controller._steady['blocked'][elbow]
    assert controller.steady_state_limited_joints == []
    assert not controller.steady_state_step()
    assert controller._tau_bias[elbow] == pytest.approx(3.0 * BLOCK_BIAS * kp[elbow],
                                                        rel=0.05)
    assert abs(robot_.measured()[elbow] - controller.low_cmd_handler.q_cmd[elbow]) < 1e-3
    # the blocked joint's bias holds where it stopped while the hold goes on
    for _ in range(15):
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert controller._tau_bias[pitch] - start[pitch] == pytest.approx(pushed, abs=1e-9)


class Sticking:
    """Load one of a FollowingRobot's slots, which answers its bias, rests a while, then answers.

    The slot settles where a PD at kp would under its load (N*m) and the controller's torque
    bias, (load - bias) / kp below its command, with a TAU_S lag, and /lowstate reports the
    rate it moves as its dq. Once it has moved stick_after (rad) from where it started, it
    rests (dq 0) until the bias the controller added since it started reaches release_at over
    kp (rad), then answers again: the left elbow's signature in the H1-2 RoboCasa sim's holds
    while the robot walks. pushed_at_release and moved_at_release (rad) record the rest's end.
    A thread updates the robot every ms until the test's end.
    """

    TAU_S = 0.02

    def __init__(self, ros, robot, controller, slot, load, kp, stick_after, release_at):
        """Start loading slot from its measured state and the controller's bias now."""
        self._stop = threading.Event()
        count = len(robot.profile.body_joints)
        bias_start = float(controller._tau_bias[slot])
        settled = (load - bias_start) / kp
        self.pushed_at_release = None
        self.moved_at_release = None

        def run():
            """Move the slot's sag toward its PD settling point, or rest, until stopped."""
            sag, stuck, last = settled, False, time.monotonic()
            while not self._stop.is_set():
                now = time.monotonic()
                bias = float(controller._tau_bias[slot])
                pushed = (bias - bias_start) / kp
                if self.pushed_at_release is None and not stuck and settled - sag >= stick_after:
                    stuck = True
                if stuck and pushed >= release_at:
                    stuck = False
                    self.pushed_at_release, self.moved_at_release = pushed, settled - sag
                before = sag
                if not stuck:
                    # the first-order lag, exact for any step however late the thread runs
                    target = (load - bias) / kp
                    sag = target + (sag - target) * np.exp(-(now - last) / self.TAU_S)
                rate = (sag - before) / max(now - last, 1e-6)
                last = now
                full, dq = np.zeros(count), np.zeros(count)
                full[slot], dq[slot] = sag, -rate
                robot.set_sag(full, dq)
                time.sleep(0.001)
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        ros.on_close(self.stop)

    def stop(self):
        """Stop updating the slot."""
        self._stop.set()
        self._thread.join(1.0)


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_joint_that_rests_while_its_bias_rises_then_answers_is_not_blocked(ros, models, robot):
    """A joint resting while its bias rises past kp * BLOCK_BIAS, having answered, is not blocked.

    The left elbow, under a load 20 mrad over kp below its command, answers the hold's bias
    for 4 mrad, rests while the bias the hold added rises to 12.5 mrad over kp (past
    BLOCK_BIAS), then answers again (Sticking). The bias it has not answered stays under
    BLOCK_BIAS, so the gate leaves it to integrate the whole load and reach its command.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_BIAS
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    elbow = profile.body_joints.index('left_elbow_joint')
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    command = controller.low_cmd_handler.q_cmd.astype(np.float64)[elbow]
    load = 0.02 * kp[elbow]
    sticking = Sticking(ros, robot_, controller, elbow, load, kp[elbow], 0.004, 0.0125)
    assert wait_for(lambda: abs(controller.robot_model.state['q'][elbow] - (command - 0.02))
                    < 1e-4, 2.0)
    controller.bias_joints = controller.arm_joint_ids(['left'])
    controller.init_steady_state()
    for _ in range(90):
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert sticking.pushed_at_release is not None
    assert sticking.pushed_at_release > BLOCK_BIAS
    assert sticking.moved_at_release < 0.5 * BLOCK_BIAS
    assert not controller._steady['blocked'].any()
    assert controller._tau_bias[elbow] == pytest.approx(load, rel=0.05)
    assert abs(robot_.measured()[elbow] - command) < 1e-3


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_stale_state_blocks_no_joint(ros, models, robot):
    """No joint is blocked on a /lowstate older than STATE_MAX_AGE; on fresh ones the held one is.

    /lowstate stops as the blocked hold (blocked_hold) begins, so the hold sees every joint
    where it was while the shoulder pitch's bias rises past kp * BLOCK_BIAS: no joint is
    blocked. Once /lowstate resumes, the shoulder pitch, which the obstacle still holds, is
    blocked, and the loaded elbow, which has answered its bias, is not.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_BIAS, STATE_MAX_AGE
    controller, robot_, _, (pitch, elbow), kp, _, start = blocked_hold(ros, models, robot,
                                                                       ticks=0)
    robot_.stop_state()
    time.sleep(1.5 * STATE_MAX_AGE)
    for _ in range(20):
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert controller._tau_bias[pitch] - start[pitch] > kp[pitch] * BLOCK_BIAS
    assert not controller._steady['blocked'].any()
    robot_.resume_state()
    for _ in range(15):
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert controller._steady['blocked'][pitch]
    assert not controller._steady['blocked'][elbow]


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_next_goal_releases_the_bias_a_blocked_hold_added(ros, models, robot):
    """The next goal starts the blocked joint at the bias its hold began with; others keep theirs.

    After the blocked hold, update_ik_solver (every goal's start) puts the shoulder pitch's
    bias back where the hold found it, keeps the elbow's integrated load, and releases nothing
    at the goal after.
    """
    controller, _, _, (pitch, elbow), _, _, start = blocked_hold(ros, models, robot)
    elbow_bias = controller._tau_bias[elbow]
    assert controller._tau_bias[pitch] != pytest.approx(start[pitch])
    controller.update_ik_solver()
    assert controller._tau_bias[pitch] == pytest.approx(start[pitch], abs=1e-9)
    assert controller._tau_bias[elbow] == pytest.approx(elbow_bias, abs=1e-9)
    controller._tau_bias[pitch] = 1.0
    controller.update_ik_solver()
    assert controller._tau_bias[pitch] == 1.0


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_stop_after_a_released_blocked_hold_stays_at_the_held_command(ros, models, robot):
    """A goal canceled after the release stops the blocked joint at its last command, no deeper.

    The release comes before the goal takes its stop reference (stop_joints), so the stop
    adds no released bias over kp to the joint's resting offset: the shoulder pitch's stop
    command is where its hold left it, the obstacle's position plus BLOCK_LEAD.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_LEAD
    controller, robot_, obstacle, (pitch, _), _, _, _ = blocked_hold(ros, models, robot)
    held = controller.low_cmd_handler.q_cmd.astype(np.float64)[pitch]
    joints = controller.arm_joint_ids(['left'])
    controller.update_ik_solver()
    reference = controller.stop_reference(joints)
    controller.stop_joints(joints, reference)
    command = controller.low_cmd_handler.q_cmd.astype(np.float64)[pitch]
    # float32 on the wire
    assert command == pytest.approx(held, abs=1e-5)
    assert command == pytest.approx(obstacle.q_blocked[0] + BLOCK_LEAD, abs=1e-5)


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_bias_holding_a_joint_off_its_clip_is_never_blocked_or_released(ros, models, robot):
    """A joint an obstacle pushes past its clip integrates back, and the next goal keeps that bias.

    The left elbow's command sits on its nearer clip limit and an obstacle holds it 10 mrad past
    that limit: its hold pushes it back inside, it does not move, yet the gate neither blocks
    it (its bias keeps growing past kp * BLOCK_BIAS) nor releases it at the next goal.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_BIAS
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    clip = config['limits']['q_clip_limits']
    elbow = profile.body_joints.index('left_elbow_joint')
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    side = 1.0 if clip[elbow, 1] - q0[elbow] < q0[elbow] - clip[elbow, 0] else -1.0
    limit = clip[elbow, 1] if side > 0 else clip[elbow, 0]
    q = controller.low_cmd_handler.q_cmd.astype(np.float64)
    q[elbow] = limit
    sag = np.zeros(len(profile.body_joints))
    sag[elbow] = -side * 0.01
    robot_.set_sag(sag)
    controller._apply_joint_position(q)
    assert wait_for(lambda: abs(robot_.measured()[elbow] - (limit + side * 0.01)) < 1e-5, 1.0)
    Obstacle(ros, robot_, controller, [elbow], [], np.zeros(len(profile.body_joints)), kp)
    controller.bias_joints = controller.arm_joint_ids(['left'])
    controller.init_steady_state()
    start = controller._tau_bias[elbow]
    for _ in range(45):
        controller.steady_state_step()
        time.sleep(controller.dt)
    back = -side * (controller._tau_bias[elbow] - start)
    assert back > 2.0 * BLOCK_BIAS * kp[elbow]
    assert not controller._steady['blocked'][elbow]
    bias = controller._tau_bias[elbow]
    controller.update_ik_solver()
    assert controller._tau_bias[elbow] == pytest.approx(bias, abs=1e-9)


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_blocked_joint_is_pressed_no_further_than_block_lead(ros, models, robot):
    """A command leads a blocked joint by BLOCK_LEAD at most, through the next goal, only inward.

    The hold that blocks the left shoulder pitch, its command 20 mrad past the obstacle, cuts
    the command to BLOCK_LEAD past it; the next goal's commands that would press further are
    cut there too, while one away from the obstacle goes through; the goal after, with no new
    block, commands as asked. The free elbow is never cut.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_LEAD
    controller, _, obstacle, (pitch, elbow), _, _, _ = blocked_hold(ros, models, robot)
    wall = obstacle.q_blocked[0]
    q_cmd = controller.low_cmd_handler.q_cmd.astype(np.float64)
    assert q_cmd[pitch] == pytest.approx(wall + BLOCK_LEAD, abs=1e-5)

    def commanded(pitch_q, elbow_shift=0.0):
        """Command the hold's pose with the pitch at pitch_q; return the pitch and elbow sent."""
        q = controller.low_cmd_handler.q_cmd.astype(np.float64)
        q[pitch] = pitch_q
        q[elbow] += elbow_shift
        controller._apply_joint_position(q)
        sent = controller.low_cmd_handler.q_cmd.astype(np.float64)
        return sent[pitch], sent[elbow], q[elbow]

    controller.update_ik_solver()
    sent, elbow_sent, elbow_asked = commanded(wall + 0.05, 0.03)
    assert sent == pytest.approx(wall + BLOCK_LEAD, abs=1e-5)
    assert elbow_sent == pytest.approx(elbow_asked, abs=1e-5)
    sent, _, _ = commanded(wall - 0.05)
    assert sent == pytest.approx(wall - 0.05, abs=1e-5)
    controller.update_ik_solver()
    sent, _, _ = commanded(wall + 0.05)
    assert sent == pytest.approx(wall + 0.05, abs=1e-5)


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_hold_integral_stops_at_its_range(ros, models, robot):
    """A free joint whose load needs twice its limits.integral integrates no further than it.

    The left elbow answers its bias (a spring, never blocked) but its load is twice the
    config's integral range: the bias stops at the range and the elbow rests the rest of
    the load over kp short of its command.
    """
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    elbow = profile.body_joints.index('left_elbow_joint')
    limit = config['limits']['integral_limits'][elbow]
    assert limit < config['limits']['tau_clip_limits'][elbow]
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    load = np.zeros(len(profile.body_joints))
    load[elbow] = 2.0 * limit
    Spring(ros, robot_, controller, [elbow], load, kp)
    controller.bias_joints = controller.arm_joint_ids(['left'])
    controller.init_steady_state()
    for _ in range(150):
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert controller._tau_bias[elbow] == pytest.approx(limit, abs=1e-6)
    command = controller.low_cmd_handler.q_cmd.astype(np.float64)[elbow]
    assert wait_for(lambda: abs(robot_.measured()[elbow] - (command - limit / kp[elbow])) < 1e-3,
                    2.0)


def test_a_saturated_motor_keeps_no_increment_that_pushes_it_further():
    """saturated_increment drops a step into a saturated motor and keeps every other."""
    from golem_upper_ik.core.controller.upper_controller import saturated_increment
    limit = np.array([10.0, 10.0, 10.0, 10.0])
    tau = np.array([10.0, -12.0, 10.0, 9.0])
    increment = np.array([0.5, -0.5, -0.5, 0.5])
    np.testing.assert_array_equal(saturated_increment(increment, tau, limit),
                                  [0.0, 0.0, -0.5, 0.5])


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_hold_into_a_saturated_motor_does_not_integrate(ros, models, robot):
    """A joint whose command leads an obstacle by 1.5 times its effort over kp never integrates.

    The left shoulder pitch is held where its PD alone asks more than the joint table's effort
    limit: its bias does not grow toward it over the hold, while the free elbow under its load
    still integrates.
    """
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    pitch = profile.body_joints.index('left_shoulder_pitch_joint')
    push = 1.5 * profile.tau_max[pitch] / np.asarray(config['gains']['kp'])[pitch]
    controller, _, _, (pitch, elbow), _, _, start = blocked_hold(ros, models, robot, push=push)
    # no growth toward the saturation (the back-calculation may bleed it the other way)
    assert controller._tau_bias[pitch] <= start[pitch] + 1e-9
    assert abs(controller._tau_bias[elbow] - start[elbow]) > 0.0


def test_back_calculation_bleeds_only_the_excess_over_the_limit():
    """back_calculation returns (clip - tau) / t_track * dt, 0 within the limit or without ki."""
    from golem_upper_ik.core.controller.upper_controller import back_calculation
    out = back_calculation([12.0, -15.0, 5.0, 20.0], [10.0, 10.0, 10.0, 10.0],
                           [0.1, 0.2, 0.1, np.inf], 0.02)
    np.testing.assert_allclose(out, [-0.4, 0.5, 0.0, 0.0])


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_saturated_hold_bleeds_its_bias(ros, models, robot):
    """A hold whose carried bias pushes a saturated motor further bleeds that bias back.

    The left shoulder pitch rests against an obstacle with its command 1.3 times its effort over
    kp past it and a carried bias of 0.8 times its integral range pushing the same way: the
    motor is asked past its limit, and over the hold the bias falls toward where the asked
    torque is the limit, at the tracking time's rate (without the back-calculation it would
    only stop growing).
    """
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    pitch = profile.body_joints.index('left_shoulder_pitch_joint')
    effort = profile.tau_max[pitch]
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    limit = config['limits']['integral_limits'][pitch]
    q = controller.low_cmd_handler.q_cmd.astype(np.float64)
    q[pitch] += 1.3 * effort / kp[pitch]
    controller._tau_bias[pitch] = 0.8 * limit
    controller._apply_joint_position(q)
    Obstacle(ros, robot_, controller, [pitch], [], np.zeros(len(profile.body_joints)), kp)
    controller.bias_joints = controller.arm_joint_ids(['left'])
    controller.init_steady_state()
    start = controller._tau_bias[pitch]
    for _ in range(60):
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert controller._tau_bias[pitch] < start - 0.5 * limit


@pytest.mark.parametrize('robot', ROBOTS)
@pytest.mark.parametrize('over', [0.5, 1.0, 3.0])
def test_a_blocked_joint_that_then_carries_a_load_settles_at_an_offset(ros, models, robot, over):
    """A blocked joint left under a load past its range rests at a bounded offset, sagging no more.

    The left elbow, its command 20 mrad past an obstacle, is flagged at the obstacle (its
    anchor). The obstacle then gives way to a steady load of the integral range plus over times
    kp * BLOCK_LEAD against the push. The next goal, its bias released to 0, commands the elbow
    no further than the anchor plus BLOCK_LEAD, so it rests load / kp below that and stays there
    instead of following its sag down (the anchor does not move back). Its hold builds the bias
    to the range without flagging the elbow again: the elbow then rests over * BLOCK_LEAD below
    its command, so at over 1 or more it stays at or below its anchor, and under 1 it moves the
    anchor on until its command reaches the target, resting that far short of it. The goal after
    commands it as asked.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_LEAD
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    elbow = profile.body_joints.index('left_elbow_joint')
    limit = config['limits']['integral_limits'][elbow]
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    count = len(profile.body_joints)
    obstacle = Obstacle(ros, robot_, controller, [elbow], [], np.zeros(count), kp)
    wall = obstacle.q_blocked[0]
    target = controller.low_cmd_handler.q_cmd.astype(np.float64)
    target[elbow] += 0.02
    controller._apply_joint_position(target)
    controller.bias_joints = controller.arm_joint_ids(['left'])
    controller.init_steady_state()
    deadline = time.monotonic() + 4.0
    while not controller._steady['blocked'][elbow] and time.monotonic() < deadline:
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert controller._steady['blocked'][elbow]
    assert controller._lead[elbow] == (1.0, pytest.approx(wall, abs=1e-9))
    obstacle.stop()
    load = np.zeros(count)
    load[elbow] = limit + over * kp[elbow] * BLOCK_LEAD
    Obstacle(ros, robot_, controller, [], [elbow], load, kp)
    controller.update_ik_solver()
    assert controller._tau_bias[elbow] == pytest.approx(0.0, abs=1e-9)
    rest = wall + BLOCK_LEAD - load[elbow] / kp[elbow]
    for _ in range(2):
        for _ in range(25):
            controller._apply_joint_position(target)
            time.sleep(controller.dt)
        sent = controller.low_cmd_handler.q_cmd[elbow]
        assert sent == pytest.approx(wall + BLOCK_LEAD, abs=1e-5)
        assert wait_for(lambda: abs(robot_.measured()[elbow] - rest) < 1e-4, 1.0)
    controller.init_steady_state()
    for _ in range(int(3.0 / controller.dt)):
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert not controller._steady['blocked'][elbow]
    assert controller._tau_bias[elbow] == pytest.approx(limit, abs=1e-6)
    sent = controller.low_cmd_handler.q_cmd[elbow]
    settled = target[elbow] - over * BLOCK_LEAD if over < 1.0 else wall + (1.0 - over) * BLOCK_LEAD
    assert rest - 1e-4 < settled <= target[elbow]
    assert sent <= target[elbow] + 1e-5
    assert wait_for(lambda: abs(robot_.measured()[elbow] - settled) < 1e-4, 1.0)
    controller.update_ik_solver()
    assert elbow not in controller._lead
    controller._apply_joint_position(target)
    assert controller.low_cmd_handler.q_cmd[elbow] == pytest.approx(target[elbow], abs=1e-5)


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_anchor_holds_through_the_next_goal(ros, models, robot):
    """A blocked joint's anchor limits it through the whole next goal, then lets go.

    The left shoulder pitch, blocked at the obstacle (its anchor), is cut to BLOCK_LEAD past
    it in the next goal, still after that goal has commanded it 50 mrad back from the anchor;
    the goal after, with no new block, commands it as asked.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_LEAD
    controller, _, obstacle, (pitch, _), _, _, _ = blocked_hold(ros, models, robot)
    wall = obstacle.q_blocked[0]
    assert controller._lead[pitch][1] == pytest.approx(wall, abs=1e-9)

    def commanded(pitch_q):
        """Command the last command with the pitch at pitch_q; return the pitch sent."""
        q = controller.low_cmd_handler.q_cmd.astype(np.float64)
        q[pitch] = pitch_q
        controller._apply_joint_position(q)
        return float(controller.low_cmd_handler.q_cmd[pitch])

    controller.update_ik_solver()
    assert commanded(wall + 0.05) == pytest.approx(wall + BLOCK_LEAD, abs=1e-5)
    assert commanded(wall - 0.05) == pytest.approx(wall - 0.05, abs=1e-5)
    assert commanded(wall + 0.05) == pytest.approx(wall + BLOCK_LEAD, abs=1e-5)
    controller.update_ik_solver()
    assert commanded(wall + 0.05) == pytest.approx(wall + 0.05, abs=1e-5)


@pytest.mark.parametrize('robot', ROBOTS)
@pytest.mark.parametrize('case', ['blocked', 'free', 'loaded'])
def test_a_flagged_joint_reaches_the_next_goal_only_if_it_moves(ros, models, robot, case):
    """A flagged joint's limit follows its progress: freed, it reaches its goal; held, it stays.

    The left elbow, its command 20 mrad past an obstacle, is flagged at the obstacle. The next
    goal asks for it 100 mrad past the obstacle, in the direction its hold pushed it, with a
    move and then a hold. Still blocked, it is commanded no further than the anchor plus
    BLOCK_LEAD throughout and stays at the obstacle. Freed, its anchor follows it and it reaches
    the goal; freed under a load of 1.5 times kp * BLOCK_LEAD against the push (inside its
    integral range), it rests that load over kp short of the cut command through the move,
    below its anchor, and the hold's integral lifts it until it reaches the goal.
    """
    from golem_upper_ik.core.controller.upper_controller import BLOCK_LEAD
    profile = profile_of(robot)
    config = config_of(robot, CONFIGS[robot])
    kp = np.asarray(config['gains']['kp'], dtype=np.float64)
    elbow = profile.body_joints.index('left_elbow_joint')
    q0 = body_pose(profile, 'prep' if robot == 'h12' else 'home')
    robot_ = FollowingRobot(ros, profile, q0, '/lowcmd')
    model = shared_model(ros, models, robot)
    controller = build(ros, model, config, init=False)
    assert wait_for(lambda: controller.low_cmd_handler.following, 2.0)
    count = len(profile.body_joints)
    obstacle = Obstacle(ros, robot_, controller, [elbow], [], np.zeros(count), kp)
    wall = obstacle.q_blocked[0]
    q = controller.low_cmd_handler.q_cmd.astype(np.float64)
    q[elbow] += 0.02
    controller._apply_joint_position(q)
    controller.bias_joints = controller.arm_joint_ids(['left'])
    controller.init_steady_state()
    deadline = time.monotonic() + 4.0
    while not controller._steady['blocked'][elbow] and time.monotonic() < deadline:
        controller.steady_state_step()
        time.sleep(controller.dt)
    assert controller._steady['blocked'][elbow]
    assert controller._lead[elbow][0] == 1.0
    target = q.copy()
    target[elbow] = wall + 0.1
    # the next goal starts (its bias released) before the obstacle gives way
    controller.update_ik_solver()
    load = np.zeros(count)
    if case != 'blocked':
        obstacle.stop()
        load[elbow] = 1.5 * kp[elbow] * BLOCK_LEAD if case == 'loaded' else 0.0
        assert load[elbow] < config['limits']['integral_limits'][elbow]
        Obstacle(ros, robot_, controller, [], [elbow], load, kp)
        time.sleep(0.02)
    sent = []
    for _ in range(25):
        controller._apply_joint_position(target)
        sent.append(float(controller.low_cmd_handler.q_cmd[elbow]))
        time.sleep(controller.dt)
    if case == 'loaded':
        # the move alone: the load holds the elbow below its anchor, which does not move
        assert sent[-1] == pytest.approx(wall + BLOCK_LEAD, abs=1e-5)
        assert wait_for(lambda: abs(robot_.measured()[elbow]
                                    - (wall + BLOCK_LEAD - load[elbow] / kp[elbow])) < 1e-4, 1.0)
    controller.init_steady_state()
    for _ in range(int(3.0 / controller.dt)):
        controller.steady_state_step()
        sent.append(float(controller.low_cmd_handler.q_cmd[elbow]))
        time.sleep(controller.dt)
    if case == 'blocked':
        assert max(sent) == pytest.approx(wall + BLOCK_LEAD, abs=1e-5)
        assert robot_.measured()[elbow] == pytest.approx(wall, abs=1e-9)
        assert controller._lead[elbow][1] == pytest.approx(wall, abs=1e-9)
        return
    assert sent[-1] == pytest.approx(target[elbow], abs=1e-5)
    assert wait_for(lambda: abs(robot_.measured()[elbow] - target[elbow]) < 1e-3, 1.0)
    assert controller._tau_bias[elbow] == pytest.approx(load[elbow],
                                                        abs=0.05 * kp[elbow] * BLOCK_LEAD)
    assert not controller._steady['blocked'][elbow]
