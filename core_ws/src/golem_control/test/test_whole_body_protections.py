"""
Test what the whole-body controller must bound, hold and refuse (no ROS nodes).

Ported from lmg_deploy's test_controller.py and test_node_config.py. The actors are stand-ins;
the export, the robot model and the IK are the shipped ones.
"""

import numpy as np
import pytest
from whole_body_harness import Actor, make_controller, state_at, term_slice, UPPER


STOPPED_SHORT = 0.015     # m: a hand farther from its arrived arm's target is held off
# Nm: the most a hand held off its goal may go on pressing with, torso and then each arm
HOLD_TORQUE = np.array([5.0] + [5.0, 5.0, 5.0, 5.0, 2.5, 2.5, 2.5] * 2)
GIVE_WAY_RAD = 0.05       # rad: an arm that pressed gives way by at most this a joint


def rest_goal(ctrl, arms=(0, 1)):
    """Return the grasp goal at the default joints for arms, {arm: (position, quaternion)}."""
    poses = ctrl.grasp_poses(ctrl.default)
    return {arm: poses[arm] for arm in arms}


# -- an export the controller would misread ------------------------------------------------

@pytest.mark.parametrize('actor', ['legs', 'arms'])
@pytest.mark.parametrize('change', ['unknown', 'missing'])
def test_an_export_with_other_observation_terms_is_refused_at_start(actor, change):
    """SAFETY: a term it cannot build, or a sum unlike num_obs, is refused before it engages."""
    terms = make_controller().cfg[f'{actor}_obs_terms']
    terms = [*terms[:-1], 'height_scan'] if change == 'unknown' else terms[:-1]
    with pytest.raises(ValueError, match=f'{actor}_obs_terms'):
        make_controller(**{f'{actor}_obs_terms': terms})


@pytest.mark.parametrize('key', ['arm_residual_scales', 'prepose_ranges', 'arm_range'])
def test_an_export_that_lost_a_value_set_by_hand_is_refused(key):
    """SAFETY: a fresh export without a hand-set value is refused by name, not run without it."""
    with pytest.raises(ValueError, match=key):
        make_controller(**{key: None})


def test_action_scales_for_another_number_of_joints_are_refused():
    """SAFETY: scales that do not fit the actor's joints are refused at the start."""
    with pytest.raises(ValueError, match='leg_action_scales'):
        make_controller(leg_action_scales=[0.25] * 11)


@pytest.mark.parametrize('imu', [
    {'source': 'livox', 'frame': 'livox_imu_link', 'gyro_lowpass_hz': 8.0},
    {'frame': 'imu_link', 'gyro_lowpass_hz': 8.0},
    {'source': 'livox', 'orientation': 'calibrated'},
])
def test_an_export_off_the_torso_imu_is_refused(imu):
    """SAFETY: an export trained on another IMU than /lowstate's torso IMU is refused."""
    with pytest.raises(ValueError):
        make_controller(imu=imu)


# -- point 11: an arm solve that fails -----------------------------------------------------

def test_a_qp_without_a_solution_keeps_the_last_arm_target(monkeypatch):
    """SAFETY: legs and arms go on with finite targets when the arms' QP has no solution."""
    from golem_control.ik import solver
    ctrl = make_controller()
    state = state_at(ctrl.default)
    ctrl.reset(state)
    goal = rest_goal(ctrl, [0])

    def fail(*args, **kwargs):
        """Fail as Pink does when the solver finds nothing."""
        raise solver.pink.exceptions.NoSolutionFound(None, None)

    kept = ctrl.seed_q.copy()
    monkeypatch.setattr(solver.pink, 'solve_ik', fail)
    ctrl.request_grasp_goal({0: (goal[0][0] + [0.05, 0.0, 0.05], goal[0][1])})
    assert np.isfinite(ctrl.step(state).q).all()
    np.testing.assert_allclose(ctrl.seed_q, kept, atol=1e-9)
    assert 'NoSolutionFound' in ctrl.take_arm_fault()


# -- point 21: the arms' integral ----------------------------------------------------------

def test_an_unreachable_goal_winds_nothing_up():
    """SAFETY: at rest short of a goal out of reach the integral adds nothing."""
    ctrl = make_controller(torque_headroom=None)
    ctrl.reset(state_at(ctrl.default))
    goal = rest_goal(ctrl)
    ctrl.request_grasp_goal({a: (p + [0.0, 0.0, -0.14], o) for a, (p, o) in goal.items()})
    for _ in range(150):
        ctrl.step(state_at(ctrl.default))
    assert ctrl.seed_error > 0.02
    np.testing.assert_allclose(ctrl.arm_pipeline.integral, 0.0, atol=1e-9)
    assert not ctrl.arm_pipeline.frozen


# -- point 6 and the bounds on what is sent ------------------------------------------------

@pytest.mark.parametrize('command', [(3.0, -3.0, 5.0), (-3.0, 3.0, -5.0)])
def test_the_velocity_command_stays_in_the_trained_range(command):
    """SAFETY: the actors never see more than the export's command_ranges (point 6)."""
    ctrl = make_controller()
    ctrl.reset(state_at(ctrl.default))
    ctrl.set_velocity_command(*command)
    for _ in range(600):
        ctrl.step(state_at(ctrl.default))
    ranges = ctrl.cfg['command_ranges']
    side = 1 if command[0] > 0 else 0
    want = [ranges['lin_vel_x'][side], ranges['lin_vel_y'][1 - side], ranges['ang_vel_z'][side]]
    seen = ctrl.legs_net.inputs[-1][term_slice(ctrl.cfg, 'legs', 'velocity_commands')]
    np.testing.assert_allclose(seen, want, atol=1e-3)


def saturated(sign=1.0, **overrides):
    """Return a controller whose actors ask for far too much."""
    return make_controller(legs=Actor(np.full(12, 1e3)), arms=Actor(np.full(15, sign * 1e3)),
                           arm_residual_scales=[1.0] * 15, **overrides)


def test_targets_stay_inside_the_exports_limits():
    """SAFETY: saturated actions leave every target inside target_limits and the profile's."""
    ctrl = saturated(torque_headroom=None)
    ctrl.reset(state_at(ctrl.default))
    for _ in range(100):
        cmd = ctrl.step(state_at(ctrl.default))
    limits = np.array([ctrl.cfg['target_limits'][name] for name in ctrl.profile.body_joints])
    low = np.maximum(limits[:, 0], ctrl.profile.q_low)
    high = np.minimum(limits[:, 1], ctrl.profile.q_high)
    assert np.all(cmd.q <= high + 1e-12) and np.all(cmd.q >= low - 1e-12)
    assert np.abs(cmd.q - ctrl.default).max() > 0.3        # the actors did pull


def test_torque_headroom_bounds_the_pd_demand():
    """SAFETY: each target's PD torque at the measured state is within the headroom's share."""
    ctrl = saturated(-1.0)
    dq = np.random.default_rng(0).normal(scale=2.0, size=27)
    ctrl.reset(state_at(ctrl.default))
    cmd = ctrl.step(state_at(ctrl.default, dq=dq))
    demand = ctrl.kp * (cmd.q - ctrl.default) - ctrl.kd * dq
    assert np.all(np.abs(demand) <= ctrl.cfg['torque_headroom'] * ctrl.effort_limits + 1e-9)


def test_a_reset_resets_both_recurrent_actors():
    """SAFETY: an episode never starts on the last one's hidden state."""
    ctrl = make_controller()
    before = ctrl.legs_net.resets, ctrl.arms_net.resets
    ctrl.reset(state_at(ctrl.default))
    assert (ctrl.legs_net.resets, ctrl.arms_net.resets) == (before[0] + 1, before[1] + 1)


def test_the_engage_blend_moves_the_legs_from_the_held_target():
    """SAFETY: with engage_blend_s the legs go linearly from the held target to the policy's."""
    ctrl = make_controller(legs=Actor(np.ones(12)), engage_blend_s=0.1, torque_headroom=None,
                           target_limits=None)
    held = ctrl.default[:12] - 0.1
    policy = ctrl.default[:12] + ctrl.leg_scales
    ctrl.reset(state_at(ctrl.default), held_legs=held)
    for k in range(12):
        cmd = ctrl.step(state_at(ctrl.default))
        want = held + min(1.0, (k + 1) / 10) * (policy - held)
        np.testing.assert_allclose(cmd.q[:12], np.clip(want, ctrl.lower[:12], ctrl.upper[:12]))


def test_the_legs_lowpass_starts_at_the_held_target():
    """SAFETY: with leg_action_lowpass_hz the legs leave the held target without a step."""
    ctrl = make_controller(legs=Actor(np.ones(12)), leg_action_lowpass_hz=8.0,
                           torque_headroom=None, target_limits=None)
    y = ctrl.default[:12] - 0.1
    policy = ctrl.default[:12] + ctrl.leg_scales
    alpha = 1.0 - np.exp(-2.0 * np.pi * 8.0 * ctrl.dt)
    ctrl.reset(state_at(ctrl.default), held_legs=y)
    for _ in range(5):
        y = y + alpha * (policy - y)
        cmd = ctrl.step(state_at(ctrl.default))
        np.testing.assert_allclose(cmd.q[:12], np.clip(y, ctrl.lower[:12], ctrl.upper[:12]))


# -- holds and reached goals ----------------------------------------------

def wrists(ctrl, q):
    """Return both wrists' positions (2, 3; m) at body joints q."""
    return np.stack([ctrl.robot_model.get_frame_pose_body(frame, q)[0]
                     for frame in ctrl.ee_frames])


def test_a_hold_keeps_the_whole_upper_body_at_the_measured_joints():
    """SAFETY: with the torso turned and an arm on its way, a hold's targets are the measured."""
    ctrl = make_controller(torque_headroom=None)
    ctrl.reset(state_at(ctrl.default))
    goal = rest_goal(ctrl, [0])
    ctrl.request_grasp_goal({0: (goal[0][0] + [0.08, 0.0, 0.12], goal[0][1])})
    q = ctrl.default.copy()
    q[12] = 0.4
    q[13:20] += [-0.3, 0.2, 0.1, 0.4, 0.0, -0.1, 0.05]
    ctrl.hold_joints(q)
    for _ in range(100):
        ctrl.step(state_at(q))
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q, q[UPPER], atol=1e-6)


def test_a_hold_stops_an_arm_at_speed_at_once():
    """
    SAFETY: what stops the arms in need does not wait for the trajectory to brake.

    The arm guard, a cancel, a timeout and a fault of the arms all hold the measured joints. The
    order stands there from the next tick on, however gently the arms start and arrive.
    """
    ctrl = make_controller(torque_headroom=None)
    q = ctrl.default.copy()
    ctrl.reset(state_at(q))
    pos, quat = rest_goal(ctrl, [0])[0]
    ctrl.request_grasp_goal({0: (pos + [0.0, 0.1, 0.3], quat)})
    for _ in range(100):
        ctrl.step(state_at(q))
        q[UPPER] = ctrl.arm_pipeline.ik_q
        if np.abs(ctrl.arm_pipeline.traj_v).max() > 1.0:
            break
    else:
        pytest.fail('the arm never came to speed')
    ctrl.hold_joints(q)
    for _ in range(50):
        ctrl.step(state_at(q))
        np.testing.assert_allclose(ctrl.arm_pipeline.ik_q, q[UPPER], atol=1e-6)
    assert not ctrl.arm_pipeline.traj_v.any()


def test_the_arms_start_gently_but_keep_the_exports_limit_for_need():
    """SAFETY: the bound on starts and arrivals leaves the shipped export's own limit alone."""
    cfg = make_controller().arm_pipeline.cfg
    assert (cfg.trajectory_gentle_acc, cfg.trajectory_max_acc) == (3.0, 10.0)


def carrying(ctrl, q, *force):
    """Return the upper joints' integral (rad) with which the left hand pushes force (N) at q."""
    jac = ctrl.poses.jacobian(ctrl.ee_frames[0], q, ctrl._wrist_to_grasp[0][0])
    integral = jac[:3, UPPER].T @ np.array(force, dtype=float) / ctrl.kp[UPPER]
    integral[0] = 0.0    # the torso
    return integral


def arrived(before, now, off):
    """
    Return (controller, measured q, integral before, integral now), both arms at their goal.

    before, now: the force (N, pelvis axes) the left hand pushes with at the goal's start and now.
    off: how far (m) the left hand is from its goal, by its shoulder's pitch.
    """
    ctrl = make_controller()
    ctrl.reset(state_at(ctrl.default))
    was, grown = (carrying(ctrl, ctrl.default, *force) for force in (before, now))
    ctrl.arm_pipeline.integral[:] = was
    ctrl.request_grasp_goal(rest_goal(ctrl))
    ctrl.step(state_at(ctrl.default))
    ctrl.arm_pipeline.integral[:] = grown
    q = ctrl.default.copy()
    q[UPPER] = ctrl.arm_pipeline.ik_q
    start = wrists(ctrl, q)[0]
    while np.linalg.norm(wrists(ctrl, q)[0] - start) < off:
        q[13] += 0.001
    return ctrl, q, was, grown


def hand_force(ctrl, q):
    """Return the force (3,; N, pelvis axes) the left arm's integral pushes the hand with at q."""
    jac = ctrl.poses.jacobian(ctrl.ee_frames[0], q, ctrl._wrist_to_grasp[0][0])
    torque = (ctrl.arm_pipeline.integral * ctrl.kp[UPPER])[1:8]
    return np.linalg.lstsq(jac[:3, 13:20].T, torque, rcond=None)[0]


@pytest.mark.parametrize('off, speed', [(0.0, 0.0), (0.5 * STOPPED_SHORT, 0.0), (0.0, 0.011),
                                        (2 * STOPPED_SHORT, 0.0), (2 * STOPPED_SHORT, 0.011)])
@pytest.mark.parametrize('push', [(0, 0, -40), (40, 0, 0), (0, -40, 0), (30, 0, -30)])
def test_a_hold_drops_the_push_that_grew_during_the_goal(push, off, speed):
    """SAFETY: however near its goal and however slow, a blocked hand does not go on pressing."""
    ctrl, q, _, _ = arrived((0, 0, 0), push, off)
    ctrl.arm_pipeline.traj_v[1:8] = speed
    ctrl.hold_joints(q)
    assert np.linalg.norm(hand_force(ctrl, q)) < 2.0


@pytest.mark.parametrize('before', [0, 10])
@pytest.mark.parametrize('off, speed', [(0.0, 0.0), (4 * STOPPED_SHORT, 0.5)])
def test_a_hold_keeps_what_carries_a_load(before, off, speed):
    """
    SAFETY: a hold must not drop a load, held since before the goal or picked up during it.

    before: how much (N) of the load the hand carried when the goal began.
    """
    ctrl, q, _, now = arrived((0, 0, before), (0, 0, 10), off)
    ctrl.arm_pipeline.traj_v[1:8] = speed
    ctrl.hold_joints(q)
    assert hand_force(ctrl, q)[2] > 9.0
    if before:
        np.testing.assert_allclose(ctrl.arm_pipeline.integral[1:8], now[1:8], atol=1e-6)


def test_a_hand_blocked_from_above_does_not_push_up():
    """SAFETY: a hand held well off its goal lets go upwards too, though a load looks the same."""
    ctrl, q, _, _ = arrived((0, 0, 0), (0, 0, 40), 2 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    np.testing.assert_allclose(ctrl.arm_pipeline.integral[1:8], 0.0, atol=1e-6)


def pushed_on(ctrl, q, shift, seconds):
    """Return the left arm's stiffness torque (Nm) seconds s after it moved by shift (rad)."""
    q = q.copy()
    q[13:20] += shift
    for _ in range(round(seconds / ctrl.dt)):
        ctrl.step(state_at(q))
    return ctrl.kp[UPPER] * (ctrl.arm_pipeline.ik_q - q[UPPER])


def test_an_arm_that_pressed_gives_way_when_it_springs_back():
    """SAFETY: after a hold that ends a push down, the arm rests where the obstacle moves it to."""
    ctrl, q, _, _ = arrived((0, 0, 0), (0, 0, -40), 2 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    push = pushed_on(ctrl, q, 0.02, 0.5)
    np.testing.assert_allclose(push[1:8], 0.0, atol=1e-6)
    held = ctrl.arm_pipeline.ik_q.copy()
    pushed_on(ctrl, q, 0.02, 1.0)
    # then it is stiff again, and gives way no further
    push = pushed_on(ctrl, q, 0.04, 0.5)
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q[1:5], held[1:5], atol=1e-6)
    assert np.all(push[1:5] < -1.0)


def test_an_arm_gives_way_no_further_than_its_bound():
    """SAFETY: a wrong gravity torque cannot take an arm far that gives way."""
    ctrl, q, _, _ = arrived((0, 0, 0), (0, 0, -40), 2 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    pushed_on(ctrl, q, 0.5, 0.5)
    assert np.abs(ctrl.arm_pipeline.ik_q - q[UPPER])[1:5].max() <= GIVE_WAY_RAD + 1e-9


@pytest.mark.parametrize('before, now, off', [
    ((0, 0, 0), (0, 0, 10), 4), ((0, 0, 0), (0, 0, 10), 0), ((0, 0, 0), (0, 0, 40), 2),
    ((0, 0, 10), (0, 0, 10), 4), ((0, 0, 10), (0, 0, -40), 2), ((0, 0, 0), (0, 0, -40), 0),
])
def test_an_arm_that_carries_or_is_not_held_off_does_not_give_way(before, now, off):
    """SAFETY: a loaded hand must not sink with a hold, even if it pressed with the load in it."""
    ctrl, q, _, _ = arrived(before, now, off * STOPPED_SHORT)
    ctrl.hold_joints(q)
    held = ctrl.arm_pipeline.ik_q.copy()
    pushed_on(ctrl, q, 0.02, 0.5)
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q[1:5], held[1:5], atol=1e-6)


def test_a_goal_during_the_giving_way_starts_where_the_arm_is():
    """SAFETY: the next goal begins at the measured joints without a jump."""
    ctrl, q, _, _ = arrived((0, 0, 0), (0, 0, -40), 2 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    pushed_on(ctrl, q, 0.02, 0.3)
    moved = q.copy()
    moved[13:20] += 0.02
    ctrl.request_grasp_goal(rest_goal(ctrl))
    ctrl.step(state_at(moved))
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q[1:5], moved[13:17], atol=0.005)
    first = ctrl.arm_pipeline.ik_q.copy()
    moved[13:17] += 0.03    # pushed on: the goal's way goes on, not along with the arm
    ctrl.step(state_at(moved))
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q[1:5], first[1:5], atol=0.01)


def test_the_other_arm_does_not_give_way():
    """Only the arm that pressed gives way; the other one stays at its measured joints."""
    ctrl, q, _, _ = arrived((0, 0, 0), (0, 0, -40), 2 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    moved = q.copy()
    moved[20:27] += 0.02
    ctrl.step(state_at(moved))
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q[8:15], q[20:27], atol=1e-6)


def test_a_loaded_hand_that_presses_keeps_no_push():
    """SAFETY: a hand that pressed with a load in it neither presses on nor springs up."""
    ctrl, q, was, now = arrived((0, 0, 10), (0, 0, -40), 2 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    np.testing.assert_allclose(ctrl.arm_pipeline.integral[1:8], 0.0, atol=1e-6)


@pytest.mark.parametrize('before, now', [
    ((0, 0, 10), (0, 0, 2)), ((0, 0, 10), (20, 5, -30)), ((5, 0, 5), (10, 0, 30)),
    ((0, 0, -20), (0, 0, 20)),
])
def test_a_hold_never_adds_to_the_integral(before, now):
    """SAFETY: no joint carries more after a hold than before it, or the other way round."""
    ctrl, q, _, grown = arrived(before, now, 0.0)
    ctrl.hold_joints(q)
    after = ctrl.arm_pipeline.integral
    assert np.all(np.abs(after) <= np.abs(grown) + 1e-9) and np.all(after * grown >= -1e-12)


def test_a_hand_held_off_its_goal_keeps_at_most_the_bound():
    """SAFETY: a push that was there before the goal, too, stays under the bound when blocked."""
    ctrl, q, _, _ = arrived((0, 0, 200), (0, 0, 200), 2 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    torque = np.abs(ctrl.arm_pipeline.integral * ctrl.kp[UPPER])[1:8]
    assert np.all(torque <= HOLD_TORQUE[1:8] + 1e-9) and torque.max() > 4.9


def test_a_second_goal_after_a_blocked_one_does_not_take_the_push_for_a_load():
    """SAFETY: a move sent in two halves lets go after the second one as after the first."""
    ctrl, q, _, push = arrived((0, 0, 0), (0, 0, -40), 0.5 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    ctrl.request_grasp_goal(rest_goal(ctrl))
    ctrl.step(state_at(q))
    ctrl.arm_pipeline.integral[:] = 2.0 * push
    ctrl.hold_joints(q)
    assert np.linalg.norm(hand_force(ctrl, q)) < 2.0


def test_replaced_goals_let_go_as_one_move():
    """SAFETY: in a stream of goals the push counts from before the first one."""
    ctrl, q, _, push = arrived((0, 0, 0), (0, 0, -40), 0.0)
    ctrl.request_grasp_goal(rest_goal(ctrl), replaces=True)
    ctrl.step(state_at(q))
    ctrl.arm_pipeline.integral[:] = 2.0 * push
    ctrl.hold_joints(q)
    assert np.linalg.norm(hand_force(ctrl, q)) < 2.0


def test_a_leaning_robot_judges_a_load_by_gravity():
    """SAFETY: what lifts is judged along gravity, not along the pelvis' own axis."""
    ctrl, q, _, _ = arrived((0, 0, 0), (0, 0, 0), 0.0)
    lean = 0.3
    quat = np.array([np.cos(lean / 2), 0.0, np.sin(lean / 2), 0.0])   # nose down
    ctrl.step(state_at(q, quat=quat))
    up = np.array([-np.sin(lean), 0.0, np.cos(lean)])
    ctrl.arm_pipeline.integral[:] = carrying(ctrl, q, *(10.0 * up))
    ctrl.hold_joints(q)
    np.testing.assert_allclose(hand_force(ctrl, q), 10.0 * up, atol=0.5)


def test_a_goal_reached_in_free_air_keeps_its_integral():
    """SAFETY: a move that ends normally has no hold, and nothing of its integral is cut."""
    ctrl, q, _, now = arrived((0, 0, 0), (3, 2, -4), 0.0)
    ctrl.step(state_at(q))
    np.testing.assert_allclose(ctrl.arm_pipeline.integral[1:8], now[1:8], atol=2e-3)


def test_canceling_one_arm_leaves_the_other_ones_command():
    """SAFETY: a resting arm keeps its command, or a loaded hand would sink with every cancel."""
    ctrl, q, _, _ = arrived((0, 0, 0), (0, 0, 10), 0.0)
    commanded, sagged = ctrl.arm_pipeline.ik_q.copy(), q.copy()
    sagged[UPPER] += 0.02
    for _ in range(3):
        ctrl.hold_joints(sagged, [0])
    ctrl.step(state_at(sagged))
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q[8:], commanded[8:], atol=1e-6)
    np.testing.assert_allclose(ctrl.arm_pipeline.ik_q[:8], sagged[12:20], atol=1e-6)


@pytest.mark.parametrize('follow, sag', [(1.0, 0.0), (0.05, 0.0), (0.05, 0.03)])
def test_a_reached_goal_keeps_the_posture_it_arrived_in(follow, sag):
    """
    SAFETY: no later solve moves elbows or torso while the hand holds its goal.

    follow: the share of the way to the command the joints go each tick. sag: how far (rad) they
    rest off it. The pelvis sways by 0.03 rad, as it does in a standing robot, so the solver has
    to move the arms all the time.
    """
    ctrl = make_controller(torque_headroom=None)
    ctrl.reset(state_at(ctrl.default))
    goal = rest_goal(ctrl, [0])
    ctrl.request_grasp_goal({0: (goal[0][0] + [0.15, 0.10, 0.20], goal[0][1])})
    pipe, q = ctrl.arm_pipeline, ctrl.default.copy()
    solved = None
    for tick in range(1200):
        half = 0.015 * np.sin(2.0 * np.pi * np.array([0.7, 0.4]) * tick / 100.0)
        quat = np.array([1.0, *half, 0.0])
        ctrl.step(state_at(q, quat=quat / np.linalg.norm(quat)))
        q[UPPER] += follow * (pipe.ik_q + sag - q[UPPER])
        if solved is None and not ctrl.searching:
            solved = ctrl.seed_q.copy()
            assert abs(solved[0]) > 0.2, 'the solution does not turn the torso: test another goal'
        elif solved is not None:
            assert np.abs(ctrl.seed_q - solved).max() < 0.15, f'tick {tick}'
    assert np.linalg.norm(wrists(ctrl, q)[0] - ctrl.believed[0, :3]) < 0.06


def test_a_solution_is_one_the_arms_are_let_to_take():
    """SAFETY: at rest off its goal an arm does not count as arrived: its integral stays 0."""
    ctrl = make_controller(torque_headroom=None)
    ctrl.reset(state_at(ctrl.default))
    goal = rest_goal(ctrl, [0])
    ctrl.request_grasp_goal({0: (goal[0][0] + [0.12, -0.20, 0.10], goal[0][1])})
    q = ctrl.default.copy()
    for _ in range(300):
        ctrl.step(state_at(q))
        q[UPPER] = ctrl.arm_pipeline.ik_q
    off = np.linalg.norm(wrists(ctrl, q)[0] - ctrl.believed[0, :3])
    assert off < ctrl.seed_error + 0.01, f'{off:.3f} m off, the solve says {ctrl.seed_error:.3f}'


# -- a joint outside its bounds --------------------------------------------------------------

@pytest.mark.parametrize('how', ['engage', 'hold', 'goal'])
def test_a_joint_pushed_out_of_its_bounds_comes_back_without_a_jump(how):
    """SAFETY: the target starts at the measured joint and returns within the speed limit."""
    ctrl = make_controller()
    slot = ctrl.profile.body_joints.index('right_shoulder_roll_joint')
    q = ctrl.default.copy()
    if how != 'engage':
        ctrl.reset(state_at(q))
        ctrl.step(state_at(q))
    q[slot] = ctrl.upper[slot] + 0.12
    if how == 'engage':
        ctrl.reset(state_at(q))
    else:
        ctrl.hold_joints(q)
    if how == 'goal':
        ctrl.step(state_at(q))
        ctrl.request_grasp_goal(rest_goal(ctrl))
    pipe, targets = ctrl.arm_pipeline, [q[slot]]
    for _ in range(150):
        ctrl.step(state_at(q))
        targets.append(pipe.ik_q[slot - UPPER.start])
        q[slot] = targets[-1]
    steps = np.abs(np.diff(targets))
    assert steps.max() <= pipe.cfg.trajectory_max_vel * ctrl.dt + 1e-9
    assert steps[0] < 0.005 and targets[-1] <= ctrl.upper[slot] + 1e-9


def test_a_commanded_target_leaves_the_bounds_no_further_than_the_joint():
    """SAFETY: gravity offset and residual push no target past the bounds or the joint outside."""
    ctrl = make_controller(arms=Actor(np.full(15, 5.0)))
    slot = ctrl.profile.body_joints.index('right_shoulder_roll_joint')
    q = ctrl.default.copy()
    q[slot] = ctrl.upper[slot] + 0.12
    ctrl.reset(state_at(q))
    for _ in range(150):
        before = ctrl.arm_pipeline.ik_q.copy()
        command = ctrl.step(state_at(q)).q
        high = np.maximum(ctrl.upper[UPPER], np.maximum(before, ctrl.arm_pipeline.ik_q))
        low = np.minimum(ctrl.lower[UPPER], np.minimum(before, ctrl.arm_pipeline.ik_q))
        assert (command[UPPER] <= high + 1e-9).all() and (command[UPPER] >= low - 1e-9).all()
        q[UPPER] = ctrl.arm_pipeline.ik_q


@pytest.mark.parametrize('name, side', [
    ('right_wrist_pitch_joint', -1), ('left_wrist_pitch_joint', 1), ('right_wrist_roll_joint', 1),
])
def test_a_bent_wrist_is_held_gently_and_the_next_goal_starts_there(name, side):
    """
    SAFETY: a wrist bent past its range pushes back with 1 Nm over gravity; a goal has no jump.

    side: -1 bends below the range, 1 above. The wrist cannot move, as against a table.
    """
    ctrl = make_controller()
    pipe, slot = ctrl.arm_pipeline, ctrl.profile.body_joints.index(name)
    i = slot - UPPER.start
    ctrl.reset(state_at(ctrl.default))
    ctrl.step(state_at(ctrl.default))
    pipe.integral[i] = ctrl._integral_before[i] = -side * 0.12
    q = ctrl.default.copy()
    edge = (pipe.cfg.ik_lower if side < 0 else pipe.cfg.ik_upper)[i]
    q[slot] = edge + side * 0.15
    ctrl.hold_joints(q)
    for _ in range(300):
        target = ctrl.step(state_at(q)).q[slot]
    held = q.copy()
    held[UPPER] = pipe.ik_q
    gravity = ctrl.robot_model.dynamics.get_gravity_compensation(
        held, imu_quat=ctrl._imu_quat_at(held, ctrl.corrected_state(state_at(q)))
    )[slot]
    push = -side * (ctrl.kp[slot] * (target - q[slot]) - gravity)
    assert push == pytest.approx(1.0, abs=0.05)
    waiting = pipe.ik_q[i]
    assert abs(waiting - q[slot]) == pytest.approx(1.0 / ctrl.kp[slot], abs=1e-6)
    ctrl.request_grasp_goal(rest_goal(ctrl))
    ordered = [waiting]
    for _ in range(100):
        ctrl.step(state_at(q))
        ordered.append(pipe.ik_q[i])
    steps = np.abs(np.diff(ordered))
    assert steps[0] < 0.005 and steps.max() <= pipe.cfg.trajectory_max_vel * ctrl.dt + 1e-9
    assert abs(ordered[-1] - ctrl.default[slot]) < abs(edge - ctrl.default[slot]) + 1e-6


def test_a_freed_wrist_comes_back_into_its_range_during_a_hold():
    """SAFETY: a gentle hold still brings the wrist back once nothing blocks it."""
    ctrl = make_controller()
    slot = ctrl.profile.body_joints.index('right_wrist_pitch_joint')
    pipe, i = ctrl.arm_pipeline, slot - UPPER.start
    ctrl.reset(state_at(ctrl.default))
    q = ctrl.default.copy()
    q[slot] = pipe.cfg.ik_lower[i] - 0.15
    ctrl.hold_joints(q)
    for _ in range(300):
        ctrl.step(state_at(q))
        q[slot] += 0.2 * (pipe.ik_q[i] - q[slot])
    assert q[slot] == pytest.approx(pipe.cfg.ik_lower[i], abs=0.005)
