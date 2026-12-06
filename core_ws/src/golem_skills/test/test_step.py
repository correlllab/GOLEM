"""
Test /skill/step: the error, the command law, the settle decision, the forward bound, the loop.

The loop runs on a stub node (no ROS graph): a fake clock and a base that follows the
published /cmd_vel exactly. Importing the skill needs the workspace's messages.
"""

import math

import numpy as np
import pytest

from custom_ros_messages.action import SkillStep
from geometry_msgs.msg import Twist
from golem_skills.base import SKILL_ACTIONS
from golem_skills.skills.step import (base_error, compose, default_config, forward_refusal,
                                      is_still, nearest_edge_ahead, passes_target, predicted_pose,
                                      relative, settle_action, StallWatch, STEP_PARAMS,
                                      StepSkill, velocity_command)

R = SkillStep.Result
# s a stub base coasts on after a zero command
COAST_SEC = 0.15
CFG = default_config()


def test_the_node_serves_skill_step():
    """/skill/step is in the table of actions SkillsNode serves, on SkillStep."""
    action, name = SKILL_ACTIONS['step']
    assert name == '/skill/step' and action.__name__ == 'SkillStep'
    goal = action.Goal()
    assert (goal.dx, goal.dy, goal.dyaw) == (0.0, 0.0, 0.0)


def test_the_error_is_in_the_live_frame_after_the_base_moved_and_turned():
    """A target 0.2 m left of the start reads ahead of a base that turned left 90 deg."""
    start = (1.0, 2.0, 0.3)
    target = compose(start, 0.0, 0.2, 0.0)
    live = compose(start, 0.0, 0.0, math.pi / 2)
    ex, ey, eyaw = base_error(live, target)
    assert ex == pytest.approx(0.2) and ey == pytest.approx(0.0, abs=1e-9)
    assert eyaw == pytest.approx(-math.pi / 2)
    assert relative(start, target) == pytest.approx((0.0, 0.2, 0.0))


def test_zero_command_inside_tolerance():
    """Inside the tolerance the command is zero."""
    assert velocity_command((0.01, -0.01, 0.02), CFG) == (0.0, 0.0, 0.0)


def test_the_command_is_clamped_to_the_limits():
    """A far target commands each axis at its limit, backward at the backward limit."""
    assert velocity_command((2.0, 2.0, 3.0), CFG) == pytest.approx(
        (CFG.max_vx, CFG.max_vy, CFG.max_wz))
    assert velocity_command((-2.0, -2.0, -3.0), CFG) == pytest.approx(
        (-CFG.max_vx_back, -CFG.max_vy, -CFG.max_wz))


@pytest.mark.parametrize('err', [(0.04, 0.0, 0.0), (-0.04, 0.0, 0.0), (0.0, 0.04, 0.0),
                                 (0.0, -0.04, 0.0), (0.0, 0.0, 0.07), (0.0, 0.0, -0.07),
                                 (0.03, 0.03, 0.06)])
def test_a_small_error_is_raised_to_the_walking_minimum(err):
    """Outside tolerance one axis reaches its direction's minimum; the direction is kept."""
    cmd = velocity_command(err, CFG)
    reach = [abs(v) / CFG.min_cmd[2 * i + (v < 0.0)] for i, v in enumerate(cmd) if v]
    assert max(reach) == pytest.approx(1.0)
    for e, c in zip(err, cmd):
        assert c == 0.0 or math.copysign(1.0, c) == math.copysign(1.0, e)


def test_an_axis_inside_its_tolerance_is_not_amplified():
    """A yaw step's small lateral residual gets no lateral command."""
    cmd = velocity_command((0.0, 0.01, 0.2), CFG)
    assert cmd[1] == 0.0 and cmd[2] > 0.0


def test_settle_corrects_up_to_its_limit_then_gives_up():
    """Corrections up to the limit after a residual outside tolerance, then the goal fails."""
    assert settle_action(True, 0, 1) == 'done'
    assert settle_action(False, 0, 1) == 'correct'
    assert settle_action(False, 1, 1) == 'give_up'


def test_still_needs_the_whole_window():
    """The base is still only after the window has passed without motion."""
    samples = [(t / 10.0, 0.0, 0.0, 0.0) for t in range(9)]
    assert not is_still(samples, 1.0, 0.005, 0.01)
    samples.append((1.0, 0.001, 0.0, 0.0))
    assert is_still(samples, 1.0, 0.005, 0.01)
    samples.append((1.1, 0.02, 0.0, 0.0))
    assert not is_still(samples, 1.0, 0.005, 0.01)


def test_a_motion_without_progress_stalls():
    """No gain on the error for the stall time is a stall; a gain resets the watch."""
    w = StallWatch(3.0, 0.01, 0.02)
    assert not w.update(0.0, (0.2, 0.0, 0.0))
    assert not w.update(2.9, (0.2, 0.0, 0.0))
    assert not w.update(3.0, (0.15, 0.0, 0.0))
    assert not w.update(5.9, (0.15, 0.0, 0.0))
    assert w.update(6.0, (0.15, 0.0, 0.0))


def _table(edge_x):
    """Return a scene: a table top 0.75 m up with its near edge at edge_x, and the floor."""
    xs, ys = np.meshgrid(np.arange(edge_x, edge_x + 0.4, 0.01), np.arange(-0.5, 0.5, 0.01))
    top = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.75)], axis=1)
    floor = np.stack([xs.ravel() - 0.3, ys.ravel(), np.zeros(xs.size)], axis=1)
    return np.concatenate([top, floor])


def test_the_edge_ahead_skips_the_floor_and_the_hands():
    """The nearest edge is the table's, not the floor or a hand seen nearer."""
    hand = np.array([[0.25, -0.28, 0.9]]) + np.random.default_rng(0).normal(0, 0.01, (50, 3))
    scene = np.concatenate([_table(0.30), hand])
    assert nearest_edge_ahead(scene, [(0.25, -0.28, 0.9)], 0.0, CFG) == pytest.approx(0.30)
    assert nearest_edge_ahead(None, [], 0.0, CFG) is None


def test_a_forward_step_toward_a_table_is_refused_with_the_room_left():
    """With a far table edge 5 cm past the clearance a 0.1 m step is refused, 0.04 m is not."""
    edge = CFG.forward_view_near + 0.05
    cfg = default_config()
    cfg.forward_clearance = CFG.forward_view_near
    why = forward_refusal(0.10, edge, cfg)
    assert why is not None and 'only 0.05 m of room ahead' in why
    assert forward_refusal(0.04, edge, cfg) is None
    assert forward_refusal(-0.3, edge, cfg) is None


def test_an_edge_inside_the_cameras_blind_range_refuses_every_forward_step():
    """A support seen nearer than forward_view_near refuses even a small forward step."""
    why = forward_refusal(0.03, CFG.forward_view_near - 0.05, CFG)
    assert why is not None and 'no room ahead' in why


def test_a_blind_forward_step_is_capped():
    """Without a support in view a forward step is capped at forward_blind_max."""
    assert forward_refusal(CFG.forward_blind_max + 0.01, None, CFG) is not None
    assert forward_refusal(CFG.forward_blind_max, None, CFG) is None


# --- the loop on a stub node -----------------------------------------------------


class Param:
    """Stand in for an rclpy Parameter."""

    def __init__(self, value):
        """Hold `value`."""
        self.value = value


class Log:
    """Stand in for the node's logger."""

    def info(self, *_a):
        """Drop the message."""

    warn = error = info


class GoalHandle:
    """Stand in for a skill goal handle that records how it ended."""

    def __init__(self, dx=0.0, dy=0.0, dyaw=0.0):
        """Hold a SkillStep goal of (dx, dy, dyaw)."""
        self.request = SkillStep.Goal(dx=dx, dy=dy, dyaw=dyaw)
        self.is_cancel_requested = False
        self.ended = None
        self.feedback = []

    def publish_feedback(self, fb):
        """Record the phase."""
        self.feedback.append(fb.phase)

    def succeed(self):
        """Record success."""
        self.ended = 'succeeded'

    def abort(self):
        """Record the abort."""
        self.ended = 'aborted'

    def canceled(self):
        """Record the cancel."""
        self.ended = 'canceled'


class StubNode(StepSkill):
    """Run StepSkill on a fake clock with a base that follows /cmd_vel exactly."""

    def __init__(self):
        """Start at the odom origin, arms at prep, a live heartbeat, nothing ahead."""
        self.t = 100.0
        self.pose = [0.0, 0.0, 0.0]
        self.cmd = (0.0, 0.0, 0.0)
        self.last_motion, self.coast_until = (0.0, 0.0, 0.0), 0.0
        self.sent = []
        self.odom_age = 0.05
        self.halt = None
        self.edge = None
        self.hooks = []
        self._arm_halt_reason = None
        self._step_own = __import__('collections').deque(maxlen=40)
        self._step_own_lock = __import__('threading').Lock()
        self._step_foreign_t = None
        self.params = {k: v[0] for k, v in STEP_PARAMS.items()}

    def get_parameter(self, name):
        """Return the parameter's default."""
        return Param(self.params[name])

    def get_logger(self):
        """Return a silent logger."""
        return Log()

    def robot_now(self):
        """Return the fake clock (s)."""
        return self.t

    def _timeout_sec(self, goal, default=float('inf')):
        """Return goal.timeout in s, or `default` when zero."""
        t = goal.timeout.sec + goal.timeout.nanosec * 1e-9
        return t if t > 0 else default

    def _sleep_robot(self, seconds, _stop):
        """
        Advance the clock, move the base by the last command, run the test's hooks.

        After a zero command the base coasts on at its last velocity for COAST_SEC, as the
        leg policy does.
        """
        x, y, yaw = self.pose
        if self.cmd != (0.0, 0.0, 0.0):
            self.last_motion, self.coast_until = self.cmd, self.t + COAST_SEC
        vx, vy, wz = (self.last_motion if self.cmd == (0.0, 0.0, 0.0)
                      and self.t < self.coast_until else self.cmd)
        self.pose = [x + (math.cos(yaw) * vx - math.sin(yaw) * vy) * seconds,
                     y + (math.sin(yaw) * vx + math.cos(yaw) * vy) * seconds,
                     yaw + wz * seconds]
        self.t += seconds
        for hook in self.hooks:
            hook(self)
        return False

    def _step_send(self, cmd):
        """Record the command and let the base follow it."""
        self.sent.append(cmd)
        self.cmd = cmd

    def _step_base_pose(self, parent='odom'):
        """Return the fake base pose and odometry age."""
        return (tuple(self.pose), self.odom_age), None

    def _step_arms_at_prep(self):
        """Report the arms at prep."""
        return True

    def _step_edge_ahead(self, dy, cfg):
        """Return the test's support edge."""
        return self.edge

    def arm_halt_reason(self):
        """Return the test's halt reason."""
        return self.halt


def _run(node, **goal):
    """Run one step goal on `node`; return (result, goal handle)."""
    gh = GoalHandle(**goal)
    return node._exec_step(gh), gh


@pytest.mark.parametrize('goal', [{'dy': 0.2}, {'dx': -0.15}, {'dyaw': 0.2},
                                  {'dx': 0.05, 'dy': -0.1, 'dyaw': -0.3}])
def test_a_short_step_is_reached_and_ends_with_zeros(goal):
    """A side-step, a step back, a turn and a mix are reached, and the last commands are zero."""
    node = StubNode()
    result, gh = _run(node, **goal)
    assert result.success and result.outcome == R.REACHED, result.message
    assert gh.ended == 'succeeded'
    want = (goal.get('dx', 0.0), goal.get('dy', 0.0), goal.get('dyaw', 0.0))
    assert result.moved_dx == pytest.approx(want[0], abs=CFG.lin_tol)
    assert result.moved_dy == pytest.approx(want[1], abs=CFG.lin_tol)
    assert result.moved_dyaw == pytest.approx(want[2], abs=CFG.ang_tol)
    assert node.sent[-1] == (0.0, 0.0, 0.0)
    assert {'wait_cmd_vel_quiet', 'step', 'settle', 'done'} <= set(gh.feedback)


def _after(seconds, action):
    """Return a hook that runs `action(node)` once the clock passes start + seconds."""
    state = {}

    def hook(node):
        """Run the action once its time has come."""
        state.setdefault('t0', node.t)
        if node.t - state['t0'] >= seconds and not state.get('done'):
            state['done'] = True
            action(node)
    return hook


def _foreign(node):
    """Deliver a /cmd_vel the skill did not publish."""
    msg = Twist()
    msg.linear.x = 0.123
    node._step_on_cmd_vel(msg)


def test_a_foreign_cmd_vel_during_the_step_blocks_it():
    """Another publisher's /cmd_vel mid-step aborts with BLOCKED and zeros."""
    node = StubNode()
    node.hooks.append(_after(2.0, _foreign))
    result, gh = _run(node, dy=0.3)
    assert result.outcome == R.BLOCKED and not result.success and gh.ended == 'aborted'
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_cmd_vel_that_never_goes_quiet_blocks_the_start():
    """A publisher that keeps sending /cmd_vel blocks the step before it moves."""
    node = StubNode()
    node.hooks.append(_foreign)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.BLOCKED
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def test_its_own_cmd_vel_is_not_foreign():
    """The skill's own messages, echoed back on /cmd_vel, do not block it."""
    node = StubNode()

    def echo(n):
        """Echo the last command sent back as a received message."""
        if not n.sent:
            return
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = n.sent[-1]
        n._step_on_cmd_vel(msg)
    node.hooks.append(echo)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED, result.message


def test_stale_odometry_halts_the_step():
    """Odometry older than the limit mid-step aborts with HALTED and zeros."""
    node = StubNode()
    node.hooks.append(_after(2.5, lambda n: setattr(n, 'odom_age', 1.0)))
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.HALTED and 'stale' in result.message
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_false_heartbeat_halts_the_step():
    """A halt from the heartbeat mid-step aborts with HALTED and zeros."""
    node = StubNode()
    node.hooks.append(_after(2.5, lambda n: setattr(n, 'halt', 'golem_safety estop latched')))
    result, _ = _run(node, dyaw=0.5)
    assert result.outcome == R.HALTED and 'estop' in result.message
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_cancel_ends_canceled_with_zeros():
    """A cancel mid-step ends the goal canceled, with outcome CANCELED and zeros."""
    node = StubNode()

    def cancel(n):
        """Request the cancel on the running goal."""
        n._gh_under_test.is_cancel_requested = True
    gh = GoalHandle(dy=0.3)
    node._gh_under_test = gh
    node.hooks.append(_after(2.5, cancel))
    result = node._exec_step(gh)
    assert result.outcome == R.CANCELED and gh.ended == 'canceled'
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_blocked_base_stalls():
    """A base that does not follow the command stalls the step."""
    node = StubNode()
    node._step_send = lambda cmd: node.sent.append(cmd)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.STALLED
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_an_exception_still_ends_with_zeros():
    """An exception escaping the loop still publishes zeros on the way out."""
    node = StubNode()

    def boom(_n):
        """Fail inside the loop."""
        raise RuntimeError('boom')
    node.hooks.append(_after(1.5, boom))
    with pytest.raises(RuntimeError):
        _run(node, dy=0.2)
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_forward_step_into_the_table_is_refused_before_moving():
    """A +x step with too little room is REFUSED without any motion command."""
    node = StubNode()
    node.edge = 0.453
    result, _ = _run(node, dx=0.1)
    assert result.outcome == R.REFUSED and 'room ahead' in result.message
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def test_a_long_move_without_nav2_fails_clearly():
    """A move over the direct cap with no Nav2 server fails HALTED, naming Nav2."""
    node = StubNode()

    class NoServer:
        """Stand in for an ActionClient whose server never appears."""

        def wait_for_server(self, timeout_sec):
            """Report no server."""
            return False
    node._step_nav = NoServer()
    result, _ = _run(node, dx=-1.0)
    assert result.outcome == R.HALTED and 'Nav2' in result.message
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def test_a_fading_gait_is_rearmed_and_the_step_reached():
    """A base that moves only for 0.8 s after each rise from zero still reaches the target."""
    node = StubNode()
    state = {'rise': None}

    def send(cmd):
        """Follow the command only within 0.8 s of its rise from zero."""
        node.sent.append(cmd)
        if cmd == (0.0, 0.0, 0.0):
            state['rise'] = None
        elif state['rise'] is None:
            state['rise'] = node.t
        node.cmd = cmd if state['rise'] is not None and node.t - state['rise'] < 0.8 \
            else (0.0, 0.0, 0.0)
    node._step_send = send
    result, _ = _run(node, dyaw=0.6)
    assert result.outcome == R.REACHED, result.message
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_drift_after_the_stop_is_corrected():
    """A base that creeps 0.15 m forward after its first stop is driven back and reached."""
    node = StubNode()
    state = {'moved': False, 'crept': 0.0}

    def creep(n):
        """Creep forward at 0.15 m/s for 1 s once the first motion has stopped."""
        if n.cmd != (0.0, 0.0, 0.0):
            state['moved'] = True
        elif state['moved'] and state['crept'] < 0.15:
            n.pose[0] += 0.0075
            state['crept'] += 0.0075
    node.hooks.append(creep)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED, result.message
    assert state['crept'] >= 0.15
    assert abs(node.pose[0]) <= CFG.lin_tol


def test_the_predicted_pose_moves_on_at_the_measured_velocity():
    """Samples moving 0.1 m/s in x and 0.2 rad/s predict 0.05 m and 0.1 rad on after 0.5 s."""
    samples = [(t / 10.0, 0.01 * t, 0.0, 0.02 * t) for t in range(7)]
    x, y, yaw = predicted_pose(samples, 0.5)
    assert x == pytest.approx(0.03 + 0.05) and y == pytest.approx(0.0)
    assert yaw == pytest.approx(0.06 + 0.1)
    assert predicted_pose(samples[:1], 0.5) == pytest.approx((0.0, 0.0, 0.0))


def test_a_prediction_past_the_target_stops_the_motion():
    """A predicted error of the opposite sign is past the target; a smaller one is not."""
    assert passes_target((0.05, 0.0, 0.0), (-0.07, 0.0, 0.0))
    assert not passes_target((0.05, 0.0, 0.0), (0.02, 0.0, 0.0))
    assert passes_target((0.0, 0.0, 0.2), (0.0, 0.0, -0.1))
