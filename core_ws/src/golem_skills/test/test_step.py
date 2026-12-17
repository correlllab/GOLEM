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
from golem_skills.skills.step import (approach_anchor, base_error, bound_move, compose,
                                      corridor_room,
                                      cell_key, edge_cells, edge_known, edge_line_cells,
                                      error_growing,
                                      legs_steady,
                                      default_config,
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


@pytest.mark.parametrize('err', [(0.06, 0.0, 0.0), (-0.06, 0.0, 0.0), (0.0, 0.06, 0.0),
                                 (0.0, -0.06, 0.0), (0.0, 0.0, 0.12), (0.0, 0.0, -0.12),
                                 (0.04, 0.04, 0.11)])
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


def _cells(x0, x1, y0, y1, z):
    """Return cell centres (0.1 m grid) of a slab from x0 to x1, y0 to y1, at height z."""
    xs, ys = np.meshgrid(np.arange(x0, x1, 0.1), np.arange(y0, y1, 0.1))
    return np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], axis=1)


NONE = {'+x': None, '-x': None, '+y': None, '-y': None}


def test_the_corridor_room_finds_the_table_ahead_and_a_wall_beside():
    """A table 0.3 m ahead and a wall 0.6 m left are found; the floor and far cells are not."""
    table = _cells(0.3, 1.0, -0.6, 0.6, 0.72)
    wall = _cells(-0.1, 0.2, 0.6, 0.7, 1.0)
    floor = _cells(-1.0, 1.0, -1.0, 1.0, 0.0)
    room = corridor_room(np.concatenate([table, wall, floor]), CFG)
    assert room['+x'] == pytest.approx(0.3) and room['+y'] == pytest.approx(0.6)
    assert room['-x'] is None and room['-y'] is None
    assert corridor_room(None, CFG) == NONE


def test_a_table_seen_turned_counts_only_in_the_hips_corridor():
    """Turned 0.44 rad from a table 0.36 m ahead, its edge reads from the hips' corridor."""
    yaw = 0.44
    xs, ys = np.meshgrid(np.arange(0.0, 0.8, 0.02), np.arange(-0.6, 0.6, 0.02))
    xs, ys = xs.ravel() + 0.36, ys.ravel()
    c, s = math.cos(yaw), math.sin(yaw)
    table = np.stack([c * xs + s * ys, -s * xs + c * ys, np.full(xs.size, 0.85)], axis=1)
    room = corridor_room(table, CFG)
    corner = 0.36 / c - CFG.hip_half_width * math.tan(yaw)
    assert room['+x'] == pytest.approx(corner, abs=0.03)
    assert room['+x'] > 0.36 / c - CFG.body_half_width * math.tan(yaw) + 0.03


def test_a_table_edge_ahead_is_not_beside_the_body():
    """At a stance 0.15 m from a table its edge cells bound the step ahead, not a side-step."""
    room = corridor_room(_cells(0.1, 1.0, -0.6, 0.6, 0.72), CFG)
    assert room['+x'] == pytest.approx(0.1)
    assert room['+y'] is None and room['-y'] is None


def test_a_forward_step_is_shortened_to_the_room_before_the_mapped_table():
    """With the table mapped 0.5 m ahead a 0.5 m step is cut to 0.5 - clearance."""
    dx, dy, why = bound_move(0.5, 0.0, dict(NONE, **{'+x': 0.5}), None, True, CFG)
    assert dx == pytest.approx(0.5 - CFG.forward_clearance) and dy == 0.0
    assert why and 'cut to' in why[0]
    assert bound_move(0.2, 0.0, dict(NONE, **{'+x': 0.5}), None, True, CFG)[:2] == (0.2, 0.0)


def test_the_camera_counts_only_beyond_its_blind_range():
    """A camera edge beyond view_near bounds; one inside it is ignored when the map has nearer."""
    far = CFG.forward_view_near + 0.05
    got = bound_move(0.5, 0.0, NONE, far, False, CFG)[0]
    assert got == pytest.approx(far - CFG.forward_clearance)
    near = CFG.forward_view_near - 0.05
    dx, _, _ = bound_move(0.5, 0.0, dict(NONE, **{'+x': 0.3}), near, True, CFG)
    assert dx == pytest.approx(0.3 - CFG.forward_clearance)


def test_an_unmapped_edge_in_the_cameras_blind_range_allows_no_forward_step():
    """The camera sees a support 0.45 m ahead and the map never saw it from far: no step."""
    dx, _, why = bound_move(0.1, 0.0, dict(NONE, **{'+x': 0.32}), 0.453, False, CFG)
    assert dx == 0.0 and 'step back' in why[0]


def test_a_blind_forward_step_is_capped():
    """Without a mapped or seen obstacle a forward step is capped at forward_blind_max."""
    assert bound_move(0.5, 0.0, NONE, None, False, CFG)[0] == CFG.forward_blind_max
    assert bound_move(0.5, 0.0, dict(NONE, **{'+x': 0.9}), None, False, CFG)[0] == \
        CFG.forward_blind_max


def test_an_approach_is_measured_from_the_camera_beyond_its_blind_range_else_the_map():
    """The camera's edge wins beyond view_near; else a trusted map; else nothing."""
    far = CFG.forward_view_near + 0.1
    assert approach_anchor(0.4, True, far, CFG) == (far, 'head camera')
    assert approach_anchor(0.4, True, 0.45, CFG) == (0.4, 'map')
    assert approach_anchor(0.4, False, 0.45, CFG) == (None, '')


def test_an_edge_seen_from_far_stays_trusted_after_a_side_step():
    """Edge cells remembered from 0.6 m back are trusted from beside them; new cells are not."""
    table = _cells(0.6, 1.2, -0.6, 0.6, 0.85)
    far = edge_line_cells(table, table)
    assert far and all(x == pytest.approx(0.6) for x, _ in far)
    seen = {cell_key(x, y) for x, y in far}
    # 0.4 m closer and 0.3 m to the side: the base frame moved, the map frame did not
    moved = table - [0.4, 0.3, 0.0]
    assert edge_known(edge_cells(moved, table, CFG), seen)
    other = _cells(0.3, 0.4, -0.6, 0.6, 0.85)
    assert not edge_known(edge_cells(other, other, CFG), seen)
    assert not edge_known([], seen)


def test_side_and_back_steps_are_bounded_by_the_map():
    """A wall 0.5 m right cuts a 0.3 m right step; one 0.5 m behind cuts a 0.4 m step back."""
    dx, dy, why = bound_move(0.0, -0.3, dict(NONE, **{'-y': 0.5}), None, False, CFG)
    assert dy == pytest.approx(-(0.5 - CFG.side_clearance)) and len(why) == 1
    dx, dy, _ = bound_move(-0.4, 0.0, dict(NONE, **{'-x': 0.5}), None, False, CFG)
    assert dx == pytest.approx(-(0.5 - CFG.back_clearance))
    assert bound_move(0.0, 0.3, NONE, None, False, CFG)[:2] == (0.0, 0.3)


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
        self.sent_t = []
        self.odom_age = 0.05
        self.halt = None
        self.edge = None
        # world x of a mapped table's near edge ahead (the stub faces +x), or None
        self.table_x = None
        self.trusted = True
        self.hooks = []
        self._arm_halt_reason = None
        self._step_own = __import__('collections').deque(maxlen=40)
        self._step_own_lock = __import__('threading').Lock()
        self._step_foreign_t = None
        self.params = {k: v[0] for k, v in STEP_PARAMS.items()}
        # the timed drive; test_a_small_move_walks_in_pulses turns pulses on
        self.params['step_pulse_below'] = 0.0
        self.params['step_pulse_below_yaw'] = 0.0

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
        """Record the command and when it was sent, and let the base follow it."""
        self.sent.append(cmd)
        self.sent_t.append(self.t)
        self.cmd = cmd

    def _step_base_pose(self, parent='odom'):
        """Return the fake base pose and odometry age."""
        return (tuple(self.pose), self.odom_age), None

    def _step_arms_at_prep(self):
        """Report the arms at prep."""
        return True

    def _step_map_room(self, cfg):
        """Return the room to the stub's table ahead (the base faces about +x)."""
        room = dict(NONE)
        if self.table_x is not None:
            room['+x'] = max(0.0, self.table_x - self.pose[0])
        return room

    def _step_map_trusted(self, cfg):
        """Return the test's verdict on the map ahead."""
        return self.trusted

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
    """A +x step with the mapped table within the clearance is REFUSED without motion."""
    node = StubNode()
    node.table_x = CFG.forward_clearance + 0.02
    result, _ = _run(node, dx=0.1)
    assert result.outcome == R.REFUSED and 'no room' in result.message
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def test_a_step_to_the_table_is_shortened_and_says_so():
    """Asking 0.5 m toward a table mapped 0.45 m ahead creeps up to the clearance, marked so."""
    node = StubNode()
    node.table_x = 0.45
    result, gh = _run(node, dx=0.5)
    assert result.outcome == R.REACHED, result.message
    assert result.message.startswith('shortened: forward 0.50 m cut to 0.28 m')
    assert 'from the obstacle ahead' in result.message and 'approach' in gh.feedback
    ahead = node.table_x - node.pose[0]
    assert CFG.forward_clearance - 1e-6 <= ahead <= CFG.forward_clearance + CFG.pulse_max


def test_a_lurch_toward_the_table_steps_back_and_blocks():
    """A base thrown to 0.05 m from the table during a side-step backs off and ends BLOCKED."""
    node = StubNode()
    node.table_x = 0.25

    def lurch(n):
        """Throw the base forward once, mid-step."""
        n.pose[0] = 0.20
    node.hooks.append(_after(1.0, lurch))
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.BLOCKED and 'stepped back' in result.message
    assert (-CFG.min_cmd[1], 0.0, 0.0) in node.sent
    assert node.sent[-1] == (0.0, 0.0, 0.0)
    assert node.table_x - node.pose[0] >= CFG.stop_distance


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


def test_legs_are_steady_only_outside_the_guards_trend_margin_and_not_closing():
    """0.20 rad and still is steady; 0.15 rad, or 0.18 rad closing at 0.1 rad/s, is not."""
    assert legs_steady(('ankle', 0.20, 0, 0, 0), 0.0)
    assert legs_steady(('ankle', 0.20, 0, 0, 0), None)
    assert not legs_steady(('ankle', 0.15, 0, 0, 0), 0.0)
    assert not legs_steady(('ankle', 0.18, 0, 0, 0), 0.1)
    assert not legs_steady(None, None)


def _legs(node, margin_of_t):
    """Make the stub's legs report margin_of_t(t) [rad], not closing."""
    node._leg_limits = {'left_ankle_roll_joint': (-0.26, 0.26)}
    node._step_legs = lambda: (('left_ankle_roll_joint', margin_of_t(node.t), 0.0, -0.26, 0.26),
                               0.0)


def test_a_leg_near_its_limit_during_a_step_ends_it_unsteady_without_a_correction():
    """The guard tripping during a step ends the goal UNSTEADY at the settle, on zero commands."""
    node = StubNode()
    t0 = node.t
    _legs(node, lambda t: 0.10 if t - t0 > 2.0 else 0.25)
    result, gh = _run(node, dy=0.3)
    assert result.outcome == R.UNSTEADY and 'legs unsteady' in result.message
    assert 'correct' not in gh.feedback
    last_move = max(i for i, c in enumerate(node.sent) if c != (0.0, 0.0, 0.0))
    assert node.sent_t[last_move] - t0 < 2.0 + 1.0 / 20.0 + 3.0
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_step_that_ends_on_leaning_legs_is_unsteady_not_reached():
    """Legs 0.15 rad from a limit at the end keep the step from ending REACHED."""
    node = StubNode()
    _legs(node, lambda t: 0.15)
    node._step_leg_check = lambda run, cfg: None
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.UNSTEADY and 'did not stand steady' in result.message
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_steady_legs_let_the_step_end_reached():
    """Legs 0.25 rad from every limit let the step end REACHED."""
    node = StubNode()
    _legs(node, lambda t: 0.25)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED, result.message


def test_two_corrections_that_each_grew_the_error_are_drift():
    """Growing twice in a row is drift; once, or shrinking, is not."""
    assert error_growing([0.05, 0.07, 0.10])
    assert not error_growing([0.05, 0.10])
    assert not error_growing([0.10, 0.07, 0.09])


def test_a_base_drifting_further_after_each_correction_stops_stalled():
    """Residuals of 0.06, 0.10 and 0.13 m after three settles end the step STALLED, drifting."""
    node = StubNode()
    residuals = iter([(0.0, -0.06, 0.0), (0.0, -0.10, 0.0), (0.0, -0.13, 0.0)])
    node._step_drive = lambda run, cfg, phase: None
    node._step_settle = lambda run, cfg: next(residuals)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.STALLED and 'keeps drifting' in result.message
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def _after_first_stop(dx=0.0, dy=0.0):
    """Return a hook that moves the stub base by (dx, dy) once its first motion has stopped."""
    state = {'moved': False, 'done': False}

    def hook(n):
        """Shift the base once, at the first zero command after motion."""
        if n.cmd != (0.0, 0.0, 0.0):
            state['moved'] = True
        elif state['moved'] and not state['done']:
            state['done'] = True
            n.pose[0] += dx
            n.pose[1] += dy
    return hook


def test_a_backward_step_that_overshoots_is_not_walked_forward():
    """A step back carried 0.12 m too far ends OVERSHOT and never commands forward."""
    node = StubNode()
    node.hooks.append(_after_first_stop(dx=-0.12))
    result, _ = _run(node, dx=-0.10)
    assert result.outcome == R.OVERSHOT and 'overshot' in result.message
    assert not result.success
    assert all(c[0] <= 0.0 for c in node.sent)
    assert result.moved_dx == pytest.approx(node.pose[0], abs=1e-6)


def test_a_forward_step_that_falls_short_is_corrected_forward():
    """A step forward pushed 0.08 m back after its stop is corrected and ends REACHED."""
    node = StubNode()
    node.table_x = 2.0
    node.hooks.append(_after_first_stop(dx=-0.08))
    result, _ = _run(node, dx=0.20)
    assert result.outcome == R.REACHED, result.message
    assert node.pose[0] == pytest.approx(0.20, abs=CFG.lin_tol)


def test_a_lateral_residual_after_an_overshoot_is_still_corrected():
    """Past the target backward and 0.10 m off to the left, the lateral part is corrected."""
    node = StubNode()
    node.hooks.append(_after_first_stop(dx=-0.12, dy=0.10))
    result, _ = _run(node, dx=-0.10)
    assert result.outcome == R.OVERSHOT, result.message
    assert abs(node.pose[1]) <= CFG.lin_tol
    assert any(c[1] < 0.0 for c in node.sent)
    assert all(c[0] <= 0.0 for c in node.sent)


def test_an_approach_past_its_first_stage_is_judged_by_its_distance_not_overshot():
    """An approach carried past its first stage's target ends REACHED by its distance."""
    node = StubNode()
    node.table_x = 0.6
    node.hooks.append(_after_first_stop(dx=0.10))
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.REACHED, result.message


def test_a_small_move_walks_in_pulses_and_never_back():
    """A 0.08 m step walks in pulses at rest; one carried past ends OVERSHOT, not walked back."""
    node = StubNode()
    node.params['step_pulse_below'] = 0.12
    result, gh = _run(node, dx=-0.08)
    assert result.outcome in (R.REACHED, R.OVERSHOT), result.message
    assert all(c[0] <= 0.0 for c in node.sent)
    moving = [c for c in node.sent if c != (0.0, 0.0, 0.0)]
    assert moving and all(c == (-CFG.min_cmd[1], 0.0, 0.0) for c in moving)


def test_only_a_straight_step_back_far_enough_is_a_recovery():
    """Back 0.12 m or more, straight, is a recovery; shorter, sideways or turning is not."""
    from golem_skills.skills.step import recovery_goal
    assert recovery_goal(-0.12, 0.0, 0.0, CFG)
    assert recovery_goal(-0.15, 0.02, 0.03, CFG)
    assert not recovery_goal(-0.06, 0.0, 0.0, CFG)
    assert not recovery_goal(-0.12, 0.08, 0.0, CFG)
    assert not recovery_goal(-0.12, 0.0, 0.2, CFG)
    assert not recovery_goal(0.12, 0.0, 0.0, CFG)


def _marginal_legs(node, start, after):
    """Make the stub's legs report `start` rad, closing fast, until the base walked 0.1 m back."""
    node._leg_limits = {'left_ankle_roll_joint': (-0.26, 0.26)}

    def legs():
        """Report the margin by how far the base has walked back."""
        back = node.pose[0] <= -0.10
        return (('left_ankle_roll_joint', after if back else start, 0.0, -0.26, 0.26),
                0.0 if back else 0.1)
    node._step_legs = legs


def test_a_marginal_stance_walks_back_in_one_drive_and_recovers():
    """From 0.15 rad and closing, a 0.12 m step back runs at 0.15 m/s and ends REACHED."""
    node = StubNode()
    _marginal_legs(node, 0.15, 0.21)
    result, _ = _run(node, dx=-0.12)
    assert result.outcome == R.REACHED and 'recovered' in result.message, result.message
    moving = [c for c in node.sent if c != (0.0, 0.0, 0.0)]
    assert moving and all(c == (-0.15, 0.0, 0.0) for c in moving)
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_stance_under_the_recovery_floor_is_refused():
    """At 0.12 rad, under the 0.14 rad floor, the recovery walk is refused without motion."""
    node = StubNode()
    _marginal_legs(node, 0.12, 0.21)
    result, _ = _run(node, dx=-0.12)
    assert result.outcome == R.REFUSED and 'too marginal' in result.message
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def test_a_side_step_on_a_marginal_stance_is_still_stopped():
    """On the same marginal stance a side-step ends UNSTEADY without walking."""
    node = StubNode()
    _marginal_legs(node, 0.15, 0.21)
    result, _ = _run(node, dy=0.10)
    assert result.outcome == R.UNSTEADY
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def test_a_long_move_drives_short_of_its_target_then_pulses():
    """A 0.4 m step stops its drive short by the walk-on margin, then pulses; never past."""
    node = StubNode()
    node.params['step_pulse_below'] = 0.12
    node.table_x = 2.0
    furthest = [0.0]
    node.hooks.append(lambda n: furthest.__setitem__(0, max(furthest[0], n.pose[0])))
    result, gh = _run(node, dx=0.40)
    assert result.outcome == R.REACHED, result.message
    assert furthest[0] <= 0.40 + CFG.lin_tol
    pulses = [c for c in node.sent if c == (CFG.min_cmd[0], 0.0, 0.0)]
    assert pulses


def test_a_step_at_rest_inside_tolerance_is_reached_even_after_growing_residuals():
    """Residuals that grew but end at rest inside tolerance end REACHED, not STALLED."""
    node = StubNode()
    # sizes 0.032, 0.062, 0.069 m grow, but the last is inside 0.04 m and 0.10 rad
    residuals = iter([(0.0, 0.0, 0.105), (0.0, 0.03, 0.105), (0.0, 0.039, 0.099)])
    node._step_drive = lambda run, cfg, phase: None
    node._step_settle = lambda run, cfg: next(residuals)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED, result.message


def test_a_stance_steady_only_now_and_then_is_still_marginal():
    """Legs that read 0.17 and 0.15 rad in turn are marginal: a 0.12 m step back recovers."""
    node = StubNode()
    node._leg_limits = {'left_ankle_roll_joint': (-0.26, 0.26)}
    calls = [0]

    def legs():
        """Alternate a steady and a marginal reading until the base walked back."""
        calls[0] += 1
        m = 0.21 if node.pose[0] <= -0.10 else (0.17 if calls[0] % 2 else 0.15)
        return ('left_ankle_roll_joint', m, 0.0, -0.26, 0.26), 0.0
    node._step_legs = legs
    result, _ = _run(node, dx=-0.12)
    assert result.outcome == R.REACHED and 'recovered' in result.message, result.message


def test_a_step_back_from_a_low_but_steady_stance_runs_as_the_recovery_walk():
    """At a steady 0.17 rad, under step_recover_below, a 0.12 m step back walks, not pulses."""
    node = StubNode()
    node.params['step_pulse_below'] = 0.12
    _marginal_legs(node, 0.17, 0.21)
    node._step_legs = (lambda f: (lambda: (f()[0], 0.0)))(node._step_legs)
    result, _ = _run(node, dx=-0.12)
    assert result.outcome == R.REACHED and 'recovered' in result.message, result.message
    moving = [c for c in node.sent if c != (0.0, 0.0, 0.0)]
    assert moving and all(c == (-0.15, 0.0, 0.0) for c in moving)


def test_an_approach_stops_before_a_pulse_that_could_end_inside_the_clearance():
    """0.24 m from a table with a 0.20 m target, no 8 cm pulse is risked past 0.17 m."""
    node = StubNode()
    node.table_x = 0.31
    node.params['step_pulse_below'] = 0.12
    result, _ = _run(node, dx=0.10)
    assert result.outcome in (R.REACHED, R.STALLED), result.message
    assert node.table_x - node.pose[0] >= CFG.forward_clearance - 1e-6


def _swinging_legs(node, moving, resting):
    """Make the stub's legs report `moving` while it walks or just stopped, `resting` after."""
    node._leg_limits = {'left_ankle_roll_joint': (-0.26, 0.26)}
    last_move = [-1e9]

    def legs():
        """Report a margin and rate by how long ago the base last walked."""
        if node.cmd != (0.0, 0.0, 0.0):
            last_move[0] = node.t
        m, r = moving if node.t - last_move[0] < 0.5 else resting
        return ('left_ankle_roll_joint', m, 0.0, -0.26, 0.26), r
    node._step_legs = legs


def test_an_ankle_swing_during_a_side_step_does_not_end_it():
    """A swing to 0.155 rad closing at 0.10 rad/s while walking, 0.25 at rest, goes on."""
    node = StubNode()
    node.params['step_pulse_below'] = 0.12
    _swinging_legs(node, (0.155, 0.10), (0.25, 0.0))
    result, _ = _run(node, dy=0.10)
    assert result.outcome != R.UNSTEADY, result.message


def test_a_stance_inside_the_trend_line_and_closing_at_rest_is_unsteady():
    """Inside 0.16 rad and closing even at rest ends the goal UNSTEADY."""
    node = StubNode()
    node.params['step_pulse_below'] = 0.12
    _swinging_legs(node, (0.155, 0.10), (0.155, 0.10))
    result, _ = _run(node, dy=0.10)
    assert result.outcome == R.UNSTEADY


def test_a_dip_under_the_warn_line_during_a_pulse_stops_it():
    """0.12 rad while walking, under the 0.13 rad warn line, ends the goal UNSTEADY."""
    node = StubNode()
    node.params['step_pulse_below'] = 0.12
    _swinging_legs(node, (0.12, 0.0), (0.25, 0.0))
    result, _ = _run(node, dy=0.10)
    assert result.outcome == R.UNSTEADY and 'unsteady' in result.message


def test_predicted_pose_caps_yaw_lead_to_now():
    """With cap_yaw_to_now, yaw is evaluated at the newest sample, never extrapolated ahead."""
    # t in [0.0, 0.3], t_mean=0.15
    samples = [(t / 10.0, 0.01 * t, 0.0, 0.02 * t) for t in range(4)]
    x, y, yaw = predicted_pose(samples, 0.5, cap_yaw_to_now=True)
    # x still extrapolates by full lead=0.5 (0.015 + 0.1 * 0.5 = 0.065)
    assert x == pytest.approx(0.015 + 0.05)
    # yaw caps lead to ts[-1] - t_mean = 0.15 -> evaluates at t=0.3 (0.06), not 0.03 + 0.1 = 0.13
    assert yaw == pytest.approx(0.06)


def test_a_turn_with_springback_still_settles_within_tolerance():
    """A turn that springs back 0.05 rad on stop aims past the target and reaches tolerance."""
    node = StubNode()
    state = {'moved': False, 'sprung': False}

    def springback(n):
        """Spring back 0.05 rad when the first turn stops."""
        if n.cmd != (0.0, 0.0, 0.0):
            state['moved'] = True
        elif state['moved'] and not state['sprung']:
            state['sprung'] = True
            n.pose[2] -= 0.05
    node.hooks.append(springback)
    result, _ = _run(node, dyaw=0.25)
    assert result.outcome == R.REACHED, result.message
    assert abs(result.moved_dyaw - 0.25) <= CFG.ang_tol


def test_yaw_springback_during_settle_does_not_abort_settling_early():
    """A yaw residual over 2*ang_tol during settle waits until still instead of aborting early."""
    node = StubNode()
    # start with a large yaw error that decays into tolerance while standing on zero commands
    state = {'ticks': 0}

    def decay(n):
        """Decay yaw smoothly toward target during settle."""
        if n.cmd == (0.0, 0.0, 0.0) and state['ticks'] < 30:
            state['ticks'] += 1
            n.pose[2] += 0.008
    node.hooks.append(decay)
    node._step_drive = lambda run, cfg, phase: None
    result, _ = _run(node, dyaw=0.25)
    assert result.outcome == R.REACHED, result.message


def test_a_futile_correction_exits_early_instead_of_looping():
    """A correction pass that changes the residual by less than the minimum aborts immediately."""
    node = StubNode()
    calls = [0]

    def settle(run, cfg):
        """Return nearly identical out-of-tolerance residuals."""
        calls[0] += 1
        return (0.0, 0.0, 0.14 - 0.005 * calls[0])
    node._step_drive = lambda run, cfg, phase: None
    node._step_settle = settle
    result, _ = _run(node, dyaw=0.25)
    assert result.outcome == R.STALLED and 'negligible progress' in result.message
    assert calls[0] == 2


def test_quiet_wait_and_steady_hold_do_not_add_dead_waits():
    """With quiet /cmd_vel and steady legs, quiet wait is ~0.1 s and steady overlaps settle."""
    node = StubNode()
    _legs(node, lambda t: 0.25)
    t0 = node.t
    result, _ = _run(node, dy=0.20)
    assert result.outcome == R.REACHED, result.message
    # quiet ~0.1 s + drive ~1.0 s + settle ~1.5 s (overlaps 1.0 s steady) < 3.2 s
    # (was ~4.7 s with 1.2 s quiet wait + separate 1.0 s steady hold)
    assert node.t - t0 < 3.2
