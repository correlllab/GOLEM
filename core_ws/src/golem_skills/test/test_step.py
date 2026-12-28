"""
Test /skill/step: the error, the command law, the settle decision, the forward bound, the loop.

The loop runs on a stub node (no ROS graph): a fake clock and a base that follows the
published /cmd_vel exactly. Importing the skill needs the workspace's messages.
"""

import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from custom_ros_messages.action import SkillStep
from geometry_msgs.msg import Twist
from golem_skills import step_gaits
from golem_skills.balance_guard import LeanTrend
from golem_skills.base import SKILL_ACTIONS
from golem_skills.odom_watch import OdomWatch
from golem_skills.onboard import Stack
from golem_skills.skills.step import (approach_anchor, base_error, bound_move, compose,
                                      corridor_room,
                                      cell_key, edge_cells, edge_known, edge_line_cells,
                                      error_growing,
                                      legs_steady, lmg_heading_command, lmg_hold_done,
                                      lmg_aim, LMG_AIM_MIN_M,
                                      lmg_hold_left, lmg_holds, lmg_pose_command,
                                      lmg_stop_lag,
                                      default_config, default_timeout, keeps_clearance,
                                      profile_config,
                                      is_still, nearest_edge_ahead, over_cap, passes_target,
                                      predicted_pose,
                                      relative, settle_action, StallWatch, STEP_PARAMS,
                                      StepSkill, TIMEOUT_AIMED_SEC, TIMEOUT_BASE_SEC,
                                      TIMEOUT_SEC_PER_M, velocity_command)
from golem_skills.step_search import STEP_CANDIDATES_M
from golem_skills.target_memory import ObjectMemory
from golem_slam.workspace import Workspace
import rclpy
import rclpy.node
from rclpy.parameter import Parameter
from test_workspace_bounds import Bounds, SQUARE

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
                                 (0.0, -0.06, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, -0.1),
                                 (0.04, 0.04, 0.09)])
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

    warn = warning = error = info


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


class Controllers:
    """Stand in for onboard.Onboard with the Stack a test sets."""

    def __init__(self, **said):
        """Start with what the controllers say."""
        self.now = Stack(**said)

    def stack(self):
        """Return the test's Stack."""
        return self.now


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
        self._step_jump, self.past = OdomWatch(), {}
        self.halt = None
        # why the map tells nothing, or None
        self.map_fault = None
        self.edge = None
        # world x of a mapped table's near edge ahead (the stub faces +x), or None
        self.table_x = None
        # (N, 3) mapped cell centres in odom, or None without a map, and the elbows' (x, y)
        self.cells = None
        self.elbows = ((-0.21, 0.32), (-0.21, -0.32))
        self.trusted = True
        self.hooks = []
        self._arm_halt_reason = None
        self._step_own = __import__('collections').deque(maxlen=40)
        self._step_own_lock = __import__('threading').Lock()
        self._step_foreign_t = None
        self._step_nav_pub, self._step_to_nav, self._step_operator_t = None, False, None
        self._step_nav_own = __import__('collections').deque(maxlen=40)
        self.params = {k: v[0] for k, v in STEP_PARAMS.items()}
        # the timed drive; test_a_small_move_walks_in_pulses turns pulses on
        self.params['step_pulse_below'] = 0.0
        self.params['step_pulse_below_yaw'] = 0.0
        self.params['step_gait'] = ''
        self.bounds = Bounds()
        self.robot = SimpleNamespace(name='h12')
        self._step_onboard = Controllers(policy='almi', state='running', kind='lower')
        self._step_explicit, self._step_said = set(), None

    def inside_workspace(self, x, y, yaw, start=None):
        """Return the verdict of the test's workspace: none is confirmed at first."""
        return self.bounds.inside_workspace(x, y, yaw, start)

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

    def _step_place_at(self, stamp):
        """Know no pose but the latest, unless a test put some in `past` (stamp -> x, y)."""
        return next((at for t, at in self.past.items() if abs(t - stamp) < 1e-3), None)

    def _step_arms_at_prep(self):
        """Report the arms at prep."""
        return True

    def _step_map_fault(self, cfg):
        """Return the test's fault of the map."""
        return self.map_fault

    def _step_map_room(self, cfg):
        """Return the room to the stub's table ahead (the base faces about +x)."""
        room = dict(NONE)
        if self.table_x is not None:
            room['+x'] = max(0.0, self.table_x - self.pose[0])
        return room

    def _step_map_cells(self):
        """Return the test's cells (odom) as the base sees them now, or None without a map."""
        if self.cells is None:
            return None
        cells = np.asarray(self.cells, dtype=float).reshape(-1, 3)
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        return (cells - (x, y, 0.0)) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), cells

    def _step_elbows(self):
        """Return the test's elbows."""
        return self.elbows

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


def _nav(vx):
    """Return an action that delivers a message of linear x `vx` on Nav2's own topic."""
    def deliver(node):
        """Deliver the message."""
        msg = Twist()
        msg.linear.x = vx
        node._step_on_nav_cmd_vel(msg)
    return deliver


def test_a_nonzero_nav_cmd_vel_during_the_step_blocks_it():
    """A non-zero message on Nav2's own topic mid-step aborts with BLOCKED and zeros."""
    node = StubNode()
    node.hooks.append(_after(2.0, _nav(0.2)))
    result, gh = _run(node, dy=0.3)
    assert result.outcome == R.BLOCKED and not result.success and gh.ended == 'aborted'
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_zeros_on_nav_cmd_vel_do_not_block_the_step():
    """The smoother's zeros on Nav2's own topic, before and during the step, do not block it."""
    node = StubNode()
    node.hooks.append(_nav(0.0))
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED, result.message


@pytest.mark.parametrize('said, topic', [
    ({'policy': 'run/agent_1', 'state': 'engaged', 'kind': 'whole_body'}, 'nav'),
    ({'policy': 'almi', 'state': 'running', 'kind': 'lower'}, 'cmd')])
@pytest.mark.parametrize('nav_topic', [True, False])
def test_a_step_goes_where_the_running_controller_takes_it(said, topic, nav_topic):
    """The whole-body policy takes Nav2's topic; the leg controller hears only /cmd_vel."""
    node, sent = StubNode(), {'cmd': 0, 'nav': 0}

    def pub(name):
        """Return a publisher that counts."""
        return SimpleNamespace(publish=lambda _: sent.update({name: sent[name] + 1}))
    node._step_onboard = Controllers(**said)
    node._step_cmd_pub, node._step_nav_pub = pub('cmd'), pub('nav') if nav_topic else None

    def send(cmd):
        """Move the stub and publish as the skill does."""
        StubNode._step_send(node, cmd)
        StepSkill._step_send(node, cmd)
    node._step_send = send
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED, result.message
    used = topic if nav_topic else 'cmd'
    assert sent[used] > 0 and sum(sent.values()) == sent[used]


def _shared(node=None):
    """Return a stub (`node`) whose step goes out on Nav2's topic and is echoed back there."""
    node = StubNode() if node is None else node
    node._step_onboard = Controllers(policy='run/agent_1', state='engaged', kind='whole_body')
    node._step_nav_pub = SimpleNamespace()
    node.params['step_nav_cmd_vel_topic'] = '/nav_cmd_vel'

    def send(cmd):
        """Move the stub and echo the message as DDS does."""
        StubNode._step_send(node, cmd)
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = cmd
        node._step_on_nav_cmd_vel(msg)
    node._step_send = send
    return node


def test_the_skills_own_echo_on_nav2s_topic_does_not_block_it():
    """A step alone on Nav2's topic is reached, and so is the next one."""
    node = _shared()
    for _ in range(2):
        result, _ = _run(node, dy=0.2)
        assert result.outcome == R.REACHED, result.message


@pytest.mark.parametrize('zero', [False, True])
def test_the_joystick_takes_over_and_the_step_does_not_resume(zero):
    """SAFETY: any /cmd_vel, a zero too, ends the step BLOCKED; only zeros go out after it."""
    node, at = _shared(), []

    def joystick(n):
        """Send one /cmd_vel."""
        msg = Twist()
        msg.linear.x = 0.0 if zero else 0.3
        n._step_on_cmd_vel(msg)
        at.append(len(n.sent))
    node.hooks.append(_after(2.5, joystick))
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.BLOCKED and 'took over' in result.message
    assert at and len(node.sent) > at[0] and set(node.sent[at[0]:]) == {(0.0, 0.0, 0.0)}


@pytest.mark.parametrize('vx', [0.17, 0.0])
@pytest.mark.parametrize('seconds', [2.5, 0.5])
def test_an_active_nav2_goal_on_the_shared_topic_blocks_the_step(vx, seconds):
    """Nav2 beside the step ends it, also with the zeros the step itself sends at times."""
    node = _shared()

    def nav2(n):
        """Send at every tick once `seconds` have passed."""
        if n.t >= 100.0 + seconds:
            _nav(vx)(n)
    node.hooks.append(nav2)
    result, _ = _run(node, dy=0.3)
    assert result.outcome == R.BLOCKED, result.message
    assert ('Nav2 is sending on /nav_cmd_vel' if seconds > 2.0 else 'Nav2') in result.message
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_nav2s_zeros_after_an_earlier_step_are_not_taken_for_its_own():
    """The zero tail of Nav2 counts, though the last step ended with zeros of its own."""
    node = _shared()
    assert _run(node, dy=0.2)[0].outcome == R.REACHED
    node.t += 5.0
    _nav(0.0)(node)
    assert node._step_foreign_t == node.t


def test_a_message_that_never_comes_back_hides_no_later_one():
    """An own message lost on the way is forgotten, not matched with Nav2's much later."""
    node = _shared()
    node._step_to_nav = True
    node._step_nav_own.append((node.t, (0.0, 0.0, 0.0)))
    node.t += 2.0
    _nav(0.0)(node)
    assert node._step_foreign_t == node.t and not node._step_nav_own


def test_a_nav_cmd_vel_that_never_goes_quiet_blocks_the_start():
    """Non-zero messages on Nav2's own topic that never stop block the step before it moves."""
    node = StubNode()
    node.hooks.append(_nav(0.2))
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
    """A base that lurches to 0.05 m from the table in a side-step backs off, ends BLOCKED."""
    node = StubNode()
    node.table_x, lurched = 0.25, []

    def lurch(n):
        """Carry the base forward at 1 m/s to there, once the side-step walks."""
        if n.pose[1] > 0.02 and not lurched:
            n.pose[0] += 0.05
            if n.pose[0] > 0.199:
                lurched.append(n.t)
    node.hooks.append(lurch)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.BLOCKED and 'stepped back' in result.message
    assert (-CFG.min_cmd[1], 0.0, 0.0) in node.sent
    assert node.sent[-1] == (0.0, 0.0, 0.0)
    assert node.table_x - node.pose[0] >= CFG.stop_distance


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


def _script_legs(node, legs):
    """Make `legs()` the stub's _step_legs; the end stops are as far away as the estop."""
    node._leg_limits = {'left_ankle_roll_joint': (-0.26, 0.26)}
    last = [None]

    def read():
        """Return legs() and keep its margin for the end stops."""
        last[0] = legs()
        return last[0]
    node._step_legs = read
    node._step_stop_margin = lambda: (last[0] or read())[0]


def _legs(node, margin_of_t):
    """Make the stub's legs report margin_of_t(t) [rad], not closing."""
    _script_legs(node, lambda: (
        ('left_ankle_roll_joint', margin_of_t(node.t), 0.0, -0.26, 0.26), 0.0))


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


def _after_first_stop(dx=0.0, dy=0.0, dyaw=0.0):
    """Return a hook that moves the stub base by (dx, dy, dyaw) once its first motion stops."""
    state = {'moved': False, 'done': False}

    def hook(n):
        """Shift the base once, at the first zero command after motion."""
        if n.cmd != (0.0, 0.0, 0.0):
            state['moved'] = True
        elif state['moved'] and not state['done']:
            state['done'] = True
            n.pose[0] += dx
            n.pose[1] += dy
            n.pose[2] += dyaw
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


def _stops_at(node, *poses):
    """Make the stub's successive drives come to rest at `poses` (x, y, yaw) in odom."""
    left = iter(poses)

    def settle(run, cfg):
        """Walk the base to the next pose at 0.3 m/s and return its error from the target."""
        there = list(next(left))
        node.t += math.dist(node.pose[:2], there[:2]) / 0.3
        node.pose = there
        return base_error(node._step_odom(cfg), node._step_target)
    node._step_drive = lambda run, cfg, phase: None
    node._step_settle = settle


def test_the_reported_overshoot_is_the_whole_distance_past_the_goal():
    """Three stops that each carry the base past the last one are reported as one distance."""
    node = StubNode()
    _stops_at(node, (0.0, -0.28, -0.30), (0.0, -0.36, -0.25), (0.0, -0.44, 0.0))
    result, _ = _run(node, dy=-0.2)
    assert result.outcome == R.OVERSHOT, result.message
    assert 'overshot: 0.240 m past' in result.message and 'dy +0.240 m' in result.message
    assert result.moved_dy == pytest.approx(-0.44, abs=1e-6)


def test_small_overshoots_that_add_up_past_the_tolerance_are_not_reached():
    """Three stops, each past the last by less than the tolerance, end OVERSHOT."""
    past = 0.75 * CFG.lin_tol
    node = StubNode()
    _stops_at(node, (0.0, -0.2 - past, -0.30), (0.0, -0.2 - 2 * past, -0.25),
              (0.0, -0.2 - 3 * past, 0.0))
    result, _ = _run(node, dy=-0.2)
    assert result.outcome == R.OVERSHOT and not result.success, result.message


def test_past_the_goal_and_sideways_together_out_of_tolerance_is_not_reached():
    """Past the goal and off to the side, each inside the tolerance, both together not."""
    off = 0.8 * CFG.lin_tol
    node = StubNode()
    _stops_at(node, (off, -0.2 - off, 0.0))
    result, _ = _run(node, dy=-0.2)
    assert result.outcome == R.OVERSHOT and not result.success, result.message


def test_an_overshoot_a_correction_brought_back_is_reached():
    """Past the goal at the first stop and inside the tolerance at the last one is REACHED."""
    node = StubNode()
    _stops_at(node, (0.0, -0.2 - 1.3 * CFG.lin_tol, -0.30),
              (0.0, -0.2 - 0.7 * CFG.lin_tol, 0.0))
    result, _ = _run(node, dy=-0.2)
    assert result.outcome == R.REACHED, result.message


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
    def legs():
        """Report the margin by how far the base has walked back."""
        back = node.pose[0] <= -0.10
        return (('left_ankle_roll_joint', after if back else start, 0.0, -0.26, 0.26),
                0.0 if back else 0.1)
    _script_legs(node, legs)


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
    # sizes 0.026, 0.056, 0.063 m grow, but the last is inside 0.04 m and 0.08 rad
    residuals = iter([(0.0, 0.0, 0.085), (0.0, 0.03, 0.085), (0.0, 0.039, 0.079)])
    node._step_drive = lambda run, cfg, phase: None
    node._step_settle = lambda run, cfg: next(residuals)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED, result.message


def test_a_stance_steady_only_now_and_then_is_still_marginal():
    """Legs that read 0.17 and 0.15 rad in turn are marginal: a 0.12 m step back recovers."""
    node = StubNode()
    calls = [0]

    def legs():
        """Alternate a steady and a marginal reading until the base walked back."""
        calls[0] += 1
        m = 0.21 if node.pose[0] <= -0.10 else (0.17 if calls[0] % 2 else 0.15)
        return ('left_ankle_roll_joint', m, 0.0, -0.26, 0.26), 0.0
    _script_legs(node, legs)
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
    last_move = [-1e9]

    def legs():
        """Report a margin and rate by how long ago the base last walked."""
        if node.cmd != (0.0, 0.0, 0.0):
            last_move[0] = node.t
        m, r = moving if node.t - last_move[0] < 0.5 else resting
        return ('left_ankle_roll_joint', m, 0.0, -0.26, 0.26), r
    _script_legs(node, legs)


# rad: an ankle whose estop latches 0.04 rad before its end stop
ANKLE_STOP, ANKLE_ESTOP = 0.30, 0.26


def _ankle(node, angle):
    """Give the stub fresh readings of a left ankle roll at `angle(node)` rad."""
    class Joints(dict):
        """Read the ankle anew at every look."""

        def items(self):
            """Return the ankle's reading, arrived now."""
            return [('left_ankle_roll_joint', (angle(node), node.t))]
    node._leg_limits = {'left_ankle_roll_joint': (-ANKLE_STOP, ANKLE_STOP)}
    node._estop_limits = {'left_ankle_roll_joint': (-ANKLE_ESTOP, ANKLE_ESTOP)}
    node._joints, node._joints_lock = Joints(), threading.Lock()
    node._step_lean = LeanTrend()


def test_a_step_stops_by_the_distance_to_the_estop():
    """SAFETY: 0.12 rad from the estop while walking ends the step, 0.16 rad from the end stop."""
    node = StubNode()
    _ankle(node, lambda n: 0.0 if n.cmd == (0.0, 0.0, 0.0) else ANKLE_ESTOP - 0.12)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.UNSTEADY and 'rad from its estop' in result.message
    assert node.sent[-1] == (0.0, 0.0, 0.0)


@pytest.mark.parametrize('stop_margin, walks', [
    (CFG.recover_below + 0.02, False), (CFG.recover_below - 0.005, True),
    (CFG.recover_floor + 0.01, True)])
def test_the_recovery_walk_goes_by_the_distance_to_the_end_stop(stop_margin, walks):
    """The recovery walk's thresholds are distances to the end stop, not to the estop."""
    node = StubNode()
    _ankle(node, lambda n: 0.05 if n.pose[0] <= -0.10 else ANKLE_STOP - stop_margin)
    result, _ = _run(node, dx=-0.12)
    assert ('recovered' in result.message) == walks, result.message
    assert result.outcome == R.REACHED, result.message


def test_a_stance_under_the_floor_of_the_end_stop_is_refused():
    """Just under step_recover_floor from the end stop the recovery walk is refused."""
    node = StubNode()
    _ankle(node, lambda n: ANKLE_STOP - CFG.recover_floor + 0.005)
    result, _ = _run(node, dx=-0.12)
    assert result.outcome == R.REFUSED and 'rad from its end stop' in result.message


@pytest.mark.parametrize('stop_margin, outcome', [
    (CFG.recover_abort + 0.01, R.REACHED), (CFG.recover_abort - 0.01, R.UNSTEADY)])
def test_the_recovery_walk_aborts_by_the_distance_to_the_end_stop(stop_margin, outcome):
    """SAFETY: a recovery walk ends under step_recover_abort from the end stop, not above it."""
    node = StubNode()

    def angle(n):
        """Lean at rest, lean further in the walk's first half, stand upright after it."""
        if n.pose[0] <= -0.06:
            return 0.05
        return ANKLE_STOP - (0.16 if n.pose[0] > -0.02 else stop_margin)
    _ankle(node, angle)
    result, _ = _run(node, dx=-0.12)
    assert result.outcome == outcome, result.message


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


def _lmg(**changes):
    """Return the default config under step_profile lmg, with `changes`."""
    from dataclasses import replace
    return profile_config(replace(CFG, profile='lmg', **changes))


def test_the_almi_profile_keeps_every_value_and_an_unknown_profile_is_refused():
    """The almi profile is the defaults unchanged; a name outside PROFILES raises."""
    from dataclasses import replace
    assert CFG.profile == 'almi' and profile_config(CFG) == CFG
    with pytest.raises(ValueError):
        profile_config(replace(CFG, profile='homie'))


def test_the_lmg_profile_stalls_later_and_walks_no_pulses_or_coast():
    """The lmg profile stalls after lmg_stall_sec, with no pulses, coast or yaw springback."""
    cfg = _lmg()
    assert cfg.stall_sec == CFG.lmg_stall_sec == 6.0
    assert (cfg.pulse_below, cfg.pulse_below_yaw, cfg.forward_coast, cfg.yaw_springback) == (
        0.0, 0.0, 0.0, 0.0)


def test_the_lmg_profile_drives_translations_up_to_lmg_max_lin_directly():
    """Under lmg the direct cap on a translation is lmg_max_lin (0.7 m); almi keeps max_lin."""
    assert _lmg().max_lin == CFG.lmg_max_lin == 0.7
    assert profile_config(CFG).max_lin == CFG.max_lin == 0.5


def _lmg_node():
    """Return a StubNode under step_profile lmg whose stop lags match the stub's coast."""
    node = StubNode()
    node.params['step_profile'] = 'lmg'
    for name in ('step_lmg_stop_lag', 'step_lmg_stop_lag_lateral', 'step_lmg_stop_lag_turn'):
        node.params[name] = COAST_SEC
    return node


@pytest.mark.parametrize('goal', [{'dx': -0.6}, {'dy': 0.6}])
def test_under_lmg_a_06_m_step_with_an_object_is_walked(goal):
    """What a carry between two stands needs is one direct walk, whatever the hand holds."""
    node = _lmg_node()
    node.object_memory = ObjectMemory()
    node.object_memory.hold('red block', 'left', 100.0)
    result, _ = _run(node, **goal)
    assert result.outcome == R.REACHED, result.message
    assert math.hypot(result.moved_dx, result.moved_dy) == pytest.approx(0.6, abs=CFG.lin_tol)


@pytest.mark.parametrize('make, goal, limit', [
    (StubNode, {'dx': -0.6}, '0.50 m'), (StubNode, {'dyaw': 1.2}, '1.00 rad'),
    (_lmg_node, {'dx': -0.8}, '0.70 m')])
def test_a_step_over_the_caps_is_refused(make, goal, limit):
    """It names what was asked and the cap, says what to do instead, and nothing moves."""
    node = make()
    result, _ = _run(node, **goal)
    assert result.outcome == R.REFUSED and limit in result.message
    assert 'several short steps' in result.message and '%.2f' % abs(
        next(iter(goal.values()))) in result.message
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent) and node.pose == [0.0, 0.0, 0.0]


def test_a_turn_over_its_cap_is_refused_before_the_arms_move():
    """Nothing near can shorten a turn, so nothing has to be looked at first."""
    node = StubNode()
    node._step_arms_at_prep = lambda: pytest.fail('the arms were asked for')
    assert _run(node, dx=-0.2, dyaw=1.2)[0].outcome == R.REFUSED


@pytest.mark.parametrize('cap', [CFG.max_lin, CFG.lmg_max_lin])
def test_a_step_of_exactly_the_cap_is_walked_whatever_its_heading(cap):
    """The rounding of the goal's 32-bit fields does not make a move over its cap; 1 mm does."""
    def length(lin, heading):
        """Return the length of the goal as its fields hold it."""
        return math.hypot(*np.float32([lin * math.cos(heading), lin * math.sin(heading)]).tolist())

    headings = np.linspace(-math.pi, math.pi, 600)
    assert max(length(cap, h) for h in headings) > cap  # the case is real
    assert not any(over_cap(length(cap, h), cap) for h in headings)
    assert all(over_cap(length(cap + 0.001, h), cap) for h in headings)


def test_a_goal_of_exactly_a_cap_is_not_refused_for_rounding():
    """A walk and a turn that a rounding over their caps are driven, longer ones are not."""
    for name, cap in (('dx', CFG.max_lin), ('dyaw', CFG.max_ang)):
        back = -1.0 if name == 'dx' else 1.0
        assert _run(StubNode(), **{name: back * (cap + 1e-7)})[0].outcome == R.REACHED
        result, _ = _run(StubNode(), **{name: back * (cap + 0.01)})
        assert result.outcome == R.REFUSED and 'too long' in result.message


def test_a_long_step_the_table_cuts_under_the_cap_is_walked():
    """A forward goal over the cap that ends at the clearance before a table stays allowed."""
    node = StubNode()
    node.table_x = 0.55
    result, _ = _run(node, dx=0.8)
    assert result.outcome == R.REACHED and result.message.startswith('shortened')


def _holds(sent):
    """Return the runs of one non-zero command in `sent`, as (kind, command), in order."""
    out, last = [], None
    for c in sent:
        if c == (0.0, 0.0, 0.0):
            last = None
            continue
        if c != last:
            out.append(('turn' if c[2] else 'translate', c))
        last = c
    return out


def test_lmg_creep_tol_walks_a_creep_a_coarse_lin_tol_would_skip():
    """With step_lin_tol 0.08 a creep of about 0.06 m is walked only under step_lmg_creep_tol."""
    gap = {}
    for tol in (0.0, 0.04):
        node = _lmg_node()
        node.table_x = 0.8
        node.params['step_lin_tol'] = 0.08
        node.params['step_lmg_creep_tol'] = tol
        # carried 0.12 m on after the first stop, the approach is left a creep under 0.08 m
        node.hooks.append(_after_first_stop(dx=0.12))
        result, _ = _run(node, dx=0.65)
        assert 'from the obstacle ahead' in result.message, result.message
        gap[tol] = node.table_x - node.pose[0]
    assert gap[0.04] < gap[0.0] - 0.02, gap


def test_without_lmg_hold_max_a_06_m_walk_is_one_translation_hold():
    """By default (step_lmg_hold_max 0) a 0.6 m move is a single translation hold."""
    node = _lmg_node()
    result, _ = _run(node, dx=-0.6)
    assert result.outcome == R.REACHED, result.message
    assert [k for k, _ in _holds(node.sent)] == ['translate']


def test_lmg_hold_max_splits_a_long_walk_into_holds_of_at_most_that_length():
    """With step_lmg_hold_max 0.3 a 0.6 m step back is walked as two holds and still reached."""
    node = _lmg_node()
    node.params['step_lmg_hold_max'] = 0.3
    result, _ = _run(node, dx=-0.6)
    assert result.outcome == R.REACHED, result.message
    assert result.moved_dx == pytest.approx(-0.6, abs=CFG.lin_tol)
    assert [k for k, _ in _holds(node.sent)] == ['translate', 'translate']


def test_lmg_hold_max_turns_back_to_the_target_yaw_between_holds():
    """A base that turns while it walks straight gets a turn hold back before the next hold."""
    node = _lmg_node()
    node.params['step_lmg_hold_max'] = 0.3

    last = {'t': node.t}

    def veer(n):
        """Turn the base 0.6 rad per s while a translation is commanded, as the legs did."""
        if n.cmd[0] and not n.cmd[2]:
            n.pose[2] -= 0.6 * (n.t - last['t'])
        last['t'] = n.t

    node.hooks.append(veer)
    result, _ = _run(node, dx=-0.6)
    kinds = [k for k, _ in _holds(node.sent)]
    assert kinds[:3] == ['translate', 'turn', 'translate'], kinds
    assert _holds(node.sent)[1][1][2] > 0.0
    assert result.outcome == R.REACHED, result.message


def test_without_a_heading_gain_a_translation_hold_is_left_as_is():
    """With step_lmg_heading_gain 0 (the default) the held command is never re-aimed."""
    assert lmg_heading_command((0.22, 0.0, 0.0), 0.0, 0.3, 0.0, _lmg()) == (0.22, 0.0, 0.0)


def test_the_heading_hold_turns_toward_the_target_yaw_within_its_limit():
    """The yaw command is the gain times the yaw left, plus the integral, within its limit."""
    cfg = _lmg(lmg_heading_gain=1.5)
    assert lmg_heading_command((0.22, 0.0, 0.0), 0.0, 0.0, 0.1, cfg)[2] == pytest.approx(0.15)
    assert lmg_heading_command((0.22, 0.0, 0.0), 0.0, 0.0, -0.5, cfg)[2] == pytest.approx(
        -cfg.lmg_heading_max_wz)
    assert lmg_heading_command((0.22, 0.0, 0.0), 0.0, 0.0, 0.0, cfg)[2] == 0.0
    assert lmg_heading_command((0.22, 0.0, 0.0), 0.0, 0.0, 0.1, cfg, 0.05)[2] == pytest.approx(
        0.2)


def test_the_heading_hold_keeps_the_translation_direction_in_odom():
    """A base turned 0.2 rad left gets its forward command turned 0.2 rad right, speed kept."""
    cfg = _lmg(lmg_heading_gain=1.5)
    vx, vy, _ = lmg_heading_command((0.22, 0.0, 0.0), 0.0, 0.2, 0.0, cfg)
    assert math.hypot(vx, vy) == pytest.approx(0.22)
    assert math.atan2(vy, vx) == pytest.approx(-0.2)


def test_the_heading_hold_keeps_a_turned_side_step_within_lmg_max_vy():
    """A turned command whose |vy| would pass lmg_max_vy is scaled down, its direction kept."""
    cfg = _lmg(lmg_heading_gain=1.5)
    vx, vy, _ = lmg_heading_command((0.1, -cfg.lmg_max_vy, 0.0), 0.0, 0.3, 0.0, cfg)
    assert abs(vy) == pytest.approx(cfg.lmg_max_vy)
    assert math.atan2(vy, vx) == pytest.approx(math.atan2(-cfg.lmg_max_vy, 0.1) - 0.3)


def _veer(rate):
    """Return a stub hook that turns the base `rate` rad/s while a translation is commanded."""
    last = {}

    def veer(n):
        """Turn the base on top of its command, as the game's legs did on a straight walk."""
        if n.cmd[0] or n.cmd[1]:
            n.pose[2] += rate * (n.t - last.get('t', n.t))
        last['t'] = n.t
    return veer


def test_the_heading_hold_keeps_a_veering_walk_on_its_yaw():
    """On a walk veering 0.12 rad/s the hold halves the worst yaw and ends in tolerance."""
    worst, end = {}, {}
    for gain in (0.0, 1.5):
        node = _lmg_node()
        node.params['step_lmg_heading_gain'] = gain
        node.hooks.append(_veer(-0.12))
        # the yaw through the first translation hold, until its first zero command
        yaws, done = [], []

        def first_hold(n):
            """Record the yaw while the first translation hold runs."""
            if n.cmd[0] and not done:
                yaws.append(n.pose[2])
            elif yaws:
                done.append(True)
        node.hooks.append(first_hold)
        result, _ = _run(node, dx=-0.6)
        assert result.outcome == R.REACHED, result.message
        worst[gain], end[gain] = max(abs(y) for y in yaws), abs(yaws[-1])
        turned = [c for c in node.sent if c[2] and not (c[0] or c[1])]
        if gain:
            assert not turned, 'a heading-held walk needs no separate turn hold'
            assert any(c[0] and c[2] > 0.0 for c in node.sent)
    assert end[0.0] > CFG.ang_tol and end[1.5] < CFG.ang_tol, end
    assert worst[1.5] < worst[0.0] / 2.0, worst


def test_the_heading_hold_re_aims_only_every_period():
    """Between re-aims the published command is held unchanged."""
    node = _lmg_node()
    node.params['step_lmg_heading_gain'] = 1.5
    node.hooks.append(_veer(-0.12))
    _run(node, dx=-0.6)
    moving = [(t, c) for t, c in zip(node.sent_t, node.sent) if c[0]]
    changes = [t for (t, c), (_, p) in zip(moving[1:], moving) if c != p]
    assert changes and all(b - a >= CFG.lmg_heading_period - 1e-6
                           for a, b in zip(changes, changes[1:]))


def test_the_pose_hold_points_at_the_target_in_the_base_frame():
    """A target 0.3 m ahead and 0.1 m left of a base turned 0.2 rad is aimed at in its frame."""
    cfg = _lmg(lmg_heading_gain=1.5, lmg_pose_gain=0.5)
    vx, vy, wz = lmg_pose_command((0.0, 0.0, 0.2), (0.3, 0.1, 0.0), cfg)
    assert math.atan2(vy, vx) == pytest.approx(math.atan2(0.1, 0.3) - 0.2)
    assert math.hypot(vx, vy) == pytest.approx(0.5 * math.hypot(0.3, 0.1))
    assert wz == pytest.approx(-0.3)


def test_the_pose_hold_speed_is_bounded_by_lmg_speed_and_its_minimum():
    """Far, the speed is lmg_speed; near, lmg_pose_min_speed, above lmg_deploy's deadband."""
    cfg = _lmg(lmg_heading_gain=1.5, lmg_pose_gain=2.0)
    far = lmg_pose_command((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), cfg)
    near = lmg_pose_command((0.0, 0.0, 0.0), (0.01, 0.0, 0.0), cfg)
    assert far[0] == pytest.approx(cfg.lmg_speed)
    assert near[0] == pytest.approx(cfg.lmg_pose_min_speed)


def test_the_pose_hold_caps_each_axis_on_its_own():
    """A far sideways target gets |vy| lmg_max_vy, while vx stays the gain times its offset."""
    cfg = _lmg(lmg_heading_gain=1.5, lmg_pose_gain=2.0, lmg_speed=0.4)
    vx, vy, _ = lmg_pose_command((0.0, 0.0, 0.0), (0.1, -0.5, 0.0), cfg)
    assert vy == pytest.approx(-cfg.lmg_max_vy) and vx == pytest.approx(0.2)


def _slip(rate):
    """Return a stub hook that slides the base `rate` m/s along odom y while it translates."""
    last = {}

    def slip(n):
        """Slide the base sideways on top of its command, as the game's legs did."""
        if n.cmd[0] or n.cmd[1]:
            n.pose[1] += rate * (n.t - last.get('t', n.t))
        last['t'] = n.t
    return slip


def test_the_pose_hold_cuts_the_sideways_slide_of_a_walk():
    """On a walk sliding 0.06 m/s sideways the pose hold at least halves the lateral error."""
    end = {}
    for gain in (0.0, 2.0):
        node = _lmg_node()
        node.params['step_lmg_heading_gain'] = 1.5
        node.params['step_lmg_pose_gain'] = gain
        node.hooks.append(_slip(-0.06))
        ys, done = [], []

        def first_hold(n):
            """Record the odom y while the first translation hold runs."""
            if n.cmd[0] and not done:
                ys.append(n.pose[1])
            elif ys:
                done.append(True)
        node.hooks.append(first_hold)
        _run(node, dx=-0.6)
        end[gain] = abs(ys[-1])
    assert end[0.0] > 0.08 and end[2.0] < end[0.0] / 2.0, end


def test_a_mixed_error_is_a_translation_hold_then_a_turn_hold():
    """The translation goes first at lmg_speed toward the target with no turn, then the turn."""
    cfg = _lmg()
    holds = lmg_holds((0.3, -0.4, -0.5), cfg)
    assert [k for k, _ in holds] == ['translate', 'turn']
    (vx, vy, wz), (tx, ty, tw) = holds[0][1], holds[1][1]
    assert wz == 0.0 and math.hypot(vx, vy) == pytest.approx(cfg.lmg_speed)
    assert (vx / vy) == pytest.approx(0.3 / -0.4)
    assert (tx, ty) == (0.0, 0.0) and tw == -cfg.lmg_turn


def test_a_sideways_hold_is_capped_at_lmg_max_vy_its_direction_kept():
    """Raised past it, lmg_speed is cut so |vy| is lmg_max_vy; a forward hold keeps its speed."""
    cfg = _lmg(lmg_speed=0.4)
    (_, (vx, vy, wz)), = lmg_holds((0.1, -0.3, 0.0), cfg)
    assert vy == pytest.approx(-cfg.lmg_max_vy) and vx / vy == pytest.approx(0.1 / -0.3)
    (_, (fx, fy, _)), = lmg_holds((0.3, 0.0, 0.0), cfg)
    assert (fx, fy) == (pytest.approx(0.4), 0.0)


@pytest.mark.parametrize('err, kinds', [((0.0, 0.2, 0.0), ['translate']),
                                        ((0.0, 0.0, 0.3), ['turn']),
                                        ((0.02, 0.0, 0.3), ['turn']),
                                        ((0.2, 0.0, 0.05), ['translate']),
                                        ((0.01, 0.01, 0.05), [])])
def test_an_axis_inside_its_tolerance_gets_no_hold(err, kinds):
    """Only the parts outside tolerance get a hold; inside tolerance there is none."""
    assert [k for k, _ in lmg_holds(err, _lmg())] == kinds


def test_a_hold_stops_on_what_is_left():
    """A translation or a turn stops under half its tolerance left, or past the target."""
    cfg = _lmg()
    assert not lmg_hold_done('translate', 0.05, cfg)
    assert lmg_hold_done('translate', 0.01, cfg) and lmg_hold_done('translate', -0.05, cfg)
    assert not lmg_hold_done('turn', 0.2, cfg)
    assert lmg_hold_done('turn', 0.03, cfg) and lmg_hold_done('turn', -0.1, cfg)


def test_a_turn_just_outside_its_tolerance_is_not_done():
    """
    A turn with a little more than half its tolerance left goes on.

    So it does not stop at the tolerance's edge and settle outside it.
    """
    cfg = _lmg()
    assert not lmg_hold_done('turn', cfg.ang_tol * 0.9, cfg)
    assert not lmg_hold_done('turn', cfg.ang_tol / 2.0 + 0.005, cfg)
    assert lmg_hold_done('turn', cfg.ang_tol / 2.0 - 0.005, cfg)


def test_each_hold_uses_its_axis_stop_lag():
    """A turn, a sideways and a forward or back hold each predict with their own stop lag."""
    cfg = _lmg(lmg_stop_lag=0.6, lmg_stop_lag_lateral=0.1, lmg_stop_lag_turn=0.2)
    assert lmg_stop_lag('turn', (0.0, 0.0, 0.3), cfg) == 0.2
    assert lmg_stop_lag('translate', (0.05, 0.2, 0.0), cfg) == 0.1
    assert lmg_stop_lag('translate', (0.2, 0.05, 0.0), cfg) == 0.6
    assert lmg_stop_lag('translate', (-0.2, 0.0, 0.0), cfg) == 0.6


def _window(v=(0.0, 0.0, 0.0), sway_yaw=0.0, sway_y=0.0, x0=(0.0, 0.0, 0.0), n=13, dt=0.05):
    """Return a (t, x, y, yaw) window moving at odom velocity v, with a sway ramp added."""
    out = []
    for k in range(n):
        t = k * dt
        out.append((t, x0[0] + v[0] * t, x0[1] + v[1] * t + sway_y * t,
                    x0[2] + v[2] * t + sway_yaw * t))
    return out


def test_what_is_left_counts_only_motion_along_the_hold_toward_the_target():
    """Along the hold: travelled plus velocity x lead; sway across or in yaw changes nothing."""
    start, target = (0.0, 0.0, 0.0), (0.0, 0.30, 0.0)
    cmd = (0.0, 0.22, 0.0)
    still = lmg_hold_left('translate', cmd, start, target, _window(), 0.95)
    assert still == pytest.approx(0.30)
    # a yaw sway of 0.6 rad/s and a sideways sway of 0.2 m/s do not read as progress
    swaying = lmg_hold_left('translate', cmd, start, target,
                            _window(sway_yaw=0.6, v=(0.2, 0.0, 0.0)), 0.95)
    assert swaying == pytest.approx(0.30)
    # walking toward the target at 0.2 m/s: the window's mean (0.3 s in) is 0.06 m on, 0.19 more
    walking = lmg_hold_left('translate', cmd, start, target, _window(v=(0.0, 0.2, 0.0)), 0.95)
    assert walking == pytest.approx(0.30 - 0.06 - 0.19, abs=1e-6)
    # walking away is no progress, and its velocity is not carried ahead
    away = lmg_hold_left('translate', cmd, start, target, _window(v=(0.0, -0.2, 0.0)), 0.95)
    assert away == pytest.approx(0.30 + 0.06, abs=1e-6)


def test_what_is_left_of_a_turn_counts_its_yaw_rate_toward_the_target():
    """A turn's left is the yaw still to go less its rate toward the target x lead."""
    start, target = (0.0, 0.0, 0.0), (0.0, 0.0, -0.4)
    cmd = (0.0, 0.0, -0.3)
    left = lmg_hold_left('turn', cmd, start, target, _window(v=(0.0, 0.0, -0.2)), 0.5)
    assert left == pytest.approx(0.4 - 0.06 - 0.1, abs=1e-6)
    wrong_way = lmg_hold_left('turn', cmd, start, target, _window(v=(0.0, 0.0, 0.2)), 0.5)
    assert wrong_way == pytest.approx(0.4 + 0.06, abs=1e-6)


def _runs(sent):
    """Return the runs of consecutive equal nonzero commands in `sent`, as [command, length]."""
    out = []
    prev_zero = True
    for cmd in sent:
        if cmd == (0.0, 0.0, 0.0):
            prev_zero = True
            continue
        if not prev_zero and out and out[-1][0] == cmd:
            out[-1][1] += 1
        else:
            out.append([cmd, 1])
        prev_zero = False
    return out


def test_under_lmg_the_loop_sends_held_commands_never_mixed_nor_re_aimed():
    """A side-step with a turn is reached by fixed holds: translation, zeros, turn."""
    node = StubNode()
    node.params['step_profile'] = 'lmg'
    # the stub base coasts COAST_SEC after a stop: every hold's stop lag
    for name in ('step_lmg_stop_lag', 'step_lmg_stop_lag_lateral', 'step_lmg_stop_lag_turn'):
        node.params[name] = COAST_SEC
    result, _ = _run(node, dy=0.3, dyaw=0.3)
    assert result.success and result.outcome == R.REACHED, result.message
    runs = _runs(node.sent)
    assert runs, 'no motion was commanded'
    for cmd, _n in runs:
        assert cmd[2] == 0.0 or (cmd[0], cmd[1]) == (0.0, 0.0), f'mixed command {cmd}'
    first, second = runs[0][0], runs[1][0]
    assert first[2] == 0.0 and math.hypot(first[0], first[1]) == pytest.approx(
        node.params['step_lmg_speed'])
    assert second[:2] == (0.0, 0.0) and second[2] == pytest.approx(node.params['step_lmg_turn'])
    # each hold is one command held across ticks, separated from the next by zeros
    assert runs[0][1] > 10 and runs[1][1] > 10
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def _prep_node(settle, margin_of_t):
    """Return a StubNode whose arms start away from prep, recording when the prep move starts."""
    node = StubNode()
    node.params['step_settle_before_prep'] = settle
    node.prep_at = []
    node._step_arms_at_prep = lambda: bool(node.prep_at)

    def goto_posture(name, posture, outer_gh=None):
        """Record the move's start and put the arms at prep."""
        node.prep_at.append(node.t)
        return True
    node.goto_posture = goto_posture
    node.robot = type('Robot', (), {'prep_posture': None})()
    _legs(node, margin_of_t)
    return node


def test_without_settle_before_prep_the_arms_move_at_once():
    """By default (step_settle_before_prep false) the prep move starts with the goal."""
    node = _prep_node(False, lambda t: 0.12)
    t0 = node.t
    _run(node, dy=0.2)
    assert node.prep_at and node.prep_at[0] - t0 < 0.1


def test_settle_before_prep_waits_for_steady_legs_on_zero_commands():
    """With the flag the prep move waits until the legs stood steady for step_steady_sec."""
    t0 = 100.0
    node = _prep_node(True, lambda t: 0.12 if t - t0 < 1.5 else 0.25)
    _run(node, dy=0.2)
    assert node.prep_at[0] - t0 >= 1.5 + CFG.steady_sec - 0.1
    before = [c for c, t in zip(node.sent, node.sent_t) if t < node.prep_at[0]]
    assert before and all(c == (0.0, 0.0, 0.0) for c in before)


def test_settle_before_prep_moves_the_arms_anyway_after_its_wait():
    """Legs that never steady hold the prep move for step_steady_wait, then it goes ahead."""
    t0 = 100.0
    node = _prep_node(True, lambda t: 0.12)
    _run(node, dy=0.2)
    assert node.prep_at[0] - t0 == pytest.approx(CFG.steady_wait, abs=0.2)


# a 6 m square around the stub's start, whose footprint and stop margin leave the base 2 m
# or so to every side
ROOM = Workspace([(-3, -3), (3, -3), (3, 3), (-3, 3)], SQUARE.footprint, SQUARE.stop_margin)


def _odometry_off(node):
    """Put the odometry 4 m from the robot, with a fresh stamp."""
    node.pose[0] -= 1.1
    node.pose[1] += 3.8


@pytest.mark.parametrize('goal', [{'dx': 0.3}, {'dyaw': 0.3}, {'dx': -0.3}])
def test_a_step_whose_odometry_jumps_ends_and_the_next_is_refused(goal):
    """SAFETY: it ends HALTED on zeros within one command, and no step starts from there."""
    node = StubNode()
    jumped = {}

    def jump(n):
        """Jump once the step walks, and remember how much was sent by then."""
        if any(any(cmd) for cmd in n.sent) and not jumped:
            jumped['sent'] = len(n.sent)
            _odometry_off(n)
    node.hooks.append(jump)
    result, _ = _run(node, **goal)
    assert result.outcome == R.HALTED and 'farther than the robot can walk' in result.message
    assert not any(any(cmd) for cmd in node.sent[jumped['sent']:])
    sent = len(node.sent)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REFUSED, result.message
    assert 'the position is not known' in result.message
    assert not any(any(cmd) for cmd in node.sent[sent:])


def test_a_jump_while_the_arms_move_ends_the_step_before_it_walks():
    """The target was set on the good pose; no walk to it starts from the wrong one."""
    node = StubNode()
    node._step_arms_at_prep = lambda: False
    node.robot = SimpleNamespace(name='h12', prep_posture={})
    node._step_look_at_odom()

    def goto_posture(*args, **kwargs):
        """Reach the posture, the odometry off by then."""
        node.t += 0.6
        _odometry_off(node)
        return True
    node.goto_posture = goto_posture
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.HALTED, result.message
    assert not any(any(cmd) for cmd in node.sent)


def test_a_jump_inside_a_burst_is_seen_although_only_the_last_pose_is_read():
    """0.38 m off 0.7 s after the last look is a walk; the poses in between show the jump."""
    node = StubNode()
    node._step_look_at_odom()
    last = node.t - node.odom_age
    node.t += 0.7
    node.pose = [0.10, 0.38, 0.0]
    assert OdomWatch().update(last, 0.0, 0.0) is None
    node.past = {last + 0.1 * k: (0.0, 0.0) if k < 5 else (0.1, 0.33) for k in range(1, 7)}
    assert _run(node, dy=0.2)[0].outcome == R.REFUSED


def test_steps_go_on_once_the_odometry_is_back():
    """A pose back at the last good one is good: the next step is walked."""
    node = StubNode()
    node._step_look_at_odom()
    node.t += 0.1
    good = list(node.pose)
    _odometry_off(node)
    assert _run(node, dy=0.2)[0].outcome == R.REFUSED
    node.pose = good
    assert _run(node, dy=0.2)[0].outcome == R.REACHED


def test_a_step_out_of_the_workspace_is_refused_before_the_base_moves():
    """With a polygon in force a step that leaves it is refused; one that stays inside walks."""
    node = StubNode()
    node.bounds.hear(True, '', ROOM)
    node.pose = [-2.0, 0.0, 0.0]
    result, _ = _run(node, dx=-0.4)
    assert result.outcome == R.REFUSED and 'outside the workspace' in result.message
    assert not any(any(cmd) for cmd in node.sent)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED


def test_a_step_without_a_map_pose_is_refused_only_under_a_workspace():
    """Without a map pose a step cannot be checked: refused with a polygon, allowed without."""
    node = StubNode()
    pose = node._step_base_pose
    node._step_base_pose = lambda parent='odom': (
        (None, 'no map') if parent == 'map' else pose(parent))
    assert _run(node, dy=0.2)[0].outcome == R.REACHED
    node.bounds.hear(True, '', ROOM)
    result, _ = _run(node, dy=-0.2)
    assert result.outcome == R.REFUSED and 'no map' in result.message


def _swinging_back(coast_sec):
    """Return (outcome, corrections) of a back step whose base turns 0.28 rad and back."""
    node = _lmg_node()
    node.params['step_lmg_coast_sec'] = coast_sec
    state = {'stopped': None}

    def swing(n):
        """Turn the base 0.28 rad on from where it stopped and back over the 2 s after a hold."""
        if n.cmd != (0.0, 0.0, 0.0):
            state['stopped'] = None
            return
        if not any(c != (0.0, 0.0, 0.0) for c in n.sent):
            return
        state['stopped'] = n.t if state['stopped'] is None else state['stopped']
        dt = n.t - state['stopped']
        if dt < 2.0:
            n.pose[2] += (1.0 if dt < 1.0 else -1.0) * 0.28 * 0.05
    node.hooks.append(swing)
    result, _ = _run(node, dx=-0.4)
    return result.outcome, len(_holds(node.sent)) - 1


def test_lmg_coast_sec_waits_out_a_swing_that_a_correction_would_chase():
    """A base that swings back needs a correction only when judged before the coast ends."""
    assert _swinging_back(2.2) == (R.REACHED, 0)
    assert _swinging_back(0.0)[1] > 0


def test_lmg_coast_sec_leaves_almi_and_a_zero_value_unchanged():
    """The wait applies under lmg only, and never shortens the settle or the gap."""
    from dataclasses import replace
    assert profile_config(replace(CFG, lmg_coast_sec=2.2)).zero_sec == CFG.zero_sec
    assert _lmg().zero_sec == CFG.zero_sec
    cfg = _lmg(lmg_coast_sec=2.2)
    assert (cfg.zero_sec, cfg.lmg_hold_gap) == (2.2, 2.2)


def test_the_stop_lag_follows_the_direction_only_where_one_is_measured():
    """Back, right and clockwise holds take their own lag, or the other direction's if negative."""
    holds = [('translate', (-0.2, 0.0, 0.0)), ('translate', (0.0, -0.2, 0.0)),
             ('turn', (0.0, 0.0, -0.3))]
    same = _lmg()
    assert [lmg_stop_lag(k, c, same) for k, c in holds] == [
        same.lmg_stop_lag, same.lmg_stop_lag_lateral, same.lmg_stop_lag_turn]
    own = _lmg(lmg_stop_lag_back=0.0, lmg_stop_lag_right=0.7, lmg_stop_lag_turn_right=0.9)
    assert [lmg_stop_lag(k, c, own) for k, c in holds] == [0.0, 0.7, 0.9]
    assert [lmg_stop_lag(k, tuple(-v for v in c), own) for k, c in holds] == [
        own.lmg_stop_lag, own.lmg_stop_lag_lateral, own.lmg_stop_lag_turn]


# a coast on all three axes after every hold, as the 100 Hz H1-2 policy's
COASTS = {'step_lmg_coast_forward': [0.22, -0.10, -0.09],
          'step_lmg_coast_back': [-0.03, -0.06, -0.14],
          'step_lmg_coast_left': [0.09, 0.02, -0.02],
          'step_lmg_coast_right': [0.08, -0.15, -0.07],
          'step_lmg_coast_turn_left': [0.11, -0.08, 0.07],
          'step_lmg_coast_turn_right': [0.10, -0.08, -0.23]}


def _aim_config():
    """Return an lmg config with COASTS set."""
    return _lmg(**{k[len('step_'):]: tuple(v) for k, v in COASTS.items()})


def _landing(cmd, stop, cfg):
    """Return where the coast of hold `cmd` ends from `stop`, blending the measured coasts."""
    c, s = cmd[0] / math.hypot(*cmd[:2]), cmd[1] / math.hypot(*cmd[:2])
    ahead = cfg.lmg_coast_forward if c >= 0.0 else cfg.lmg_coast_back
    side = cfg.lmg_coast_left if s >= 0.0 else cfg.lmg_coast_right
    w = abs(c) / (abs(c) + abs(s))
    return compose(stop, *(w * a + (1.0 - w) * b for a, b in zip(ahead, side)))


@pytest.mark.parametrize('goal', [(0.4, 0.0, 0.0), (-0.4, 0.0, 0.1), (0.0, 0.4, 0.0),
                                  (0.05, -0.4, -0.1), (0.3, 0.3, 0.2)])
def test_an_aimed_hold_points_at_a_stop_whose_coast_ends_on_the_target(goal):
    """The command points from the base to its stop point, and the coast there reaches the goal."""
    cfg = _aim_config()
    cmd, stop, _ = lmg_aim((0.0, 0.0, 0.0), goal, cfg)
    assert abs(cmd[1]) <= cfg.lmg_max_vy + 1e-9 and cmd[2] == 0.0
    assert math.atan2(cmd[1], cmd[0]) == pytest.approx(math.atan2(stop[1], stop[0]), abs=1e-6)
    assert _landing(cmd, stop, cfg) == pytest.approx(goal, abs=0.02)


@pytest.mark.parametrize('goal', [(0.05, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, -0.06, 0.0)])
def test_an_aimed_hold_always_walks_since_only_a_walk_coasts(goal):
    """A goal the coast alone would cover still gets a walk, never a hold done at once."""
    _, stop, _ = lmg_aim((0.0, 0.0, 0.0), goal, _aim_config())
    assert math.hypot(*stop[:2]) >= LMG_AIM_MIN_M - 1e-9


@pytest.mark.parametrize('goal', [(0.1, 0.0, 0.0), (0.05, 0.1, 0.0), (0.0, -0.06, 0.1)])
def test_an_aimed_hold_never_lands_forward_of_the_target(goal):
    """A goal shorter than the least walk and its coast is not overshot toward the table."""
    cfg = _aim_config()
    cmd, stop, _ = lmg_aim((0.0, 0.0, 0.0), goal, cfg)
    assert _landing(cmd, stop, cfg)[0] <= goal[0] + cfg.lin_tol / 2.0 + 0.01


def _coasting_node(coasts):
    """Return an lmg node whose base slides by its hold's COASTS over 1 s after each hold."""
    node = _lmg_node()
    node.params.update({'step_lmg_coast_sec': 2.2, 'step_lmg_heading_gain': 1.0,
                        'step_lmg_pose_gain': 1.0, 'step_lmg_pose_min_speed': 0.2})
    if coasts:
        node.params.update(COASTS)
    state = {'last': None, 'since': None}

    def slide(n):
        """Add a twentieth of the coast in each 0.05 s step of the first second at rest."""
        n.coast_until = 0.0
        if n.cmd != (0.0, 0.0, 0.0):
            state.update(last=n.cmd, since=None)
            return
        if state['last'] is None:
            return
        state['since'] = n.t if state['since'] is None else state['since']
        if n.t - state['since'] >= 1.0 - 1e-6:
            return
        vx, vy, wz = state['last']
        if math.hypot(vx, vy) < 1e-6:
            d = COASTS['step_lmg_coast_turn_left' if wz > 0 else 'step_lmg_coast_turn_right']
        else:
            d = _landing((vx, vy), (0.0, 0.0, 0.0), _aim_config())
        n.pose = list(compose(n.pose, *(v * 0.05 for v in d)))
    node.hooks.append(slide)
    return node


def test_an_aimed_approach_is_one_walk_to_the_asked_distance():
    """An approach to a table is REACHED in a single walk, on the goal's line and yaw."""
    node = _coasting_node(True)
    node.table_x = 0.9
    node.params.update({'step_lin_tol': 0.08, 'step_ang_tol': 0.15})
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.REACHED, result.message
    zero = (0.0, 0.0, 0.0)
    assert sum(p == zero != c for p, c in zip([zero] + node.sent, node.sent)) == 1
    assert node.table_x - node.pose[0] == pytest.approx(0.3, abs=0.08)
    assert abs(node.pose[1]) <= 0.08 and abs(node.pose[2]) <= 0.15


def test_an_aimed_approach_out_of_tolerance_is_not_called_reached():
    """An approach that every stop twists 0.5 rad ends STALLED, naming the residual."""
    node = _coasting_node(True)
    node.params['step_max_corrections'] = 1
    node.table_x = 0.9
    was = {'moving': False}

    def twist(n):
        """Turn the base 0.5 rad at each stop, one way then the other."""
        moving = n.cmd != (0.0, 0.0, 0.0)
        if was['moving'] and not moving and n.pose[0] > 0.2:
            n.pose[2] += 0.5 if n.pose[2] <= 0.0 else -1.0
        was['moving'] = moving
    node.hooks.append(twist)
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.STALLED, result.message


def test_an_aimed_approach_that_lands_twisted_backs_off_and_approaches_again():
    """A landing 0.5 rad off is walked back from, never past the start, and reached next time."""
    node = _coasting_node(True)
    node.table_x = 0.9
    node.params.update({'step_lin_tol': 0.08, 'step_ang_tol': 0.15})
    node.params['step_lmg_creep_tol'] = 0.03
    node.hooks.append(_after_first_stop(0.0, 0.0, 0.5))
    seen = []
    node.hooks.append(lambda n: seen.append(n.pose[0]))
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.REACHED, result.message
    top = next(i for i, x in enumerate(seen) if x > 0.5)
    assert min(seen[top:]) < 0.4 and min(seen) > -0.05
    assert abs(node.pose[2]) <= 0.15


def test_an_aimed_approach_that_lands_too_near_backs_off_and_approaches_again():
    """A stop 7 cm nearer the table than asked is a miss, though inside the step tolerance."""
    node = _coasting_node(True)
    node.table_x = 0.9
    node.params.update({'step_lin_tol': 0.08, 'step_ang_tol': 0.15,
                        'step_lmg_creep_tol': 0.03, 'step_creep_band': 0.05})
    node.hooks.append(_after_first_stop(0.07, 0.0, 0.0))
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.REACHED, result.message
    assert node.table_x - node.pose[0] == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize('goal', [{'dx': -0.4}, {'dy': 0.4}, {'dx': 0.4}, {'dyaw': 0.6}])
def test_a_base_that_coasts_on_every_axis_reaches_its_goal_only_when_aimed(goal):
    """With the coasts known the step ends in tolerance; without them it stalls or overshoots."""
    aimed, unaimed = _coasting_node(True), _coasting_node(False)
    # far enough that a forward step is no approach, and seen, so it is not capped as blind
    aimed.table_x = unaimed.table_x = 2.0
    result, _ = _run(aimed, **goal)
    assert result.outcome == R.REACHED, result.message
    result, _ = _run(unaimed, **goal)
    assert result.outcome != R.REACHED, result.message


def _coarse_node():
    """Return a coasting node with the tolerances and bands of the shipped gait."""
    node = _coasting_node(True)
    node.params.update({'step_lin_tol': 0.08, 'step_ang_tol': 0.15,
                        'step_lmg_creep_tol': 0.03, 'step_creep_band': 0.05})
    return node


def _room(node, **sides):
    """Put obstacles at rest in odom beside or behind the stub: m from the origin per side."""
    ahead = node._step_map_room
    away = {'back': ('-x', lambda p: p[0]), 'left': ('+y', lambda p: -p[1]),
            'right': ('-y', lambda p: p[1])}

    def room(cfg):
        """Return the stub's room ahead plus the walls' distances (the base faces about +x)."""
        got = ahead(cfg)
        for side, at in sides.items():
            key, moved = away[side]
            got[key] = max(0.0, at + moved(node.pose))
        return got
    node._step_map_room = room


def _at_rest_after_a_walk(sent):
    """Return whether the last command is zero and an earlier one was not."""
    return bool(sent) and sent[-1] == (0.0, 0.0, 0.0) and any(c != (0.0, 0.0, 0.0) for c in sent)


@pytest.mark.parametrize('stops', [1, 2])
def test_a_leg_near_its_limit_in_an_aimed_approachs_coast_ends_it_unsteady(stops):
    """Legs that lean out once a walk has stopped end the goal there, in a retreat's coast too."""
    node = _coarse_node()
    node.table_x = 0.9
    node.hooks.append(_after_first_stop(0.0, 0.0, 0.5))
    count = {'n': 0, 'moving': False}

    def stopped(n):
        """Count the stops."""
        moving = n.cmd != (0.0, 0.0, 0.0)
        count['n'] += count['moving'] and not moving
        count['moving'] = moving
    node.hooks.append(stopped)
    _legs(node, lambda t: 0.10 if count['n'] >= stops and not count['moving'] else 0.25)
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.UNSTEADY and count['n'] == stops, result.message


def test_the_legs_are_checked_through_an_aimed_approachs_coast_and_rest():
    """The guard reads the legs at every tick from the approach's stop to the end of its rest."""
    node = _coarse_node()
    node.table_x = 0.9
    checked = []
    node._step_leg_check = lambda run, cfg: checked.append(node.t)
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.REACHED, result.message
    last = max(t for t, c in zip(node.sent_t, node.sent) if c != (0.0, 0.0, 0.0))
    ticks = [t for t in checked if last < t]
    assert len(ticks) >= 20 * (node.params['step_lmg_coast_sec'] + CFG.still_sec) - 3


def test_the_legs_are_checked_at_every_stop_of_an_approach_that_backs_off():
    """Between the first walk and the last every zero command has its own leg check."""
    node = _coarse_node()
    node.table_x = 0.9
    node.hooks.append(_after_first_stop(0.07, 0.0, 0.0))
    checked = set()
    node._step_leg_check = lambda run, cfg: checked.add(node.t)
    result, gh = _run(node, dx=0.6)
    assert result.outcome == R.REACHED and 'retreat' in gh.feedback, result.message
    moves = [t for t, c in zip(node.sent_t, node.sent) if c != (0.0, 0.0, 0.0)]
    zeros = [t for t, c in zip(node.sent_t, node.sent)
             if c == (0.0, 0.0, 0.0) and moves[0] < t < moves[-1]]
    assert zeros and not [t for t in zeros if t not in checked]


def test_the_legs_are_checked_between_an_aimed_turn_and_its_walk():
    """Legs that lean out while the base coasts from the turn keep it from walking."""
    node = _coarse_node()
    turned = {'at': None}

    def after_turn(t):
        """Lean out from 0.5 s after the turn's last command."""
        if node.cmd[2]:
            turned['at'] = t
        return 0.10 if turned['at'] is not None and t > turned['at'] + 0.5 else 0.25
    _legs(node, after_turn)
    result, _ = _run(node, dx=-0.4, dyaw=0.5)
    assert result.outcome == R.UNSTEADY, result.message
    assert all(c[:2] == (0.0, 0.0) for c in node.sent)


def test_an_aimed_turn_stops_short_by_its_measured_coast():
    """The turn's command ends 0.07 rad before the target to the left, 0.23 rad to the right."""
    for dyaw, coast in ((0.6, 0.07), (-0.6, -0.23)):
        node = _coarse_node()
        stops = []
        was = {'turning': False}

        def stop(n, stops=stops, was=was):
            """Record the yaw at the end of the turn's command."""
            if was['turning'] and n.cmd == (0.0, 0.0, 0.0):
                stops.append(n.pose[2])
            was['turning'] = n.cmd[2] != 0.0
        node.hooks.insert(0, stop)
        _run(node, dyaw=dyaw)
        # a hold stops half its tolerance early
        assert stops[0] == pytest.approx(dyaw - coast, abs=0.075 + 0.03)


@pytest.mark.parametrize('goal', [{'dx': 0.10}, {'dx': 0.15, 'dy': -0.1},
                                  {'dx': 0.05, 'dy': -0.10}])
def test_a_short_move_no_aimed_walk_reaches_is_refused_before_the_base_moves(goal):
    """A goal the coasts make unreachable is REFUSED instead of walked in another direction."""
    node = _coarse_node()
    node.params['step_lmg_coast_forward'] = [0.30, -0.20, -0.02]
    result, _ = _run(node, **goal)
    assert result.outcome == R.REFUSED and 'longer move' in result.message, result.message
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def test_an_aimed_walk_goes_round_a_wall_or_is_refused():
    """A walk whose stop would come too near a wall beside the goal's line is not taken."""
    open_, stop, _ = lmg_aim((0.0, 0.0, 0.0), (0.4, 0.0, 0.0), _aim_config())
    assert stop[1] > 0.05
    node = _coarse_node()
    _room(node, left=0.30)
    result, _ = _run(node, dx=-0.4)
    assert result.outcome == R.REACHED, result.message
    node = _coarse_node()
    node.params['step_lmg_coast_forward'] = [0.30, -0.25, -0.02]
    node.table_x = 1.2
    _room(node, left=0.30)
    result, _ = _run(node, dx=0.5)
    assert result.outcome == R.REFUSED and 'clearances' in result.message, result.message
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def test_the_stop_and_the_landing_of_an_aimed_walk_are_both_checked():
    """`clear` gets the stop and where the coast ends from it, and turns the best walk down."""
    cfg, pose, goal, seen = _aim_config(), (1.0, 2.0, 0.7), (0.4, 0.1, 0.2), []
    target = compose(pose, *goal)

    def second(stop, landing):
        """Turn down the first walk offered."""
        seen.append((stop, landing))
        return len(seen) > 1
    best, other = lmg_aim(pose, target, cfg), lmg_aim(pose, target, cfg, second)
    assert compose(pose, *seen[0][0]) == pytest.approx(best[1])
    assert seen[0][1] == pytest.approx(goal, abs=0.02)
    assert compose(pose, *seen[1][0]) == pytest.approx(other[1]) and other[2] >= best[2]
    assert lmg_aim(pose, target, cfg, lambda *_: False) is None


def test_room_beside_and_behind_is_kept_with_the_accepted_miss():
    """The base may use a side's room less its clearance plus the slack; an open side is free."""
    room = dict(NONE, **{'-x': 0.5, '+y': 0.3})
    back = 0.5 - CFG.back_clearance
    assert keeps_clearance((-back - 0.03, 0.0), room, 0.04, CFG)
    assert not keeps_clearance((-back - 0.05, 0.0), room, 0.04, CFG)
    assert keeps_clearance((0.0, 0.03), room, 0.04, CFG)
    assert not keeps_clearance((0.0, 0.05), room, 0.04, CFG)
    assert keeps_clearance((0.0, -5.0), room, 0.04, CFG)


def test_an_aimed_walk_stays_in_the_workspace():
    """Beside the workspace's edge a walk that would bow out over it is refused."""
    node = _coarse_node()
    node.params['step_lmg_coast_forward'] = [0.30, -0.25, -0.02]
    # the footprint's side is 0.52 m from the left edge, of which 0.5 m are the stop margin
    node.pose = [2.0, 6.0 - 0.275 - 0.52, 0.0]
    node.table_x = 3.2
    node.bounds.hear(True, workspace=SQUARE)
    result, _ = _run(node, dx=0.5)
    assert result.outcome == R.REFUSED and 'workspace' in result.message, result.message
    assert all(c == (0.0, 0.0, 0.0) for c in node.sent)


def _clear_of(node, slack=0.08):
    """Return the stub's _step_clear under the shipped gait's tolerance."""
    return node._step_clear(node._step_config(), slack)


def test_the_workspace_is_checked_in_the_map_frame_for_a_turned_base():
    """Facing the map's +y near its upper edge, ahead is refused and left (map -x) is not."""
    node = _coarse_node()
    node.pose = [3.0, 6.0 - 0.45 - 0.6, math.pi / 2.0]
    node.bounds.hear(True, workspace=SQUARE)
    clear = _clear_of(node)
    assert not clear((0.4, 0.0, 0.0)) and clear((0.0, 0.4, 0.0)) and clear((-0.4, 0.0, 0.0))


def test_a_base_past_the_stop_margin_may_only_walk_back_in():
    """0.2 m from the workspace's left edge the walk away from it is clear, along it is not."""
    node = _coarse_node()
    node.pose = [3.0, 6.0 - 0.275 - 0.2, 0.0]
    node.bounds.hear(True, workspace=SQUARE)
    clear = _clear_of(node)
    assert clear((0.0, -0.3, 0.0)) and not clear((0.0, 0.1, 0.0))


def test_without_a_map_pose_nothing_is_clear_in_a_workspace_and_all_without_one():
    """A walk that cannot be placed in the workspace is refused; with none confirmed it goes."""
    node = _coarse_node()
    pose = node._step_base_pose
    node._step_base_pose = lambda parent='odom': (
        (None, 'no map') if parent == 'map' else pose(parent))
    assert _clear_of(node)((-0.3, 0.0, 0.0))
    node.bounds.hear(True, workspace=SQUARE)
    assert not _clear_of(node)((-0.3, 0.0, 0.0))


def test_a_turn_whose_walk_is_not_clear_ends_with_the_turn():
    """Hemmed in on the sides and behind, a turn is judged where it ends, without a walk."""
    node = _coarse_node()
    node._step_clear = lambda cfg, slack: lambda *_: False
    _run(node, dyaw=0.6)
    assert any(c[2] for c in node.sent) and all(c[:2] == (0.0, 0.0) for c in node.sent)


def test_only_steps_the_policy_can_walk_are_suggested():
    """Grasp and place never suggest a step that is reached standing or refused."""
    node = _coarse_node()
    node.params['step_lmg_coast_forward'] = [0.30, -0.20, -0.02]
    steps = node.walkable_steps(STEP_CANDIDATES_M)
    assert not {(0.06, 0.0), (-0.06, 0.0), (0.0, 0.08), (0.0, -0.08), (0.12, 0.0),
                (0.12, -0.08)} & set(steps)
    assert {(-0.12, 0.0), (0.24, 0.0), (0.0, 0.14), (0.0, -0.20), (0.0, 0.0, 0.30)} <= set(steps)
    for dx, dy, *turn in steps:
        node = _coarse_node()
        node.params['step_lmg_coast_forward'] = [0.30, -0.20, -0.02]
        node.table_x = 0.6
        result, _ = _run(node, dx=dx, dy=dy, dyaw=turn[0] if turn else 0.0)
        assert result.outcome != R.REFUSED, (dx, dy, result.message)
        assert any(c != (0.0, 0.0, 0.0) for c in node.sent), (dx, dy)
    # without measured coasts every step stays on offer
    assert StubNode().walkable_steps(STEP_CANDIDATES_M) == STEP_CANDIDATES_M


def test_a_retreat_goes_back_along_the_way_the_approach_came():
    """After a twisted landing of a diagonal approach every walk back aims at the line walked."""
    node = _coarse_node()
    node.table_x = 0.9
    node.hooks.append(_after_first_stop(0.0, 0.0, 0.5))
    targets = []
    drive = node._step_drive_aimed

    def record(run, cfg, phase, tol=None):
        """Record a retreat's target."""
        if phase == 'retreat':
            targets.append(node._step_target)
        return drive(run, cfg, phase, tol)
    node._step_drive_aimed = record
    _run(node, dx=0.65, dy=0.2)
    assert targets
    for x, y, _yaw in targets:
        assert y == pytest.approx(x * 0.2 / 0.65, abs=0.01) and 0.0 <= x < 0.35


def _turns_in_place(sent):
    """Return the commands of `sent` that turn the base without walking it."""
    return [c for c in sent if c[2] and c[:2] == (0.0, 0.0)]


@pytest.mark.parametrize('twist', [0.5, -0.5])
def test_a_twisted_approach_never_turns_in_place_at_the_table(twist):
    """With legs that walk forward while they turn, a twisted landing still ends REACHED."""
    node = _coarse_node()
    node.table_x = 0.9
    node.hooks.append(_after_first_stop(0.0, 0.0, twist))
    rooms = []

    def creep(n):
        """Walk the base 0.1 m/s forward while it turns in place; record the room ahead."""
        if _turns_in_place([n.cmd]):
            rooms.append(n.table_x - n.pose[0])
            n.pose[0] += 0.005
    node.hooks.append(creep)
    result, gh = _run(node, dx=0.6)
    assert result.outcome == R.REACHED and 'retreat' in gh.feedback, result.message
    assert all(room > 0.45 for room in rooms), min(rooms)


def test_a_retreat_with_no_clear_walk_ends_the_goal_without_a_turn():
    """A twisted landing that cannot be walked back from is STALLED where it stands."""
    node = _coarse_node()
    node.table_x = 0.9
    node.hooks.append(_after_first_stop(0.0, 0.0, 0.5))
    clear = node._step_clear
    node._step_clear = lambda cfg, slack: (
        (lambda *_: False) if _at_rest_after_a_walk(node.sent) else clear(cfg, slack))
    result, _ = _run(node, dx=0.6)
    assert result.outcome == R.STALLED and 'retreat' in result.message, result.message
    assert not _turns_in_place(node.sent) and node.sent[-1] == (0.0, 0.0, 0.0)


def test_a_correction_no_walk_reaches_ends_stalled_with_its_residual():
    """A miss the aimed walks cannot mend is reported, not walked at in another direction."""
    node = _coarse_node()
    node.params['step_lmg_coast_forward'] = [0.30, -0.20, -0.02]
    node.hooks.append(_after_first_stop(-0.12, 0.06, 0.0))
    result, _ = _run(node, dy=0.4)
    assert result.outcome == R.STALLED and 'correct from error' in result.message, result.message
    assert _at_rest_after_a_walk(node.sent)


def test_an_aimed_move_has_time_for_its_corrections():
    """The default deadline grows with the corrections allowed, and only for aimed moves."""
    assert default_timeout(0.6, 0.0, 0.0) == TIMEOUT_BASE_SEC + 0.6 * TIMEOUT_SEC_PER_M
    assert default_timeout(0.6, 0.0, 0.0, 4) - default_timeout(0.6, 0.0, 0.0) == \
        4 * TIMEOUT_AIMED_SEC


RUN = 'run/agent_1'
WALKING = {'policy': RUN, 'state': 'engaged', 'kind': 'whole_body'}
LEGS = {'policy': 'almi', 'state': 'running', 'kind': 'lower'}


def _measured(monkeypatch, **values):
    """Let step_gaits hold `values` for RUN alone."""
    def load(key, robot, defaults):
        """Return RUN's values."""
        assert robot == 'h12' and set(defaults) == set(STEP_PARAMS)
        return step_gaits.gait_values({RUN: values}, key, defaults)
    monkeypatch.setattr(step_gaits, 'load', load)


@pytest.mark.parametrize('said, gait, lin_tol, why', [
    (WALKING, 'whole_body', 0.07, None),
    (WALKING, RUN, 0.07, None),
    (WALKING, '', CFG.lin_tol, None),
    # a robot whose whole-body policy is unnamed yet steps with the defaults as before
    ({'state': 'engaged', 'kind': 'whole_body'}, '', CFG.lin_tol, None),
    (LEGS, 'whole_body', CFG.lin_tol, None),
    (WALKING, 'run/agent_2', CFG.lin_tol, 'the robot runs'),
    ({'policy': 'run/agent_2', 'state': 'engaged', 'kind': 'whole_body'}, 'whole_body',
     CFG.lin_tol, 'step-sweep'),
    ({'policy': '', 'state': 'engaged', 'kind': 'whole_body'}, 'whole_body',
     CFG.lin_tol, 'does not say which'),
    ({'state': 'engaged', 'kind': 'whole_body'}, 'whole_body',
     CFG.lin_tol, 'does not say which'),
])
def test_measured_settings_need_the_policy_they_were_measured_for(said, gait, lin_tol, why,
                                                                  monkeypatch):
    """They follow the policy the robot runs; without a match only /skill/step refuses."""
    _measured(monkeypatch, step_lin_tol=0.07)
    monkeypatch.setattr('golem_skills.skills.step.ONBOARD_WAIT_SEC', 0.0)
    node = StubNode()
    node._step_onboard = Controllers(**said)
    node.params['step_gait'] = gait
    assert node._step_config().lin_tol == lin_tol
    result, _ = _run(node, dy=0.2)
    if why is None:
        assert result.outcome == R.REACHED, result.message
        assert node.walkable_steps(((0.2, 0.0),)) == ((0.2, 0.0),)
    else:
        assert result.outcome == R.REFUSED and why in result.message
        assert node.sent == []
        assert node.walkable_steps(((0.2, 0.0),)) == ()


def test_the_settings_change_with_the_robots_controller(monkeypatch):
    """A robot restarted with the other stack gets that stack's settings, with no restart here."""
    _measured(monkeypatch, step_lin_tol=0.07)
    node = StubNode()
    node.params['step_gait'] = 'whole_body'
    for said, want in ((WALKING, 0.07), (LEGS, CFG.lin_tol), (WALKING, 0.07)):
        node._step_onboard.now = Stack(**said)
        assert node._step_config().lin_tol == want


@pytest.mark.parametrize('said, why', [
    ({'policy': RUN, 'state': 'waiting_confirm', 'kind': 'whole_body'}, 'waiting_confirm'),
    ({'policy': RUN, 'state': 'prepose', 'kind': 'whole_body'}, 'prepose'),
    ({'policy': RUN, 'state': 'faulted', 'kind': 'whole_body'}, 'faulted'),
    ({'policy': 'idle', 'state': 'holding', 'kind': 'lower'}, 'holding'),
    ({'policy': RUN, 'state': 'engaged', 'kind': 'conflict'}, 'multiple locomotion'),
    ({}, 'no controller heard'),
])
def test_a_step_needs_a_controller_that_walks(said, why, monkeypatch):
    """SAFETY: no /cmd_vel goes out before the engage, after a fault or to two controllers."""
    monkeypatch.setattr('golem_skills.skills.step.ONBOARD_WAIT_SEC', 0.0)
    node = StubNode()
    node._step_onboard = Controllers(**said)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REFUSED and why in result.message
    assert node.sent == []


@pytest.mark.parametrize('said', [{'policy': RUN, 'state': 'faulted', 'kind': 'whole_body'}, {}])
def test_a_controller_that_stops_walking_ends_the_step(said):
    """SAFETY: a fault or a node that went ends the move with zeros, not with the stall check."""
    node = StubNode()
    node._step_onboard = Controllers(**WALKING)
    node.hooks.append(_after(2.0, lambda n: setattr(n._step_onboard, 'now', Stack(**said))))
    result, _ = _run(node, dx=0.0, dy=0.3)
    assert result.outcome == R.HALTED, result.message
    assert node.sent[-1] == (0.0, 0.0, 0.0)


def test_no_refusal_is_logged_before_the_controller_has_said_its_policy(monkeypatch):
    """At start-up the state can come first: that is no error; an unmeasured policy is one."""
    _measured(monkeypatch, step_lin_tol=0.07)
    node, errors = StubNode(), []
    monkeypatch.setattr(node, 'get_logger', lambda: SimpleNamespace(
        info=lambda _: None, warning=lambda _: None, error=errors.append))
    node.params['step_gait'] = 'whole_body'
    for said in ({'state': 'waiting_confirm', 'kind': 'whole_body'},
                 {'policy': RUN, 'state': 'waiting_confirm', 'kind': 'whole_body'}):
        node._step_onboard.now = Stack(**said)
        node._step_choice()
    assert errors == []
    node._step_onboard.now = Stack(policy='run/agent_2', state='waiting_confirm',
                                   kind='whole_body')
    node._step_choice()
    node._step_choice()
    assert len(errors) == 1 and 'step-sweep' in errors[0]


def test_a_step_waits_for_a_controller_that_has_not_been_heard_yet():
    """The latched messages come a moment after start-up; a step sent before them is walked."""
    node = StubNode()

    class Late(Controllers):
        """Say nothing the first three times."""

        asked = 0

        def stack(self):
            """Return the Stack once asked often enough."""
            self.asked += 1
            return self.now if self.asked > 3 else Stack()
    node._step_onboard = Late(**LEGS)
    result, _ = _run(node, dy=0.2)
    assert result.outcome == R.REACHED, result.message


def test_a_parameter_somebody_set_beats_the_measured_value(monkeypatch):
    """Set at launch or later, even to its default, it stays; the others follow the policy."""
    _measured(monkeypatch, step_lin_tol=0.07, step_ang_tol=0.11, step_max_vy=0.05)
    context = rclpy.Context()
    rclpy.init(context=context, domain_id=97)

    class Skills(StepSkill, rclpy.node.Node):
        """Hold the step skill's parameters on a real node."""

        robot = SimpleNamespace(name='h12')

    node = Skills('step_parameters', context=context, start_parameter_services=False,
                  parameter_overrides=[Parameter('step_ang_tol', value=0.2),
                                       Parameter('step_gait', value='whole_body')])
    try:
        node._cb_group = None
        node._step_init()
        node._step_onboard = Controllers(**WALKING)
        cfg = node._step_config()
        assert (cfg.lin_tol, cfg.ang_tol, cfg.max_vy) == (0.07, 0.2, 0.05)
        node.set_parameters([Parameter('step_max_vy', value=STEP_PARAMS['step_max_vy'][0])])
        cfg = node._step_config()
        assert (cfg.lin_tol, cfg.max_vy) == (0.07, STEP_PARAMS['step_max_vy'][0])
    finally:
        node.destroy_node()
        rclpy.shutdown(context=context)
