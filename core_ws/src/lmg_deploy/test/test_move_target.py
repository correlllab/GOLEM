"""Test move_target.py and what the controller does with it: the legs' way to go and the gait clock after a move.

    python -m pytest test/test_move_target.py

Needs no ROS. The rule's equality with Locomanipulation_game's simulations is tested there.
"""

import math

import numpy as np
import pytest

from lmg_deploy.controller import MOVE_TERM, MarlController
from lmg_deploy.move_target import LOSS, MoveTarget, floor_pose
from shipped_policy import ZERO_CALIBRATION, shipped_cfg
from test_controller import ConstNetwork, _kin, _state

DT, EPS, TAU = 0.01, 0.03, 0.5
SPEC = {"distance": {"pos_cap": 0.6, "yaw_cap": 1.0},
        "correct": {"inside": [0.03, 0.06], "outside": [0.05, 0.09], "most_s": 2.2}}
GO, STAND = np.array([0.2, 0.0, 0.0]), np.zeros(3)


class Walk:
    """A MoveTarget with its command's low-pass and an odometry at 10 Hz, 50 ms late, of a robot placed by hand."""

    def __init__(self, spec=SPEC):
        """Start with the robot at a place of its own."""
        self.target, self.t, self.command = MoveTarget(spec, DT, EPS), 0.0, np.zeros(3)
        self.pose, self.sent, self.on = np.array([3.0, -2.0, 2.0]), None, True

    def ticks(self, asked, seconds, periods=1.0, follow=0.0):
        """Ask for a velocity for so long; the robot moves by follow x the low-passed one. Return the last input."""
        way = None
        for _ in range(int(round(seconds / DT / periods))):
            self.t += periods * DT
            self.command = self.command + (1.0 - math.exp(-DT / TAU)) * (asked - self.command)
            step, (c, s) = follow * self.command * DT * periods, (math.cos(self.pose[2]), math.sin(self.pose[2]))
            self.pose = self.pose + [c * step[0] - s * step[1], s * step[0] + c * step[1], step[2]]
            stamp = math.floor(self.t * 10.0 + 1e-6) / 10.0
            if self.on and (self.sent is None or stamp > self.sent[0]):
                self.sent = (stamp, *self.pose)
            way = self.target.step(self.command, asked, periods, [] if self.sent is None else [self.sent], self.t)
        return way


def _nothing(walk, way):
    """Return whether the policy gets no distance and the gait clock does not run on."""
    return not way.any() and not walk.target.walking


def test_the_target_ends_as_far_as_the_command_asked():
    """A robot that stands sees the whole way asked, the low-pass's coast included, in its own frame."""
    walk = Walk()
    assert _nothing(walk, walk.ticks(STAND, 1.0))
    walk.ticks(GO, 1.0)
    np.testing.assert_allclose(walk.ticks(STAND, 5.0), [0.2, 0.0, 0.0], atol=0.005)
    # a new move has a new target, which only what is left of the last command's low-pass still moves forward
    left = GO[0] * math.exp(-5.0 / TAU) * TAU
    np.testing.assert_allclose(walk.ticks(np.array([0.0, 0.0, -0.5]), 1.0)[:2], 0.0, atol=left)
    assert walk.ticks(STAND, 5.0)[2] == pytest.approx(-0.5, abs=0.01)


def test_the_way_is_cut_to_the_exports_bounds():
    """The length is cut at pos_cap along its direction, the yaw at yaw_cap."""
    walk = Walk()
    walk.ticks(np.array([0.3, 0.4, 0.0]), 3.0)
    np.testing.assert_allclose(walk.ticks(STAND, 3.0), [0.36, 0.48, 0.0], atol=1e-9)
    walk.ticks(np.array([0.0, 0.0, -1.0]), 2.0)
    assert walk.ticks(STAND, 3.0)[2] == -1.0


def test_late_ticks_count_for_as_long_as_they_took():
    """Ticks that each come after several periods move the target as far, and turn it on the way, as a tick for each."""
    curve, ways = np.array([0.2, 0.1, 0.5]), []
    for periods in ([1.0] * 27, [3.0] * 9, [7.0, 10.0, 6.0, 4.0]):
        target = MoveTarget(SPEC, DT, EPS)
        for p in [1.0, *periods]:
            ways.append(target.step(curve, curve, p, [(0.0, 0.0, 0.0, 0.0)]))
    on_time, threes, uneven = ways[27], ways[37], ways[-1]
    np.testing.assert_allclose(threes, on_time, atol=1e-12)
    np.testing.assert_allclose(uneven, on_time, atol=1e-12)
    assert on_time[2] == pytest.approx(0.5 * 28 * DT, abs=1e-12)


def test_the_gait_clock_runs_on_until_the_robot_is_there_and_ends_once():
    """It ends inside correct.inside, or after most_s; pushed away again, the robot does not step before the next move."""
    walk = Walk()
    walk.ticks(STAND, 0.5)
    walk.ticks(GO, 1.5)
    walk.ticks(STAND, 2.0)
    assert walk.target.walking and np.linalg.norm(walk.command) < EPS    # it did not move at all: it steps on
    walk.ticks(STAND, 0.25)
    assert not walk.target.walking                                       # 2.2 s are used up
    walk.ticks(GO, 1.5, follow=0.8)
    walk.ticks(STAND, 1.2, follow=0.8)
    assert walk.target.walking
    walk.pose = np.array([*walk.target.target])
    walk.ticks(STAND, 0.2)
    assert not walk.target.walking and walk.target.budget > 0.5
    walk.pose = walk.pose + [0.08, 0.0, 0.0]
    assert np.hypot(*walk.ticks(STAND, 0.3)[:2]) == pytest.approx(0.08, abs=0.01)
    assert not walk.target.walking and not walk.target.lost


def test_without_the_rule_the_clock_never_runs_on():
    """A policy trained without target_odometry.correct gets the distance and no more."""
    walk = Walk({"distance": SPEC["distance"]})
    walk.ticks(STAND, 0.5)
    walk.ticks(GO, 1.0)
    assert walk.ticks(STAND, 0.5).any() and not walk.target.walking


def _silence(walk):
    """No new pose."""
    walk.on = False


def _jump(walk):
    """The odometry jumps by 0.5 m."""
    walk.pose = walk.pose + [0.3, 0.4, 0.0]


def _back(walk):
    """The stamps go back by a second and stay behind: none of them counts as new."""
    walk.sent, walk.on = (walk.sent[0] - 1.0, *walk.sent[1:]), False


def _nan(walk):
    """A pose that is no number."""
    walk.sent = (walk.t, math.nan, 0.0, 0.0)


@pytest.mark.parametrize("fault", [_silence, _jump, _back, _nan])
@pytest.mark.parametrize("standing", [False, True])
def test_a_lost_reading_gives_nothing_until_the_next_move(fault, standing):
    """SAFETY: within lost_s the input is 0 and the clock off, and stays so when poses come back, until the next move."""
    walk = Walk()
    walk.ticks(STAND, 0.5)
    assert walk.ticks(GO, 1.0).any()
    if standing:
        assert walk.ticks(STAND, 0.3).any() and walk.target.walking
    asked = STAND if standing else GO
    fault(walk)
    assert _nothing(walk, walk.ticks(asked, LOSS["lost_s"] + 0.11))
    walk.on = True
    for _ in range(100):
        assert _nothing(walk, walk.ticks(asked, DT))
    for _ in range(100):
        assert _nothing(walk, walk.ticks(STAND, DT))
    assert walk.ticks(GO, 0.1).any()


def test_a_pose_that_runs_away_is_lost():
    """Between two poses it stays under lost_speed; over window_s it does not stay under window_speed."""
    walk = Walk()
    walk.ticks(STAND, 0.5)
    walk.ticks(GO, 0.5)
    for _ in range(70):
        walk.pose = walk.pose + [1.3 * DT, 0.0, 0.0]
        way = walk.ticks(GO, DT)
    assert _nothing(walk, way)


@pytest.mark.parametrize("age", [0.31, -0.31])
def test_no_pose_and_a_pose_far_from_now_are_none(age):
    """Without a valid pose at its start a whole move has no distance, also when poses come later."""
    target = MoveTarget(SPEC, DT, EPS)
    for k in range(100):
        assert not target.step(GO, GO, 1.0, [] if k < 50 else [(k * DT, 1.0, 1.0, 0.0)], k * DT + age).any()
    for k in range(100, 200):
        assert not target.step(GO, GO, 1.0, [(k * DT, 1.0, 1.0, 0.0)], k * DT + 0.05).any()
    assert not target.step(STAND, STAND).any() and not target.walking
    assert target.step(GO, GO, 1.0, [(2.0, 1.0, 1.0, 0.0)], 2.05).any()


@pytest.mark.parametrize("periods", [1, 5])
@pytest.mark.parametrize("jump", [0.0, 0.11])
def test_a_late_step_judges_every_pose_that_came(periods, jump):
    """Poses 30 ms apart: a jump over 1.5 m/s x 30 ms + 5 cm is lost, however many came since the last step. The newest pose
    alone, 60 ms after the one read last, would allow 14 cm."""
    target = MoveTarget(SPEC, DT, EPS)
    poses = [(0.03 * n, 0.0 if n < 41 else jump, 0.0, 0.0) for n in range(60)]
    for k in range(5, 130, periods):
        target.step(GO, GO, periods, [p for p in poses if k - periods < round(p[0] / DT) + 2 <= k], k * DT)
    assert target.lost == (jump > 0.0)


def test_the_silence_counts_from_when_the_last_pose_came():
    """Also when a late step found it: the reading is lost 0.3 s after it came, not after that step."""
    lost_at = []
    for late in (False, True):   # the last pose, stamp 1.0, 20 ms on its way, comes at step 102; the late step is step 106
        target = MoveTarget(SPEC, DT, EPS)
        for k in range(1, 200):
            if late and 102 <= k < 106:
                continue
            stamp = 0.1 * (min(k - 2, 100) // 10)
            target.step(GO, GO, 5.0 if late and k == 106 else 1.0, [(stamp, 0.0, 0.0, 0.0)] if k >= 2 else [], k * DT)
            if target.lost:
                lost_at.append(k)
                break
    assert lost_at == [133, 133]


def test_the_floor_pose():
    """x, y and yaw of a pose; nan for one that is none."""
    yaw = -2.5
    np.testing.assert_allclose(floor_pose((1.0, 2.0, 0.9), (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))), (1.0, 2.0, yaw))
    for position, quat in (((math.nan, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
                           ((0.0, 0.0, 0.0), (math.nan, 0.0, 0.0, 1.0))):
        assert np.isnan(floor_pose(position, quat)).all()


# -- the controller --------------------------------------------------------------------


def _controller(spec=SPEC, terms=(MOVE_TERM,)):
    """Return a controller on the shipped config whose legs also see terms, with its legs' stand-in actor."""
    cfg = shipped_cfg()
    cfg["legs_obs_terms"] = [*cfg["legs_obs_terms"], *terms]
    if spec is not None:
        cfg["target_odometry"] = spec
    legs = ConstNetwork(np.zeros(12))
    return MarlController(cfg, _kin(cfg), legs, ConstNetwork(np.zeros(15)), imu_calibration=ZERO_CALIBRATION), legs, cfg


def test_the_shipped_policy_has_no_move_target():
    """The shipped export has no input for it: no object, 94 inputs, and a pose given to it changes nothing."""
    ctrl, legs, cfg = _controller(spec=None, terms=())
    ctrl.reset(_state(cfg))
    ctrl.set_velocity_command(GO)
    ctrl.set_base_poses([(0.0, 1.0, 1.0, 0.0)], 0.0)
    ctrl.step(_state(cfg), 1.0, 5.0)
    assert ctrl.move_target is None and not ctrl.walks_on() and np.ravel(legs.inputs[-1]).shape == (94,)


def test_an_input_without_its_settings_is_refused():
    """The term needs the export's target_odometry block; it is the last one and the legs' alone."""
    with pytest.raises(ValueError, match="target_odometry.distance"):
        _controller(spec=None)
    with pytest.raises(ValueError):
        _controller(terms=(MOVE_TERM, "target_mode"))


def test_the_legs_see_the_way_and_the_clock_runs_on():
    """The way is the legs' last 3 inputs, and the phase moves on after the command has faded, until the clock's end; a
    reset forgets the move."""
    ctrl, legs, cfg = _controller()
    state = _state(cfg)
    ctrl.reset(state)
    seen = []
    for k in range(600):
        ctrl.set_velocity_command(GO if 50 <= k < 200 else STAND)
        ctrl.set_base_poses([(0.1 * (k // 10), 5.0, 6.0, math.pi / 2)], 0.01 * k)
        ctrl.step(state)
        seen.append((np.ravel(legs.inputs[-1])[-3:].copy(), np.ravel(legs.inputs[-1])[77:81].copy(), ctrl.walks_on(),
                     np.linalg.norm(ctrl.observed_command()) < EPS))
    assert np.ravel(legs.inputs[-1]).shape == (97,)
    np.testing.assert_allclose(seen[-1][0], [0.3, 0.0, 0.0], atol=0.005)
    on = [k for k, s in enumerate(seen) if s[2]]
    assert on == list(range(200, on[-1] + 1)) and len(on) == pytest.approx(220, abs=1)
    faded = [k for k in on if seen[k][3]]
    assert len(faded) > 50
    phase = (on[-1] * DT % cfg["gait_period"]) / cfg["gait_period"] * 2 * math.pi
    np.testing.assert_allclose(seen[on[-1]][1][[0, 2]], [math.sin(phase), math.cos(phase)], atol=1e-6)
    np.testing.assert_allclose(seen[on[-1] + 1][1], [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    ctrl.set_velocity_command(STAND)
    ctrl.reset(state)
    ctrl.step(state)
    assert not np.ravel(legs.inputs[-1])[-3:].any() and not ctrl.walks_on()


def test_the_target_counts_the_periods_the_gait_clock_leaves_out():
    """After a gap over GaitTime's limit the target moves on by all of it, the gait clock by its part."""
    ctrl, _, cfg = _controller()
    ctrl.cmd_alpha = None
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.set_velocity_command(GO)
    for periods, left_out in ((1.0, 0.0), (1.0, 0.0), (3.0, 7.0)):
        ctrl.set_base_poses([(0.0, 0.0, 0.0, 0.0)], 0.0)
        ctrl.step(state, periods, left_out)
    assert ctrl.move_way[0] == pytest.approx(0.2 * DT * 12) and ctrl.gait_clock == 4.0
