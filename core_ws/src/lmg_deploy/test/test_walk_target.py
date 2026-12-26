"""Test walk_target.py against the training's own steps, and what it does when something goes wrong.

    python -m pytest test/test_walk_target.py

Needs no ROS. testdata/walk_target_steps.csv: 900 steps of one walk in the training's simulator (stand 1 s, then .30 m forward,
.10 m left, .40 rad left), from Locomanipulation_game's law of 1af851e; the columns are the reading in, the speed, inputs and
`arrived` out. walk_target_steps_aim.csv: the same walk with the target set back 3.4 cm.
"""

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from lmg_deploy import target_law as law
from lmg_deploy.controller import WALK_TERM, MarlController
from lmg_deploy.rotations import quat_mul
from lmg_deploy.walk_target import STRAY_M, WalkTarget, check_aim, check_settings
from shipped_policy import ZERO_CALIBRATION, shipped_cfg
from test_controller import ConstNetwork, _kin, _state

DT = 0.01
DATA = Path(__file__).parent / "testdata"


def test_the_rule_is_the_trainings_own_file():
    assert hashlib.sha256(Path(law.__file__).read_bytes()).hexdigest().startswith("3e4d7f721286c34d")


@pytest.mark.parametrize("name, aim, yaw_at_100", [("walk_target_steps", (0.0, 0.0), 0.029123501872264024), ("walk_target_steps_aim", (-0.034, 0.0), None)])
def test_every_recorded_step_comes_out_the_same(name, aim, yaw_at_100):
    """The readings as they came, with the time stamps their IMU headings show; the speed, the 8 inputs and arriving."""
    STEPS = np.genfromtxt(DATA / f"{name}.csv", delimiter=",", names=True)
    imu, then = STEPS["imu_yaw"], STEPS["imu_yaw_at_reading"]
    n, w = len(imu), WalkTarget(DT)
    early = np.linspace(-0.2, -DT, 20)              # the heading before step 0, for the readings that are older
    w.headings.extend((t, 0.0012921954194397515) for t in early)
    first = (-0.05, 0.00936264524704305, -0.025478932198424294, -0.012758453181144536)
    w.take([first], 0.0, DT)
    w.turned_at = 0.0012921954194397515
    here = lambda yaw: w.read[None] + [[0.0, 0.0, yaw - w.turned_at]]  # noqa: E731
    w.give(law.place(here(0.0012921954194397515), np.zeros((1, 3)))[0])     # "stay here": not shifted
    w.aim[0, :2] = aim
    worst, new = np.zeros(3), 0
    for k in range(n):
        if k == 100:
            w.give(law.place(here(yaw_at_100 or imu[99]), np.array([[0.30, 0.10, 0.40]]))[0], (0.4, 1.0))
        row, came = STEPS[k], []
        if k and row["read_x"] != STEPS["read_x"][k - 1]:
            at = np.flatnonzero(np.abs(imu[:k + 1] - then[k]) < 1e-11)          # the step it was taken at, by its heading
            stamp = at[-1] * DT if len(at) else w.stamp + 1e-3                  # taken before step 0
            came, new = [(stamp, row["read_x"], row["read_y"], row["read_yaw"])], new + 1
        w.step(imu[k], came, k * DT)
        speed = [row["speed_x"], row["speed_y"], row["speed_yaw"]]
        seen = [row[c] for c in ("in_x", "in_y", "in_x_fine", "in_y_fine", "in_sin", "in_cos", "in_speed_limit", "in_turn_limit")]
        worst = np.maximum(worst, [np.abs(w.command - speed).max(), np.abs(w.seen - seen).max(), w.arrived != bool(row["arrived"])])
    assert new > 80 and worst[0] < 1e-8 and worst[1] < 1e-8 and worst[2] == 0, worst
    assert w.state == "done"


# -- one robot that follows the speed with a lag ------------------------------------------


class Robot:
    """A point that follows the asked speed .15 s late, its odometry (10 Hz, 80 ms late) and its IMU, whose zero is elsewhere."""

    def __init__(self, stays=True, dt=DT):
        self.walk, self.dt, self.t, self.v = WalkTarget(DT, stays), dt, 0.0, np.zeros(3)
        self.pose, self.waiting, self.on, self.off = np.array([3.0, -2.0, 2.5]), [], True, np.zeros(3)

    def run(self, seconds, push=None):
        for _ in range(int(round(seconds / self.dt))):
            self.t += self.dt
            self.v += min(self.dt / 0.15, 1.0) * (self.walk.command - self.v)
            self.pose = law.place(self.pose[None], self.v[None] * self.dt)[0]
            if push is not None:
                self.pose[:2] += np.array(push) * self.dt
            if self.on and (not self.waiting or self.t - self.waiting[-1][0] > 0.1 - 1e-9):
                self.waiting.append((self.t, *(self.pose + self.off)))
            came = [r for r in self.waiting if r[0] <= self.t - 0.08 + 1e-9]
            self.walk.step(float(law.wrap(self.pose[2] + 1.0)), came[-2:], self.t, self.dt / DT)
        return self

    def miss(self, target):
        return np.linalg.norm(self.pose[:2] - target[:2]), abs(law.wrap(self.pose[2] - target[2]))


GOAL = np.array([3.3, -1.8, 2.9])


@pytest.mark.parametrize("dt", [DT, 0.025])
def test_it_walks_there_and_the_end_is_final(dt):
    """The heading's cut at pi and late ticks in it; 'done' comes 2 s after the last correction, then a small push changes nothing
    and one over .2 m opens the walk again."""
    r = Robot(dt=dt).run(0.5)
    assert r.walk.state == "none" and not r.walk.command.any() and np.abs(r.walk.seen[:4]).max() < 1e-3
    r.walk.give(GOAL, (0.4, 1.0))
    r.run(1.0)
    assert r.walk.state == "walking" and np.linalg.norm(r.walk.command[:2]) > 0.1
    r.run(12.0)
    assert r.walk.state == "done" and r.miss(GOAL)[0] < 0.08 and r.miss(GOAL)[1] < 0.12
    r.run(0.5, push=(0.2, 0.0)).run(2.0)
    assert r.walk.state == "done" and not r.walk.command.any() and np.linalg.norm(r.walk.seen[:2]) > 0.05   # it stands, and sees the way
    r.run(0.5, push=(0.6, 0.0)).run(1.0)
    assert r.walk.state == "walking"
    assert r.run(12.0).walk.state == "done" and r.miss(GOAL)[0] < 0.08


@pytest.mark.parametrize("fault", ["silent", "jump"])
@pytest.mark.parametrize("stays", [True, False])
def test_a_lost_reading_ends_the_walk(fault, stays):
    r = Robot(stays).run(0.5)
    r.walk.give(GOAL + [1.0, 0.0, 0.0])
    r.run(1.5)
    if fault == "silent":
        r.on = False
    else:
        r.off = np.array([0.4, 0.0, 0.0])
    r.run(2.0)
    assert r.walk.state == "lost" and np.linalg.norm(r.walk.command) < 1e-6 and r.walk.seen[:6].tolist() == [0, 0, 0, 0, 0, 1]
    r.on = True
    assert r.run(2.0).walk.state == "lost" and np.linalg.norm(r.walk.command) < 1e-6      # it doesn't go on by itself
    r.walk.give(r.pose + r.off + [0.2, 0.0, 0.0])
    assert r.run(8.0).walk.state == "done"


@pytest.mark.parametrize("stays", [True, False])
def test_a_robot_that_walks_away_is_given_no_target(stays):
    """It is carried off at .5 m/s against the rule: once the way grew by STRAY_M there is no target, until a new one."""
    r = Robot(stays).run(0.5)
    r.walk.give(GOAL)
    r.run(1.0)
    ways = []
    while r.walk.state in ("walking", "there") and len(ways) < 1000:
        r.pose[0] += (0.5 + np.linalg.norm(r.walk.command)) * DT * (1 if r.pose[0] > GOAL[0] else -1)
        ways.append(np.linalg.norm(r.run(DT).pose[:2] - GOAL[:2]))
    assert r.walk.state == "strayed" and STRAY_M - 0.03 < ways[-1] - min(ways) < STRAY_M + 0.12       # its readings are late
    assert r.walk.why.startswith("it was ") and r.walk.target is None and r.walk.seen[:6].tolist() == [0, 0, 0, 0, 0, 1]
    assert r.run(2.0).walk.state == "strayed" and not r.walk.command.any()      # it doesn't go on by itself
    r.walk.give(GOAL)
    assert r.run(12.0).walk.state == "done"


def test_a_push_after_the_end_is_not_walking_away():
    r = Robot().run(0.5)
    r.walk.give(GOAL)
    r.run(12.0)
    assert r.walk.state == "done"
    r.run(0.8, push=(0.8, 0.0))         # .64 m, faster than it may set off again (.5 s over .2 m)
    assert r.run(14.0).walk.state == "done" and r.miss(GOAL)[0] < 0.08


def test_the_readings_may_end_once_it_is_done():
    r = Robot().run(0.5)
    r.walk.give(GOAL)
    r.run(12.0).on = False
    assert r.run(3.0).walk.state == "done" and np.linalg.norm(r.walk.command) < 1e-6


def test_stop_brakes_and_stays():
    r = Robot().run(0.5)
    r.walk.give(GOAL + [2.0, 0.0, 0.0])
    r.run(2.0).walk.stop()
    at = r.pose.copy()
    while r.run(DT).walk.state != "stopped":
        assert r.walk.state == "stopping" and r.t < 6.0
    stood = r.pose.copy()
    assert np.linalg.norm(r.run(2.0).pose - stood) < 0.005 and r.walk.state == "stopped"
    assert r.run(4.0).walk.state == "stopped" and np.linalg.norm(r.walk.command) < 1e-6 and r.miss(at)[0] < 0.4


def test_what_is_refused():
    w = WalkTarget(DT)
    for target, limits in (((math.nan, 0, 0), (0.5, 1.0)), ((0, 0, 0), (0.1, 1.0)), ((0, 0, 0), (0.5, 0.2)), ((0, 0, 0), (math.inf, 1.0))):
        with pytest.raises(ValueError):
            w.give(target, limits)
    good = {k: list(v) if isinstance(v, tuple) else v for k, v in law.PICKED.items()}
    assert check_settings(good) == law.PICKED
    for bad in ({}, None, {**good, "gain": 1.0}, {k: v for k, v in good.items() if k != "final"}, {**good, "turns": 1}):
        with pytest.raises(ValueError, match="PICKED"):
            check_settings(bad)
    assert check_aim(None) == (0.0, 0.0) and check_aim([-0.034, 0.0]) == (-0.034, 0.0)
    for bad in ([-3.4, 0.0], [0.0], [math.nan, 0.0], 0.01):
        with pytest.raises(ValueError, match="aim"):
            check_aim(bad)


# -- the controller --------------------------------------------------------------------


def _controller(sees):
    """A controller on the shipped config: a policy that sees its target, or the shipped one driven by the rule (sees False), or alone (None)."""
    cfg = shipped_cfg()
    if sees:
        cfg |= {"legs_obs_terms": [*cfg["legs_obs_terms"], WALK_TERM], "target": {"law": {k: list(v) if isinstance(v, tuple) else v for k, v in law.PICKED.items()}}}
    elif sees is not None:
        cfg["walk_targets"] = True
    legs = ConstNetwork(np.zeros(12))
    ctrl = MarlController(cfg, _kin(cfg), legs, ConstNetwork(np.zeros(15)), imu_calibration=ZERO_CALIBRATION)
    ctrl.reset(_state(cfg))
    return ctrl, legs, _state(cfg)


def test_the_exports_aim_shifts_a_given_target_only():
    """In the target's own heading; where the robot stays after a stop is not shifted."""
    cfg = shipped_cfg()
    cfg |= {"legs_obs_terms": [*cfg["legs_obs_terms"], WALK_TERM], "target": {"aim": [-0.034, 0.01], "law": dict(law.PICKED)}}
    ctrl = MarlController(cfg, _kin(cfg), ConstNetwork(np.zeros(12)), ConstNetwork(np.zeros(15)), imu_calibration=ZERO_CALIBRATION)
    state = _state(cfg)
    ctrl.reset(state)
    t = _ticks(ctrl, state, 20, 0.0)
    np.testing.assert_allclose(ctrl.walk.target[0], (1.0, 2.0, 0.5), atol=1e-6)
    ctrl.walk_to((1.5, 2.0, math.pi / 2))
    np.testing.assert_allclose(ctrl.walk.target[0], (1.49, 1.966, math.pi / 2), atol=1e-9)
    ctrl.stop_walk()
    _ticks(ctrl, state, 20, t)
    np.testing.assert_allclose(ctrl.walk.target[0], (1.0, 2.0, 0.5), atol=1e-6)
    with pytest.raises(ValueError, match="aim"):
        MarlController(cfg | {"target": {"aim": [-3.4, 0.0], "law": dict(law.PICKED)}}, _kin(cfg), ConstNetwork(np.zeros(12)), ConstNetwork(np.zeros(15)),
                       imu_calibration=ZERO_CALIBRATION)


def _ticks(ctrl, state, n, t, pose=(1.0, 2.0, 0.5)):
    for _ in range(n):
        t += DT
        ctrl.set_base_poses([(t - 0.02, *pose)] if pose is not None and round(t / DT) % 10 == 0 else [], t)
        ctrl.step(state)
    return t


def test_the_policy_sees_its_target_and_the_rules_speed():
    """The speed goes in where a velocity command goes, without the low-pass, the target last; 102 inputs."""
    ctrl, legs, state = _controller(True)
    seen = lambda: np.ravel(legs.inputs[-1])  # noqa: E731
    t = _ticks(ctrl, state, 30, 0.0)
    assert seen().shape == (102,) and np.abs(seen()[6:9]).max() == 0 and seen()[94:].tolist() == [0, 0, 0, 0, 0, 1, 0.5, 1.0]
    ctrl.walk_to(law.place(np.array([[1.0, 2.0, 0.5]]), np.array([[0.3, 0.1, 0.4]]))[0], (0.4, 1.0))
    t = _ticks(ctrl, state, 5, t)
    np.testing.assert_allclose(seen()[94:], law.inputs(np.array([[0.3, 0.1, 0.4]]), np.array([[0.4, 1.0]]))[0], atol=1e-6)
    np.testing.assert_allclose(seen()[6:9], [0.05 * 3 / math.sqrt(10), 0.05 / math.sqrt(10), 0.1], atol=1e-6)     # 5 steps of 1 m/s2 and 2 rad/s2
    np.testing.assert_allclose(ctrl.observed_command(), ctrl.walk.command)
    assert ctrl.arms.inputs[-1] is not None and ctrl._gait_phase(ctrl.observed_command()).any()
    ctrl.set_velocity_command([0.3, 0.0, 0.0])      # such a policy follows none: it only stops
    t = _ticks(ctrl, state, 100, t)
    assert ctrl.walk.state == "stopped" and np.abs(seen()[6:9]).max() == 0


def test_the_rule_drives_a_velocity_policy_until_a_command_takes_over():
    ctrl, legs, state = _controller(False)
    plain, plain_legs, _ = _controller(None)
    for c in (ctrl, plain):
        c.set_velocity_command([0.2, 0.0, 0.1])
        t = _ticks(c, state, 40, 0.0)
        c.set_velocity_command([0.0, 0.0, 0.0])
        t = _ticks(c, state, 10, t)
    np.testing.assert_array_equal([np.ravel(x) for x in legs.inputs], [np.ravel(x) for x in plain_legs.inputs])  # no target: nothing changes
    before = ctrl.observed_command()
    ctrl.walk_to([1.5, 2.0, 0.5], (0.4, 1.0))
    t = _ticks(ctrl, state, 1, t)
    now = ctrl.observed_command()
    assert np.ravel(legs.inputs[-1]).shape == (94,) and 0 < np.abs(now - before).max() < 0.03                     # no jump
    t = _ticks(ctrl, state, 60, t)
    before = ctrl.observed_command()
    ctrl.set_velocity_command([-0.2, 0.0, 0.0])
    t = _ticks(ctrl, state, 1, t)
    assert ctrl.walk.staying == "stopped" and np.abs(ctrl.observed_command() - before).max() < 0.03
    t = _ticks(ctrl, state, 400, t)
    np.testing.assert_allclose(ctrl.observed_command(), [-0.2, 0.0, 0.0], atol=1e-3)


def test_a_velocity_policy_stands_at_exactly_zero_after_a_stop():
    """Nothing of the walk's speed is left in the command low-pass."""
    ctrl, _, state = _controller(False)
    t = _ticks(ctrl, state, 30, 0.0)
    ctrl.walk_to([2.0, 2.0, 0.5], (0.4, 1.0))
    t = _ticks(ctrl, state, 60, t)
    assert np.linalg.norm(ctrl.observed_command()) > 0.1
    ctrl.stop_walk()
    speeds = []
    for _ in range(100):
        t = _ticks(ctrl, state, 1, t)
        speeds.append(np.linalg.norm(ctrl.observed_command()))
    assert np.diff(speeds).max() <= 0 and speeds[-1] == 0.0


def test_a_controller_without_targets_refuses_them():
    ctrl, *_ = _controller(None)
    assert ctrl.walk is None and not ctrl.walks_to_target()
    ctrl.stop_walk()
    with pytest.raises(ValueError, match="velocity commands"):
        ctrl.walk_to([0.0, 0.0, 0.0])


@pytest.mark.parametrize("yaw", [0.0, 2.0, -3.0])
def test_the_heading_is_the_pelvis_not_the_torso(yaw):
    """The IMU sits on the torso: turned by the waist joint alone, the pelvis's heading stays."""
    ctrl, _, state = _controller(True)
    for waist in (0.0, 0.5):
        q = state.q.copy()
        q[12] = waist
        tilt = np.array([math.cos(0.02), 0.0, math.sin(0.02), 0.0])
        ((_, imu),) = ctrl.kin.frame_poses(q, [ctrl.imu_frame])
        quat = quat_mul(quat_mul(np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]), tilt), imu)
        assert abs(law.wrap(ctrl._heading(replace(state, q=q, quat=quat)) - yaw)) < 1e-6


def test_the_example_export_has_the_rules_settings():
    example = yaml.safe_load((Path(__file__).parents[1] / "config" / "example.export.yaml").read_text())
    assert check_settings(example["target"]["law"]) == law.PICKED
