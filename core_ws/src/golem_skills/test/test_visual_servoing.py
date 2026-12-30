"""Tests of the node's visual_servoing: the grasp servo's jaw-yaw term and the place servo."""

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from geometry_msgs.msg import Pose, Quaternion

from golem_skills.skills.grasp_servo import (footprint_yaw_error, turned_about_z,
                                             FOOTPRINT_MIN_POINTS)
from golem_skills.skills import place_servo as PS
from golem_skills.skills.place_servo import PlaceServo, next_step, servo_shift


def _square(cx, cy, yaw, side=0.05, n=12):
    """Return a square footprint's points (m), centre (cx, cy), turned `yaw` rad."""
    u = np.linspace(-side / 2, side / 2, n)
    g = np.array([(a, b) for a in u for b in u])
    c, s = math.cos(yaw), math.sin(yaw)
    return g @ np.array([[c, s], [-s, c]]) + [cx, cy]


@pytest.mark.parametrize('block_yaw', [0.0, 0.2, -0.3, 0.7])
def test_the_yaw_error_squares_the_jaws_with_the_footprint(block_yaw):
    """The returned turn, applied to the jaws, lines them up with a side of the square."""
    jaw = 0.1
    err = footprint_yaw_error(_square(0.4, 0.2, block_yaw), jaw)
    assert -math.pi / 4 <= err < math.pi / 4
    turned = jaw + err
    # a side of the square lies along the turned jaws (any of its four)
    assert abs(math.remainder(turned - block_yaw, math.pi / 2)) < 0.02


def test_too_few_points_give_no_yaw():
    """A footprint under FOOTPRINT_MIN_POINTS points has no yaw."""
    pts = _square(0.0, 0.0, 0.0, n=3)
    assert len(pts) < FOOTPRINT_MIN_POINTS
    assert footprint_yaw_error(pts, 0.0) is None


def test_turned_about_z_adds_yaw_and_keeps_the_rest():
    """Turning a pitched orientation about z adds the angle to its yaw and keeps its pitch."""
    pitch, yaw = 0.9, 0.3
    cp, sp, cy, sy = math.cos(pitch / 2), math.sin(pitch / 2), math.cos(yaw / 2), math.sin(yaw / 2)
    # q = Rz(yaw) * Ry(pitch)
    q = Quaternion(x=-sy * sp, y=cy * sp, z=sy * cp, w=cy * cp)
    t = turned_about_z(q, 0.25)
    expect = Quaternion(x=-math.sin(0.275) * sp, y=math.cos(0.275) * sp,
                        z=math.sin(0.275) * cp, w=math.cos(0.275) * cp)
    for a, b in zip((t.x, t.y, t.z, t.w), (expect.x, expect.y, expect.z, expect.w)):
        assert a == pytest.approx(b, abs=1e-9)


def test_servo_shift_is_the_measured_offset_within_its_bound():
    """A measured target 4 cm off the aim moves the release 4 cm; 10 cm off is not used."""
    assert servo_shift((0.44, 0.20, 0.1), (0.40, 0.20)) == pytest.approx((0.04, 0.0))
    assert servo_shift((0.50, 0.20), (0.40, 0.20)) is None


def test_next_step_descends_one_step_onto_the_shifted_xy_never_below_the_release():
    """Each step takes the shifted xy and goes one step down, stopping at the release height."""
    rel = Pose()
    rel.position.x, rel.position.y, rel.position.z = 0.4, 0.2, -0.05
    p = next_step(0.03, rel, (0.01, -0.02))
    assert (p.position.x, p.position.y) == pytest.approx((0.41, 0.18))
    assert p.position.z == pytest.approx(0.03 - PS.PLACE_SERVO_STEP_DOWN_M)
    assert next_step(-0.04, rel, (0.0, 0.0)).position.z == pytest.approx(-0.05)
    assert rel.position.x == 0.4


def _cube_cloud(cx, cy, top, side=0.05):
    """Return a cube's visible points (top face and one side), pelvis frame, m."""
    u = np.linspace(-side / 2, side / 2, 10)
    topf = [(cx + a, cy + b, top) for a in u for b in u]
    sidef = [(cx - side / 2, cy + b, top - h) for b in u for h in np.linspace(0.005, side, 8)]
    return np.array(topf + sidef)


class _Clock:
    """Stand in for the node clock: now() stamps from the stub's robot time."""

    def __init__(self, node):
        """Keep the node whose time it reads."""
        self.node = node

    def now(self):
        """Return an object whose to_msg() has sec and nanosec."""
        t = self.node.t

        def to_msg():
            """Return the stamp."""
            return SimpleNamespace(sec=int(t), nanosec=int((t % 1) * 1e9))
        return SimpleNamespace(to_msg=to_msg)


class ServoStub(PlaceServo):
    """Run PlaceServo with the world frame equal to the pelvis and a scripted free-hand camera."""

    world_frame = 'pelvis'
    # m the base moved back in x between a look and now
    sway = 0.0

    def _pelvis_moved_since(self, seen_from):
        """Return the shift that carries a look's points to the pelvis now."""
        T = np.eye(4)
        T[0, 3] = seen_from
        return T

    def __init__(self, target_xy, sightings=None):
        """Put the target's top at `target_xy`, z 0; the holding (left) hand at pre-release."""
        self.t = 0.0
        self.target = list(target_xy)
        # None entries: no sighting at that call; else True (see the target)
        self.sightings = list(sightings) if sightings is not None else None
        self.hand = {'left': [0.40, 0.20, 0.08 + 0.02], 'right': [0.30, -0.15, 0.10]}
        self.moves, self.looks, self.lifts = [], 0, 0
        self.robot = SimpleNamespace(look_postures={'left': 1, 'right': 1},
                                     pinch_frames={'left': 'lp', 'right': 'rp'})
        self.object_memory = SimpleNamespace(held_by=lambda arm: 'cube' if arm == 'left' else None)
        self.logs = []
        log = SimpleNamespace(info=self.logs.append, warn=self.logs.append)
        self.get_logger = lambda: log

    def robot_now(self):
        """Return the fake robot time."""
        return self.t

    def get_clock(self):
        """Return the fake clock."""
        return _Clock(self)

    def arm_halt_reason(self):
        """Never halted."""
        return None

    def balance_halt_reason(self):
        """Never warned."""
        return None

    def _transform_pose(self, pose, src, dst):
        """Return `pose` unchanged: the world frame is the pelvis."""
        return copy.deepcopy(pose)

    def measured_frame_pose(self, frame):
        """Return the left (holding) or right (free) hand's pose."""
        arm = 'left' if frame in ('lp', 'left_grasp') else 'right'
        p = Pose()
        p.position.x, p.position.y, p.position.z = self.hand[arm]
        return p

    def _see(self):
        """Return a Sighting of the target, or None, per the script."""
        self.t += 1.0
        if self.sightings is not None:
            if not self.sightings:
                return None
            if self.sightings.pop(0) is None:
                return None
        return SimpleNamespace(
            obj_cloud=_cube_cloud(self.target[0] - self.sway, self.target[1], 0.0),
            seen_from=self.sway)

    def aimed_look(self, obj, point_p, arms, run, gh):
        """Look with the free hand (no move in the stub)."""
        self.looks += 1
        s = self._see()
        return (s, None) if s is not None else (None, 'not seen')

    def _wait_frame(self, arm, after):
        """Return a frame."""
        return object()

    def _sight(self, obj, arm, frame, after, gh, ref=None, or_by_name=False):
        """Detect the target in the frame."""
        s = self._see()
        return (s, None) if s is not None else (None, 'no box')

    def move_frame_to(self, frame, pose, **kw):
        """Move the holding hand there at once."""
        self.t += 2.0
        if kw.get('label', '').startswith('place servo lift'):
            self.lifts += 1
        self.moves.append(kw.get('label'))
        self.hand['left'] = [pose.position.x, pose.position.y, pose.position.z]
        return True


def _release(xy=(0.40, 0.20), z=0.02):
    """Return (pose_p, pose_w) of a release pose and the target top's world Pose."""
    p = Pose()
    p.position.x, p.position.y, p.position.z = xy[0], xy[1], z
    top = Pose()
    top.position.x, top.position.y = xy
    return (p, copy.deepcopy(p)), top


RUN = SimpleNamespace(remaining=lambda: 100.0)
GH = SimpleNamespace(is_cancel_requested=False)


def test_a_target_that_moved_moves_the_release_and_the_hand_descends_toward_it():
    """A target 4 cm off the aim moves the release 4 cm; the hand steps down over it."""
    node = ServoStub((0.44, 0.20))
    rel, top = _release()
    got = node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top)
    assert got[0].position.x == pytest.approx(0.44, abs=0.005)
    assert got[1].position.x == pytest.approx(0.44, abs=0.005)
    assert node.moves and node.hand['left'][0] == pytest.approx(0.44, abs=0.005)
    # it stops measuring PLACE_SERVO_LOOK_GAP_M above the release, before reaching it
    assert node.hand['left'][2] - 0.02 >= PS.PLACE_SERVO_LOOK_GAP_M - 1e-9
    assert any('servo done' in str(m) for m in node.logs)


def test_a_target_where_it_was_aimed_keeps_the_release():
    """A target where the carry aimed moves nothing."""
    node = ServoStub((0.40, 0.20))
    rel, top = _release()
    got = node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top)
    assert (got[0].position.x, got[0].position.y) == pytest.approx((0.40, 0.20), abs=0.003)


def test_a_look_is_measured_where_the_base_stands_now():
    """A base that swayed 5 cm after each look moves the release no differently."""
    node = ServoStub((0.44, 0.20))
    node.sway = 0.05
    rel, top = _release()
    got = node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top)
    assert got[0].position.x == pytest.approx(0.44, abs=0.005)


def test_no_first_sighting_keeps_the_release_as_aimed():
    """When the free hand never sees the target the release is unchanged and the hand stays."""
    node = ServoStub((0.44, 0.20), sightings=[])
    rel, top = _release()
    got = node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top)
    assert got is rel
    assert node.moves == []


def test_lost_sight_lifts_once_looks_again_then_hands_over_the_last_estimate():
    """Two misses lift the hand and re-aim; two more hand over with the last good estimate."""
    node = ServoStub((0.43, 0.20), sightings=[True, None, None, None, None, None])
    rel, top = _release()
    got = node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top)
    assert node.lifts == 1 and node.looks == 2
    assert got[0].position.x == pytest.approx(0.43, abs=0.005)


def test_the_servo_is_bounded_by_its_measurements():
    """A hand that never descends stops the servo after PLACE_SERVO_MAX_ITER measurements."""
    node = ServoStub((0.42, 0.20))
    node.move_frame_to = lambda frame, pose, **kw: node.moves.append(kw.get('label'))
    rel, top = _release()
    node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top)
    assert len(node.moves) == PS.PLACE_SERVO_MAX_ITER


def test_hands_too_close_end_the_servo_at_once():
    """A free hand within PLACE_SERVO_MIN_HAND_GAP_M of the holding hand ends it before a move."""
    node = ServoStub((0.44, 0.20))
    node.hand['right'] = [0.40, 0.25, 0.10]
    rel, top = _release()
    got = node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top)
    assert node.moves == [] and got[0].position.x == pytest.approx(0.40)


def test_a_halt_returns_none_so_the_caller_backs_up():
    """An arm halt mid-servo returns None."""
    node = ServoStub((0.44, 0.20))
    node.arm_halt_reason = lambda: 'heartbeat lost'
    rel, top = _release()
    assert node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top) is None


def test_without_a_free_hand_the_servo_does_not_run():
    """When the other hand holds something the release is returned unchanged, nothing moves."""
    node = ServoStub((0.44, 0.20))
    node.object_memory = SimpleNamespace(held_by=lambda arm: 'cube')
    rel, top = _release()
    assert node._place_servo(RUN, GH, 'left', 'red block', 'left_grasp', rel, top) is rel
    assert node.looks == 0
