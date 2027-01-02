"""
Test the hand-camera look: which arms look, which sighting wins, and the look with stub cameras.

No ROS graph: the look runs on a stand-in node whose cameras, box source and
SAM are stubs; importing the skill needs the workspace's messages.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Pose, TransformStamped
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from golem_skills.base import SKILL_ACTIONS
from golem_skills.box_sources import BoxReading
from golem_skills.hand_camera import HandFrame, lift
from golem_skills.robots import H12, G1
from golem_skills.target_memory import ObjectMemory
from golem_skills.perception import Perception
from golem_skills.perception_utils import quat_to_rot
from golem_skills.reach_model import ReachResult
from golem_skills.skills.hand_look import (
    AIM_MAX_MOVES, HandLook, LOOK_LOADED_MIN_X_M, LOOK_MIN_DEPTH_M, LOOK_NEAR_TRAVEL_RAD,
    LOOK_STAY_TRAVEL_RAD, LOOK_SWEEP_MAX_SEC, look_arms, nearest_index, pick_sighting,
    posture_pose, Sighting)

W, H = 80, 60
# the RoboCasa hand camera the look poses are solved for: 256 px, fx 231 px, and
# <arm>_grasp_frame -> <arm>_hand_color_optical_frame as TF has it in the sim
SIM_K = [230.918, 0.0, 127.5, 0.0, 230.918, 127.5, 0.0, 0.0, 1.0]
SIM_T = np.eye(4)
SIM_T[:3, :3] = quat_to_rot(0.7071068, 0.0, 0.7071068, 0.0)
SIM_T[:3, 3] = (-0.103, 0.0, -0.004)
SIM_CAM = (SIM_T, SIM_K, (256, 256))


def test_a_requested_arm_looks_alone_and_no_arm_looks_with_both():
    """The goal's arm looks by itself; without one, every arm with a camera looks."""
    cams = H12.look_postures
    assert look_arms('left', cams) == ['left']
    assert look_arms(None, cams) == ['left', 'right']
    assert look_arms('left', G1.look_postures) == [] and look_arms(None, {}) == []


def _sighting(arm, centre):
    """Return a Sighting whose object cloud sits at `centre`."""
    cloud = np.asarray(centre, float) + np.zeros((40, 3))
    return Sighting(arm, cloud, cloud, [0, 0, 1, 1], 1)


def test_one_sighting_wins_and_of_two_the_nearer_hand_wins():
    """Only one camera seeing it picks that arm; both seeing it pick the nearer hand."""
    assert pick_sighting({}, {}) is None
    assert pick_sighting({'right': _sighting('right', (0.3, 0.1, 0))}, {}) == 'right'
    both = {'left': _sighting('left', (0.3, 0.05, 0)), 'right': _sighting('right', (0.3, 0.05, 0))}
    assert pick_sighting(both, {'left': (0.3, 0.2, 0.1), 'right': (0.3, -0.2, 0.1)}) == 'left'


def test_the_nearest_instance_skips_ones_without_depth():
    """An instance whose box has no depth is never picked."""
    assert nearest_index([None, (1, 0, 0), (0.2, 0, 0)], (0, 0, 0)) == 2
    assert nearest_index([None], (0, 0, 0)) is None


def _frame(stamp_s=5, depth_m=0.30, focal=0.9 * W):
    """Return a W x H HandFrame at `depth_m` everywhere, `focal` px: by default 58 deg wide."""
    info = CameraInfo(width=W, height=H)
    info.k = [focal, 0.0, W / 2.0, 0.0, focal, H / 2.0, 0.0, 0.0, 1.0]
    color = CompressedImage()
    color.header.stamp = Time(sec=stamp_s)
    color.header.frame_id = 'right_hand_color_optical_frame'
    return HandFrame(color, np.full((H, W), depth_m, np.float32), info)


def test_the_lift_places_the_points_where_the_camera_was():
    """Lifted points go through the frame's pose: the centre pixel lands on the ray."""
    mask = np.zeros((H, W), bool)
    mask[H // 2, W // 2] = True
    T = np.eye(4)
    T[:3, 3] = (0.25, -0.2, 0.15)
    # camera looking straight down: optical z -> pelvis -z
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    pts = lift(_frame(), mask, T, LOOK_MIN_DEPTH_M, 3.0)
    assert pts.shape == (1, 3)
    assert pts[0] == pytest.approx([0.25, -0.2, 0.15 - 0.30], abs=1e-6)
    assert len(lift(_frame(depth_m=0.10), None, T, LOOK_MIN_DEPTH_M, 3.0)) == 0


class _Sway(Perception):
    """Lift a frame on a pelvis that stands at x = `stamp s` / 100 in the world, now at 10 s."""

    world_frame = 'camera_init'

    def __init__(self):
        """Look down from 0.4 m above the pelvis's origin."""
        self.tf_buffer = self

    def lookup_transform(self, target, _source, when, timeout=None):
        """Return the pelvis's world pose at `when`, or the camera's fixed pose on the pelvis."""
        t = TransformStamped().transform
        t.rotation.w = 1.0
        if target == 'camera_init':
            t.translation.x = (when.nanoseconds * 1e-9 or 10.0) / 100.0
        else:
            t.translation.z = 0.4
            t.rotation.x, t.rotation.w = 1.0, 0.0
        return SimpleNamespace(transform=t)


def test_a_cloud_without_a_pose_to_carry_it_to_stays_in_the_pelvis_of_its_frame():
    """What the robot holds sways with it, so its points are not moved by the base's sway."""
    mask = np.zeros((H, W), bool)
    mask[H // 2, W // 2] = True
    pts = _Sway().frame_to_cloud(_frame(stamp_s=5), mask, 'pelvis', LOOK_MIN_DEPTH_M)
    assert pts[0] == pytest.approx([0.0, 0.0, 0.1], abs=1e-6)


def test_a_point_is_anchored_with_the_pose_its_cloud_was_carried_to():
    """The base sways on after the lift; the anchor uses the pose the cloud is expressed in."""
    mask = np.zeros((H, W), bool)
    mask[H // 2, W // 2] = True
    now = np.eye(4)
    now[0, 3] = 0.08
    pts = _Sway().frame_to_cloud(_frame(stamp_s=5), mask, 'pelvis', LOOK_MIN_DEPTH_M, now=now)
    assert pts[0] == pytest.approx([-0.03, 0.0, 0.1], abs=1e-6)
    w = HandLook.pelvis_point_in_world(None, pts[0], now)
    assert (w.position.x, w.position.y, w.position.z) == pytest.approx((0.05, 0.0, 0.1), abs=1e-6)


class _Clock:
    """Stand in for the node clock: now() and a no-op sleep."""

    def now(self):
        """Return a clock time of 1 s."""
        return SimpleNamespace(to_msg=lambda: Time(sec=1))

    def sleep_for(self, _):
        """Return at once."""


class _Logger:
    """Collect log lines."""

    def __init__(self):
        """Start with no lines."""
        self.lines = []

    def info(self, msg, **_):
        """Record an info line."""
        self.lines.append(msg)

    warn = info


class _Node(HandLook):
    """Run HandLook on stub cameras: each arm's camera sees the object or not."""

    def __init__(self, sees):
        """`sees`: arm -> whether its camera boxes the object."""
        self.robot = H12
        self.sees = sees
        self.moves = []
        self.short = False
        # names of the looks golem_ompl finds no way to
        self.no_way = ()
        self._last_planning_failed = False
        self._last_plan_message = 'the sink is in the way'
        # the travel_max of each move
        self.travels = []
        self.opened = []
        self.halt = None
        self._log = _Logger()
        self.servo_box_source = SimpleNamespace(boxes=self._boxes)
        self.object_memory = ObjectMemory()
        self.world_frame = 'camera_init'
        self.refresh = True
        # name -> the box every camera shows it in (beyond the target)
        self.others = {}
        # the look moves after which the cameras that see the target find it (1-based;
        # None: every move)
        self.sees_from = None
        # robot time (s), advanced by every move
        self.now = 0.0
        # the head camera's scene cloud (pelvis frame), or None
        self.scene = None
        # (pinch frame, goal Pose) -> ReachResult the reach model returns; None: the
        # check cannot run
        self.reach = None

    def get_parameter(self, name):
        """Return the stand-in's memory_refresh."""
        assert name == 'memory_refresh'
        return SimpleNamespace(value=self.refresh)

    def get_logger(self):
        """Return the line collector."""
        return self._log

    def get_clock(self):
        """Return the stub clock."""
        return _Clock()

    def robot_now(self):
        """Return the stand-in's robot time."""
        return self.now

    def goto_posture(self, name, posture, outer_gh=None, travel_max=None):
        """Record the posture; reach it unless there is no way or the move stops short."""
        self.moves.append((name, posture))
        self.travels.append(travel_max)
        self.now += 6.0
        self._last_planning_failed = any(word in name for word in self.no_way)
        return not (self.short or self._last_planning_failed)

    def _camera_model(self, arm):
        """Return the sim's hand-camera model."""
        return SIM_CAM, None

    def scene_to_cloud(self, target_frame='pelvis'):
        """Return the stand-in head camera's scene."""
        return self.scene

    def reach_assess(self, frame, waypoints, obstacles, margin_at):
        """Return the stand-in reach model's verdict on the one pose, by its label."""
        if self.reach is None:
            return None
        return self.reach(frame, waypoints[0][0])

    def open_gripper(self, arm, amount=1.0):
        """Record the opening."""
        self.opened.append(arm)
        return True

    def arm_halt_reason(self):
        """Return the stand-in's halt, or None."""
        return self.halt

    def hand_frame(self, arm, after=None, stamp=None):
        """Return a frame of `arm`'s camera."""
        return _frame()

    def _boxes(self, arm, obj, frame, after, gh, or_by_name=False):
        """Box the target in the camera that sees it, and every other object anywhere."""
        if obj in self.others:
            return [BoxReading(self.others[obj], (5, 0))]
        if self.sees_from is not None and len(self.moves) < self.sees_from:
            return []
        return [BoxReading([45.0, 20.0, 65.0, 40.0], (5, 0))] if self.sees[arm] else []

    def segment_one(self, name, box, image, outer_gh=None):
        """Return a mask of the box."""
        m = np.zeros((H, W), np.uint8)
        m[20:40, 45:65] = 255
        return Image(height=H, width=W, encoding='mono8', step=W, data=m.tobytes()), None

    def misplaced(self, obj, cloud, now):
        """Take whatever is found for the object."""

    def known_object(self, obj):
        """Return the memory's entry of an object it knows; the odometry is fine."""
        return self.object_memory.known(obj, self.robot_now())

    def frame_to_cloud(self, frame, mask, target_frame, min_depth=0.1, latest_ok=True,
                       now=None):
        """Lift with the camera 0.3 m above the pelvis origin, looking down; keep `now`."""
        self.carried_to = [*getattr(self, 'carried_to', []), now]
        T = np.diag([1.0, -1.0, -1.0, 1.0])
        return lift(frame, mask, T, min_depth, 3.0)

    def _pelvis_in_world(self, when=None):
        """Return the stub base's world pose, None unless a test sets one."""
        return getattr(self, 'base_pose', None)

    def _transform_pose(self, pose, src, dst):
        """Return the hand's pose: left at +y, right at -y."""
        y = 0.2 if src.startswith('left') else -0.2
        return Pose(position=Point(x=0.0, y=y, z=0.0))

    def measured_frame_pose(self, frame):
        """Return the hand's measured pose."""
        return self._transform_pose(None, frame, 'pelvis')


RUN = SimpleNamespace(remaining=lambda: 100.0)
GH = SimpleNamespace(is_cancel_requested=False)


def test_both_arms_look_in_one_move_and_the_seeing_camera_wins():
    """With no arm, both hands go to the sweep's first step at once; the one that sees is used."""
    node = _Node({'left': False, 'right': True})
    sight, why = node.hand_look('red block', ['left', 'right'], RUN, GH)
    assert why is None and sight.arm == 'right'
    assert len(node.moves) == 1 and node.opened == ['left', 'right']
    step = node.moves[0][1]
    assert step['left'][1] > 0.1 and step['right'][1] < -0.1
    assert len(sight.obj_cloud) == 400 and len(sight.scene) == W * H


def test_the_sweep_goes_from_near_to_far_and_stops_at_the_first_sighting():
    """The near steps go first, then the design's further ahead; it ends at the finding step."""
    node = _Node({'left': True, 'right': False})
    node.scene = _table(-0.13)
    node.sees_from = 2
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert why is None and sight.arm == 'left' and len(node.moves) == 2
    assert node.moves[0][1]['right'][:3] == (0.0, -0.2, 0.0)  # kept where it is
    node = _Node({'left': False, 'right': False})
    node.scene = _table(-0.13)
    node.hand_look('red block', ['left'], RUN, GH)
    names = [m[0] for m in node.moves]
    assert names[0] == 'look sweep 1/7' and len(names) == 7
    xs = [m[1]['left'][0] for m in node.moves[4:]]
    assert xs == sorted(xs)


def test_no_camera_seeing_it_says_where_the_hands_looked():
    """The reason names every sweep step, the support it assumed and why each found nothing."""
    node = _Node({'left': False, 'right': False})
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert sight is None and 'no box' in why and 'assumed' in why
    # no memory and no scene: every assumed support's steps, within the sweep's time
    # one arm: the four near steps and the design's three per support height
    steps = 4 + 3
    assert len(node.moves) == min(steps * len(H12.look_support_z),
                                  int(LOOK_SWEEP_MAX_SEC // 6) + 1)
    assert f'sweep step {steps}/{steps}' in why
    assert node.moves[0][1]['right'][:3] == (0.0, -0.2, 0.0)  # kept where it is


def test_the_sweep_takes_the_support_from_the_memory_then_the_scene():
    """A remembered bottom, else the head scene's table, sets the one support the sweep aims at."""
    node = _Node({'left': False, 'right': False})
    node.object_memory.remember('cube', (0.4, 0.2, -0.20), 'pelvis', 0.0, 'head',
                                bottom=(0.4, 0.2, -0.232))
    node.object_memory.remember('top', (0.4, 0.0, -0.15), 'pelvis', 0.0, 'head',
                                bottom=(0.4, 0.0, -0.182))
    assert node.support_heights() == [(pytest.approx(-0.232),
                                       "the support under 'cube', remembered")]
    node.object_memory = ObjectMemory()
    node.scene = _table(-0.132)
    (z, source), = node.support_heights()
    assert z == pytest.approx(-0.132, abs=0.005) and 'scene' in source
    node.hand_look('red block', ['left'], RUN, GH)
    assert len(node.moves) == 4 + 3  # one arm: the four near steps, the design's three


def _table(z, n=4000):
    """Return a scene cloud of a table top at pelvis z `z` ahead of the robot."""
    rng = np.random.default_rng(0)
    return np.c_[rng.uniform(0.3, 0.9, n), rng.uniform(-0.4, 0.4, n), np.full(n, z)]


def test_a_robot_without_hand_cameras_does_not_move():
    """No look posture: nothing moves and the reason says so."""
    node = _Node({'left': True, 'right': True})
    sight, why = node.hand_look('red block', [], RUN, GH)
    assert sight is None and 'no hand camera' in why and not node.moves


def test_a_look_posture_missed_still_looks_but_a_halt_does_not():
    """A move that stops short still looks from where the hand is; a halted arm does not look."""
    node = _Node({'left': True, 'right': False})
    node.short = True
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert why is None and sight.arm == 'left'
    node.halt = 'heartbeat lost'
    node.moves = []
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert sight is None and 'heartbeat lost' in why and len(node.moves) == 1


class _Finder(_Node):
    """Run find_target with the looks replaced by recorders."""

    def __init__(self, head_sees, aimed_sees, fixed_sees):
        """Whether the head, an aimed look and the sweep each find the object."""
        super().__init__({'left': True, 'right': True})
        self.object_memory = ObjectMemory()
        self.world_frame = 'camera_init'
        self.head_sees, self.aimed_sees, self.fixed_sees = head_sees, aimed_sees, fixed_sees
        self.head_cut = []
        self.aperture = None
        # the pelvis's world pose the head's clouds are expressed in
        self.head_from = None
        self.calls = []

    def gripper_aperture(self, arm):
        """Return the stand-in gripper's opening, mm."""
        return self.aperture

    def _transform_pose(self, pose, src, dst):
        """Return `pose`: the stand-in's world frame is the pelvis frame."""
        return pose

    def head(self):
        """Return the head camera's result."""
        self.calls.append('head')
        cloud = np.full((40, 3), 0.3)
        return ((cloud, cloud, None, self.head_from, self.head_cut) if self.head_sees
                else (None, None, 'no mask', None, []))

    def aimed_look(self, obj, point_p, arms, run, gh):
        """Record the aim and return its sighting."""
        self.calls.append(('aimed', tuple(np.round(point_p, 3)), tuple(arms)))
        return (_sighting(arms[0], (0.27, 0.2, -0.19)), None) if self.aimed_sees \
            else (None, 'no box')

    def hand_look(self, obj, arms, run, gh):
        """Record the sweep and return its sighting."""
        self.calls.append(('fixed', tuple(arms)))
        return (_sighting(arms[0], (0.27, 0.2, -0.19)), None) if self.fixed_sees \
            else (None, 'no box')


def test_the_head_finds_it_first_and_the_memory_learns_it():
    """A head sighting needs no look and is remembered as 'head'."""
    f = _Finder(True, True, True)
    found, why = f.find_target('cube', RUN, GH, ['left', 'right'], f.head)
    assert why is None and found.camera == 'head' and f.calls == ['head']
    assert f.object_memory.recall('cube').source == 'head'


def test_a_cut_head_sighting_leaves_a_whole_one_in_the_memory():
    """The part in view is the caller's answer, but the memory keeps the older, whole object."""
    f = _Finder(True, True, True)
    whole = f.find_target('cube', RUN, GH, ['left'], f.head)[0].entry
    f.head_cut = ['bottom']
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head)
    assert why is None and found.camera == 'head' and found.entry is whole
    assert f.object_memory.recall('cube') is whole


def test_a_cut_head_sighting_is_remembered_until_a_whole_one_comes():
    """Without a whole sighting the part in view still says where to look."""
    f = _Finder(True, True, True)
    f.head_cut = ['bottom']
    first = f.find_target('cube', RUN, GH, ['left'], f.head)[0].entry
    assert first.cut and f.object_memory.recall('cube') is first
    assert f.find_target('cube', RUN, GH, ['left'], f.head)[0].entry is not first
    f.head_cut = []
    f.find_target('cube', RUN, GH, ['left'], f.head)
    assert not f.object_memory.recall('cube').cut


def test_a_head_sighting_is_anchored_with_the_pose_its_clouds_are_in():
    """The memory and the caller get the pelvis pose of the sighting, not a later one."""
    f = _Finder(True, True, True)
    f.head_from = np.eye(4)
    f.head_from[0, 3] = 0.02  # the pelvis was 2 cm ahead of where the world TF has it now
    found, _ = f.find_target('cube', RUN, GH, ['left'], f.head)
    assert found.seen_from is f.head_from
    assert found.entry.point == pytest.approx((0.32, 0.3, 0.3))


def test_a_hand_sighting_carries_the_pose_its_clouds_are_in():
    """A hand camera's sighting names the one pelvis pose its object and scene are in."""
    node = _Node({'left': True, 'right': False})
    node.base_pose = np.eye(4)
    sight, _ = node.hand_look('red block', ['left'], RUN, GH)
    assert sight.seen_from is node.base_pose
    # the box's centre only picks the instance and stays uncarried; then the object and the scene
    assert [now is node.base_pose for now in node.carried_to] == [False, True, True]


def test_a_remembered_object_is_aimed_at_before_the_fixed_look():
    """The memory's point aims a hand camera; the sweep is not needed."""
    f = _Finder(False, True, True)
    f.object_memory.remember('cube', (0.27, 0.2, -0.19), 'camera_init', 0.0, 'head')
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head)
    assert why is None and found.camera == 'left_hand'
    assert f.calls == ['head', ('aimed', (0.27, 0.2, -0.19), ('left',))]
    assert f.object_memory.recall('cube').source == 'left_hand'


def test_a_failed_aim_falls_back_to_the_fixed_look_and_no_memory_skips_the_aim():
    """Without a hint, or when the aim sees nothing, the sweep looks."""
    f = _Finder(False, False, True)
    f.object_memory.remember('cube', (0.27, 0.2, -0.19), 'camera_init', 0.0, 'head')
    assert f.find_target('cube', RUN, GH, ['left'], f.head)[0].camera == 'left_hand'
    assert [c[0] for c in f.calls] == ['h', 'aimed', 'fixed']
    g = _Finder(False, True, False)
    found, why = g.find_target('ball', RUN, GH, ['right'], g.head)
    assert found is None and 'not in memory' in why and 'head camera: no mask' in why
    assert [c[0] for c in g.calls] == ['h', 'fixed']


CORNERS = [(x, y, z) for x in (0.24, 0.30) for y in (0.17, 0.23) for z in (-0.22, -0.16)]


def test_a_known_object_that_is_gone_is_expected_not_replaced():
    """The reason says where it was; the next search goes by its name, no longer by its place."""
    f = _Finder(False, False, False)
    f.now = 40.0
    f.object_memory.remember('cube', (0.27, 0.2, -0.19), 'camera_init', 0.0, 'head',
                             corners=CORNERS, by_name=False)
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head)
    assert found is None and why.startswith(
        "expected 'cube' at pelvis (0.27, 0.20, -0.19), its place 40 s ago (head)")
    assert 'point at it again' in why and 'head camera: no mask' in why
    # a look that failed says where the memory places it, and nothing of a reach nobody checked
    assert 'aimed look: no box (remembered at pelvis (0.27, 0.20, -0.19) m)' in why
    assert 'reach' not in why
    assert f.object_memory.recall('cube').doubted
    assert not f.find_target('cube', RUN, GH, ['left'], f.head)[1].startswith('expected')


def test_a_canceled_search_does_not_doubt_the_memory():
    """Nobody looked to the end, so the object may still be there."""
    f = _Finder(False, False, False)
    f.object_memory.remember('cube', (0.27, 0.2, -0.19), 'camera_init', 0.0, 'head',
                             corners=CORNERS)
    gone = SimpleNamespace(is_cancel_requested=True)
    assert f.find_target('cube', RUN, gone, ['left'], f.head)[0] is None
    assert not f.object_memory.recall('cube').doubted


@pytest.mark.parametrize('by_name', [False, True])
def test_a_sighting_keeps_how_the_object_was_picked(by_name):
    """An object pointed at stays pointed at over later sightings; any other was named only."""
    f = _Finder(True, False, False)
    f.object_memory.remember('cube', (0.27, 0.2, -0.19), 'camera_init', 0.0, 'head',
                             corners=CORNERS, by_name=by_name)
    found, _ = f.find_target('cube', RUN, GH, ['left'], f.head)
    assert found.entry.by_name is by_name and found.entry.corners is not None
    assert f.find_target('ball', RUN, GH, ['left'], f.head)[0].entry.by_name


def test_a_held_object_is_not_looked_for_until_its_gripper_reads_empty():
    """A hold the gripper still reads is refused; one it no longer reads is let go."""
    f = _Finder(True, True, True)
    f.aperture = 50.0
    f.object_memory.hold('cube', 'right', 0.0)
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head)
    assert found is None and 'held in the right hand' in why and f.calls == []
    f.aperture = 106.0
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head)
    assert why is None and found.camera == 'head'
    assert f.object_memory.held_by('right') is None


def test_locate_is_served():
    """/skill/locate is in the table of actions SkillsNode serves, on SkillLocate."""
    action, name = SKILL_ACTIONS['locate']
    assert name == '/skill/locate' and action.__name__ == 'SkillLocate'


def test_a_look_frame_refreshes_the_other_known_objects_whole_in_it():
    """Known objects the frame shows whole are remembered; one cut by the fingers is not."""
    node = _Node({'left': True, 'right': False})
    node.object_memory.note('green block')
    node.object_memory.note('blue block')
    node.others = {'green block': [50.0, 10.0, 60.0, 20.0], 'blue block': [41.0, 30.0, 60.0, 40.0]}
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert why is None
    assert node.object_memory.recall('green block').source == 'left_hand'
    assert node.object_memory.recall('blue block') is None
    assert node.object_memory.recall('red block') is None  # find_target writes the target
    node.refresh = False
    node.object_memory = ObjectMemory()
    node.object_memory.note('green block')
    node.hand_look('red block', ['left'], RUN, GH)
    assert node.object_memory.recall('green block') is None


def test_a_target_cut_by_the_image_edge_is_no_sighting():
    """A box touching the image's edge is refused: the top face may be outside it."""
    node = _Node({'left': True, 'right': False})
    node.others = {'red block': [50.0, 30.0, 60.0, H - 1.0]}
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert sight is None and 'cut by the image edge' in why


def test_a_target_cut_by_the_far_finger_link_is_no_sighting():
    """A box reaching the far finger link's edge (0.4 of the depth off the axis) is refused."""
    node = _Node({'left': True, 'right': False})
    node.others = {'red block': [58.0, 20.0, 68.0, 40.0]}
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert sight is None and 'or the fingers' in why


def test_the_far_finger_link_stays_in_its_direction_in_a_wider_picture():
    """In an 89 deg wide picture the link lies nearer the middle than in a 58 deg wide one."""
    node = _Node({'left': True, 'right': False})
    node.hand_frame = lambda arm, after=None, stamp=None: _frame(focal=0.51 * W)
    for u2, seen in ((52.0, True), (58.0, False)):
        node.others = {'red block': [u2 - 8.0, 20.0, u2, 40.0]}
        sight, _ = node.hand_look('red block', ['left'], RUN, GH)
        assert (sight is not None) is seen


def test_a_mostly_hidden_target_is_no_sighting_at_any_focal_length():
    """A 60 px mask is enough at 72 px focal length and too small a part of the view at 135."""
    strip = np.zeros((H, W), np.uint8)
    strip[25:31, 50:60] = 255
    for focal, seen in ((0.9 * W, True), (1.7 * W, False)):
        node = _Node({'left': True, 'right': False})
        node.hand_frame = lambda arm, after=None, stamp=None, f=focal: _frame(focal=f)
        node.segment_one = lambda *_a: (Image(
            height=H, width=W, encoding='mono8', step=W, data=strip.tobytes()), None)
        sight, why = node.hand_look('red block', ['left'], RUN, GH)
        assert (sight is not None) is seen and (seen or 'mostly hidden' in why)


def test_a_fresh_entry_stands_in_for_a_place_detection_and_a_hint_does_not():
    """With fresh_ok a fresh hand-camera entry is the target; without it the looks run."""
    f = _Finder(False, False, False)
    f.object_memory.remember('cube', (0.3, 0.0, -0.2), 'camera_init', 0.0, 'left_hand',
                             pelvis=(0.0, 0.0, 0.0), top=(0.3, 0.0, -0.17))
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head, fresh_ok=True)
    assert why is None and found.camera == 'memory' and found.obj_cloud is None
    assert found.entry.top == (0.3, 0.0, -0.17)
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head)
    assert found is None and [c[0] for c in f.calls] == ['h', 'h', 'aimed', 'fixed']


def test_a_grasp_takes_a_fresh_entry_only_after_every_look_failed():
    """With fresh_last the head, the aimed look and the sweep run first; then the fresh entry."""
    f = _Finder(False, False, False)
    f.object_memory.remember('cube', (0.3, 0.0, -0.2), 'camera_init', 0.0, 'right_hand',
                             pelvis=(0.0, 0.0, 0.0), top=(0.3, 0.0, -0.17),
                             bottom=(0.3, 0.0, -0.22))
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head, fresh_last=True)
    assert why is None and found.camera == 'memory' and found.obj_cloud is None
    assert found.entry.source == 'right_hand' and found.entry.bottom == (0.3, 0.0, -0.22)
    assert [c[0] for c in f.calls] == ['h', 'aimed', 'fixed']


def test_a_look_that_sees_the_target_wins_over_a_fresh_entry():
    """With fresh_last a camera that sees the object is used, not the memory."""
    f = _Finder(False, False, True)
    f.object_memory.remember('cube', (0.3, 0.0, -0.2), 'camera_init', 0.0, 'right_hand',
                             pelvis=(0.0, 0.0, 0.0), top=(0.3, 0.0, -0.17))
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head, fresh_last=True)
    assert why is None and found.camera == 'left_hand'


def test_a_stale_entry_is_no_fallback():
    """An entry fresh() refuses (here: written by the head camera) leaves the grasp failing."""
    f = _Finder(False, False, False)
    f.object_memory.remember('cube', (0.3, 0.0, -0.2), 'camera_init', 0.0, 'head',
                             pelvis=(0.0, 0.0, 0.0))
    found, why = f.find_target('cube', RUN, GH, ['left'], f.head, fresh_last=True)
    assert found is None and 'no box' in why


def test_a_seen_object_is_remembered_with_the_bottom_under_it():
    """remember_seen with the frame's scene writes the support found under the object."""
    from test_held_geometry import _cube_cloud, _table, CUBE as C, TABLE_Z
    f = _Finder(False, False, False)
    cloud = _cube_cloud()
    e = f.remember_seen('cube', cloud, 'left_hand', np.concatenate([_table(), cloud]))
    np.testing.assert_allclose(e.bottom, [C[0], C[1], TABLE_Z], atol=0.003)
    assert f.remember_seen('cube', cloud, 'left_hand').bottom is None


def _aim_node(reach):
    """Return a stand-in whose cameras see nothing and whose reach model answers `reach`."""
    node = _Node({'left': False, 'right': False})
    node.reach = reach
    return node


def _travel_by_roll(frame, pose):
    """Return a ReachResult whose travel grows with the pose's turn from straight down."""
    from golem_skills.perception_utils import quat_geodesic
    q = (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)
    travel = quat_geodesic(q, (0.0, 0.7071068, 0.0, 0.7071068))
    return ReachResult(None, 0.3, f'{frame[:-12]}_wrist_roll_joint', travel=travel,
                       travel_joint='x')


def test_the_aimed_look_goes_to_the_nearest_look_first():
    """The look whose IK solution moves the arm least goes first; nothing is far."""
    node = _aim_node(_travel_by_roll)
    sight, why = node.aimed_look('cube', (0.42, -0.20, -0.107), ['right'], RUN, GH)
    assert sight is None and 'no box' in why
    assert len(node.moves) == AIM_MAX_MOVES
    turns = [_travel_by_roll('right_grasp_frame', posture_pose(m[1]['right'])).travel
             for m in node.moves]
    assert turns == sorted(turns)


def test_a_far_look_is_refused_while_a_hand_holds():
    """Far looks go with free hands; holding something, only near looks go."""
    def far(frame, pose):
        """Return a passing reach whose arm swings 2.5 rad."""
        return ReachResult(None, 0.3, 'x', travel=2.5, travel_joint='y')

    node = _aim_node(far)
    node.aimed_look('cube', (0.42, 0.20, -0.107), ['left'], RUN, GH)
    assert node.moves
    node = _aim_node(far)
    node.object_memory.hold('ball', 'right', 0.0)
    sight, why = node.aimed_look('cube', (0.42, 0.20, -0.107), ['left'], RUN, GH)
    assert sight is None and not node.moves and 'a hand holds' in why


def test_a_look_that_would_dip_to_the_support_is_dropped():
    """A look whose pinch point ends under the clearance above the support is not tried."""
    node = _aim_node(lambda frame, pose: ReachResult(None, 0.3, 'x', travel=0.2,
                                                     travel_joint='y'))
    near, far = node.rank_looks([('left', (0.3, 0.2, -0.1, 0.0, 0.7071068, 0.0, 0.7071068),
                                  'low')], support_z=-0.13)
    assert not near and not far


def test_the_aimed_look_frames_the_point_where_the_fingers_leave_the_image():
    """Every aimed pose puts the remembered point where it aims, deep enough to frame it."""
    from golem_skills.look_aim import AIM_XY, project
    node = _aim_node(_travel_by_roll)
    point = (0.50, -0.20, -0.107)
    node.aimed_look('cube', point, ['right'], RUN, GH)
    assert node.moves
    for _, posture in node.moves:
        pose = posture['right']
        u, v, d = project(point, pose[:3], quat_to_rot(*pose[3:]), SIM_T, SIM_K)
        xy = (u - SIM_K[2]) / SIM_K[0], (v - SIM_K[5]) / SIM_K[4]
        assert xy == pytest.approx(AIM_XY, abs=1e-6) and d > 0.2


def test_a_look_without_a_clear_way_is_skipped():
    """SAFETY: nothing is looked for from where the hand stands when no way leads to the look."""
    node = _aim_node(_travel_by_roll)
    node.sees['right'], node.no_way = True, ('aimed look',)
    sight, why = node.aimed_look('cube', (0.42, -0.20, -0.107), ['right'], RUN, GH)
    assert sight is None
    assert why.count('the sink is in the way') == len(node.moves) == AIM_MAX_MOVES
    node.no_way = ()
    assert node.aimed_look('cube', (0.42, -0.20, -0.107), ['right'], RUN, GH)[0] is not None


def test_the_way_to_a_look_swings_no_arm_while_a_hand_holds():
    """SAFETY: the holding arm stays, the looking one keeps to a near move; else no bound."""
    for held, most in ((False, None), (True, {'left': LOOK_STAY_TRAVEL_RAD,
                                              'right': LOOK_NEAR_TRAVEL_RAD})):
        node = _aim_node(_travel_by_roll)
        node.sees['right'] = True
        if held:
            node.object_memory.hold('blue cube', 'left', 0.0)
        node.aimed_look('cube', (0.42, -0.20, -0.107), ['right'], RUN, GH)
        assert node.travels == [most]


def test_the_aimed_look_without_the_reach_model_tries_every_look():
    """When the reach check cannot run, every look is far and goes as the tries come."""
    node = _aim_node(None)
    node.aimed_look('cube', (0.45, 0.20, -0.107), ['left'], RUN, GH)
    assert node.moves


def test_the_sweep_keeps_the_design_roll_while_it_is_near():
    """A sweep step takes roll 0 when its look is near, even if another roll moves less."""
    def reach(frame, pose):
        """Pass every look; roll 0 (pinch +Y level) moves 1.0 rad, the others 0.2 rad."""
        from golem_skills.perception_utils import quat_to_rot
        level = abs(quat_to_rot(pose.orientation.x, pose.orientation.y, pose.orientation.z,
                                pose.orientation.w)[2, 1]) < 1e-6
        return ReachResult(None, 0.3, 'x', travel=1.0 if level else 0.2, travel_joint='y')

    node = _aim_node(reach)
    node.scene = _table(-0.13)
    node.hand_look('red block', ['left'], RUN, GH)
    from golem_skills.perception_utils import quat_to_rot
    R = quat_to_rot(*node.moves[0][1]['left'][3:])
    assert abs(R[2, 1]) < 1e-6


def test_a_holding_hand_looks_last_and_never_opens():
    """When the free hand finds nothing, the hand that holds looks, its gripper closed."""
    node = _Node({'left': False, 'right': True})
    node.scene = _table(-0.13)
    node.reach = lambda frame, pose: ReachResult(None, 0.3, 'x', travel=0.4, travel_joint='y')
    node.object_memory.hold('purple block', 'right', 0.0)
    found, why = node.find_target('blue block', RUN, GH, ['left'],
                                  lambda: (None, None, 'no mask', None, []))
    assert why is None and found.camera == 'right_hand'
    assert 'right' not in node.opened and 'left' in node.opened
    looks = [m for m in node.moves if m[1]['right'] != node.moves[0][1]['right']]
    assert looks, 'the holding hand moved to look'


def test_a_refused_look_never_goes_and_the_assessment_reaches_a_later_near_one():
    """Poses the reach model refuses are not sent; past the first refusals a near one is."""
    calls = []

    def reach(frame, pose):
        """Refuse the first 20 assessments, then pass near."""
        calls.append(1)
        if len(calls) <= 20:
            return ReachResult('the IK stops 80 mm short', residual=(0.08, 0.1))
        return ReachResult(None, 0.3, 'x', travel=0.4, travel_joint='y')

    node = _aim_node(reach)
    node.aimed_look('cube', (0.42, 0.20, -0.107), ['left'], RUN, GH)
    assert len(calls) > 20 and node.moves
    node = _aim_node(lambda frame, pose: ReachResult('refused', residual=(0.1, 0.1)))
    sight, why = node.aimed_look('cube', (0.42, 0.20, -0.107), ['left'], RUN, GH)
    assert sight is None and not node.moves


def test_with_no_near_look_the_hand_goes_back_to_prep_first():
    """No near look from where the hand is: a near move to 'prep', then the looks."""
    def reach(frame, pose):
        """Only 'prep' and the looks after it pass near; a look from elsewhere swings far."""
        at_prep = node.moves and node.moves[-1][0] == 'left back to prep'
        if at_prep or (pose.position.z > 0.17):
            return ReachResult(None, 0.3, 'x', travel=0.5, travel_joint='y')
        return ReachResult(None, 0.3, 'x', travel=2.5, travel_joint='y')

    node = _aim_node(reach)
    node.object_memory.hold('ball', 'right', 0.0)
    node.aimed_look('cube', (0.42, 0.20, -0.107), ['left'], RUN, GH)
    assert node.moves[0][0] == 'left back to prep'
    assert node.moves[0][1]['left'] == H12.prep_posture['left'] and len(node.moves) > 1


def test_while_a_hand_holds_no_sweep_step_puts_the_looking_hand_beside_the_body():
    """At both supports the steps beside the body are left out at every roll; the others go."""
    for table, beside in ((-0.132, [2]), (-0.232, [2, 5])):
        node = _near_node(table, 'right')
        _, why = node.hand_look('red block', ['left'], RUN, GH)
        assert [name for name, _ in node.moves] == [
            f'look sweep {i}/7' for i in range(1, 8) if i not in beside]
        assert all(m[1]['left'][0] >= LOOK_LOADED_MIN_X_M for m in node.moves)
        assert why.count('beside the body') == len(beside)


def test_with_both_hands_empty_every_sweep_step_goes():
    """Nothing held: the steps beside the body go as before, for one hand and for both."""
    node = _near_node(-0.132, None)
    node.hand_look('red block', ['left'], RUN, GH)
    assert len(node.moves) == 7 and node.moves[1][1]['left'][0] < LOOK_LOADED_MIN_X_M
    node = _near_node(-0.132, None)
    node.hand_look('red block', ['left', 'right'], RUN, GH)
    assert len(node.moves) == 5 and node.moves[1][1]['right'][0] < LOOK_LOADED_MIN_X_M


@pytest.mark.parametrize('looking, holding', [('left', 'right'), ('right', 'right')])
def test_while_a_hand_holds_no_aimed_look_goes_beside_the_body(looking, holding):
    """A point near the body: tried from beside the body when empty, from ahead when loaded."""
    side = 1.0 if looking == 'left' else -1.0
    point = (0.24, side * 0.30, -0.107)
    node = _near_node(-0.132, None)
    node.aimed_look('cube', point, [looking], RUN, GH)
    assert min(m[1][looking][0] for m in node.moves) < LOOK_LOADED_MIN_X_M
    node = _near_node(-0.132, holding)
    node.aimed_look('cube', point, [looking], RUN, GH, keep_closed=looking == holding)
    assert node.moves
    assert all(m[1][looking][0] >= LOOK_LOADED_MIN_X_M for m in node.moves)
    point = (0.0, side * 0.45, -0.107)
    node = _near_node(-0.132, holding)
    sight, why = node.aimed_look('cube', point, [looking], RUN, GH)
    assert sight is None and not node.moves and 'beside the body' in why


def _near_node(table, holding):
    """Return a stand-in that sees nothing, every look near, `holding` ('right', None) loaded."""
    node = _aim_node(lambda frame, pose: ReachResult(
        None, 0.3, 'x', travel=0.4 + pose.position.x, travel_joint='y'))
    node.scene = _table(table)
    if holding is not None:
        node.object_memory.hold('ball', holding, 0.0)
    return node


def test_a_look_leaves_what_is_behind_the_object_out():
    """The mask's last column shows the table 10 cm behind: the cloud ends at the object."""
    node = _Node({'left': True, 'right': False})
    frame = _frame()
    frame.depth[:, 64] = 0.40
    sight, why = node._sight('block', 'left', frame, (4, 0), GH)
    assert why is None and len(sight.obj_cloud) == 20 * 19
    assert sight.obj_cloud[:, 2].min() > -0.35


def test_a_look_at_two_things_in_one_mask_finds_nothing():
    """A mask half on something far nearer than the object gives no cloud."""
    node = _Node({'left': True, 'right': False})
    frame = _frame()
    frame.depth[:, 48:58] = 0.17
    sight, why = node._sight('block', 'left', frame, (4, 0), GH)
    assert sight is None and 'on something else' in why
