"""
Test the hand-camera look: which arms look, which sighting wins, and the look with stub cameras.

No ROS graph: the look runs on a stand-in node whose cameras, box source and
SAM are stubs; importing the skill needs the workspace's messages.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Pose
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from golem_skills.box_sources import BoxReading
from golem_skills.hand_camera import HandFrame, lift
from golem_skills.robots import H12, G1
from golem_skills.skills.hand_look import (
    HandLook, LOOK_MIN_DEPTH_M, look_arms, look_posture, nearest_index, pick_sighting,
    Sighting)

W, H = 80, 60


def test_a_requested_arm_looks_alone_and_no_arm_looks_with_both():
    """The goal's arm looks by itself; without one, every arm with a camera looks."""
    cams = H12.look_postures
    assert look_arms('left', cams) == ['left']
    assert look_arms(None, cams) == ['left', 'right']
    assert look_arms('left', G1.look_postures) == [] and look_arms(None, {}) == []


def test_the_look_posture_puts_the_other_arm_at_prep():
    """An arm that does not look waits at prep, out of the looking camera's view."""
    posture = look_posture(H12, ['right'])
    assert posture['right'] == H12.look_postures['right']
    assert posture['left'] == H12.prep_posture['left']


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


def _frame(stamp_s=5, depth_m=0.30):
    """Return a W x H HandFrame at `depth_m` everywhere, focal 100 px."""
    info = CameraInfo(width=W, height=H)
    info.k = [100.0, 0.0, W / 2.0, 0.0, 100.0, H / 2.0, 0.0, 0.0, 1.0]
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
        self.opened = []
        self.halt = None
        self._log = _Logger()
        self.servo_box_source = SimpleNamespace(boxes=self._boxes)

    def get_logger(self):
        """Return the line collector."""
        return self._log

    def get_clock(self):
        """Return the stub clock."""
        return _Clock()

    def robot_now(self):
        """Return a fixed robot time."""
        return 0.0

    def goto_posture(self, name, posture, outer_gh=None):
        """Record the posture; reach it unless the stand-in says the move stops short."""
        self.moves.append((name, posture))
        return not self.short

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

    def _boxes(self, arm, obj, image, info, after, gh):
        """Box the object in the camera that sees it."""
        return [BoxReading([30.0, 20.0, 50.0, 40.0], (5, 0))] if self.sees[arm] else []

    def segment(self, text='', positive_boxes=None, image=None, outer_gh=None):
        """Return a mask of the box."""
        m = np.zeros((H, W), np.uint8)
        m[20:40, 30:50] = 255
        return Image(height=H, width=W, encoding='mono8', step=W, data=m.tobytes())

    def frame_to_cloud(self, frame, mask, target_frame, min_depth=0.1):
        """Lift with the camera 0.3 m above the pelvis origin, looking down."""
        T = np.diag([1.0, -1.0, -1.0, 1.0])
        return lift(frame, mask, T, min_depth, 3.0)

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
    """With no arm, both hands go to their look postures at once; the one that sees is used."""
    node = _Node({'left': False, 'right': True})
    sight, why = node.hand_look('red block', ['left', 'right'], RUN, GH)
    assert why is None and sight.arm == 'right'
    assert len(node.moves) == 1 and node.opened == ['left', 'right']
    assert node.moves[0][1] == {a: H12.look_postures[a] for a in ('left', 'right')}
    assert len(sight.obj_cloud) == 400 and len(sight.scene) == W * H


def test_no_camera_seeing_it_says_where_the_hands_looked():
    """The reason names the hands and where they looked, and why each found nothing."""
    node = _Node({'left': False, 'right': False})
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert sight is None
    assert 'left hand at (0.25, 0.2, 0.1)' in why and 'no box' in why
    assert node.moves[0][1]['right'] == H12.prep_posture['right']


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
    sight, why = node.hand_look('red block', ['left'], RUN, GH)
    assert sight is None and 'heartbeat lost' in why
