"""Test the head-view check that decides whether a detection needs the arms at 'prep'."""

import types

from golem_skills.skills.hand_look import HandLook, in_head_view
from golem_skills.target_memory import ObjectMemory
from sensor_msgs.msg import CameraInfo

# a 640 x 360 head camera, fx = fy = 320 px
K = [320.0, 0.0, 320.0, 0.0, 320.0, 180.0, 0.0, 0.0, 1.0]


def test_point_ahead_is_in_view():
    """A point on the optical axis 1 m out is in view."""
    assert in_head_view((0.0, 0.0, 1.0), K, 640, 360)


def test_point_below_the_image_is_out_of_view():
    """A block at the table's near edge, far below the image, is out of view."""
    # v = 320 * 0.5 / 0.5 + 180 = 500 px, past 360 * 1.1
    assert not in_head_view((0.0, 0.5, 0.5), K, 640, 360)


def test_margin_admits_a_point_just_past_the_edge():
    """A point 5 % of the height past the bottom edge is in view with the 10 % margin."""
    z = 1.0
    y = (360 * 1.05 - 180.0) / 320.0 * z
    assert in_head_view((0.0, y, z), K, 640, 360)


def test_point_behind_or_too_near_is_out_of_view():
    """A point behind the camera or nearer than the depth minimum is out of view."""
    assert not in_head_view((0.0, 0.0, -1.0), K, 640, 360)
    assert not in_head_view((0.0, 0.0, 0.05), K, 640, 360)


class _Log:
    """Swallow log lines."""

    def info(self, *_a, **_k):
        """Drop an info line."""


class FakeLook:
    """Stand in for the skills node around HandLook.head_may_see and clear_head_view."""

    def __init__(self, cam_point):
        """Remember one block; the head camera sees it at `cam_point` (optical frame)."""
        self.object_memory = ObjectMemory()
        self.cam_point = cam_point
        self.prepped = 0
        self.robot = types.SimpleNamespace(prep_posture={})
        for name in ('head_may_see', 'clear_head_view', 'memory_point_in_pelvis'):
            setattr(self, name, types.MethodType(getattr(HandLook, name), self))

    def robot_now(self):
        """Return robot time [s]."""
        return 10.0

    def pelvis_in_world(self):
        """Return the pelvis position (unknown)."""
        return None

    def latest_caminfo(self):
        """Return the head camera's intrinsics."""
        info = CameraInfo(width=640, height=360, k=K)
        info.header.frame_id = 'head_color_optical_frame'
        return info

    def _transform_pose(self, pose, source, target):
        """Return the scripted optical-frame point."""
        out = type(pose)()
        out.position.x, out.position.y, out.position.z = self.cam_point
        return out

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def goto_posture(self, name, posture, outer_gh=None, plan=True):
        """Count a 'prep' move and note whether it was planned."""
        self.prepped += 1
        self.planned = plan
        return True


def test_no_memory_entry_goes_to_prep():
    """Without a memory entry the head may see the object: the arms go to 'prep'."""
    s = FakeLook((0.0, 0.5, 0.5))
    assert s.clear_head_view('blue block', None)
    assert s.prepped == 1


def test_a_full_hand_clears_the_view_without_a_plan():
    """Asked for no plan, the arms go to 'prep' straight; by default they are planned."""
    s = FakeLook((0.0, 0.5, 0.5))
    assert s.clear_head_view('blue block', None) and s.planned
    assert s.clear_head_view('blue block', None, plan=False) and not s.planned


def test_a_remembered_block_below_the_head_image_skips_prep():
    """A remembered block the head cannot see is detected without the 'prep' detour."""
    s = FakeLook((0.0, 0.5, 0.5))
    s.object_memory.remember('blue block', (0.3, -0.2, -0.17), 'pelvis', 9.0, 'right_hand')
    may, why = s.head_may_see('blue block')
    assert not may and 'outside the head image' in why
    assert s.clear_head_view('blue block', None)
    assert s.prepped == 0


def test_a_remembered_block_in_the_head_image_goes_to_prep():
    """A remembered block the head can see still gets the arms out of its view."""
    s = FakeLook((0.0, 0.0, 1.0))
    s.object_memory.remember('blue block', (0.8, 0.0, -0.17), 'pelvis', 9.0, 'head')
    assert s.clear_head_view('blue block', None)
    assert s.prepped == 1
