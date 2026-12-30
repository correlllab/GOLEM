"""Test where a camera is told to look for an object: by its remembered place or its name."""

from types import SimpleNamespace

from geometry_msgs.msg import TransformStamped
from golem_skills.hand_camera import HandFrame
from golem_skills.perception import Boxed, Perception
from golem_skills.target_memory import ObjectMemory
from golem_skills.target_view import cloud_corners
import numpy as np
import pytest
from sensor_msgs.msg import Image
from test_hand_camera import color_msg, CX, CY, F, H, info_msg, W
from test_target_view import cube
from tf2_ros import TransformException


class _Node(Perception):
    """See objects in the middle of the picture; the camera looks down on the world's origin."""

    world_frame = 'camera_init'

    def __init__(self, fits_box=1, fits_name=1):
        """`fits_box`, `fits_name`: how many objects SAM finds with a box, and by name alone."""
        self.object_memory = ObjectMemory()
        self.fits = {True: fits_box, False: fits_name}
        self.asked = []
        self.jumped = None
        self.sam_cli = None
        self.tf_buffer = self
        self.stamps_known = True

    def lookup_transform(self, target, source, when, timeout=None):
        """Return the camera 1 m over the origin, looking down; the pelvis stands at it."""
        if when.nanoseconds and not self.stamps_known:
            raise TransformException('not in the buffer')
        t = TransformStamped().transform
        t.rotation.w = 1.0
        if target == 'cam':
            t.translation.z = 1.0
            t.rotation.x, t.rotation.w = 1.0, 0.0
        return SimpleNamespace(transform=t)

    def robot_now(self):
        """Return robot time."""
        return 10.0

    def pelvis_in_world(self):
        """Return the pelvis's place."""
        return (0.0, 0.0, 0.0)

    def _step_look_at_odom(self):
        """Return the odometry watch's fault."""
        return self.jumped

    def _call_service(self, _client, request, _name, outer_gh=None):
        """Answer as sam_server, with a 4 x 6 px mask at (10, 20)."""
        boxed = len(request.positive_boxes) > 0
        self.asked.append('box' if boxed else 'name')
        mask = np.zeros((H, W), np.uint8)
        mask[20:26, 10:14] = 255
        return SimpleNamespace(success=self.fits[boxed] > 0, alike=self.fits[boxed],
                               mask=Image(height=H, width=W, data=mask.tobytes()))

    def know(self, at=(0.0, 0.0, 0.0), **entry):
        """Remember a 10 cm cube at `at`."""
        self.object_memory.remember('cup', at, 'camera_init', 9.0, 'head', (0, 0, 0),
                                    corners=cloud_corners(cube(at, size=0.1)), **entry)


FRAME = HandFrame(color_msg(5.0, 'cam'), np.ones((H, W), np.float32), info_msg())
BY_NAME = [10.0, 20.0, 14.0, 26.0]


@pytest.mark.parametrize('stamps_known', [True, False])
def test_a_known_object_is_looked_for_at_its_place(stamps_known):
    """Its corners are projected; how many of its name are in the picture does not matter."""
    node = _Node(fits_name=5)
    node.stamps_known = stamps_known
    node.know()
    boxed, why = node.find_box('cup', FRAME, None)
    half = F * 0.05 / 0.95
    assert why is None and not boxed.by_name and node.asked == []
    assert boxed.box == pytest.approx([CX - half, CY - half, CX + half, CY + half], abs=0.3)


def test_a_known_object_outside_the_picture_is_not_replaced_by_another():
    """Another cup in the picture is not the one that was pointed at."""
    node = _Node()
    node.know(at=(3.0, 0.0, 0.0))
    assert node.find_box('cup', FRAME, None) == (None, 'its place is not in the picture')
    assert node.asked == []


def test_an_object_nobody_showed_is_found_by_a_name_that_fits_one():
    """Two that fit alike are refused, unless any one will do."""
    assert _Node().find_box('cup', FRAME, None) == (Boxed(BY_NAME, True, False), None)
    boxed, why = _Node(fits_name=2).find_box('cup', FRAME, None)
    assert boxed is None and '2 objects' in why and 'point at the one' in why
    assert _Node(fits_name=2).find_box('cup', FRAME, None, any_one=True)[0] == Boxed(
        BY_NAME, True, True)
    assert _Node(fits_name=0).find_box('cup', FRAME, None, any_one=True)[0] is None


@pytest.mark.parametrize('loose', [{'any_one': True}, {'or_by_name': True}])
def test_an_object_that_may_have_moved_is_looked_for_by_name_too(loose):
    """Its place goes first; when it is not there, its name finds where it lies now."""
    node = _Node()
    node.know()
    assert not node.find_box('cup', FRAME, None, **loose)[0].by_name
    node = _Node(fits_box=0)
    node.know()
    assert node.find_box('cup', FRAME, None, **loose)[0] == Boxed(BY_NAME, True, False)
    assert node.asked == ['box', 'name']


def test_a_jump_of_the_odometry_or_a_doubt_leaves_only_the_name():
    """The remembered place is somewhere else then."""
    node = _Node()
    node.know()
    node.jumped = 'the odometry jumped'
    assert node.find_box('cup', FRAME, None)[0].by_name
    node.jumped = None
    node.object_memory.doubt('cup')
    assert node.find_box('cup', FRAME, None)[0].by_name


def test_a_held_object_is_looked_for_in_the_hand():
    """Its remembered size goes around the point the hand holds, not where it stood."""
    node = _Node()
    node.know(at=(3.0, 0.0, 0.0))
    node.object_memory.hold('cup', 'left', 9.5)
    boxed, _ = node.find_box('cup', FRAME, None, held_at=(0.0, 0.0, 0.0))
    half = F * 0.05 / 0.95
    assert boxed.box == pytest.approx([CX - half, CY - half, CX + half, CY + half], abs=0.3)


def test_what_is_found_must_lie_where_the_object_was():
    """A cloud 30 cm off is refused in the pelvis frame of any moment; unknown ones are not."""
    node = _Node()
    node.know(at=(0.5, 0.0, 0.0))
    now = np.eye(4)
    now[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    now[0, 3] = 0.1
    here = cube((0.0, -0.4, 0.0), size=0.1)
    assert node.misplaced('cup', here, now) is None
    assert '30 cm from there' in node.misplaced('cup', here + [0.3, 0.0, 0.0], now)
    assert node.misplaced('plate', here, now) is None
