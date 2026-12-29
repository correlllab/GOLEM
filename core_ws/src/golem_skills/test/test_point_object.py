"""Test ~/point_object: a box in one picture becomes an entry of the object memory."""

from types import SimpleNamespace

from builtin_interfaces.msg import Time
from custom_ros_messages.srv import PointObject as Srv
from geometry_msgs.msg import PoseStamped
from golem_skills.actions.slot import SkillSlot
from golem_skills.perception import Perception
from golem_skills.perception_utils import matrix_to_pose
from golem_skills.skills.hand_look import HandLook
from golem_skills.skills.point_object import MAX_PICTURE_AGE_SEC, PointObject
from golem_skills.target_memory import ObjectMemory
import numpy as np
import pytest
from sensor_msgs.msg import Image
from test_hand_camera import color_msg, depth_msg, H, info_msg, W

# s: when the picture was taken, by the node's clock
TAKEN = 50.0


class _Node(PointObject, HandLook, Perception):
    """Answer sam_segment with one mask; a camera 1 m over a table shows a 10 cm high box."""

    world_frame = 'camera_init'

    def __init__(self):
        """Stand still, with one object that fits the box."""
        self.object_memory = ObjectMemory()
        self._skill_slot = SkillSlot()
        self.sam_cli = None
        self.jumped = None
        self.now = TAKEN + 10.0
        self.asked = []
        self.alike = 1
        self.mask = np.zeros((H, W), np.uint8)
        self.mask[H // 2 - 10:H // 2 + 10, W // 2 - 20:W // 2 + 20] = 255

    def get_logger(self):
        """Return a logger that drops everything."""
        return SimpleNamespace(info=lambda *_a, **_k: None, error=lambda *_a, **_k: None)

    def get_clock(self):
        """Return a clock at `now`."""
        return SimpleNamespace(now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=int(self.now))))

    def robot_now(self):
        """Return robot time, which on the robot is not the clock of the stamps."""
        return self.now + 1000.0

    def _step_look_at_odom(self):
        """Return the odometry watch's fault."""
        return self.jumped

    def _call_service(self, _client, request, _name, outer_gh=None):
        """Answer as sam_server."""
        self.asked.append(request)
        return SimpleNamespace(success=self.alike > 0, alike=self.alike, mask=Image(
            height=H, width=W, data=self.mask.tobytes()))


def pose(xyz, down=False):
    """Return a PoseStamped in camera_init, upright or looking straight down."""
    T = np.eye(4)
    T[:3, 3] = xyz
    if down:
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    msg = PoseStamped(pose=matrix_to_pose(T))
    msg.header.frame_id = 'camera_init'
    return msg


def request(node, **fields):
    """Return a request for the box around the node's object, the pelvis at (2, 0, 0.9)."""
    depth = np.full((H, W), 1.0, np.float32)
    depth[node.mask > 0] = 0.9
    req = Srv.Request(
        name='blue block', camera='head', image=color_msg(TAKEN), depth=depth_msg(TAKEN, depth),
        camera_info=info_msg(), camera_pose=pose((2.4, 0.0, 1.8), down=True),
        pelvis_pose=pose((2.0, 0.0, 0.9)),
        box=[W / 2 - 22.0, H / 2 - 12.0, W / 2 + 22.0, H / 2 + 12.0])
    for k, v in fields.items():
        setattr(req, k, v)
    return req


def test_a_boxed_object_is_remembered_where_the_picture_was_taken():
    """Its place and size come from the picture's own poses and time, and it is pointed at."""
    node = _Node()
    r = node._on_point_object(request(node), Srv.Response())
    assert r.success, r.message
    assert list(node.asked[0].positive_boxes) == list(request(node).box)
    assert node.asked[0].text == 'blue block'
    e = node.object_memory.known('blue block', node.robot_now())
    assert e.frame == 'camera_init' and e.source == 'head' and e.by_name is False
    assert e.stamp == pytest.approx(TAKEN + 1000.0) and e.pelvis == (2.0, 0.0, 0.9)
    assert e.top[2] == pytest.approx(0.9, abs=0.01)
    assert (r.position.point.x, r.position.point.y) == pytest.approx((2.4, 0.0), abs=0.01)
    k = info_msg().k
    assert (r.size.x, r.size.y) == pytest.approx((40 * 0.9 / k[0], 20 * 0.9 / k[4]), rel=0.1)


def test_a_free_spot_is_remembered_without_a_mask():
    """Only the middle of the box counts; place reads it as a fresh top."""
    node = _Node()
    r = node._on_point_object(request(node, name='free corner', surface=True), Srv.Response())
    assert r.success and not node.asked
    e, _ = node.object_memory.fresh('free corner', node.robot_now(), (2.0, 0.0, 0.9))
    assert e.source == 'pointed' and e.top == pytest.approx((2.4, 0.0, 0.9), abs=0.01)


@pytest.mark.parametrize('fields, node_is, why', [
    ({'name': ' '}, {}, 'empty name'),
    ({'camera': 'lidar'}, {}, 'unknown camera'),
    ({}, {'now': TAKEN + MAX_PICTURE_AGE_SEC + 5.0}, 'look again'),
    ({'pelvis_pose': PoseStamped()}, {}, "must be in 'camera_init'"),
    ({}, {'jumped': 'odometry jumped'}, 'does not know where it is'),
    ({'box': [50.0, 50.0, 40.0, 60.0]}, {}, 'marks nothing'),
    ({'box': [float('nan')] * 4}, {}, 'marks nothing'),
    ({}, {'alike': 0}, 'found no'),
    ({}, {'alike': 2}, '2 objects fit'),
    ({}, {'mask': np.zeros((H, W), np.uint8)}, 'only 0 points'),
])
def test_what_cannot_be_trusted_is_refused_and_not_remembered(fields, node_is, why):
    """Every refusal says what to do and leaves the memory as it was."""
    node = _Node()
    req = request(node, **fields)
    for k, v in node_is.items():
        setattr(node, k, v)
    r = node._on_point_object(req, Srv.Response())
    assert not r.success and why in r.message
    assert node.object_memory.recall('blue block') is None


def test_no_pointing_while_a_skill_runs():
    """A running grasp reads the memory, so the entry must not change under it."""
    node = _Node()
    node._skill_slot.enter('grasp')
    r = node._on_point_object(request(node), Srv.Response())
    assert not r.success and 'grasp is running' in r.message
    assert node._skill_slot.enter('place') is not None


@pytest.mark.parametrize('rows, cols, edge', [
    ((H - 3, H), (20, 40), 'the bottom edge'),             # a sliver
    ((H - 21, H - 1), (20, 40), 'the bottom edge'),        # nearly whole: it cannot be told
    ((10, 20), (0, W), 'the left and right edge'),         # wider than the picture
])
def test_an_object_cut_by_the_picture_does_not_replace_a_good_sighting(rows, cols, edge):
    """The part in view has another middle and size, so the older whole sighting stays."""
    node = _Node()
    assert node._on_point_object(request(node), Srv.Response()).success
    before = node.object_memory.recall('blue block')
    node.mask = np.zeros((H, W), np.uint8)
    node.mask[slice(*rows), slice(*cols)] = 255
    r = node._on_point_object(request(node), Srv.Response())
    assert not r.success and f'cut off at {edge}' in r.message and 'step back' in r.message
    assert node.object_memory.recall('blue block') is before


def test_an_object_near_the_edge_but_whole_is_remembered():
    """A few free pixels between the object and the picture's edge are enough."""
    node = _Node()
    node.mask = np.zeros((H, W), np.uint8)
    node.mask[H - 24:H - 4, 4:44] = 255
    assert node._on_point_object(request(node), Srv.Response()).success


def test_a_free_spot_may_lie_on_something_wider_than_the_picture():
    """A spot has no outline to be cut, so a box over the whole picture is fine."""
    node = _Node()
    whole = [0.0, 0.0, float(W), float(H)]
    r = node._on_point_object(request(node, box=whole, surface=True), Srv.Response())
    assert r.success, r.message


def test_a_finger_in_front_of_the_object_does_not_replace_a_good_sighting():
    """Points on the finger would give the object the size and middle of both."""
    node = _Node()
    node.mask = np.zeros((H, W), np.uint8)
    node.mask[H // 2 - 7:H // 2 + 7, W // 2 - 7:W // 2 + 7] = 255
    assert node._on_point_object(request(node), Srv.Response()).success
    before = node.object_memory.recall('blue block')
    depth = np.full((H, W), 1.0, np.float32)
    depth[node.mask > 0] = 0.9
    depth[:, W // 2:W // 2 + 14] = 0.3
    r = node._on_point_object(request(node, depth=depth_msg(TAKEN, depth)), Srv.Response())
    assert not r.success and 'in front of the rest' in r.message and 'another side' in r.message
    assert node.object_memory.recall('blue block') is before


def test_a_finger_at_the_rim_does_not_change_the_size():
    """The mask's last column on a finger half way to the camera is left out."""
    node = _Node()
    want = node._on_point_object(request(node), Srv.Response()).size
    depth = np.full((H, W), 1.0, np.float32)
    depth[node.mask > 0] = 0.9
    depth[:, W // 2 + 19:] = 0.3
    r = node._on_point_object(request(node, depth=depth_msg(TAKEN, depth)), Srv.Response())
    assert r.success and r.size.z < 0.01
    assert r.size.x == pytest.approx(want.x, abs=0.03)
