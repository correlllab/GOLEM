"""Test that a head detection's mask and clouds come from one camera frame."""

from types import SimpleNamespace

from golem_skills.hand_camera import HandCameraCache
from golem_skills.perception import MIN_GRASP_POINTS, Perception
from golem_skills.skills.grasp_detection import GraspDetection
import numpy as np
import pytest

from test_hand_camera import color_msg, depth_msg, flat, info_msg


class SwayingHead(GraspDetection, Perception):
    """Stand in for the skills node: a new head frame arrives at every segmentation."""

    def __init__(self):
        """Start at frame 0, with nothing segmented or lifted."""
        self.now, self.segmented, self.lifted = 0, [], []
        self.poses, self.carried = 0, []
        self.rows = slice(5, 15)
        self.depth, self.masks = np.full((20, 20), 0.8, np.float32), []

    def head_frame(self):
        """Return the latest frame."""
        info = SimpleNamespace(k=[40.0, 0.0, 10.0, 0.0, 40.0, 10.0, 0.0, 0.0, 1.0])
        return SimpleNamespace(color=self.now, number=self.now, depth=self.depth, info=info)

    def latest_image(self):
        """Return the latest colour image."""
        return self.now

    def segment(self, text='', positive_boxes=None, negative_boxes=None, image=None,
                outer_gh=None):
        """Note the image the mask is made on, while the next frame arrives."""
        self.segmented.append(self.now if image is None else image)
        self.now += 1
        mask = np.zeros((20, 20), np.uint8)
        mask[self.rows, 5:15] = 255
        return SimpleNamespace(height=20, width=20, data=mask.tobytes())

    def frame_to_cloud(self, frame, mask, target_frame='pelvis', *_args, now=None, **_kwargs):
        """Note the frame a cloud is lifted from and the pelvis pose it is carried to."""
        self.lifted.append(frame.number)
        self.masks.append(mask)
        self.carried.append(now)
        return np.zeros((MIN_GRASP_POINTS, 3))

    def _pelvis_in_world(self, when=None):
        """Return a new pose at every lookup, as the standing robot sways."""
        self.poses += 1
        return self.poses

    def _gemini_box(self, _obj, _run, _gh):
        """Return a box on the current frame."""
        return [1.0, 1.0, 9.0, 9.0]


GOAL = SimpleNamespace(is_cancel_requested=False)
RUN = SimpleNamespace(remaining=lambda: 10.0)


@pytest.mark.parametrize('detect', [
    lambda head: head.segment_object('block', None, GOAL),
    lambda head: head.detect_object_cloud('block', RUN, GOAL)])
def test_the_mask_and_both_clouds_are_of_one_frame(detect):
    """The object and scene are lifted from the frame the mask was made on, not a later one."""
    head = SwayingHead()
    cloud, scene, why, _, cut = detect(head)
    assert why is None and cloud is not None and scene is not None and cut == []
    assert head.segmented == [0] and head.lifted == [0, 0]


@pytest.mark.parametrize('detect', [
    lambda head: head.segment_object('block', None, GOAL),
    lambda head: head.detect_object_cloud('block', RUN, GOAL)])
def test_both_clouds_and_their_anchor_share_one_pelvis_pose(detect):
    """The object, the scene and the pose returned with them come from one pelvis lookup."""
    head = SwayingHead()
    _, _, _, seen_from, _ = detect(head)
    assert head.carried == [seen_from, seen_from] and head.poses == 1


def test_a_held_object_is_not_carried_with_the_world():
    """What the hand holds sways with the robot, so its cloud stays in its frame's pelvis."""
    head = SwayingHead()
    _, _, _, seen_from, _ = head.segment_object('block', None, GOAL, held=True)
    assert seen_from is None and head.carried == [None, None] and head.poses == 0


@pytest.mark.parametrize('detect', [
    lambda head: head.segment_object('block', None, GOAL),
    lambda head: head.detect_object_cloud('block', RUN, GOAL)])
def test_no_head_frame_is_a_failed_detection(detect):
    """Without a head frame nothing is segmented and the reason says so."""
    head = SwayingHead()
    head.head_frame = lambda: None
    assert detect(head) == (None, None, 'no head-camera frame', None, [])
    assert not head.segmented


def test_a_grasp_does_not_aim_at_what_the_pictures_edge_cuts():
    """A place or locate gets the part in view and is told; a grasp leaves it to a hand camera."""
    head = SwayingHead()
    head.detect_object = lambda *_a: None
    assert head.detect_whole('block', RUN, GOAL)[2] is None
    head.rows = slice(12, 20)
    cloud, _, why, _, cut = head.detect_object_cloud('block', RUN, GOAL)
    assert cloud is not None and why is None and cut == ['bottom']
    cloud, _, why, _, cut = head.detect_whole('block', RUN, GOAL)
    assert cloud is None and 'cut off at the bottom edge' in why


class HeadCamera(Perception):
    """Stand in for the skills node with only its head-camera callbacks."""

    def __init__(self):
        """Start with an empty head camera and a log."""
        self._head_cam, self.errors = HandCameraCache(depth_names_frame=True), []
        self._latest_image, self.t, self.limit, self.late = None, 100.0, 1.0, None

    def robot_now(self):
        """Return the fake robot time (s)."""
        return self.t

    def get_parameter(self, name):
        """Return the test's limit."""
        assert name == 'head_frame_max_age'
        return SimpleNamespace(value=self.limit)

    def _sleep_robot(self, seconds, _stop):
        """Advance the time; the late picture comes at its time."""
        self.t += seconds
        if self.late is not None and self.t >= self.late:
            self.late = None
            _picture(self, 9.0)

    def get_logger(self):
        """Return a logger that notes the errors."""
        return SimpleNamespace(error=self.errors.append)


def _picture(head, stamp):
    """Deliver one whole picture."""
    head._on_caminfo(info_msg())
    head._on_color_image(color_msg(stamp))
    head._on_depth_image(depth_msg(stamp, flat(0.5)))


@pytest.mark.parametrize('age, limit, used', [
    (0.9, 1.0, True), (1.1, 1.0, False), (60.0, 1.0, False), (60.0, 0.0, True)])
def test_a_silent_cameras_last_picture_is_not_used(age, limit, used):
    """SAFETY: only a picture that came within the limit is one; its stamp does not matter."""
    head = HeadCamera()
    head.limit = limit
    _picture(head, 1.0)
    head.t += age
    assert (head.latest_image() is not None) == used
    assert (head.head_frame() is not None) == used
    assert any('not used' in text for text in head.errors) != used


def test_a_late_picture_is_waited_for():
    """A gap in the stream costs a moment, not the detection."""
    head = HeadCamera()
    _picture(head, 1.0)
    head.t += 1.2
    head.late = head.t + 0.5
    assert head.head_frame().stamp == (9, 0) and not head.errors


def test_a_colour_image_is_never_paired_with_the_depth_before_it():
    """Between a new colour frame and its depth, the last whole pair is the head frame."""
    head = HeadCamera()
    head._on_caminfo(info_msg())
    head._on_color_image(color_msg(1.0))
    assert head.head_frame() is None and 'no aligned depth' in head.errors[0]
    depth = depth_msg(1.0, flat(0.5))
    depth.header.frame_id = 'head_depth_optical_frame'
    head._on_depth_image(depth)
    head._on_color_image(color_msg(1.068))
    frame = head.head_frame()
    assert frame.stamp == (1, 0) and frame.depth[0, 0] == pytest.approx(0.5)
    assert frame.frame_id == 'head_depth_optical_frame'
    head._on_depth_image(depth_msg(1.068, flat(0.6)))
    frame = head.head_frame()
    assert frame.stamp == (1, 68000000) and frame.depth[0, 0] == pytest.approx(0.6)
    assert head.latest_image().header.stamp.nanosec == 68000000


def test_a_head_sighting_leaves_what_is_behind_the_object_out():
    """The mask's last column shows the table: it is not lifted."""
    head = SwayingHead()
    head.depth[:, 14] = 1.0
    assert head.head_sighting('block', head.head_frame(), None, GOAL)[2] is None
    assert head.masks[0][5:15, 5:14].all() and not head.masks[0][:, 14].any()


def test_a_head_sighting_of_two_things_in_one_mask_says_so():
    """A finger over part of the object's mask gives no cloud, and the reason."""
    head = SwayingHead()
    head.depth[:, 7:12] = 0.2
    cloud, _, why, _, _ = head.head_sighting('block', head.head_frame(), None, GOAL)
    assert cloud is None and "'block'" in why and 'at another depth' in why
