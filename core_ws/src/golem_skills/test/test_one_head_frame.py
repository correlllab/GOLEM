"""Test that a head detection's mask and clouds come from one camera frame."""

from types import SimpleNamespace

from golem_skills.perception import MIN_GRASP_POINTS, Perception
from golem_skills.skills.grasp_detection import GraspDetection
import numpy as np
import pytest


class SwayingHead(GraspDetection, Perception):
    """Stand in for the skills node: a new head frame arrives at every segmentation."""

    def __init__(self):
        """Start at frame 0, with nothing segmented or lifted."""
        self.now, self.segmented, self.lifted = 0, [], []

    def head_frame(self):
        """Return the latest frame."""
        return SimpleNamespace(color=self.now, number=self.now)

    def latest_image(self):
        """Return the latest colour image."""
        return self.now

    def segment(self, text='', positive_boxes=None, negative_boxes=None, image=None,
                outer_gh=None):
        """Note the image the mask is made on, while the next frame arrives."""
        self.segmented.append(self.now if image is None else image)
        self.now += 1
        return SimpleNamespace(height=20, width=20, data=bytes([255] * 400))

    def frame_to_cloud(self, frame, mask, target_frame='pelvis', *_args, **_kwargs):
        """Note the frame a cloud is lifted from."""
        self.lifted.append(frame.number)
        return np.zeros((MIN_GRASP_POINTS, 3))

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
    cloud, scene, why = detect(head)
    assert why is None and cloud is not None and scene is not None
    assert head.segmented == [0] and head.lifted == [0, 0]


@pytest.mark.parametrize('detect', [
    lambda head: head.segment_object('block', None, GOAL),
    lambda head: head.detect_object_cloud('block', RUN, GOAL)])
def test_no_head_frame_is_a_failed_detection(detect):
    """Without a head frame nothing is segmented and the reason says so."""
    head = SwayingHead()
    head.head_frame = lambda: None
    assert detect(head) == (None, None, 'no head-camera frame')
    assert not head.segmented
