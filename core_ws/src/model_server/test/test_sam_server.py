"""Unit tests of sam_server's request handling on a stubbed SAM3; no GPU, no weights."""

import threading
from types import SimpleNamespace

from custom_ros_messages.srv import SamSegment
from cv_bridge import CvBridge
import numpy as np
import torch

from model_server.sam_server import SAM3, SamServer

# two like objects, pixel x1, y1, x2, y2; SAM3 is surer of the second
LEFT, RIGHT = (5, 10, 25, 30), (60, 10, 80, 30)


class _Processor:
    """Answer every prompt with both objects, in the tensor types SAM3 answers with."""

    def set_image(self, image):
        """Return an inference state that holds both masks, scored in bfloat16."""
        masks = torch.zeros((2, 1, image.height, image.width), dtype=torch.bool)
        for i, (x1, y1, x2, y2) in enumerate((LEFT, RIGHT)):
            masks[i, 0, y1:y2, x1:x2] = True
        return {'masks': masks, 'scores': torch.tensor([0.80, 0.85], dtype=torch.bfloat16)}

    def reset_all_prompts(self, state):
        """Keep the state."""

    def set_text_prompt(self, prompt, state):
        """Return the state: the text finds both."""
        return state

    def add_geometric_prompt(self, box, label, state):
        """Return the state: to SAM3 a box is an example, so it still finds both."""
        return state


def _ask(**prompt):
    """Return the response of a SamServer on the stub to a request with `prompt`."""
    sam = object.__new__(SAM3)
    sam.device, sam.processor = torch.device('cpu'), _Processor()
    record = SimpleNamespace(set=lambda **_: None, finish=lambda **_: None,
                             save_image=lambda *_, **__: None)
    log = SimpleNamespace(info=print, warn=print, error=print)
    server = SimpleNamespace(
        sam=sam, bridge=CvBridge(), _lock=threading.RLock(), get_logger=lambda: log,
        logger=SimpleNamespace(start=lambda: record, visualize=False),
        _save_sam_overlay=lambda *_: None)
    server._fail = lambda *a: SamServer._fail(server, *a)
    image = CvBridge().cv2_to_compressed_imgmsg(np.zeros((40, 100, 3), np.uint8))
    return SamServer.segment_callback(
        server, SamSegment.Request(image=image, **prompt), SamSegment.Response())


def _columns(response):
    """Return the first and last masked pixel column of a response."""
    mask = np.frombuffer(response.mask.data, np.uint8).reshape(40, 100)
    found = np.flatnonzero(mask.any(axis=0))
    return found[0], found[-1]


def test_a_box_picks_its_object_over_a_better_score():
    """The object in the box is the answer, and the only one that fits."""
    r = _ask(text='mug', positive_boxes=[float(v) for v in LEFT])
    assert r.success and r.alike == 1 and _columns(r) == (5, 24)


def test_a_name_alone_says_that_two_fit():
    """By name the better score is the answer, and the response says there are two."""
    r = _ask(text='mug')
    assert r.success and r.alike == 2 and _columns(r) == (60, 79)


def test_a_box_around_nothing_fails():
    """A box where neither object is gives no mask."""
    r = _ask(text='mug', positive_boxes=[35.0, 10.0, 50.0, 30.0])
    assert not r.success and 'fits' in r.message
