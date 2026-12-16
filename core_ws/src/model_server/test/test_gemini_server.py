"""Unit tests of gemini_server's request contents, pointing parser and per-model config."""

import pytest
from google.genai import types
from PIL import Image

from model_server.gemini_server import (
    config_for_other_models,
    extract_points,
    point_prompt,
    query_contents,
)


def _img(color):
    """Return a 2x2 PIL image of `color`."""
    return Image.new('RGB', (2, 2), color)


def test_image_and_prompt_keep_their_order():
    """A request without further images sends its image, then its prompt."""
    image = _img('red')
    assert query_contents(image, 'what is this?', [], []) == [image, 'what is this?']
    assert query_contents(None, 'hello', [], []) == ['hello']
    assert query_contents(image, '', [], []) == [image]


def test_further_images_follow_the_prompt_after_their_captions():
    """Each further image follows the prompt, after its caption."""
    first, second = _img('red'), _img('blue')
    contents = query_contents(None, 'rank these', [first, second],
                              ['Candidate 1 image:', 'Candidate 2 image:'])
    assert contents == ['rank these', 'Candidate 1 image:', first, 'Candidate 2 image:', second]


def test_empty_captions_send_no_text():
    """An empty caption list, or an empty caption, sends the image alone."""
    first, second = _img('red'), _img('blue')
    assert query_contents(None, 'p', [first, second], []) == ['p', first, second]
    assert query_contents(None, 'p', [first, second], ['', 'b:']) == ['p', first, 'b:', second]


def test_captions_of_another_length_are_refused():
    """Captions that are neither empty nor one per image are refused."""
    with pytest.raises(ValueError, match='one per image'):
        query_contents(None, 'p', [_img('red')], ['a', 'b'])


def test_an_empty_request_is_refused():
    """A request with no image, prompt or further images is refused."""
    with pytest.raises(ValueError, match='provide an image'):
        query_contents(None, '', [], [])


def test_other_models_keep_everything_but_the_thinking_budget():
    """Another model's config keeps the system prompt, safety and temperature, without a thinking budget."""
    base = types.GenerateContentConfig(
        system_instruction='rules',
        temperature=0.1,
        safety_settings=[types.SafetySetting(category='HARM_CATEGORY_DANGEROUS_CONTENT',
                                             threshold='BLOCK_ONLY_HIGH')],
        thinking_config=types.ThinkingConfig(thinking_budget=0))
    other = config_for_other_models(base)
    assert other.thinking_config is None
    assert other.system_instruction == 'rules'
    assert other.temperature == 0.1
    assert other.safety_settings == base.safety_settings
    assert base.thinking_config.thinking_budget == 0


def test_point_prompt_wraps_user_prompt_and_refuses_blank():
    """point_prompt wraps the instruction with [y, x] JSON rules and rejects blank prompts."""
    wrapped = point_prompt('  empty spot on the table  ')
    assert 'empty spot on the table' in wrapped
    assert '[y, x]' in wrapped
    assert '0-1000' in wrapped
    with pytest.raises(ValueError, match='non-empty'):
        point_prompt('   ')


def test_extract_points_converts_normalized_yx_to_pixel_xy():
    """Normalized [y, x] in 0-1000 converts to pixel (x, y) on a width x height image."""
    reply = (
        '[{"point": [250, 500], "label": "left spot"}, '
        '{"point": [750, 100], "label": "right"}]'
    )
    pts = extract_points(reply, width=640, height=480)
    assert len(pts) == 2
    assert pts[0][:2] == pytest.approx((320.0, 120.0))
    assert pts[0][2] == 'left spot'
    assert pts[1][:2] == pytest.approx((64.0, 360.0))
    assert pts[1][2] == 'right'


def test_extract_points_accepts_fenced_single_object_point_2d_and_bare_pairs():
    """Fenced JSON, single dicts, point_2d keys, and bare [y, x] pairs are accepted."""
    fenced = '```json\n{"point_2d": [500, 250]}\n```'
    assert extract_points(fenced, 800, 400) == [(200.0, 200.0, '')]
    assert extract_points('[[100, 200]]', 1000, 500) == [(200.0, 50.0, '')]


def test_extract_points_empty_array_returns_empty_list():
    """An explicit [] from Gemini (nothing visible) returns [] without error."""
    assert extract_points('[]', 640, 480) == []
    assert extract_points('```json\n[]\n```', 640, 480) == []


def test_extract_points_rejects_invalid_json_coords_or_dimensions():
    """Unparseable text, out-of-range-only points, and bad dimensions raise ValueError."""
    with pytest.raises(ValueError, match='positive'):
        extract_points('[]', 0, 480)
    with pytest.raises(ValueError, match='valid JSON'):
        extract_points('not json at all', 640, 480)
    with pytest.raises(ValueError, match='no valid'):
        extract_points('[{"point": [1500, -10]}]', 640, 480)


def test_point_callback_returns_pixel_points_and_validates_inputs():
    """point_callback decodes the image, calls Gemini, and returns geometry_msgs/Point pixels."""
    from types import SimpleNamespace
    import numpy as np
    from custom_ros_messages.srv import GeminiPoint
    from model_server.gemini_server import GeminiServer

    class _NoopRec:
        def set(self, **_kw):
            pass

        def save_text(self, *_args):
            pass

        def save_image(self, *_args, **_kw):
            pass

        def finish(self, **_kw):
            pass

    class _NoopLogger:
        visualize = False

        def start(self):
            return _NoopRec()

    class _RosLog:
        def info(self, *_a):
            pass

        def warn(self, *_a):
            pass

        def error(self, *_a):
            pass

    srv = object.__new__(GeminiServer)
    srv.model = 'default-model'
    srv.gen_config = object()
    srv.override_config = object()
    srv.max_retries = 1
    srv.logger = _NoopLogger()
    srv.get_logger = lambda: _RosLog()
    srv.bridge = SimpleNamespace(
        compressed_imgmsg_to_cv2=lambda _msg, desired_encoding='rgb8': np.zeros(
            (400, 800, 3), dtype=np.uint8)
    )
    called = {}

    def _fake_generate(model, contents, config):
        called['model'] = model
        called['contents'] = contents
        return '[{"point": [500, 250], "label": "table spot"}]', 0.1, []

    srv._generate_with_retries = _fake_generate

    # Missing image -> refused
    req = GeminiPoint.Request()
    req.prompt = 'empty table spot'
    resp = srv.point_callback(req, GeminiPoint.Response())
    assert not resp.success
    assert 'image' in resp.message

    # Missing prompt -> refused
    req = GeminiPoint.Request()
    req.image.data = [1, 2, 3]
    req.prompt = '   '
    resp = srv.point_callback(req, GeminiPoint.Response())
    assert not resp.success
    assert 'prompt' in resp.message

    # Valid request -> pixel Point(x=200.0, y=200.0, z=0.0)
    req = GeminiPoint.Request()
    req.image.data = [1, 2, 3]
    req.prompt = 'empty table spot'
    resp = srv.point_callback(req, GeminiPoint.Response())
    assert resp.success
    assert len(resp.points) == 1
    assert resp.points[0].x == pytest.approx(200.0)
    assert resp.points[0].y == pytest.approx(200.0)
    assert resp.points[0].z == 0.0
    assert list(resp.labels) == ['table spot']
    assert called['model'] == 'default-model'
    assert isinstance(called['contents'][0], Image.Image)
    assert 'empty table spot' in called['contents'][1]


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
