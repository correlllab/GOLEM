"""Unit tests of gemini_server's request contents and per-model generation config."""

import pytest
from google.genai import types
from PIL import Image

from model_server.gemini_server import config_for_other_models, query_contents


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


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
