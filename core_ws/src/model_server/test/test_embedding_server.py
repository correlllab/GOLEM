"""Unit tests of embedding_server's request checks, model source and SigLIP output."""

import os
import tempfile
import types

import numpy as np
import pytest
import torch

from model_server import embedding_server
from model_server.embedding_server import (
    MAX_INPUTS_PER_REQUEST, SIGLIP_DIR, SIGLIP_MODEL, SigLIP, model_source, request_error)


def test_request_with_images_or_texts_is_accepted():
    """A request of only images or only texts, up to the limit, is accepted."""
    assert request_error(1, 0) is None
    assert request_error(0, MAX_INPUTS_PER_REQUEST) is None


def test_request_with_both_or_neither_is_refused():
    """A request with both images and texts, or with neither, is refused."""
    assert 'not both' in request_error(2, 1)
    assert 'at least one' in request_error(0, 0)


def test_request_over_the_limit_is_refused():
    """A request with more inputs than the limit is refused."""
    assert 'exceed' in request_error(MAX_INPUTS_PER_REQUEST + 1, 0)


def test_model_source_prefers_a_local_copy(monkeypatch):
    """The model loads from weights/<SIGLIP_DIR> when it holds a config, else from HuggingFace."""
    with tempfile.TemporaryDirectory() as weights:
        monkeypatch.setattr(embedding_server, '_WEIGHTS_DIR', weights)
        assert model_source() == SIGLIP_MODEL
        os.makedirs(os.path.join(weights, SIGLIP_DIR))
        open(os.path.join(weights, SIGLIP_DIR, 'config.json'), 'w').close()
        assert model_source() == os.path.join(weights, SIGLIP_DIR)


class _Inputs(dict):
    """Stand in for a processor's BatchEncoding."""

    def to(self, _device):
        """Return self, as BatchEncoding.to does."""
        return self


def _stub_siglip(pooled):
    """Return a SigLIP whose towers output `pooled` and whose processor records its arguments."""
    siglip = SigLIP.__new__(SigLIP)
    siglip.device = torch.device('cpu')
    calls = []

    def processor(**kwargs):
        """Record the processor arguments."""
        calls.append(kwargs)
        return _Inputs()

    def tower(**_inputs):
        """Return the fixed pooled output."""
        return types.SimpleNamespace(pooler_output=pooled)

    siglip.processor = processor
    siglip.model = types.SimpleNamespace(vision_model=tower, text_model=tower)
    return siglip, calls


def test_vectors_are_unit_rows_in_float32():
    """Image and text vectors come back as float32 rows of unit L2 norm."""
    siglip, _ = _stub_siglip(torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.float64))
    for vectors in (siglip.embed_images([np.zeros((4, 4, 3), np.uint8)] * 2),
                    siglip.embed_texts(['a', 'b'])):
        assert vectors.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
        np.testing.assert_allclose(vectors[0], [0.6, 0.8], rtol=1e-6)


def test_texts_are_padded_to_the_maximum_length():
    """Texts are tokenized with max-length padding and truncation, as SigLIP was trained."""
    siglip, calls = _stub_siglip(torch.ones((1, 2)))
    siglip.embed_texts(['a mug'])
    assert calls[-1]['padding'] == 'max_length'
    assert calls[-1]['truncation'] is True
    assert calls[-1]['text'] == ['a mug']


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
