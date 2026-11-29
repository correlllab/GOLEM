"""Provide a deterministic embedder for the tests: colours in, colour vectors out."""

import threading

import numpy as np

# word -> its vector; an image's vector is its mean RGB, so a red frame matches 'red'
COLOURS = {
    'red': (1.0, 0.0, 0.0),
    'green': (0.0, 1.0, 0.0),
    'blue': (0.0, 0.0, 1.0),
}


class FakeEmbedder:
    """Embed images as their mean RGB and texts by the first colour word they contain."""

    def __init__(self, fail_images=False, fail_texts=False):
        """Embed normally, or raise on images or texts when asked to."""
        self.fail_images = fail_images
        self.fail_texts = fail_texts
        self.image_calls = 0
        self.text_calls = []
        self._lock = threading.Lock()

    def embed_images(self, rgb_images):
        """Return one unit row per image: its mean RGB."""
        with self._lock:
            self.image_calls += 1
        if self.fail_images:
            raise RuntimeError('embedder down')
        rows = np.stack([np.asarray(img, np.float32).reshape(-1, 3).mean(axis=0) + 1e-3
                         for img in rgb_images])
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    def embed_texts(self, texts):
        """Return one unit row per text: its first colour word's vector, else grey."""
        with self._lock:
            self.text_calls.extend(texts)
        if self.fail_texts:
            raise RuntimeError('embedder down')
        rows = []
        for text in texts:
            vec = next((v for word, v in COLOURS.items() if word in text.lower()), (1.0, 1.0, 1.0))
            rows.append(vec)
        rows = np.asarray(rows, np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def frame(colour):
    """Return an 8x8 RGB frame filled with `colour` ('red', 'green' or 'blue')."""
    rgb = (np.asarray(COLOURS[colour]) * 255).astype(np.uint8)
    return np.tile(rgb, (8, 8, 1))
