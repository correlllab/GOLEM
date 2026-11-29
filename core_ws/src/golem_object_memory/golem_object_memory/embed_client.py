"""
Embed images and texts through model_server's /embed, as ObjectMemory's embedder.

EmbedClient gives FrameIndex the embedder interface (embed_images, embed_texts) over the
custom_ros_messages/srv/Embed service. A call blocks its thread until the reply comes,
without spinning: the node's MultiThreadedExecutor delivers the reply on another thread,
so a call may come from the index's worker thread or from an executor callback.
"""

import threading
import time

import cv2
import numpy as np
from sensor_msgs.msg import CompressedImage

from custom_ros_messages.srv import Embed


def png_message(rgb) -> CompressedImage:
    """
    Encode an HxWx3 uint8 RGB array as a PNG CompressedImage.

    PNG is lossless, so the server embeds exactly the pixels the memory stored.
    """
    ok, buf = cv2.imencode('.png', cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError('PNG encoding failed')
    msg = CompressedImage()
    msg.format = 'png'
    msg.data = buf.tobytes()
    return msg


class EmbedClient:
    """Call /embed and return its vectors as (N, D) float32 arrays; raise on any failure."""

    def __init__(self, node, service='embed', timeout_sec=10.0, callback_group=None):
        """Create the service client on `node`; `timeout_sec` is s of wall time per call."""
        self._service = service
        self._timeout = float(timeout_sec)
        self._client = node.create_client(Embed, service, callback_group=callback_group)
        self._closed = threading.Event()
        self.model = ''    # the server's model id, from its last successful reply

    def ready(self) -> bool:
        """Return whether the service is available."""
        return self._client.service_is_ready()

    def close(self) -> None:
        """Make every call in flight and every later call raise at once."""
        self._closed.set()

    def embed_images(self, rgb_images) -> np.ndarray:
        """Return one unit row per HxWx3 uint8 RGB image."""
        request = Embed.Request()
        request.images = [png_message(img) for img in rgb_images]
        return self._call(request, len(request.images))

    def embed_texts(self, texts) -> np.ndarray:
        """Return one unit row per text."""
        request = Embed.Request()
        request.texts = [str(t) for t in texts]
        return self._call(request, len(request.texts))

    def _call(self, request, n) -> np.ndarray:
        """Send `request` for `n` inputs; return the (n, dim) vectors or raise RuntimeError."""
        if self._closed.is_set():
            raise RuntimeError('embed client is closed')
        if not self._client.service_is_ready():
            raise RuntimeError(f'{self._service} service not available')
        future = self._client.call_async(request)
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        deadline = time.monotonic() + self._timeout
        while not done.wait(0.1):
            if self._closed.is_set():
                raise RuntimeError('embed client is closed')
            if time.monotonic() > deadline:
                raise RuntimeError(f'{self._service} gave no reply in {self._timeout:.0f} s')
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f'{self._service} failed: '
                               f'{response.message if response else "no response"}')
        if response.dim == 0 or len(response.embeddings) != n * response.dim:
            raise RuntimeError(f'{self._service} returned {len(response.embeddings)} values '
                               f'for {n} inputs of width {response.dim}')
        self.model = response.model
        return np.asarray(response.embeddings, dtype=np.float32).reshape(n, response.dim)
