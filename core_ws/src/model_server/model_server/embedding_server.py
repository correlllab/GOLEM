#!/usr/bin/env python3
"""
Serve custom_ros_messages/srv/Embed on `embed`: images or texts in, unit vectors out.

The model is SigLIP (SIGLIP_MODEL), whose image and text towers were trained
into one space: the inner product of a text vector and an image vector is
their cosine similarity, so a text query ranks images with no detector or
labels. golem_object_memory indexes head-camera frames with the image vectors
and searches them with the text vectors.

An image vector is the vision tower's pooled output, a text vector the text
tower's, each L2-normalised, in float32. Texts are padded to the tokenizer's
maximum length: SigLIP's text tower was trained on fixed-length sequences and
gives degraded vectors under padding to the longest text in a batch.

ROS parameters:
  enable_logging, enable_visualization, clear_logs: model_logging
"""
import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from cv_bridge import CvBridge

from transformers import AutoModel, AutoProcessor

from custom_ros_messages.srv import Embed

from model_server.model_logging import ModelLogger, declare_logging_params

# HuggingFace id of the model: SigLIP base at 256 px, 768-d vectors.
# golem_object_memory's on-disk indexes hold vectors of this model; vectors of
# another model are not comparable with them.
SIGLIP_MODEL = "google/siglip-base-patch16-256"
# Local copy under the weights directory (weights/README.md); without it the
# model downloads from HuggingFace into the HF cache on first start.
SIGLIP_DIR = "siglip-base-patch16-256"
# Inputs one request may carry, to bound the GPU memory of one batch.
MAX_INPUTS_PER_REQUEST = 64

# The weights directory is the package's weights/, or MODEL_SERVER_WEIGHTS_DIR.
# realpath, not abspath: under `colcon build --symlink-install` this module is
# a symlink into the source tree, where weights/ is.
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
_WEIGHTS_DIR = os.environ.get("MODEL_SERVER_WEIGHTS_DIR",
                              os.path.join(_PKG_ROOT, "weights"))


def model_source():
    """Return the local SigLIP directory when it holds a model, else the HuggingFace id."""
    local = os.path.join(_WEIGHTS_DIR, SIGLIP_DIR)
    if os.path.isfile(os.path.join(local, "config.json")):
        return local
    return SIGLIP_MODEL


def request_error(n_images, n_texts):
    """Return why a request with `n_images` images and `n_texts` texts is refused, or None."""
    if n_images and n_texts:
        return "send images or texts, not both"
    if not n_images and not n_texts:
        return "send at least one image or text"
    n = n_images or n_texts
    if n > MAX_INPUTS_PER_REQUEST:
        return f"{n} inputs exceed the limit of {MAX_INPUTS_PER_REQUEST} per request"
    return None


class SigLIP:
    """Embed images and texts with SigLIP's two towers into one unit-norm space."""

    def __init__(self, source):
        """Load the processor and model from `source` (a directory or HF id) on CUDA when available."""
        self.device = (torch.device("cuda") if torch.cuda.is_available()
                       else torch.device("cpu"))
        self.processor = AutoProcessor.from_pretrained(source)
        self.model = AutoModel.from_pretrained(source).to(self.device).eval()
        # the width of the pooled outputs of both towers (768 for SigLIP base)
        self.dim = int(self.embed_texts([""]).shape[1])
        print(f"[SigLIP init] {source} ({self.dim}-d) on device {self.device}")

    @torch.no_grad()
    def embed_images(self, rgb_images):
        """Return an (N, dim) float32 array, one unit row per HxWx3 uint8 RGB image."""
        pil = [PILImage.fromarray(img).convert("RGB") for img in rgb_images]
        inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
        pooled = self.model.vision_model(**inputs).pooler_output
        return F.normalize(pooled, p=2, dim=-1).cpu().float().numpy()

    @torch.no_grad()
    def embed_texts(self, texts):
        """Return an (N, dim) float32 array, one unit row per text."""
        inputs = self.processor(text=list(texts), return_tensors="pt",
                                padding="max_length", truncation=True).to(self.device)
        pooled = self.model.text_model(**inputs).pooler_output
        return F.normalize(pooled, p=2, dim=-1).cpu().float().numpy()


# s a request waits for the model lock. A batch takes well under a second; a
# lock held far longer means a previous call has wedged (CUDA stall or OOM), and
# failing with a clear error beats queueing every later request behind it.
LOCK_ACQUIRE_TIMEOUT_SEC = 20.0


class EmbeddingServer(Node):
    """Serve embed with SigLIP."""

    def __init__(self):
        """Load SigLIP at startup, so weight and GPU errors surface then, and create the service."""
        super().__init__("embedding_server")
        self.bridge = CvBridge()
        log, viz, clear = declare_logging_params(self)
        self.logger = ModelLogger(self, 'embedding', 'model_server', __file__,
                                  log=log, visualize=viz, clear=clear)
        # the model is not safe to run from two threads at once
        self._lock = threading.Lock()
        self.source = model_source()
        self.get_logger().info(f"embedding_server loading {self.source} ...")
        self.siglip = SigLIP(self.source)
        self.srv = self.create_service(
            Embed, "embed", self.embed_callback,
            callback_group=ReentrantCallbackGroup(),
        )
        self.get_logger().info(f"embedding_server ready ({self.siglip.dim}-d)")

    def embed_callback(self, request, response):
        """Answer one Embed request; a bad request or a failed inference fails it."""
        rec = self.logger.start()
        n_images, n_texts = len(request.images), len(request.texts)
        rec.set(n_images=n_images, n_texts=n_texts)
        error = request_error(n_images, n_texts)
        if error:
            return self._fail(response, error, rec)

        rgb_images = []
        for i, image in enumerate(request.images):
            try:
                rgb_images.append(
                    self.bridge.compressed_imgmsg_to_cv2(image, desired_encoding="rgb8"))
            except Exception as e:
                return self._fail(response, f"failed to decode image {i}: {e}", rec)

        if not self._lock.acquire(timeout=LOCK_ACQUIRE_TIMEOUT_SEC):
            return self._fail(
                response,
                f"embedding model busy: lock held > {LOCK_ACQUIRE_TIMEOUT_SEC:.0f}s "
                "(prior inference wedged or GPU overloaded)", rec)
        started = time.monotonic()
        try:
            if rgb_images:
                vectors = self.siglip.embed_images(rgb_images)
            else:
                vectors = self.siglip.embed_texts(request.texts)
        except Exception as e:
            self.get_logger().error(f"SigLIP embed failed: {e}")
            return self._fail(response, f"embedding error: {e}", rec)
        finally:
            self._lock.release()
        elapsed_ms = (time.monotonic() - started) * 1000.0

        response.embeddings = np.ascontiguousarray(vectors, dtype=np.float32).ravel().tolist()
        response.dim = int(vectors.shape[1])
        response.model = SIGLIP_MODEL
        response.success = True
        response.message = "ok"
        rec.set(dim=response.dim, ms=round(elapsed_ms, 1))
        if n_texts:
            rec.save_text('texts', "\n".join(request.texts))
        self.get_logger().debug(
            f"embedded {n_images or n_texts} {'image' if n_images else 'text'}(s) "
            f"in {elapsed_ms:.1f} ms")
        rec.finish(success=True, message="ok")
        return response

    def _fail(self, response, msg, rec):
        """Fill `response` as a failure with `msg` and no vectors; return it."""
        response.embeddings = []
        response.dim = 0
        response.model = SIGLIP_MODEL
        response.success = False
        response.message = msg
        self.get_logger().warn(f"embed: {msg}")
        rec.finish(success=False, message=msg)
        return response


def RunEmbeddingServer(args=None):
    """Spin an EmbeddingServer on a MultiThreadedExecutor until interrupted."""
    rclpy.init(args=args)
    node = EmbeddingServer()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    RunEmbeddingServer()
