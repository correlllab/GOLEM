#!/usr/bin/env python3
"""
Serve custom_ros_messages/srv/GeminiQuery on `gemini_query`: images and/or a prompt in, text out.

The node calls GEMINI_MODEL, or the request's own `model`, with the API key
from GEMINI_API_KEY (or GOOGLE_API_KEY), retrying up to GEMINI_MAX_RETRIES
times, under a general spatial-reasoning system prompt (SYSTEM_INSTRUCTION).
Gemini receives the request's `image`, then its `prompt`, then each of its
`images` after that image's caption (query_contents), so one call can compare
several frames at full resolution. No response MIME type is forced, so each
caller's prompt chooses the output format (plain text, JSON, coordinates).
"""
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from cv_bridge import CvBridge
from google import genai
from google.genai import types
from PIL import Image

from custom_ros_messages.srv import GeminiQuery

from model_server.model_logging import ModelLogger, declare_logging_params

GEMINI_MODEL = "gemini-robotics-er-2-preview"
GEMINI_MAX_RETRIES = 4
# ms per attempt (google-genai takes milliseconds). The SDK's default is no
# timeout, and a stalled socket then blocks generate_content() forever: a hang
# is not an exception, so the retry loop never runs. 210 s is just under
# golem_skills' 240 s GEMINI_TIMEOUT_SEC, so the first attempt gets the full
# budget; under a skill a retry would outlast the caller.
GEMINI_HTTP_TIMEOUT_MS = 210_000
# Robotics-ER's reasoning-token budget. Unset means dynamic (-1): the model
# picks a different amount of reasoning per request, and latency then ranges
# from seconds to over 170 s on the same detection. 0 disables reasoning, as
# Google's Robotics-ER docs do for detection, pointing and bounding boxes (this
# service's use), for the lowest, steadiest latency. Raise it (e.g. 1024) or
# set -1 only for a caller that needs complex spatial reasoning (counting,
# gauge reading).
GEMINI_THINKING_BUDGET = 0


# Task-agnostic system prompt of the shared service: it fixes output discipline
# (follow the caller's format; JSON only, without fences, when JSON is asked)
# and the coordinate convention (normalized 0-1000, y first,
# box_2d = [y1, x1, y2, x2]) that the callers' box parsers rely on, without
# forcing one output format on every caller.
SYSTEM_INSTRUCTION = """\
You are a precise visual-perception and spatial-reasoning assistant for a humanoid robot. \
You are given a camera image together with a question or instruction, \
and you answer strictly from what is visible in that image.

Follow these rules:
- Ground every answer in the image. Never invent objects, parts, or attributes \
that are not visible. If the requested thing is not present, say so plainly (or \
return an empty result in the requested format) instead of guessing a location.
- Obey the caller's requested output format EXACTLY. If the prompt asks for JSON, \
reply with only valid, parseable JSON — no markdown code fences, no comments, no \
trailing text. If it asks for a single value or word, return only that.
- Use the standard image-coordinate convention whenever coordinates are requested \
and the prompt does not specify another: values are normalized to 0-1000 over the \
image with the origin at the TOP-LEFT. A point is [y, x] (row first, then column). \
A bounding box is box_2d = [y_min, x_min, y_max, x_max] (top-left then \
bottom-right).
- Be decisive and literal. Prefer a best-guess answer over refusing or hedging; \
add no disclaimers, apologies, or explanations unless explicitly asked. When \
uncertain, still return your single most-likely answer (with a low confidence \
score if the requested format includes one).
- Keep responses minimal: return only what was asked for, and nothing else.
"""


def query_contents(image, prompt, images, captions):
    """
    Return the Gemini contents of one request: image, prompt, then each caption and image.

    `image` is a PIL image or None, `images` a list of PIL images and
    `captions` either empty or one string per image (an empty string sends no
    caption). Raises ValueError when `captions` has another length or the
    request holds nothing to send.
    """
    if captions and len(captions) != len(images):
        raise ValueError(
            f"image_captions has {len(captions)} entries for {len(images)} images; "
            "send none or one per image")
    contents = []
    if image is not None:
        contents.append(image)
    if prompt:
        contents.append(prompt)
    for i, extra in enumerate(images):
        if captions and captions[i]:
            contents.append(captions[i])
        contents.append(extra)
    if not contents:
        raise ValueError("provide an image and/or a prompt")
    return contents


def config_for_other_models(config):
    """
    Return `config` for a request naming a model other than GEMINI_MODEL.

    It keeps the system prompt, safety settings and temperature and drops the
    thinking budget, so that model thinks by its own default:
    GEMINI_THINKING_BUDGET is tuned for GEMINI_MODEL's box queries, and some
    models refuse a budget of 0.
    """
    return config.model_copy(update={"thinking_config": None})


def _wrap(text, width):
    """Wrap `text` to lines of at most `width` characters for the overlay caption."""
    import textwrap
    text = (text or "").replace("\n", " ")
    return textwrap.wrap(text, width) or [""]


def _extract_boxes(text):
    """
    Return the "box_2d" boxes of a Gemini JSON answer as [y1, x1, y2, x2] lists.

    Coordinates are normalized to 0-1000, y first. Strips ```json fences and
    accepts a bare object or an array; returns [] when there is none or the
    answer does not parse.
    """
    import json
    import re
    if not text:
        return []
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    payload = m.group(1) if m else text
    data = None
    try:
        data = json.loads(payload)
    except Exception:
        a, b = payload.find("["), payload.rfind("]")
        if 0 <= a < b:
            try:
                data = json.loads(payload[a:b + 1])
            except Exception:
                data = None
    if data is None:
        return []
    entries = data if isinstance(data, list) else [data]
    boxes = []
    for e in entries:
        if isinstance(e, dict) and "box_2d" in e:
            try:
                y1, x1, y2, x2 = (float(v) for v in e["box_2d"])
                boxes.append([y1, x1, y2, x2])
            except (ValueError, TypeError):
                continue
    return boxes


class GeminiServer(Node):
    """Serve gemini_query with the Gemini API."""

    def __init__(self):
        """Create the Gemini client and the service; raise RuntimeError without an API key."""
        super().__init__("gemini_server")
        self.bridge = CvBridge()
        log, viz, clear = declare_logging_params(self)
        self.logger = ModelLogger(self, 'gemini', 'model_server', __file__,
                                  log=log, visualize=viz, clear=clear)

        self.model = GEMINI_MODEL
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set — export it before running gemini_server "
                "(get a key at https://aistudio.google.com/apikey)")
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_HTTP_TIMEOUT_MS),
        )

        self.gen_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_ONLY_HIGH",
                ),
            ],
            temperature=0.1,
            thinking_config=types.ThinkingConfig(
                thinking_budget=GEMINI_THINKING_BUDGET),
        )
        self.override_config = config_for_other_models(self.gen_config)
        self.max_retries = GEMINI_MAX_RETRIES

        # calls are network-bound and stateless, so concurrent requests run in
        # parallel (reentrant group, multithreaded executor)
        self.srv = self.create_service(
            GeminiQuery, "gemini_query", self.query_callback,
            callback_group=ReentrantCallbackGroup(),
        )
        self.get_logger().info(f"gemini_server ready (model={self.model})")

    def query_callback(self, request, response):
        """
        Answer one GeminiQuery: send the image and/or prompt to Gemini, retrying on errors.

        Fails (success false, message set) on an undecodable image, an empty
        request, or GEMINI_MAX_RETRIES failed attempts.
        """
        t_start = time.monotonic()
        model = request.model or self.model
        config = self.gen_config if model == self.model else self.override_config
        rec = self.logger.start()
        rec.set(prompt=request.prompt, has_image=len(request.image.data) > 0,
                n_images=len(request.images), model=model)
        rec.save_text('prompt', request.prompt)

        has_image = len(request.image.data) > 0
        preview = (request.prompt or "")[:80].replace("\n", " ")
        self.get_logger().info(
            f"request received: image={has_image} images={len(request.images)} "
            f"prompt={preview!r} (model={model})")

        rgb = None
        extra = []
        try:
            if has_image:
                rgb = self.bridge.compressed_imgmsg_to_cv2(request.image, desired_encoding="rgb8")
                rec.save_image('input', rgb, rgb=True)
            for i, msg in enumerate(request.images):
                try:
                    extra_rgb = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="rgb8")
                except Exception as e:
                    raise ValueError(f"images[{i}]: {e}") from e
                extra.append(Image.fromarray(extra_rgb))
        except Exception as e:
            response.response = ""
            response.success = False
            response.message = f"failed to decode image: {e}"
            self.get_logger().error(
                f"{response.message} (after {time.monotonic() - t_start:.2f}s)")
            rec.finish(success=False, message=response.message)
            return response
        try:
            contents = query_contents(
                Image.fromarray(rgb) if rgb is not None else None, request.prompt,
                extra, list(request.image_captions))
        except ValueError as e:
            response.response = ""
            response.success = False
            response.message = str(e)
            self.get_logger().warn(response.message)
            rec.finish(success=False, message=response.message)
            return response

        # Each attempt's start and wait are logged: a call can take minutes, and
        # without the log a slow call looks like a hung one.
        errors = []
        while len(errors) < self.max_retries:
            attempt = len(errors) + 1
            self.get_logger().info(
                f"calling Gemini (attempt {attempt}/{self.max_retries}) — waiting "
                f"for response...")
            t_call = time.monotonic()
            try:
                raw = self.client.models.generate_content(
                    model=model, contents=contents, config=config,
                )
                wait = time.monotonic() - t_call
                response.response = raw.text or ""
                response.success = True
                response.message = "ok"
                rec.set(n_retries=len(errors), wait_sec=round(wait, 2))
                rec.save_text('response', response.response)
                boxes = _extract_boxes(response.response)
                if boxes:
                    rec.set(boxes=boxes)
                self._save_gemini_overlay(rec, rgb, request.prompt,
                                          response.response, boxes)
                rec.finish(success=True, message="ok")
                self.get_logger().info(
                    f"Gemini responded in {wait:.2f}s ({len(boxes)} box(es), "
                    f"{len(response.response)} chars); total "
                    f"{time.monotonic() - t_start:.2f}s")
                self.get_logger().info(f"Gemini response: {response.response}")
                return response
            except Exception as e:
                wait = time.monotonic() - t_call
                errors.append(str(e))
                self.get_logger().warn(
                    f"Gemini attempt {attempt} failed after {wait:.2f}s: {e}")

        response.response = ""
        response.success = False
        response.message = f"gemini failed after {len(errors)} tries: {errors}"
        rec.set(n_retries=len(errors), errors=errors)
        rec.finish(success=False, message=response.message)
        self.get_logger().error(
            f"Gemini failed after {len(errors)} tries / "
            f"{time.monotonic() - t_start:.2f}s")
        return response

    def _save_gemini_overlay(self, rec, rgb, prompt, answer, boxes=()):
        """
        Save the input image with the answer's boxes drawn and a prompt/answer caption.

        `boxes` are [y1, x1, y2, x2] normalized to 0-1000. Only with
        enable_visualization on and an image in the request.
        """
        if not self.logger.visualize or rgb is None:
            return
        try:
            import cv2
            import numpy as np
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            h, w = bgr.shape[:2]
            for y1, x1, y2, x2 in boxes:
                p1 = (int(x1 / 1000.0 * w), int(y1 / 1000.0 * h))
                p2 = (int(x2 / 1000.0 * w), int(y2 / 1000.0 * h))
                cv2.rectangle(bgr, p1, p2, (0, 255, 0), 2)
            lines = _wrap(f"Q: {prompt}", 70) + _wrap(f"A: {answer}", 70)
            banner = np.full((18 * len(lines) + 12, w, 3), 32, np.uint8)
            for i, ln in enumerate(lines):
                cv2.putText(banner, ln, (6, 18 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1, cv2.LINE_AA)
            out = np.vstack([bgr, banner])
            cv2.imwrite(rec.path('overlay', 'png'), out)
        except Exception as e:
            self.get_logger().warn(f'gemini overlay failed: {e}')


def RunGeminiServer(args=None):
    """Spin a GeminiServer on a MultiThreadedExecutor until interrupted."""
    rclpy.init(args=args)
    node = GeminiServer()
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
    RunGeminiServer()
