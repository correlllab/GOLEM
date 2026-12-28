"""Unit tests of graspgen_server's GPU lock timeout and gripper width lookup."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from custom_ros_messages.srv import GraspGen
from model_server import graspgen_server
from model_server.graspgen_server import GraspGenServer, _sampler_width
from model_server.model_logging import _NullCall


def test_sampler_width_checks_known_attributes_and_falls_back():
    """_sampler_width reads gripper width from known attributes or falls back to 0.08 m."""
    assert _sampler_width(SimpleNamespace(gripper_info=SimpleNamespace(width=0.11))) == 0.11
    assert _sampler_width(SimpleNamespace(gripper=SimpleNamespace(max_width=0.09))) == 0.09
    assert _sampler_width(SimpleNamespace(gripper_config={'maximum_aperture': 0.12})) == 0.12
    assert _sampler_width(SimpleNamespace()) == 0.08


def test_plan_cb_fails_when_model_lock_is_held(monkeypatch):
    """_plan_cb returns a busy failure when another thread holds the model lock past the timeout."""
    monkeypatch.setattr(graspgen_server, 'LOCK_ACQUIRE_TIMEOUT_SEC', 0.05)

    srv = object.__new__(GraspGenServer)
    srv._lock = threading.RLock()
    srv._cloud_pub = Mock()
    srv._scene_pub = Mock()
    srv.logger = SimpleNamespace(start=lambda: _NullCall(), visualize=False)
    srv.get_logger = lambda: Mock()

    pts = np.zeros((graspgen_server.MIN_OBJECT_POINTS, 3), dtype=np.float32)
    req = GraspGen.Request()
    req.object_cloud = point_cloud2.create_cloud_xyz32(Header(frame_id='pelvis'), pts)

    locked = threading.Event()
    release = threading.Event()

    def _hold_lock():
        """Hold the server's model lock until the test releases it."""
        with srv._lock:
            locked.set()
            release.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_lock)
    holder.start()
    try:
        assert locked.wait(timeout=2.0)
        resp = srv._plan_cb(req, GraspGen.Response())
    finally:
        release.set()
        holder.join(timeout=2.0)

    assert not resp.success
    assert 'busy' in resp.message.lower()
