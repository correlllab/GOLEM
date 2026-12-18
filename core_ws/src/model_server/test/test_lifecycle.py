"""Check startup log retention and server teardown without loading any model."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from model_server import lifecycle
from model_server.model_logging import declare_logging_params, ModelLogger


def test_logs_survive_default_startup(tmp_path, monkeypatch):
    """Delete old logs only when explicitly requested, even with recording off."""
    monkeypatch.setenv('MODEL_LOG_DIR', str(tmp_path))
    node = Mock()
    node.declare_parameter.side_effect = lambda key, default: SimpleNamespace(value=default)
    previous = tmp_path / 'model' / 'calls.jsonl'
    previous.parent.mkdir()
    previous.write_text('previous')
    options = declare_logging_params(node)
    ModelLogger(node, 'model', 'model_server', __file__, *options)
    assert previous.read_text() == 'previous'
    ModelLogger(node, 'model', 'model_server', __file__, clear=True)
    assert not previous.exists()


def test_server_cleanup_on_spin_error(monkeypatch):
    """Release the executor, node and context in order and propagate the original error."""
    ros, executor, node = Mock(), Mock(), Mock()
    monkeypatch.setattr(lifecycle, 'rclpy', ros)
    monkeypatch.setattr(lifecycle, 'MultiThreadedExecutor', lambda: executor)
    executor.spin.side_effect = RuntimeError('spin failed')
    order = []
    executor.shutdown.side_effect = lambda: order.append('executor')
    node.destroy_node.side_effect = lambda: order.append('node')
    ros.try_shutdown.side_effect = lambda: order.append('ros')
    with pytest.raises(RuntimeError, match='spin failed'):
        lifecycle.spin_server(lambda: node)
    assert order == ['executor', 'node', 'ros']
