"""Share ROS node utilities: pose conversions, robot parameter helper, and clean signal run()."""

import os
import signal
import sys
import threading
import warnings

from geometry_msgs.msg import Pose
from golem_safety.console import never_wait_for_terminal
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.logging import get_logger
from rclpy.signals import SignalHandlerOptions

from golem_control.model.profile import known_robots
from golem_control.sensors.rotations import quat_apply, quat_from_matrix

__all__ = ['matrix_to_pose', 'pose_to_matrix', 'robot_parameter', 'run']

EXIT_CALLBACK_TIMEOUT = 1.0
EXIT_JOIN_TIMEOUT = 0.5


def _project_to_so3(rotation: np.ndarray) -> np.ndarray:
    """Return nearest proper rotation matrix (SVD, det +1)."""
    u, _, vh = np.linalg.svd(rotation)
    projected = u @ vh
    if np.linalg.det(projected) < 0.0:
        u[:, -1] *= -1.0
        projected = u @ vh
    return projected


def pose_to_matrix(pose: Pose) -> np.ndarray:
    """Convert geometry_msgs/Pose to a 4x4 homogeneous transform matrix."""
    q = np.array([pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z],
                 dtype=np.float64)
    q = q / np.linalg.norm(q)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 0] = quat_apply(q, np.array([1.0, 0.0, 0.0]))
    matrix[:3, 1] = quat_apply(q, np.array([0.0, 1.0, 0.0]))
    matrix[:3, 2] = quat_apply(q, np.array([0.0, 0.0, 1.0]))
    matrix[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return matrix


def matrix_to_pose(matrix: np.ndarray) -> Pose:
    """Convert a 4x4 homogeneous transform matrix to geometry_msgs/Pose."""
    pose = Pose()
    translation = np.asarray(matrix[:3, 3], dtype=float)
    if not np.isfinite(translation).all():
        translation = np.zeros(3)
    pose.position.x = float(translation[0])
    pose.position.y = float(translation[1])
    pose.position.z = float(translation[2])
    rotation_matrix = np.asarray(matrix[:3, :3], dtype=float)

    if not np.isfinite(rotation_matrix).all():
        warnings.warn(
            'matrix_to_pose: rotation matrix contains non-finite values; '
            'falling back to identity rotation.',
            RuntimeWarning,
            stacklevel=2,
        )
        rotation_matrix = np.eye(3)
    else:
        ortho_err = np.linalg.norm(rotation_matrix.T @ rotation_matrix - np.eye(3), ord='fro')
        det = np.linalg.det(rotation_matrix)
        if ortho_err > 1e-6 or not np.isfinite(det) or det <= 0.0:
            rotation_matrix = _project_to_so3(rotation_matrix)

    q = quat_from_matrix(rotation_matrix)
    pose.orientation.w = float(q[0])
    pose.orientation.x = float(q[1])
    pose.orientation.y = float(q[2])
    pose.orientation.z = float(q[3])
    return pose


def robot_parameter(node) -> str:
    """Declare and return node's required 'robot' parameter."""
    robot = node.declare_parameter('robot', '').value
    if not robot:
        raise ValueError(
            'the robot parameter is required: '
            + ' or '.join(f'robot:={name}' for name in known_robots())
        )
    return robot


def _ignored(_signum, _frame) -> None:
    """Ignore a signal after shutdown begins."""


def _ignore_signals() -> None:
    """Install no-op SIGINT/SIGTERM handlers."""
    signal.signal(signal.SIGINT, _ignored)
    signal.signal(signal.SIGTERM, _ignored)


def _interrupt(_signum, _frame) -> None:
    """Raise KeyboardInterrupt once on first SIGINT/SIGTERM."""
    _ignore_signals()
    raise KeyboardInterrupt


def _spin(executor, errors: list) -> None:
    """Spin executor in background thread, recording unexpected exceptions."""
    try:
        executor.spin()
    except Exception as error:
        errors.append(error)


def run(name: str, make_node, args=None) -> None:
    """
    Spin a control node until SIGINT/SIGTERM, running node.shutdown() while context is alive.

    SAFETY: disables rclpy's default signal handlers so the final zero-gain shutdown
    command publishes before the ROS context closes.
    """
    never_wait_for_terminal()
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    logger = get_logger(name)
    executor = MultiThreadedExecutor()
    spin_errors: list = []
    spinner = threading.Thread(
        target=_spin, args=(executor, spin_errors), name='executor', daemon=True
    )
    node = None
    code = 0
    try:
        node = make_node()
        executor.add_node(node)
        spinner.start()
        node.start()
        while spinner.is_alive():
            spinner.join(0.5)
        logger.error(f'{name}: the executor stopped: {spin_errors!r}')
        code = 1
    except KeyboardInterrupt:
        pass
    except Exception as error:
        where = '' if node is None else f' ({node.summary})'
        logger.error(f'{name}{where} did not start: {error}')
        code = 1
    finally:
        _ignore_signals()
        if node is not None:
            try:
                node.shutdown()
            except Exception as error:
                logger.error(f'{name}: shutdown failed: {error!r}')
                code = 1
        executor.shutdown(timeout_sec=EXIT_CALLBACK_TIMEOUT)
        if spinner.is_alive():
            spinner.join(EXIT_JOIN_TIMEOUT)
        rclpy.try_shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
