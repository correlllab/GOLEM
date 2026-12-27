"""
Check LowerControlNode behind golem_safety's installed safety_node on a test domain.

Runs LowerControlNode (robot g1, sim, HOMIE) alongside a real golem_safety safety_node
subprocess on isolated prefixed topics and verifies startup, relay, heartbeat loss, estop
latching, and bad /lowstate fault handling.
"""

from contextlib import contextmanager
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
import time

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from geometry_msgs.msg import PoseStamped
from golem_control.lifecycle.policy_spec import load_policy_spec
from golem_control.lifecycle.supervisor import Phase, UPPER_KIND
from golem_control.model.profile import load_profile
from golem_control.ros.lower_node import LowerControlNode, make_executor
import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState
import yaml

pytest.importorskip('onnxruntime', reason='HOMIE runs on onnxruntime')

_SHELL_DOMAIN = int(os.environ.get('ROS_DOMAIN_ID') or 0)
TEST_DOMAIN = _SHELL_DOMAIN if _SHELL_DOMAIN > 1 else 97
NAMES = (
    '/lowstate',
    '/lowcmd',
    '/safety/lowcmd_lower_in',
    '/safety/lowcmd_upper_in',
    '/safety/heartbeat',
    '/left_grasp_frame_pose',
    '/elastic_band/toggle',
    '/cmd_vel',
    '/nav_cmd_vel',
    '/control/height',
    '/control/state',
    '/control/active_policy',
    '/control/confirm_engage',
)
PROFILE = load_profile('g1')
LEG_SLOTS = [int(slot) for slot in PROFILE.slots(PROFILE.legs)]
PREPOSE = np.array([load_policy_spec('g1', 'homie').default_pose[leg] for leg in PROFILE.legs])
SHOULDER = 15
STATE_PERIOD = 0.004
START_TIMEOUT = 15.0
LATE_S = 0.3
ALARMS = ('estop_command_written', 'input_quiet', 'state_quiet')
LOG_LINE = re.compile(r'^\[(DEBUG|INFO|WARN|ERROR|FATAL)\] \[([0-9.]+)\] \[[^\]]*\]: (.*)$')
_runs = itertools.count()


def _tilted(degrees: float) -> list[float]:
    """Return a pelvis quaternion (w, x, y, z) rolled by degrees about x."""
    half = math.radians(degrees) / 2.0
    return [math.cos(half), math.sin(half), 0.0, 0.0]


def _wait(condition, timeout: float) -> bool:
    """Poll condition until True or timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


class SafetyNode:
    """Run golem_safety's installed safety_node subprocess for robot g1."""

    def __init__(self, config: Path, heartbeat: str):
        """Start safety_node and collect stdout/stderr lines."""
        executable = (
            Path(get_package_prefix('golem_safety')) / 'lib' / 'golem_safety' / 'safety_node'
        )
        env = dict(os.environ, ROS_DOMAIN_ID=str(TEST_DOMAIN), RCUTILS_COLORIZED_OUTPUT='0')
        env.pop('RCUTILS_CONSOLE_OUTPUT_FORMAT', None)
        env.pop('RCUTILS_LOGGING_USE_STDOUT', None)
        self.lines: list[str] = []
        self.exit_code: int | None = None
        self.proc = subprocess.Popen(
            [
                str(executable),
                '--ros-args',
                '-p', 'robot:=g1',
                '-p', f'config:={config}',
                '-p', 'sim:=true',
                '-p', 'use_estop:=false',
                '-r', f'/safety/heartbeat:={heartbeat}',
            ],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        """Collect output lines until subprocess exits."""
        for line in self.proc.stdout:
            self.lines.append(line.rstrip('\n'))

    def output(self) -> str:
        """Return collected output."""
        return '\n'.join(self.lines)

    def events(self, names=None) -> list[dict]:
        """Return parsed JSON events logged by safety_node."""
        events = []
        for line in list(self.lines):
            match = LOG_LINE.match(line)
            if match and match.group(3).startswith('{'):
                event = json.loads(match.group(3))
                if names is None or event['event'] in names:
                    events.append(event)
        return events

    def wait_for(self, name: str, timeout: float = 15.0) -> None:
        """Wait until safety_node logs JSON event name."""
        deadline = time.monotonic() + timeout
        while not self.events((name,)):
            assert self.proc.poll() is None, f'safety_node exited:\n{self.output()}'
            assert time.monotonic() < deadline, f'no {name} within {timeout} s:\n{self.output()}'
            time.sleep(0.02)

    def stop(self) -> None:
        """Stop safety_node cleanly with SIGINT."""
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._reader.join(timeout=5.0)
        self.exit_code = self.proc.returncode


class FakeG1:
    """Stand in for G1 sensors, arm controller, band toggle, and command recorder."""

    def __init__(self, context, legs, quat):
        """Create publishers, subscribers, band service and timers."""
        self.node = rclpy.create_node('test_control_safety_g1', context=context)
        self.lock = threading.Lock()
        self.q = np.zeros(len(PROFILE.body_joints))
        self.q[LEG_SLOTS] = legs
        self.quat = list(quat)
        self.gyro = [0.0, 0.0, 0.0]
        self.arms = False
        self.arm_pose = False
        self.lowcmd = []
        self.lower = []
        self.beats = []
        self.toggle_calls = []
        self._resume = 0.0
        self._t0 = time.monotonic()
        self._arm_cmd = LowCmd()
        for slot in range(12, len(PROFILE.body_joints)):
            self._arm_cmd.motor_cmd[slot].mode = 1
            self._arm_cmd.motor_cmd[slot].kp = 60.0
            self._arm_cmd.motor_cmd[slot].kd = 1.5
        newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._state = self.node.create_publisher(LowState, '/lowstate', newest)
        self._upper = self.node.create_publisher(LowCmd, '/safety/lowcmd_upper_in', 1)
        self._arm_pose = self.node.create_publisher(PoseStamped, '/left_grasp_frame_pose', 10)
        self.node.create_subscription(
            LowCmd,
            '/lowcmd',
            lambda m: self.lowcmd.append((time.monotonic(), m)),
            QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.node.create_subscription(
            LowCmd,
            '/safety/lowcmd_lower_in',
            lambda m: self.lower.append((time.monotonic(), m)),
            10,
        )
        self.node.create_subscription(
            Bool,
            '/safety/heartbeat',
            lambda m: self.beats.append((time.monotonic(), m.data)),
            10,
        )
        self.node.create_service(Trigger, '/elastic_band/toggle', self._toggle)
        self.node.create_timer(STATE_PERIOD, self._publish_state)
        self.node.create_timer(0.01, self._publish_inputs)

    def set(self, quat=None, gyro=None, motor=None) -> None:
        """Update simulated IMU orientation, gyro, or one motor position."""
        with self.lock:
            if quat is not None:
                self.quat = list(quat)
            if gyro is not None:
                self.gyro = list(gyro)
            if motor is not None:
                self.q[motor[0]] = motor[1]

    def pause(self, seconds: float) -> None:
        """Suppress /lowstate publication for seconds."""
        with self.lock:
            self._resume = time.monotonic() + seconds

    def _publish_state(self) -> None:
        """Publish /lowstate unless paused."""
        now = time.monotonic()
        with self.lock:
            if now < self._resume:
                return
            msg = LowState()
            msg.tick = int((now - self._t0) * 1000.0) & 0xFFFFFFFF
            msg.mode_machine = PROFILE.mode_machine
            for slot, value in enumerate(self.q):
                msg.motor_state[slot].q = float(value)
            msg.imu_state.quaternion = [float(v) for v in self.quat]
            msg.imu_state.gyroscope = [float(v) for v in self.gyro]
        self._state.publish(msg)

    def _publish_inputs(self) -> None:
        """Publish arm commands and arm pose while enabled."""
        if self.arms:
            self._upper.publish(self._arm_cmd)
        if self.arm_pose:
            self._arm_pose.publish(PoseStamped())

    def _toggle(self, _request, response):
        """Record band toggle call and answer disabled."""
        self.toggle_calls.append(time.monotonic())
        response.success, response.message = True, 'disabled'
        return response


class TimedNode(LowerControlNode):
    """LowerControlNode recording timestamped log messages."""

    def __init__(self, records, **kwargs):
        """Keep records list then construct node."""
        self.records = records
        super().__init__(**kwargs)

    def _log(self, level: str, message: str) -> None:
        """Record then forward log line."""
        self.records.append((time.monotonic(), level, message))
        super()._log(level, message)


class Rig:
    """Container for safety_node, LowerControlNode, and FakeG1."""


@contextmanager
def _rig(legs=PREPOSE, quat=(1.0, 0.0, 0.0, 0.0), state_seconds=None):
    """Launch isolated safety_node, LowerControlNode, and FakeG1."""
    prefix = f'/test_golem_control_safety/run{next(_runs)}'
    share = Path(get_package_share_directory('golem_safety'))
    safety = yaml.safe_load((share / 'config' / 'g1' / 'sim_split.yaml').read_text())
    safety['logging']['enabled'] = False
    safety['topics'] = {key: prefix + name for key, name in safety['topics'].items()}
    if state_seconds is not None:
        safety['stale']['state_seconds'] = state_seconds
    remaps = [arg for name in NAMES for arg in ('-r', f'{name}:={prefix}{name}')]
    rig = Rig()
    rig.safety_config = safety
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / 'g1' / 'sim_split.yaml'
        config.parent.mkdir()
        config.write_text(yaml.safe_dump(safety))
        rig.safety = SafetyNode(config, prefix + '/safety/heartbeat')
        context = rclpy.Context()
        spinning = []
        try:
            rig.safety.wait_for('relay_started')
            rclpy.init(args=['--ros-args', *remaps], context=context, domain_id=TEST_DOMAIN)
            rig.node = TimedNode(
                [],
                context=context,
                parameter_overrides=[
                    Parameter('robot', value='g1'),
                    Parameter('config', value='sim'),
                    Parameter('policy', value='homie'),
                ],
            )
            rig.robot = FakeG1(context, legs, quat)
            robot_executor = SingleThreadedExecutor(context=context)
            robot_executor.add_node(rig.robot.node)
            for spun, executor in (
                (rig.node, make_executor(rig.node, context=context)),
                (rig.robot.node, robot_executor),
            ):
                thread = threading.Thread(target=executor.spin, daemon=True)
                thread.start()
                spinning.append((spun, executor, thread))
            yield rig
        finally:
            rig.safety.stop()
            for spun, executor, thread in spinning:
                executor.shutdown()
                thread.join(timeout=5.0)
                spun.destroy_node()
            if context.ok():
                rclpy.shutdown(context=context)


def _legs(msg: LowCmd) -> np.ndarray:
    """Return LowCmd leg targets in leg order."""
    return np.array([msg.motor_cmd[slot].q for slot in LEG_SLOTS])


def _is_off(motors) -> bool:
    """Return whether every motor in motors has mode 0 and zero fields."""
    return all(m.mode == 0 and m.q == m.dq == m.tau == m.kp == m.kd == 0.0 for m in motors)


def _has_gains(msg: LowCmd, kp: np.ndarray, kd: np.ndarray) -> bool:
    """Return whether every leg slot carries mode 1 and exact policy gains."""
    return all(
        msg.motor_cmd[slot].mode == 1
        and msg.motor_cmd[slot].kp == pytest.approx(kp[i])
        and msg.motor_cmd[slot].kd == pytest.approx(kd[i])
        for i, slot in enumerate(LEG_SLOTS)
    )


def _running(rig: Rig) -> None:
    """Enable arm liveness and wait until HOMIE is running."""
    rig.robot.arms = True
    rig.robot.arm_pose = True
    assert _wait(lambda: rig.node.supervisor.phase is Phase.RUNNING, START_TIMEOUT), (
        rig.node.supervisor.phase,
        rig.node.supervisor.wait_reason,
        rig.node.records[-5:],
    )


def test_g1_legs_start_behind_safety_node():
    """SAFETY: legs stay silent tilted, pre-pose upright, release band once, then run HOMIE."""
    legs = PREPOSE + np.linspace(-0.2, 0.2, len(LEG_SLOTS))
    with _rig(legs, quat=_tilted(40.0)) as rig:
        kp, kd = rig.node.runner.kp, rig.node.runner.kd
        assert _wait(lambda: len(rig.robot.beats) >= 10, 5.0), rig.safety.output()
        time.sleep(0.5)
        assert rig.robot.lower == []
        assert rig.node.supervisor.phase is Phase.WAITING

        rig.robot.set(quat=[1.0, 0.0, 0.0, 0.0])
        assert _wait(lambda: rig.node.supervisor.phase is Phase.HOLDING, START_TIMEOUT)
        assert rig.node.supervisor.wait_reason.startswith(UPPER_KIND)

        rig.robot.arms = True
        rig.robot.arm_pose = True
        assert _wait(lambda: rig.node.supervisor.phase is Phase.RUNNING, START_TIMEOUT)
        time.sleep(0.5)
        lower = list(rig.robot.lower)
        lowcmd = list(rig.robot.lowcmd)
        toggles = list(rig.robot.toggle_calls)
        assert rig.node.supervisor.fault is None
    assert rig.safety.exit_code == 0, rig.safety.output()
    assert len(toggles) == 1
    assert [e['source'] for e in rig.safety.events(('input_engaged',))] == [
        'split_mode_lower',
        'split_mode_upper',
    ]
    assert rig.safety.events(ALARMS) == []
    first = next(i for i, (_, m) in enumerate(lowcmd) if m.motor_cmd[LEG_SLOTS[0]].kp > 0.0)
    assert all(_is_off([m.motor_cmd[s] for s in LEG_SLOTS]) for _, m in lowcmd[:first])
    assert _has_gains(lower[-1][1], kp, kd)
    assert lowcmd[-1][1].motor_cmd[SHOULDER].kp == 60.0


@pytest.mark.parametrize('inject, reason', [
    (lambda rig: rig.safety.stop(), 'no /safety/heartbeat for '),
    (
        lambda rig: rig.robot.set(motor=(LEG_SLOTS[0], 3.5)),
        "golem_safety's /safety/heartbeat is false: its estop has latched",
    ),
], ids=['safety_stopped', 'estop_latched'])
def test_heartbeat_loss_stops_the_legs(inject, reason):
    """SAFETY: stopping safety_node or latching estop stops leg commands for good."""
    with _rig() as rig:
        _running(rig)
        time.sleep(0.3)
        inject(rig)
        assert _wait(lambda: rig.node.supervisor.phase is Phase.FAULTED, 3.0)
        fault = rig.node.supervisor.fault
    assert fault.startswith(reason), fault
    assert rig.safety.exit_code == 0, rig.safety.output()
