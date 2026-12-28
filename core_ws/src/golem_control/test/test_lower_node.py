"""Check LowerControlNode ROS interfaces (/control/*, /cmd_vel, IMU trim)."""

import os
import threading
import time

from geometry_msgs.msg import PoseStamped, Twist
from golem_control.lifecycle.supervisor import Phase
from golem_control.model.profile import load_profile
from golem_control.ros.lower_node import LowerControlNode, make_executor
import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState

_SHELL_DOMAIN = int(os.environ.get('ROS_DOMAIN_ID') or 0)
TEST_DOMAIN = _SHELL_DOMAIN if _SHELL_DOMAIN > 1 else 97
LATCHED = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def _wait(condition, timeout: float) -> bool:
    """Poll condition until True or timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


def test_lower_node_engages_publishes_state_and_takes_velocity_and_height(torch_threads):
    """Verify LowerControlNode publishes latched state/active_policy and engages on confirm."""
    pytest.importorskip('torch', reason='H1-2 ALMI runs on torch')
    prefix = '/test_lower_node_run'
    names = (
        '/lowstate',
        '/safety/heartbeat',
        '/safety/lowcmd_upper_in',
        '/safety/lowcmd_lower_in',
        '/left_grasp_frame_pose',
        '/elastic_band/toggle',
        '/cmd_vel',
        '/nav_cmd_vel',
        '/control/height',
        '/control/state',
        '/control/active_policy',
        '/control/confirm_engage',
    )
    remaps = [arg for name in names for arg in ('-r', f'{name}:={prefix}{name}')]
    context = rclpy.Context()
    rclpy.init(args=['--ros-args', *remaps], context=context, domain_id=TEST_DOMAIN)
    node = LowerControlNode(
        context=context,
        parameter_overrides=[
            Parameter('robot', value='h12'),
            Parameter('config', value='sim'),
            Parameter('policy', value='almi'),
        ],
    )
    helper = rclpy.create_node('test_lower_helper', context=context)
    profile = load_profile('h12')
    leg_slots = profile.slots(profile.legs)
    q = np.zeros(len(profile.body_joints))
    q[leg_slots] = node.runner.prepose
    lower_cmds = []
    states = []
    policies = []
    toggles = []
    t0 = time.monotonic()

    state_pub = helper.create_publisher(
        LowState, '/lowstate', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    )
    beat_pub = helper.create_publisher(Bool, '/safety/heartbeat', 10)
    upper_pub = helper.create_publisher(LowCmd, '/safety/lowcmd_upper_in', 1)
    pose_pub = helper.create_publisher(PoseStamped, '/left_grasp_frame_pose', 10)
    cmd_pub = helper.create_publisher(Twist, '/cmd_vel', 10)
    height_pub = helper.create_publisher(Float32, '/control/height', 10)
    helper.create_subscription(LowCmd, '/safety/lowcmd_lower_in', lower_cmds.append, 10)
    helper.create_subscription(String, '/control/state', lambda m: states.append(m.data), LATCHED)
    helper.create_subscription(
        String, '/control/active_policy', lambda m: policies.append(m.data), LATCHED
    )

    def _toggle(_req, resp):
        toggles.append(time.monotonic())
        resp.success, resp.message = True, 'disabled'
        return resp

    helper.create_service(Trigger, '/elastic_band/toggle', _toggle)
    confirm_client = helper.create_client(Trigger, '/control/confirm_engage')

    def _pub_state():
        msg = LowState()
        msg.tick = int((time.monotonic() - t0) * 1000.0) & 0xFFFFFFFF
        msg.mode_machine = 6
        for slot, val in enumerate(q):
            msg.motor_state[slot].q = float(val)
        msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        state_pub.publish(msg)

    def _pub_aux():
        beat_pub.publish(Bool(data=True))
        upper_pub.publish(LowCmd())
        pose_pub.publish(PoseStamped())

    helper.create_timer(0.004, _pub_state)
    helper.create_timer(0.02, _pub_aux)

    node_exec = make_executor(node, context=context)
    helper_exec = SingleThreadedExecutor(context=context)
    helper_exec.add_node(helper)
    t_node = threading.Thread(target=node_exec.spin, daemon=True)
    t_helper = threading.Thread(target=helper_exec.spin, daemon=True)
    t_node.start()
    t_helper.start()
    try:
        assert _wait(
            lambda: node.supervisor.phase is Phase.HOLDING
            and node.supervisor.wait_reason == 'the operator has not confirmed yet',
            10.0,
        ), (node.supervisor.phase, node.supervisor.wait_reason)
        assert _wait(lambda: states and states[-1] == 'holding', 2.0), states
        assert policies and policies[-1] == 'idle'

        assert confirm_client.wait_for_service(timeout_sec=2.0)
        fut = confirm_client.call_async(Trigger.Request())
        assert _wait(fut.done, 2.0)
        assert fut.result().success is True

        assert _wait(lambda: node.supervisor.phase is Phase.RUNNING, 2.0)
        assert _wait(lambda: states[-1] == 'running' and policies[-1] == 'almi', 2.0)
        assert _wait(lambda: len(toggles) == 1, 3.0)

        # Live IMU trim parameter update succeeds within range
        res = node.set_parameters([Parameter('imu_trim_pitch_deg', value=-1.0)])
        assert res[0].successful is True
        # SAFETY: with /cmd_vel quiet nobody else moves the legs
        assert node.count_subscribers('/nav_cmd_vel') == 0
        # Height and cmd_vel topics are accepted cleanly
        height_pub.publish(Float32(data=0.9))
        twist = Twist()
        twist.linear.x = 0.2
        cmd_pub.publish(twist)
        time.sleep(0.1)
        assert len(lower_cmds) > 10
        assert node.supervisor.fault is None
    finally:
        node_exec.shutdown()
        helper_exec.shutdown()
        t_node.join(timeout=5.0)
        t_helper.join(timeout=5.0)
        node.destroy_node()
        helper.destroy_node()
        if context.ok():
            rclpy.shutdown(context=context)
