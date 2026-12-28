"""Verify JointStatePublisher, UpperControlNode, WholeBodyControlNode, and Phase 2 launches."""

import copy
import importlib.util
import os
from pathlib import Path
import threading
import time

from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import PoseStamped
from golem_control.model.profile import load_profile
from golem_control.ros.joint_state_publisher import JointStatePublisher
from golem_control.ros.pose_stream import STREAM_FRAME
from golem_control.ros.upper_node import UpperControlNode
from golem_control.ros.whole_body_node import WholeBodyControlNode, make_executor
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
import numpy as np
import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState

_SHELL_DOMAIN = int(os.environ.get('ROS_DOMAIN_ID') or 0)
TEST_DOMAIN = _SHELL_DOMAIN if _SHELL_DOMAIN > 1 else 97
LAUNCH_DIR = Path(__file__).resolve().parents[1] / 'launch'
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


def test_joint_state_publisher_republishes_lowstate():
    """Verify JointStatePublisher republishes /lowstate positions onto /joint_states."""
    prefix = '/test_jsp_run'
    remaps = [
        '-r', f'/lowstate:={prefix}/lowstate',
        '-r', f'joint_states:={prefix}/joint_states',
    ]
    ctx = rclpy.Context()
    rclpy.init(args=['--ros-args', *remaps], context=ctx, domain_id=TEST_DOMAIN)
    jsp = JointStatePublisher(context=ctx, parameter_overrides=[Parameter('robot', value='h12')])
    helper = rclpy.create_node('test_jsp_helper', context=ctx)
    got = []
    pub = helper.create_publisher(
        LowState, '/lowstate', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    )
    helper.create_subscription(JointState, 'joint_states', got.append, 10)
    jsp.start()
    ex = MultiThreadedExecutor(num_threads=2, context=ctx)
    ex.add_node(jsp)
    ex.add_node(helper)
    t = threading.Thread(target=ex.spin, daemon=True)
    t.start()
    try:
        msg = LowState()
        msg.tick = 10
        msg.motor_state[13].q = 0.42
        for _ in range(5):
            pub.publish(msg)
            time.sleep(0.02)
        assert _wait(lambda: any(abs(m.position[13] - 0.42) < 1e-4 for m in got), 3.0)
        assert len(got[-1].name) == 27
    finally:
        jsp.shutdown()
        ex.shutdown()
        t.join(timeout=3.0)
        jsp.destroy_node()
        helper.destroy_node()
        if ctx.ok():
            rclpy.shutdown(context=ctx)


def test_upper_control_node_grasp_goal_and_zero_gain_shutdown():
    """Verify UpperControlNode reaches a grasp target and sends zero-gain command on shutdown."""
    prefix = '/test_upper_node_run'
    names = (
        '/lowstate',
        '/lowcmd',
        '/safety/lowcmd_upper_in',
        '/left_grasp_frame_pose',
        '/right_grasp_frame_pose',
        '/left_grasp_frame_stream',
        '/right_grasp_frame_stream',
        '/grasp_frame_target',
    )
    remaps = [arg for n in names for arg in ('-r', f'{n}:={prefix}{n}')]
    ctx = rclpy.Context()
    rclpy.init(args=['--ros-args', *remaps], context=ctx, domain_id=TEST_DOMAIN)
    profile = load_profile('h12')
    node = UpperControlNode(
        init=False,
        context=ctx,
        parameter_overrides=[
            Parameter('robot', value='h12'),
            Parameter('config', value='safety_split'),
        ],
    )
    helper = rclpy.create_node('test_upper_helper', context=ctx)
    q = np.zeros(27, dtype=np.float64)
    upper_cmds = []
    left_poses = []
    t0 = time.monotonic()

    state_pub = helper.create_publisher(
        LowState, '/lowstate', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    )
    relayed_pub = helper.create_publisher(
        LowCmd, '/lowcmd', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    )

    def _on_upper(msg: LowCmd):
        upper_cmds.append(msg)
        # Simulate perfect motor tracking + safety relay
        for slot in profile.upper_slots:
            if msg.motor_cmd[slot].mode == 1:
                q[slot] = msg.motor_cmd[slot].q
        relayed_pub.publish(msg)

    helper.create_subscription(LowCmd, '/safety/lowcmd_upper_in', _on_upper, 10)
    helper.create_subscription(PoseStamped, '/left_grasp_frame_pose', left_poses.append, 10)

    def _pub_state():
        msg = LowState()
        msg.tick = int((time.monotonic() - t0) * 1000.0) & 0xFFFFFFFF
        msg.mode_machine = 6
        for slot, val in enumerate(q):
            msg.motor_state[slot].q = float(val)
        msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        state_pub.publish(msg)

    helper.create_timer(0.005, _pub_state)
    ex = MultiThreadedExecutor(num_threads=4, context=ctx)
    ex.add_node(node)
    ex.add_node(helper)
    t = threading.Thread(target=ex.spin, daemon=True)
    t.start()
    try:
        node.start()
        assert _wait(lambda: len(left_poses) > 0, 5.0)
        client = ActionClient(helper, GraspFrameTarget, '/grasp_frame_target')
        assert client.wait_for_server(timeout_sec=5.0)

        # Send current measured left grasp pose -> must succeed as REACHED
        goal = GraspFrameTarget.Goal()
        goal.left = left_poses[-1]
        goal.timeout.sec = 3
        send_fut = client.send_goal_async(goal)
        assert _wait(send_fut.done, 3.0)
        gh = send_fut.result()
        assert gh.accepted
        res_fut = gh.get_result_async()
        assert _wait(res_fut.done, 5.0)
        assert res_fut.result().result.outcome == GraspFrameTarget.Result.REACHED

        # A streamed goal follows the poses that arrive while it runs, 3 cm up in 1 s
        start = copy.deepcopy(left_poses[-1])
        ticks = []

        def _stream():
            pose = copy.deepcopy(start)
            pose.header.stamp = helper.get_clock().now().to_msg()
            pose.pose.position.z += 0.03 * min(1.0, len(ticks) / 30.0)
            ticks.append(pose.pose.position.z)
            stream_pub.publish(pose)

        stream_pub = helper.create_publisher(PoseStamped, '/left_grasp_frame_stream', 1)
        goal.left = copy.deepcopy(start)
        goal.left.header.frame_id = STREAM_FRAME
        goal.left.pose.position.z += 0.03
        goal.timeout.sec = 10
        send_fut = client.send_goal_async(goal)
        assert _wait(send_fut.done, 3.0)
        timer = helper.create_timer(1.0 / 30.0, _stream)
        res_fut = send_fut.result().get_result_async()
        assert _wait(res_fut.done, 12.0)
        result = res_fut.result().result
        assert result.outcome == GraspFrameTarget.Result.REACHED, result.message
        assert len(ticks) >= 30, 'the goal ended before its stream did'
        assert _wait(lambda: abs(left_poses[-1].pose.position.z - ticks[-1]) < 0.003, 2.0)

        # The same goal without a stream fails and leaves the hand where it is
        helper.destroy_timer(timer)
        goal.left.pose.position.z += 0.03
        send_fut = client.send_goal_async(goal)
        assert _wait(send_fut.done, 3.0)
        res_fut = send_fut.result().get_result_async()
        assert _wait(res_fut.done, 5.0)
        assert res_fut.result().result.outcome == GraspFrameTarget.Result.FAILED
        assert abs(left_poses[-1].pose.position.z - ticks[-1]) < 0.003

        # Empty goal fails cleanly
        bad_fut = client.send_goal_async(GraspFrameTarget.Goal())
        assert _wait(bad_fut.done, 3.0)
        bad_res = bad_fut.result().get_result_async()
        assert _wait(bad_res.done, 3.0)
        assert bad_res.result().result.outcome == GraspFrameTarget.Result.FAILED

        # Shutdown sends zero-gain command on H1-2 upper slots
        node.shutdown()
        time.sleep(0.05)
        last = upper_cmds[-1]
        assert all(last.motor_cmd[s].mode == 0 and last.motor_cmd[s].kp == 0.0
                   for s in profile.upper_slots)
    finally:
        node.shutdown()
        ex.shutdown()
        t.join(timeout=3.0)
        node.destroy_node()
        helper.destroy_node()
        if ctx.ok():
            rclpy.shutdown(context=ctx)


def test_whole_body_node_engages_and_serves_grasp_action(torch_threads):
    """Verify WholeBodyControlNode engages on /control/confirm_engage and runs grasp action."""
    pytest.importorskip('torch', reason='WholeBodyControlNode runs TorchScript actors')
    prefix = '/test_wb_node_run'
    names = (
        '/lowstate',
        '/safety/heartbeat',
        '/safety/lowcmd_lower_in',
        '/safety/lowcmd_upper_in',
        '/left_grasp_frame_pose',
        '/right_grasp_frame_pose',
        '/grasp_frame_target',
        '/cmd_vel',
        '/nav_cmd_vel',
        '/control/state',
        '/control/active_policy',
        '/control/confirm_engage',
    )
    remaps = [arg for n in names for arg in ('-r', f'{n}:={prefix}{n}')]
    ctx = rclpy.Context()
    rclpy.init(args=['--ros-args', *remaps], context=ctx, domain_id=TEST_DOMAIN)
    node = WholeBodyControlNode(
        context=ctx,
        parameter_overrides=[
            Parameter('robot', value='h12'),
            Parameter('calibration_key', value='h12_sim'),
            Parameter('wait_for_confirm', value=True),
            Parameter('disable_elastic_band', value=False),
        ],
    )
    helper = rclpy.create_node('test_wb_helper', context=ctx)
    q = node._ctrl.default.copy()
    states = []
    policies = []
    poses = []
    t0 = time.monotonic()

    state_pub = helper.create_publisher(
        LowState, '/lowstate', QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    )
    beat_pub = helper.create_publisher(Bool, '/safety/heartbeat', 10)
    helper.create_subscription(String, '/control/state', lambda m: states.append(m.data), LATCHED)
    helper.create_subscription(
        String, '/control/active_policy', lambda m: policies.append(m.data), LATCHED
    )
    helper.create_subscription(PoseStamped, '/left_grasp_frame_pose', poses.append, 10)
    confirm = helper.create_client(Trigger, '/control/confirm_engage')

    def _pub_state():
        msg = LowState()
        msg.tick = int((time.monotonic() - t0) * 1000.0) & 0xFFFFFFFF
        msg.mode_machine = 6
        for slot, val in enumerate(q):
            msg.motor_state[slot].q = float(val)
        msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        state_pub.publish(msg)

    helper.create_timer(0.005, _pub_state)
    helper.create_timer(0.05, lambda: beat_pub.publish(Bool(data=True)))

    node_ex = make_executor(node, context=ctx)
    helper_ex = SingleThreadedExecutor(context=ctx)
    helper_ex.add_node(helper)
    t1 = threading.Thread(target=node_ex.spin, daemon=True)
    t2 = threading.Thread(target=helper_ex.spin, daemon=True)
    t1.start()
    t2.start()
    try:
        assert _wait(lambda: node.state_name == 'waiting_confirm', 8.0), (node.state_name, states)
        assert _wait(lambda: len(poses) > 0, 3.0)
        assert confirm.wait_for_service(timeout_sec=2.0)
        fut = confirm.call_async(Trigger.Request())
        assert _wait(fut.done, 2.0) and fut.result().success is True
        assert _wait(lambda: node.state_name == 'engaged', 2.0)
        assert _wait(
            lambda: policies and policies[-1] == 'PPO-2026-12-21_0347_PaperV3_100Hz/agent_124800',
            2.0,
        )

        # Send a grasp goal at current pose -> REACHED
        client = ActionClient(helper, GraspFrameTarget, '/grasp_frame_target')
        assert client.wait_for_server(timeout_sec=3.0)
        goal = GraspFrameTarget.Goal()
        goal.left = poses[-1]
        goal.timeout.sec = 3
        send_fut = client.send_goal_async(goal)
        assert _wait(send_fut.done, 3.0) and send_fut.result().accepted
        res_fut = send_fut.result().get_result_async()
        assert _wait(res_fut.done, 5.0)
        assert res_fut.result().result.outcome == GraspFrameTarget.Result.REACHED
    finally:
        node.shutdown()
        node_ex.shutdown()
        helper_ex.shutdown()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        node.destroy_node()
        helper.destroy_node()
        if ctx.ok():
            rclpy.shutdown(context=ctx)


def _run_launch(filename: str, **args):
    """Execute OpaqueFunctions in launch/<filename> with args over defaults."""
    spec = importlib.util.spec_from_file_location('launch_mod', LAUNCH_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    desc = mod.generate_launch_description()
    ctx = LaunchContext()
    for ent in desc.entities:
        if isinstance(ent, DeclareLaunchArgument) and ent.default_value is not None:
            ctx.launch_configurations[ent.name] = perform_substitutions(
                ctx, normalize_to_list_of_substitutions(ent.default_value)
            )
    ctx.launch_configurations.update(args)
    out = []
    for ent in desc.entities:
        if isinstance(ent, OpaqueFunction):
            out += ent.execute(ctx) or []
    return out


def test_phase2_launch_safety_checks(monkeypatch):
    """Verify upper_control and whole_body_control launches enforce pairing and hardware gates."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '97')
    with pytest.raises(RuntimeError, match='not starting upper_control_node'):
        _run_launch(
            'upper_control.launch.py',
            robot='h12',
            config='safety_full',
            safety_config='default_safety_split',
            sim='true',
        )
    assert len(
        _run_launch(
            'upper_control.launch.py',
            robot='h12',
            config='safety_split',
            safety_config='default_safety_split',
            sim='true',
        )
    ) == 1

    with pytest.raises(RuntimeError, match='start_position_verified:=true'):
        _run_launch('whole_body_control.launch.py', robot='h12', sim='false')
    monkeypatch.setenv('ROS_DOMAIN_ID', '0')
    with pytest.raises(RuntimeError, match='ROS domain 0'):
        _run_launch('whole_body_control.launch.py', robot='h12', sim='true')
