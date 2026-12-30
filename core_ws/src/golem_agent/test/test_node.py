"""Test the agent node against fake sensors, action servers and services."""

import math
import os
import signal
import subprocess
import sys
import threading
import time

from builtin_interfaces.msg import Time
from custom_ros_messages.action import GraspFrameTarget, SkillRetrieveMemory, SkillStep
from geometry_msgs.msg import PoseStamped, TransformStamped
from golem_agent.goals import Refused
from golem_agent.node import AgentNode
from golem_control.model.profile import load_profile
from golem_slam.workspace import Workspace, WorkspaceState
from magpie_msgs.msg import GripperState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
import pytest
import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster
from unitree_hg.msg import LowState


def _until(done, timeout=10.0):
    """Wait up to `timeout` s for done(); return it."""
    end = time.monotonic() + timeout
    while not done() and time.monotonic() < end:
        time.sleep(0.01)
    return done()


class _Robot:
    """Beat like golem_safety and serve goals that run until released or canceled."""

    def __init__(self):
        """Start the servers and a 20 Hz heartbeat on their own executor thread."""
        self.node = rclpy.create_node('agent_test_robot')
        self.group = ReentrantCallbackGroup()
        self.beat = True               # what the heartbeat says; None: silent
        self.release = threading.Event()
        self.ended = []                # (action, 'succeeded' or 'canceled')
        self.accept_delay = 0.0
        self.started = []
        self._beats = self.node.create_publisher(Bool, '/safety/heartbeat', 10)
        self.node.create_timer(0.05, self._on_beat, callback_group=self.group)
        self.servers = [self.serve(SkillStep, '/skill/step'),
                        self.serve(SkillRetrieveMemory, '/skill/retrieve_memory'),
                        self.serve(GraspFrameTarget, '/grasp_frame_target'),
                        self.serve(NavigateToPose, '/navigate_to_pose')]
        self.gripper = self.node.create_service(
            Trigger, '/left/gripper/open', self._on_gripper, callback_group=self.group)
        self.executor = MultiThreadedExecutor(num_threads=8)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def _on_beat(self):
        """Publish one beat unless silent."""
        if self.beat is not None:
            self._beats.publish(Bool(data=self.beat))

    def _on_gripper(self, _request, response):
        """Answer one gripper call."""
        response.success = True
        return response

    def serve(self, kind, name):
        """Serve action `name`."""
        def accept(_goal):
            """Accept after accept_delay s."""
            time.sleep(self.accept_delay)
            return rclpy.action.GoalResponse.ACCEPT

        def run(handle):
            """Send feedback until released or canceled."""
            self.started.append(name)
            result = kind.Result()
            while not self.release.is_set():
                if handle.is_cancel_requested:
                    handle.canceled()
                    self.ended.append((name, 'canceled'))
                    return result
                handle.publish_feedback(kind.Feedback())
                time.sleep(0.02)
            handle.succeed()
            self.ended.append((name, 'succeeded'))
            return result

        return ActionServer(self.node, kind, name, run, goal_callback=accept,
                            cancel_callback=lambda _: CancelResponse.ACCEPT,
                            callback_group=self.group)


@pytest.fixture
def robot():
    """Yield a running fake robot."""
    rclpy.init()
    fake = _Robot()
    yield fake
    fake.release.set()
    fake.executor.shutdown()
    fake.thread.join(5.0)
    rclpy.try_shutdown()


@pytest.fixture
def make_agent(robot):
    """Yield a function that starts an AgentNode with parameters on its own thread."""
    started = []

    def make(**parameters):
        """Start an agent and wait until it hears the heartbeat and sees the servers."""
        agent = AgentNode(parameter_overrides=[
            Parameter(name, value=value) for name, value in parameters.items()])
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(agent)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        started.append((executor, thread))
        names = ('step', 'retrieve_memory', 'grasp_frame_target', 'navigate_to_pose',
                 'left_gripper_open')
        assert _until(lambda: all(agent.available().get(name) for name in names))
        assert robot.beat is not True or _until(lambda: agent.halt_reason() is None)
        return agent

    yield make
    for executor, thread in started:
        executor.shutdown()
        thread.join(5.0)


def test_holds_the_newest_data(robot, make_agent):
    """Streams, joints of two publishers, a map latched before the start and the pose arrive."""
    node = robot.node
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    grid = node.create_publisher(OccupancyGrid, '/map', latched)
    grid.publish(OccupancyGrid())
    agent = make_agent()
    assert agent.latest['low_state'] is None and agent.age('low_state') == float('inf')
    assert agent.robot_pose() is None
    sensors = [(node.create_publisher(type(message), topic, qos_profile_sensor_data), message)
               for topic, message in (
                   ('/lowstate', LowState(tick=7)), ('/Odometry', Odometry()),
                   ('/realsense/head/color/image_raw/compressed', CompressedImage()),
                   ('/realsense/left_hand/color/image_rect_raw/compressed', CompressedImage()))]
    joints = node.create_publisher(JointState, '/joint_states', 10)
    tf = TransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id, transform.child_frame_id = 'map', 'base_footprint'
    transform.transform.translation.x, transform.transform.rotation.w = 2.0, 1.0

    def arrived():
        """Publish everything once and return whether the agent has it all."""
        for publisher, message in sensors:
            publisher.publish(message)
        joints.publish(JointState(name=['knee'], position=[0.5], velocity=[0.1]))
        joints.publish(JointState(name=['finger'], position=[0.2]))
        transform.header.stamp = node.get_clock().now().to_msg()
        tf.sendTransform(transform)
        return (all(agent.latest[name] is not None for name in (
            'low_state', 'odometry', 'head_color', 'left_hand_color', 'map'))
            and len(agent.joints) == 2 and agent.robot_pose() is not None)

    assert _until(arrived)
    assert agent.latest['low_state'].tick == 7
    assert agent.joints == {'knee': (0.5, 0.1), 'finger': (0.2, None)}
    assert agent.robot_pose().transform.translation.x == 2.0
    assert agent.age('low_state') < 5.0
    assert 'low_state' not in agent.silent_streams()
    assert 'head_depth' in agent.silent_streams()


def test_knows_where_a_frame_was(robot, make_agent):
    """pose_at is the frame's pose in the odometry frame at a stamp, None where TF has none."""
    agent = make_agent()
    sent = TransformStamped()
    sent.header.frame_id, sent.child_frame_id = 'camera_init', 'pelvis'
    sent.header.stamp.sec = 5
    sent.transform.translation.x, sent.transform.rotation.x = 1.5, 1.0
    sent.transform.rotation.w = 0.0
    broadcaster = TransformBroadcaster(robot.node)

    def known():
        """Send the pose again and ask for it."""
        broadcaster.sendTransform(sent)
        return agent.pose_at('pelvis', sent.header.stamp) is not None

    assert _until(known)
    pose = agent.pose_at('pelvis', sent.header.stamp)
    assert pose.header.frame_id == 'camera_init' and pose.header.stamp.sec == 5
    assert pose.pose.position.x == 1.5 and pose.pose.orientation.x == 1.0
    assert agent.pose_at('pelvis', Time(sec=9)) is None


def test_runs_one_motion_at_a_time(robot, make_agent):
    """A motion holds off other motions and hand calls, not queries, until it succeeds."""
    agent = make_agent()
    step = agent.send_goal('step', SkillStep.Goal(dx=0.1))
    assert _until(lambda: step.feedback is not None)
    for refused in (lambda: agent.send_goal('grasp_frame_target',
                                            GraspFrameTarget.Goal()),
                    lambda: agent.call('left_gripper_open', Trigger.Request())):
        with pytest.raises(Refused, match='step is still running'):
            refused()
    query = agent.send_goal('retrieve_memory', SkillRetrieveMemory.Goal())
    robot.release.set()
    assert step.wait(5.0) and query.wait(5.0)
    assert step.succeeded and step.result is not None and not step.error
    opened = agent.call('left_gripper_open', Trigger.Request())
    assert _until(opened.done) and opened.result().success


def test_cancels_a_motion(robot, make_agent):
    """A cancel reaches the server, also when it was asked for before the acceptance."""
    agent = make_agent()
    for delay in (0.0, 0.5):
        robot.accept_delay = delay
        step = agent.send_goal('step', SkillStep.Goal())
        if not delay:
            assert _until(lambda: step.feedback is not None)
        assert agent.cancel_motion() is step
        assert step.wait(5.0) and not step.succeeded
    assert robot.ended == [('/skill/step', 'canceled')] * 2
    assert agent.cancel_motion() is None


def test_the_cancel_service_succeeds_once_nothing_moves(robot, make_agent):
    """/agent/cancel_motion cancels the running goal and says when it has ended."""
    agent = make_agent()
    client = robot.node.create_client(Trigger, '/agent/cancel_motion', callback_group=robot.group)
    assert client.wait_for_service(5.0)

    def cancel():
        """Return the service's answer."""
        future = client.call_async(Trigger.Request())
        assert _until(future.done)
        return future.result()

    assert cancel().success
    step = agent.send_goal('step', SkillStep.Goal())
    assert _until(lambda: robot.started)
    first = cancel()
    assert not first.success and 'step' in first.message
    assert _until(lambda: cancel().success) and step.done()
    assert robot.ended == [('/skill/step', 'canceled')]


def test_silent_heartbeat_cancels_and_refuses(robot, make_agent):
    """Without beats the running motion is canceled and none starts; beats allow it again."""
    agent = make_agent()
    step = agent.send_goal('step', SkillStep.Goal())
    assert _until(lambda: step.feedback is not None)
    robot.beat = None
    assert step.wait(5.0) and robot.ended == [('/skill/step', 'canceled')]
    with pytest.raises(Refused, match='silent'):
        agent.send_goal('step', SkillStep.Goal())
    robot.beat = True
    assert _until(lambda: agent.halt_reason() is None)


def test_false_heartbeat_is_final(robot, make_agent):
    """After one false beat no motion starts, though true beats follow."""
    agent = make_agent()
    robot.beat = False
    assert _until(lambda: agent.latest['heartbeat'].data is False)
    robot.beat = True
    assert _until(lambda: agent.latest['heartbeat'].data is True)
    with pytest.raises(Refused, match='latched'):
        agent.send_goal('step', SkillStep.Goal())
    assert robot.started == []


def test_refuses_what_it_must_not_send(robot, make_agent):
    """A missing server, an unplanned arm goal and a walk without a workspace are refused."""
    agent = make_agent()
    with pytest.raises(Refused, match='no server'):
        agent.send_goal('grasp', agent.action_table['grasp'].kind.Goal())
    with pytest.raises(Refused, match='no server'):
        agent.call('sam_segment', agent.service_table['sam_segment'].kind.Request())
    with pytest.raises(Refused, match='no workspace state'):
        agent.send_goal('navigate_to_pose', NavigateToPose.Goal())
    states = robot.node.create_publisher(String, '/workspace/state', 1)

    def say(state):
        """Publish `state` until the agent holds it."""
        def held():
            """Publish once and look."""
            states.publish(String(data=state.to_json()))
            latest = agent.latest['workspace']
            return latest is not None and latest.data == state.to_json()

        assert _until(held)

    say(WorkspaceState(False, 'not confirmed'))
    with pytest.raises(Refused, match='not confirmed'):
        agent.send_goal('navigate_to_pose', NavigateToPose.Goal())
    assert robot.started == []
    square = [[-3.0, -3.0], [3.0, -3.0], [3.0, 3.0], [-3.0, 3.0]]
    foot = [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]]
    say(WorkspaceState(True, '', Workspace(square, foot, 0.5)))
    robot.release.set()
    _hold_arms(robot, agent)
    assert agent.send_goal('navigate_to_pose', NavigateToPose.Goal()).wait(5.0)


def test_limits_a_hand_goal(robot, make_agent):
    """A hand goal runs only near the fresh measured pose, in the pelvis frame."""
    agent = make_agent()
    robot.release.set()

    def goal(x=0.3, frame='pelvis', w=1.0, z=0.0):
        """Return a left-hand goal at x (m)."""
        target = PoseStamped()
        target.header.frame_id, target.pose.position.x = frame, x
        target.pose.orientation.w, target.pose.orientation.z = w, z
        return GraspFrameTarget.Goal(left=target)

    def refusal(sent):
        """Return why `sent` is refused."""
        with pytest.raises(Refused) as refused:
            agent.send_goal('grasp_frame_target', sent)
        return str(refused.value)

    assert 'neither hand' in refusal(GraspFrameTarget.Goal())
    assert 'no fresh measured pose' in refusal(goal())
    poses = robot.node.create_publisher(PoseStamped, '/left_grasp_frame_pose', 10)
    robot.node.create_timer(0.04, lambda: poses.publish(goal().left),
                            callback_group=robot.group)
    assert _until(lambda: agent.age('left_hand_pose') < 0.3)
    assert 'pelvis frame' in refusal(goal(frame='map'))
    assert 'at most' in refusal(goal(x=0.45))
    assert 'at most' in refusal(goal(w=0.7, z=0.7))
    assert 'at most' in refusal(goal(x=math.nan))
    assert 'at most' in refusal(goal(w=0.0))
    assert robot.started == []
    sent = agent.send_goal('grasp_frame_target', goal(x=0.38))
    assert sent.wait(5.0) and sent.succeeded


def _hold_arms(robot, agent, opening=108.0, **off):
    """Publish the H1-2's arms at home but for `off` (rad), its grippers `opening` mm open."""
    profile = load_profile('h12')
    names = list(profile.enabled_joints)
    angles = dict(zip(names, map(float, profile.named_configs['home'])), **off)
    joints = robot.node.create_publisher(JointState, '/joint_states', 10)
    grippers = [robot.node.create_publisher(GripperState, f'/{arm}/gripper/state', 10)
                for arm in ('left', 'right')]

    def say():
        """Publish one round."""
        joints.publish(JointState(name=names, position=[angles[name] for name in names]))
        for gripper in grippers:
            gripper.publish(GripperState(position=opening))

    timer = robot.node.create_timer(0.05, say, callback_group=robot.group)
    assert _until(lambda: set(names) <= set(agent.joints)
                  and all(agent.age(f'{arm}_gripper') < 0.3 for arm in ('left', 'right')))
    return timer, angles


def test_drives_only_with_the_arms_home_and_empty(robot, make_agent):
    """A direct Nav2 goal needs fresh arm joints at home and grippers open or shut."""
    agent = make_agent(require_workspace=False)
    robot.release.set()

    def refusal():
        """Return why the drive is refused."""
        with pytest.raises(Refused) as refused:
            agent.send_goal('navigate_to_pose', NavigateToPose.Goal())
        return str(refused.value)

    assert 'not measured' in refusal()
    timer, angles = _hold_arms(robot, agent, opening=50.0)
    assert _until(lambda: agent.latest['left_gripper'].position == 50.0)
    assert 'may hold something' in refusal()
    for wrong in (0.3, math.nan):
        angles['left_elbow_joint'] = wrong
        assert _until(lambda: "not at 'home' (left_elbow_joint)" in refusal())
    timer.cancel()
    assert _until(lambda: 'not measured' in refusal())
    assert robot.started == []


def test_walks_without_a_workspace_when_told(robot, make_agent):
    """require_workspace false sends a Nav2 goal without a workspace state."""
    agent = make_agent(require_workspace=False)
    robot.release.set()
    _hold_arms(robot, agent)
    goal = agent.send_goal('navigate_to_pose', NavigateToPose.Goal())
    assert goal.wait(5.0) and goal.succeeded


@pytest.mark.parametrize('parameters', [{'robot': 'h1'}, {'report_interval_sec': 0.0}])
def test_refuses_bad_parameters(parameters):
    """An unknown robot or a zero report interval stops the node at the start."""
    rclpy.init()
    try:
        with pytest.raises(ValueError):
            AgentNode(parameter_overrides=[
                Parameter(name, value=value) for name, value in parameters.items()])
    finally:
        rclpy.try_shutdown()


# main() with a goal sent as soon as it may be
MOVING_AGENT = """
import threading, time
from custom_ros_messages.action import SkillStep
from golem_agent import node
class Moving(node.AgentNode):
    def __init__(self):
        super().__init__()
        threading.Thread(target=self.go, daemon=True).start()
    def go(self):
        while True:
            try:
                return self.send_goal('step', SkillStep.Goal())
            except node.Refused:
                time.sleep(0.05)
node.AgentNode = Moving
node.main()
"""


@pytest.mark.parametrize('number', [signal.SIGINT, signal.SIGTERM])
def test_exit_cancels_the_motion(robot, number):
    """A signal, even sent twice, cancels the running goal before a clean exit."""
    process = subprocess.Popen([sys.executable, '-c', MOVING_AGENT, '--ros-args',
                                '-p', 'mcp_port:=0'], env=os.environ,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert _until(lambda: robot.started, 20.0)
        process.send_signal(number)
        process.send_signal(number)
        output = process.communicate(timeout=10.0)[0]
    finally:
        process.kill()
    assert process.returncode == 0, output
    assert 'Traceback' not in output
    assert robot.ended == [('/skill/step', 'canceled')]
