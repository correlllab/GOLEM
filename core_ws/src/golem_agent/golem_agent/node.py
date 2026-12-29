"""
Give an agent the robot's data and its high-level controls.

AgentNode keeps the newest message of every data source (`latest`, `joints`, robot_pose) and
sends goals to the skills, the arm controller and Nav2 (send_goal) and requests to the hands,
the vision models and the memory (call). interfaces.py lists them all. It decides nothing and
moves nothing by itself: agent code does, or a terminal agent through the MCP server that the
node starts (mcp_server.py).

SAFETY: motion goes only through servers that keep their own checks, and only while
golem_safety's heartbeat is alive. The agent runs one motion goal at a time and cancels it when
the heartbeat stops or the node exits.

The service /agent/cancel_motion (std_srvs/Trigger) cancels that goal: success once nothing it
started is moving, else the message names what still ends. Call it again until then.

ROS parameters (launch/agent.launch.py describes each):
  robot, require_workspace, report_interval_sec, mcp, mcp_port, mcp_lease_sec
"""

import math
from pathlib import Path
import signal
import threading
import time

from ament_index_python.packages import get_package_prefix
from golem_control.model.profile import load_profile
from golem_slam.workspace import WorkspaceState
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, LookupException, TransformException, TransformListener

from .goals import GoalCall, Refused
from .interfaces import actions, ARMS, ROBOTS, services, streams

# a reader that falls behind gets the newest sample, never a queue of old ones
NEWEST_ONLY = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
LATCHED = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
# s of wall time without a beat that stops motion, as in golem_skills; the beat is 10 Hz
HEARTBEAT_TIMEOUT_SEC = 0.5
# s of wall time a workspace state holds: the node publishes at 10 Hz
WORKSPACE_MAX_AGE_SEC = 1.0
# s between looks at the heartbeat while a goal runs
WATCH_PERIOD_SEC = 0.05
# s of ROS time a transform for a picture that is newer than TF is waited for
TF_WAIT_SEC = 0.3
# s of wall time the exit waits for a canceled motion to end; a skill can need 10 s
EXIT_CANCEL_SEC = 12.0
# m, rad: the farthest one hand goal may be from where the hand is, golem_skills'
# DIRECT_GOAL_MAX_*. The controller goes straight there, as fast as the joints allow: a longer
# goal swings the arm hard enough to upset the balance
HAND_STEP_MAX_M = 0.10
HAND_STEP_MAX_RAD = 0.35
# s of wall time a measured hand pose (25 Hz), arm joint (100 Hz) or gripper state (10 Hz) holds
HAND_POSE_MAX_AGE_SEC = 0.5
# rad: how far an H1-2 arm joint may be from golem_control's 'home' for a direct Nav2 goal
HOME_JOINT_TOL = 0.12
# mm: a Magpie gripper between these openings may hold something, as golem_skills judges it
GRIPPER_SHUT_MM = 2.0
GRIPPER_OPEN_MM = 90.0
# the goals that drive Nav2 directly; the skills check the workspace themselves
NAV2_GOALS = ('navigate_to_pose', 'navigate_through_poses')


def pose_step(start, end):
    """Return the (m, rad) between two geometry_msgs Poses; inf for one that is not finite."""
    a, b = start.position, end.position
    p, q = start.orientation, end.orientation
    distance = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
    norm = math.hypot(p.x, p.y, p.z, p.w) * math.hypot(q.x, q.y, q.z, q.w)
    if not (math.isfinite(distance) and math.isfinite(norm) and norm > 0.0):
        return math.inf, math.inf
    dot = abs(p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w) / norm
    return distance, 2.0 * math.acos(min(1.0, dot))


class AgentNode(Node):
    """Hold the robot's data and send its goals and calls (the module docstring)."""

    def __init__(self, **kwargs):
        """
        Subscribe to the robot's data sources and create its clients.

        kwargs go to rclpy's Node. Raises ValueError for an unknown robot or a
        report_interval_sec that is not positive.
        """
        super().__init__('agent', **kwargs)
        self.robot = self.declare_parameter('robot', 'h12').value
        self._require_workspace = bool(self.declare_parameter('require_workspace', True).value)
        self._interval = float(self.declare_parameter('report_interval_sec', 5.0).value)
        if self.robot not in ROBOTS:
            raise ValueError(f'unknown robot {self.robot!r}; known: {list(ROBOTS)}')
        if self._interval <= 0.0:
            raise ValueError('report_interval_sec must be positive')

        # stream name -> its newest message, None before the first
        self.stream_table = streams(self.robot)
        self.latest = dict.fromkeys(self.stream_table)
        self._profile = load_profile(self.robot)
        # joint name -> (position rad, velocity rad/s or None). By name, as several nodes
        # publish /joint_states, each its own joints
        self.joints = {}
        self._joint_heard = {}
        # stream name -> monotonic s its newest message arrived
        self._heard = {}
        self._silent = None
        self._safety_latched = False
        self._motion = None
        self._motion_lock = threading.RLock()
        self._stopping = False

        for name, stream in self.stream_table.items():
            self.create_subscription(stream.kind, stream.topic, self._keeper(name),
                                     LATCHED if stream.latched else NEWEST_ONLY)
        self.create_subscription(JointState, '/joint_states', self._on_joints, 10)
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.action_table = actions(self.robot)
        self.service_table = services(self.robot)
        self._action_clients = {name: ActionClient(self, end.kind, end.name)
                                for name, end in self.action_table.items()}
        self._service_clients = {name: self.create_client(end.kind, end.name)
                                 for name, end in self.service_table.items()}

        self.create_service(Trigger, '/agent/cancel_motion', self._on_cancel_motion)

        # SAFETY: steady timers: the heartbeat watch must run while a sim's /clock stands still
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(WATCH_PERIOD_SEC, self._watch_heartbeat, clock=steady)
        self.create_timer(self._interval, self._report, clock=steady)
        self.get_logger().info(
            f'agent for {self.robot}: {len(self.stream_table)} streams, '
            f'{len(self.action_table)} actions, {len(self.service_table)} services')

    # --- data -------------------------------------------------------------------------------

    def _keeper(self, name):
        """Return the callback that keeps the newest message of stream `name`."""
        def keep(message):
            """Store one message."""
            self.latest[name] = message
            self._heard[name] = time.monotonic()
            # a false beat is final: golem_safety's estop latches until it is restarted
            if name == 'heartbeat' and not message.data:
                self._safety_latched = True

        return keep

    def _on_joints(self, message):
        """Keep each joint's position and velocity."""
        for i, name in enumerate(message.name):
            if i < len(message.position):
                self.joints[name] = (message.position[i], message.velocity[i]
                                     if i < len(message.velocity) else None)
                self._joint_heard[name] = time.monotonic()

    def age(self, name):
        """Return s of wall time since stream `name` last spoke, inf before its first message."""
        heard = self._heard.get(name)
        return float('inf') if heard is None else time.monotonic() - heard

    def since(self, stamp):
        """
        Return s of ROS time since `stamp` (builtin_interfaces Time), None for an empty one.

        A stamp later than now, from another computer's clock, counts as 0.
        """
        if stamp.sec == 0 and stamp.nanosec == 0:
            return None
        return max(0.0, (self.get_clock().now() - Time.from_msg(stamp)).nanoseconds * 1e-9)

    def robot_pose(self, frame='map'):
        """
        Return the newest TransformStamped of base_footprint in `frame`, or None without one.

        base_footprint is level on the floor under the robot: x forward, y left, m. `map` is
        corrected by SLAM and can jump; `odom` is smooth and drifts. Check header.stamp: TF
        keeps the last transform when its publisher stops.
        """
        try:
            return self._tf_buffer.lookup_transform(frame, 'base_footprint', Time())
        except TransformException:
            return None

    def frame_pose(self, frame, reference, stamp):
        """
        Return `frame`'s 4x4 pose in `reference` at `stamp` (builtin_interfaces Time).

        Waits up to TF_WAIT_SEC of ROS time for the transform; raises Refused without one.
        """
        try:
            found = self._tf_buffer.lookup_transform(
                reference, frame, Time.from_msg(stamp), Duration(seconds=TF_WAIT_SEC))
        except LookupException as error:
            raise Refused(f'TF knows no {frame} here') from error
        except TransformException as error:
            raise Refused(f'no pose at that time ({error})') from error
        t, q = found.transform.translation, found.transform.rotation
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        pose[:3, 3] = t.x, t.y, t.z
        return pose

    def available(self):
        """Return {action or service name: whether its server is up}."""
        ready = {name: client.server_is_ready() for name, client in self._action_clients.items()}
        ready.update((name, client.service_is_ready())
                     for name, client in self._service_clients.items())
        return ready

    # --- control ----------------------------------------------------------------------------

    def halt_reason(self):
        """Return why no motion goal may run now, or None."""
        if self._stopping:
            return 'the agent is exiting'
        if self._safety_latched:
            return 'golem_safety latched its estop; restart the agent once the robot runs again'
        silent = self.age('heartbeat')
        if silent > HEARTBEAT_TIMEOUT_SEC:
            return ('no safety heartbeat yet' if silent == float('inf')
                    else f'the safety heartbeat has been silent for {silent:.1f} s')
        return None

    def _workspace_reason(self):
        """Return why Nav2 may not be sent anywhere, or None."""
        if not self._require_workspace:
            return None
        if self.age('workspace') > WORKSPACE_MAX_AGE_SEC:
            return 'no workspace state: is golem_slam running?'
        state = WorkspaceState.from_json(self.latest['workspace'].data)
        return None if state.ready else f'no workspace to walk in: {state.reason}'

    def _arms_reason(self):
        """
        Return why the H1-2's arms keep Nav2 from driving, or None; the G1's never do.

        SAFETY: Nav2 keeps its outline off the walls, not the arms, and the outline fits them
        only at 'home' with empty hands. The skills that walk bring them there themselves.
        """
        if self.robot != 'h12':
            return None
        now = time.monotonic()
        profile = self._profile
        for name, home in zip(profile.enabled_joints, profile.named_configs['home']):
            if now - self._joint_heard.get(name, -math.inf) > HAND_POSE_MAX_AGE_SEC:
                return f'the arms are not measured: no fresh {name}'
            # not >, so that a NaN reading counts as off
            if not abs(self.joints[name][0] - home) <= HOME_JOINT_TOL:
                return (f"the arms are not at 'home' ({name}), where Nav2 allows for them; "
                        'the navigate and frontier_explore skills walk with the arms as they need')
        for arm in ARMS:
            if self.age(f'{arm}_gripper') > HAND_POSE_MAX_AGE_SEC:
                return f'the {arm} gripper is silent, so it may hold something'
            opening = self.latest[f'{arm}_gripper'].position
            if not (opening <= GRIPPER_SHUT_MM or opening >= GRIPPER_OPEN_MM):
                return f'the {arm} hand may hold something: open or close it fully first'
        return None

    def _hand_reason(self, goal):
        """Return why a /grasp_frame_target goal may not be sent, or None."""
        targets = {'left': goal.left, 'right': goal.right}
        targets = {arm: target for arm, target in targets.items() if target.header.frame_id}
        if not targets:
            return 'neither hand has a target'
        for arm, target in targets.items():
            # SAFETY: compared with the measured pose, which is in the pelvis frame
            if target.header.frame_id != 'pelvis':
                return f'the {arm} target must be in the pelvis frame'
            if self.age(f'{arm}_hand_pose') > HAND_POSE_MAX_AGE_SEC:
                return f'no fresh measured pose of the {arm} hand'
            distance, angle = pose_step(self.latest[f'{arm}_hand_pose'].pose, target.pose)
            if distance > HAND_STEP_MAX_M or angle > HAND_STEP_MAX_RAD:
                return (f'the {arm} target is {distance:.2f} m and {angle:.2f} rad away; at most '
                        f'{HAND_STEP_MAX_M} m and {HAND_STEP_MAX_RAD} rad at a time')
        return None

    def _motion_reason(self):
        """Return the motion goal that is still running, as a reason, or None."""
        if self._motion is not None:
            self._motion.drop_if_lost()
        if self._motion is None or self._motion.done():
            return None
        return f'{self._motion.name} is still running'

    def send_goal(self, name, goal):
        """
        Send `goal` to action `name` (interfaces.actions) and return its GoalCall at once.

        Raises KeyError for an unknown name and Refused, with the reason, when the goal may not
        be sent now. A goal type is self.action_table[name].kind.Goal.
        """
        end, client = self.action_table[name], self._action_clients[name]
        if not client.server_is_ready():
            raise Refused(f'{name}: no server on {end.name}')
        if not end.moves:
            return GoalCall(name, client, goal, self.get_logger())
        with self._motion_lock:
            reason = self.halt_reason() or self._motion_reason()
            if reason is None and name in NAV2_GOALS:
                reason = self._workspace_reason() or self._arms_reason()
            if reason is None and name == 'grasp_frame_target':
                reason = self._hand_reason(goal)
            if reason is not None:
                raise Refused(f'{name}: {reason}')
            self._motion = GoalCall(name, client, goal, self.get_logger())
            return self._motion

    def call(self, name, request):
        """
        Send `request` to service `name` (interfaces.services) and return its rclpy Future.

        Raises KeyError for an unknown name and Refused when no server is up, or when a hand
        would move under a motion goal that is using it.
        """
        end, client = self.service_table[name], self._service_clients[name]
        if not client.service_is_ready():
            raise Refused(f'{name}: no server on {end.name}')
        with self._motion_lock:
            reason = self._motion_reason() if end.moves else None
            if reason is not None:
                raise Refused(f'{name}: {reason}')
            return client.call_async(request)

    def cancel_motion(self):
        """Cancel the running motion goal, if any, and return its GoalCall or None."""
        with self._motion_lock:
            if self._motion is None or self._motion.done():
                return None
            self._motion.cancel()
            return self._motion

    def _on_cancel_motion(self, _request, response):
        """Cancel the running motion goal; succeed once none runs."""
        motion = self.cancel_motion()
        response.success = motion is None
        response.message = ('nothing the agent started is moving' if motion is None
                            else f'{motion.name} is being canceled')
        return response

    def _watch_heartbeat(self):
        """Cancel the running motion goal when motion must stop."""
        with self._motion_lock:
            if self._motion is None or self._motion.done():
                return
            reason = self.halt_reason()
            if reason is not None:
                self.get_logger().error(f'canceling {self._motion.name}: {reason}',
                                        throttle_duration_sec=1.0)
                self._motion.cancel()

    def stop(self):
        """Refuse further motion and cancel the running goal; return its GoalCall or None."""
        with self._motion_lock:
            self._stopping = True
            return self.cancel_motion()

    # --- report -----------------------------------------------------------------------------

    def silent_streams(self):
        """Return the steady streams not heard within the last report interval."""
        return [name for name, stream in self.stream_table.items()
                if stream.steady and self.age(name) > self._interval]

    def _report(self):
        """Say which steady streams are silent, whenever that changes."""
        silent = self.silent_streams()
        if silent == self._silent:
            return
        self._silent = silent
        if silent:
            self.get_logger().warn('nothing from ' + ', '.join(
                self.stream_table[name].topic for name in silent))
        else:
            self.get_logger().info('receiving every stream')


def start_mcp(node):
    """Start the MCP server the node's parameters ask for and return it, or None for mcp false."""
    if not node.declare_parameter('mcp', True).value:
        return None
    port = node.declare_parameter('mcp_port', 8765).value
    lease = float(node.declare_parameter('mcp_lease_sec', 30.0).value)
    # here, not at the top: the mcp package is needed only with the server
    from .mcp_server import McpServer
    from .tools import Toolbox
    # in the workspace, which outlives a container: <workspace>/install/golem_agent is the prefix
    workspace = Path(get_package_prefix('golem_agent')).parents[1]
    toolbox = Toolbox(node, lease, workspace / 'logs' / 'agent_feedback.md')
    server = McpServer(toolbox, port, node.context.get_domain_id())
    node.create_timer(0.5, toolbox.watch_lease, clock=Clock(clock_type=ClockType.STEADY_TIME))
    node.get_logger().info(f'MCP server on {server.url}')
    return server


def main(args=None):
    """Run the agent node until SIGINT or SIGTERM, then cancel its motion and exit."""
    # rclpy's own handlers would shut the context down at once: the cancel could not be sent
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    try:
        node = AgentNode()
        server = start_mcp(node)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.1)
        if server is not None:
            server.stop()
        motion = node.stop()
        end = time.monotonic() + EXIT_CANCEL_SEC
        while motion is not None and not motion.done() and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.1)
        if motion is not None and not motion.done():
            node.get_logger().error(f'{motion.name} did not confirm its cancel: '
                                    'the robot may still be moving')
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
