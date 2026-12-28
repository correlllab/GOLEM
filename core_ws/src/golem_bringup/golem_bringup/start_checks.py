"""
Say in the desktop's launch terminal what the skills would be missing on the real H1-2.

Every CHECK_SEC the node looks at:
- what drives the robot (the whole-body policy, the leg controller or neither, from their
  latched topics), and whether step_gait fits it;
- the map's publisher: another one means the robot's SLAM restarted (said once);
- the robot's clock against this computer's, from the stamps it puts on /joint_states;
- the arm planner's service;
- the rate of each camera's colour and aligned depth, counted on the camera_info published
  beside each image, which adds no load to the network, so an image lost on the way here
  still counts.

It logs a fault that starts, changes or clears once two looks in a row find one, and again
every REMIND_SEC while it lasts. What may be off on purpose (OFF: hand cameras that never
started, no controller) is named once. The node only prints: it stops nothing and commands
nothing.
"""

from collections import deque
import statistics
import time

from custom_ros_messages.srv import PlanArmTrajectory
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, JointState
from std_msgs.msg import String

# camera namespace -> its frames per second as cl_realsense's launch files set them
CAMERAS = {'head': 15.0, 'left_hand': 30.0, 'right_hand': 30.0}
# what is counted -> the camera_info topic under /realsense/<camera>/ beside it
STREAMS = {'colour': 'color/camera_info', 'aligned depth': 'aligned_depth_to_color/camera_info'}
PLAN_SERVICE = '/plan_arm_trajectory'
# latched by golem_control's locomotion nodes (/control/active_policy and /control/state)
POLICY_TOPIC = '/control/active_policy'
STATE_TOPIC = '/control/state'
WHOLE_BODY_NODE = 'whole_body_control_node'
LOWER_NODE = 'lower_control_node'

# the fault of what may be off on purpose, said once
OFF = 'off'
# the start of the fault of a map that replaced another, said once per map
NEW = 'new'

CHECK_SEC = 5.0       # s between looks, and the window a rate is counted over
REMIND_SEC = 60.0     # s until something still wrong is said again
START_SEC = 30.0      # s before anything missing is reported: the robot starts its hand
#                       cameras 15 s after the head's
MIN_RATE = 0.7        # fraction of a camera's rate below which it is too slow
MAX_CLOCK_SEC = 0.1   # s: a stamp this far off is more than the network's delay


def clock_report(delays):
    """
    Return (fault, text) for `delays`, s from a stamp of the robot to its arrival here.

    The fault is '' when the clocks agree. The delay holds the network's few milliseconds as
    well as the clocks' difference.
    """
    if not delays:
        return 'unknown', 'clock: not checked, nothing arrives on /joint_states'
    off = statistics.median(delays)
    if abs(off) <= MAX_CLOCK_SEC:
        return '', f'clock: the robot and this computer agree within {abs(off):.3f} s'
    side = 'ahead of' if off < 0 else 'behind'
    return side, (f"clock: the robot's is {abs(off):.2f} s {side} this computer's; the skills "
                  'then misjudge how old images and odometry are. Synchronise both with the '
                  "robot's launch stopped: a corrected clock can make a standing robot go limp")


def camera_report(camera, rates, driven=True, expected=True):
    """
    Return (fault, text) for a camera's measured `rates`, {stream name: frames per second}.

    The fault is '' when both keep their rate. When nothing publishes (`driven` false) it is
    'lost' for a camera that is `expected` to, otherwise OFF. A driver that runs without its
    camera publishes nothing either.
    """
    if not driven:
        return 'lost' if expected else OFF, (
            f'camera {camera}: nothing publishes, its driver is off or finds no camera')
    want = CAMERAS[camera]
    silent = [name for name, rate in rates.items() if rate == 0.0]
    slow = [f'{name} {rate:.0f}' for name, rate in rates.items()
            if 0.0 < rate < MIN_RATE * want]
    if not silent and not slow:
        return '', f'camera {camera}: its driver delivers colour and aligned depth'
    parts = ([f'no {" and no ".join(silent)}'] if silent else []) + (
        [f'only {", ".join(slow)} Hz of {want:.0f}'] if slow else [])
    fault = 'silent ' + ' '.join(silent) if silent else 'slow'
    return fault, f'camera {camera}: {"; ".join(parts)}'


def robot_report(whole_body, legs, step_gait):
    """
    Return (fault, text) for what drives the robot.

    `whole_body`: the policy its node announces ('' when unnamed) or None without that node;
    `legs`: whether the leg node runs; `step_gait`: golem_skills' choice of step settings.
    """
    if whole_body is not None and legs:
        return 'two', ('robot: the whole-body policy and the leg controller both run. Stop one: '
                       'they share the arm action and the command inputs')
    if whole_body is not None:
        text = f'robot: whole-body policy {whole_body or "without a name"}'
        if not step_gait:
            return 'almi steps', (f"{text}, but /skill/step uses the ALMI legs' settings; "
                                  'step_gait:=whole_body uses those measured in the sim')
        return '', text
    if legs:
        return '', 'robot: leg controller (golem_control)'
    return OFF, ('robot: no controller heard. Either it is not started yet '
                 '(start_position_verified:=true starts it) or the robot runs only sensors '
                 '(h12_real_slam)')


class StartChecks(Node):
    """Measure and report (module doc)."""

    def __init__(self, **kwargs):
        """Subscribe to the stamps and camera_infos and start looking every CHECK_SEC."""
        super().__init__('start_checks', **kwargs)
        self._started = self._looked = time.monotonic()
        self._delays = deque(maxlen=200)
        self._counts = {(camera, name): 0 for camera in CAMERAS for name in STREAMS}
        # the cameras that must publish: the head's, and each hand's once it has
        self._expected = {'head'}
        # what was said last of each item: (fault, monotonic s); and each one's last fault
        self._said = {}
        self._seen = {}
        self.create_subscription(JointState, '/joint_states', self._on_joints,
                                 qos_profile_sensor_data)
        for camera, name in self._counts:
            self.create_subscription(
                CameraInfo, f'/realsense/{camera}/{STREAMS[name]}',
                lambda _, key=(camera, name): self._count(key), qos_profile_sensor_data)
        self._planner = self.create_client(PlanArmTrajectory, PLAN_SERVICE)
        self._step_gait = self.declare_parameter('step_gait', '').value
        self._policy = ''
        self._state = ''
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, POLICY_TOPIC, self._on_policy, latched)
        self.create_subscription(String, STATE_TOPIC, self._on_state, latched)
        # the ids of every /map publisher so far, and how many came after the first
        self._map_ids, self._map_new = set(), 0
        self.create_timer(CHECK_SEC, self.look)

    def _on_joints(self, msg):
        """Keep how long ago, by this computer's clock, the robot stamped msg."""
        self._delays.append(
            (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9)

    def _on_policy(self, msg):
        """Keep the policy the locomotion controller announces."""
        self._policy = msg.data

    def _on_state(self, msg):
        """Keep the lifecycle state the locomotion controller announces."""
        self._state = msg.data

    def _map_report(self):
        """Return (fault, text) for the map; a new publisher's makes remembered positions wrong."""
        ids = {tuple(info.endpoint_gid) for info in self.get_publishers_info_by_topic('/map')}
        if self._map_ids and ids - self._map_ids:
            self._map_new += 1
        known, self._map_ids = bool(self._map_ids), self._map_ids | ids
        if not ids:
            return 'lost' if known else OFF, 'map: nothing publishes /map'
        if not self._map_new:
            return '', 'map: running'
        return f'{NEW} {self._map_new}', (
            'map: a new one, its SLAM restarted; object positions remembered before are '
            'wrong in it')

    def _count(self, key):
        """Count one frame of a camera's stream."""
        self._counts[key] += 1

    def reports(self):
        """Return {item: (fault, text)} since the last call, and start the counts again."""
        now = time.monotonic()
        window = max(now - self._looked, 1e-3)
        found = {'clock': clock_report(list(self._delays))}
        found['map'] = self._map_report()
        # A latched message outlives its publisher here, so the publisher is asked for.
        policy_pubs = self.get_publishers_info_by_topic(POLICY_TOPIC)
        state_pubs = self.get_publishers_info_by_topic(STATE_TOPIC)
        nodes = {info.node_name for info in policy_pubs} | {info.node_name for info in state_pubs}
        whole_body, legs = None, False
        if WHOLE_BODY_NODE in nodes or LOWER_NODE in nodes:
            if WHOLE_BODY_NODE in nodes:
                whole_body = self._policy if policy_pubs else ''
            legs = LOWER_NODE in nodes
        elif len(state_pubs) > 1 or len(policy_pubs) > 1:
            whole_body, legs = self._policy, True
        elif policy_pubs or state_pubs:
            if (self._policy and '/' in self._policy) or self._state in (
                'waiting_heartbeat', 'waiting_state', 'prepose', 'waiting_confirm', 'engaged'
            ) or (not self._policy and not self._state):
                whole_body = self._policy if policy_pubs else ''
            else:
                legs = True
        found['robot'] = robot_report(whole_body, legs, self._step_gait)
        ready = self._planner.service_is_ready()
        # golem_skills calls the arm planner for both the split and whole-body stacks
        missing = 'missing' if (whole_body is not None or legs) else OFF
        found['planner'] = ('', 'arm planner: running') if ready else (
            missing, f'arm planner: {PLAN_SERVICE} is not there; planned arm goals will be '
                     'refused. Start golem_ompl')
        for camera in CAMERAS:
            driven = any(self.count_publishers(f'/realsense/{camera}/{topic}')
                         for topic in STREAMS.values())
            if driven:
                self._expected.add(camera)
            found[camera] = camera_report(
                camera, {name: self._counts[camera, name] / window for name in STREAMS},
                driven, camera in self._expected)
        self._looked = now
        self._delays.clear()
        self._counts = dict.fromkeys(self._counts, 0)
        return found

    def look(self):
        """Log each item whose fault changed, and what is still wrong every REMIND_SEC."""
        now = time.monotonic()
        for item, (fault, text) in self.reports().items():
            before = self._seen.get(item)
            self._seen[item] = fault
            said, at = self._said.get(item, (None, None))
            # One look may err; two that find different faults still agree that there is one.
            if before is None or bool(before) != bool(fault):
                continue
            if fault and said is None and now - self._started < START_SEC:
                continue
            if fault == said and (fault in ('', OFF) or fault.startswith(NEW)):
                continue
            # A fault already said waits for REMIND_SEC, as does one that keeps changing.
            if said and fault and (fault == said or fault != before) and now - at < REMIND_SEC:
                continue
            self._said[item] = (fault, now)
            if fault:
                self.get_logger().warning(f'start check: {text}')
            else:
                self.get_logger().info(f'start check: {text}')


def main(args=None):
    """Run the node until interrupted."""
    rclpy.init(args=args)
    node = StartChecks()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
