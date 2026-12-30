"""
Pass Nav2's commands on while the robot knows where it is, inside the operator's polygon.

Every start has no workspace. The operator makes a draft, in the map frame, from RViz's
"Publish Point" tool (/clicked_point) or by standing the robot on each corner
(~/save_corner), looks at it in RViz (/workspace/markers: the draft orange, the workspace in
force green, or red when it is in doubt) and confirms it (~/confirm). A loaded place's polygon
(polygon_file) is the first draft: the operator confirms it once the robot's scan fits the
loaded map.

A confirmed workspace bounds all of Nav2's driving, its operator goals included, through
two keepout masks (golem_slam.workspace), and the node cancels Nav2's goals when the
footprint comes nearer the edge than the stop margin. It does not bound what does not go
through Nav2: direct velocity commands, or steps. With no workspace Nav2 is unbounded, and
callers that need one (the skills' search) refuse to drive.

The planner takes no start past its own limit, where the guard still lets the robot stand.
While the robot stands there the planner's mask is open round it, towards the inside only.

A confirmed workspace is ready only once the planner's costmap shows its keepout, and while
/projected_map, the map both costmaps are made from, keeps coming.

SAFETY: every velocity of Nav2 goes through this node (cmd_vel_unchecked to cmd_vel_nav, the
velocity smoother's input), with or without a workspace: when the node dies, nothing drives
the legs. Nav2 itself never looks at the age of the robot's pose. Once the pose is older than
POSE_MAX_AGE, or a workspace stops the drive, zero goes on instead and Nav2's goals are
canceled; Nav2 is let through again only after its drive is over (DRIVE_OVER), so that the
robot does not walk off by itself when the lidar comes back.

SAFETY: a velocity of Nav2 that is no number goes on as zero, and after a few in a row Nav2's
controller is reset: MPPI does not come out of NaN by itself while it is asked for velocities.

SAFETY: the drive is stopped in the same way when no new /projected_map has come for map_max_age:
Nav2 itself plans on with the last one, however old.

SAFETY: it is stopped in the same way once the program that sent the drive no longer signs it
(golem_slam.drive_sign), dead or out of reach. Goals from RViz are never signed and not held to it.

SAFETY: FAST-LIO can leave the robot with fresh stamps (golem_slam.odometry_watch). Once it has,
the pose and the map made with it are not trusted: the drive is stopped in the same way, and none
is let through until the operator calls ~/confirm, with or without a workspace.

SAFETY: a jump of map -> odom (SLAM correcting the map under the robot) can leave the
polygon wrong against the room. The node then cancels Nav2's goals and is no longer ready
until the operator confirms again; the masks stay in force meanwhile. Smaller corrections
move the robot's estimate and not the polygon, which is fixed to the map as the walls are.

Services (std_srvs/Trigger): ~/save_corner, ~/undo (the draft's last point), ~/clear_draft,
~/confirm (the draft, or again the workspace in force; with neither, only that the robot is
where the map shows it after the odometry had left it), ~/clear (no workspace: Nav2 is
unbounded). golem_slam.places_node saves the workspace in force with its map.
Publishes /workspace/state (std_msgs/String, WorkspaceState's JSON) at `rate`: a reader
treats a state it has not heard for a second as not ready.

SAFETY: the local costmap's outline (golem_slam.dynamic_footprint, which takes in the arms and
what the hands hold) must be known now and reach no farther than reach_max, up to which the
costmap looks at it. And no drive starts with an arm over something mapped: Nav2 clears its
costmaps under the whole outline, the strip between the body and the hand included, and would
walk the legs into the counter the hand is over.

ROS parameters: polygon_file (path, '' for none), confirmed (true confirms the file at the
start; refused without use_sim_time), footprint (Nav2's string form, m), stop_margin (m),
max_speed (m/s, of Nav2's velocity ahead and to the side together; its own limits are per axis),
reach_max (m from base_frame's origin), arms_tucked (the outline with the arms drawn in by
/skill/tuck_arms, Nav2's string form, m, or '' where there is none), resolution (m, the masks'
cells), rate (Hz),
jump_distance (m), jump_angle (rad), map_timeout (s without /projected_map after which nothing
is confirmed or ready), map_max_age (s without a new one after which Nav2's drive is stopped),
base_frame.
"""
from array import array
import math
import os
import time

import numpy as np
from scipy import ndimage
import rclpy
from action_msgs.msg import GoalStatusArray
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Point, PointStamped, Polygon, Twist
from nav2_msgs.msg import CostmapFilterInfo
from nav_msgs.msg import OccupancyGrid, Path
from rcl_interfaces.msg import Parameter
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from unique_identifier_msgs.msg import UUID
from visualization_msgs.msg import Marker, MarkerArray
import yaml

from golem_slam.drive_sign import SIGN_TOPIC, SIGNED_ACTIONS, SignedDrives
from golem_slam.dynamic_footprint import convex_hull, OUTLINE_TOPIC, parse_polygon
from golem_slam.odometry_watch import OdometryWatch
from golem_slam.workspace import (
    BUFFER, contains, edge_distance, FORBIDDEN, MASK_BORDER, NO_SAY, polygon_error,
    START_RADIUS, Workspace, WorkspaceState)

MAP_FRAME = 'map'
STATE_TOPIC = '/workspace/state'
# nav2.yaml's static_layer.map_topic
MAP_TOPIC = '/projected_map'
PLANNER_COSTMAP = '/global_costmap/costmap'
# the costmaps the masks go to: nav2.yaml's keepout_filter.filter_info_topic is
# /workspace/<costmap>_keepout_info
COSTMAPS = ('global', 'local')
# SAFETY: the least cells of the planner's mask per side. On a new mask Nav2's KeepoutFilter
# refreshes the costmap from the costmap's own corner over as many cells as the mask has, not
# where the mask lies, and the global costmap refreshes the rest only with its next map: a
# smaller mask can leave a new polygon out of the planner, or an old one in it
MASK_CELLS = 1000
# the Nav2 actions that drive the base; canceling an unknown one does nothing
NAV2_ACTIONS = ('navigate_to_pose', 'navigate_through_poses', 'follow_path', 'backup', 'spin',
                'drive_on_heading')
# s: a robot pose older than this is not known
POSE_MAX_AGE = 0.5
# s a stamp may lie ahead of the clock; further ahead, the clock was set back
CLOCK_SLACK = 0.1
# s without a moving command after which a stopped drive of Nav2 is over
DRIVE_OVER = 1.0
# Nav2's commands in a row that are no number before its controller is reset, and the wall s
# between two resets; a parameter of the controller, any of which resets it when it is set
INVALID_IN_A_ROW = 3
RESET_PERIOD = 0.5
RESET_NODE, RESET_PARAMETER = '/controller_server', 'FollowPath.reset_period'
# s of wall time after a stopped drive its reason is still told, for those who sent the drive
STOPPED_SEC = 3.0
# s after which the local costmap's outline is old; it comes several times a second
OUTLINE_MAX_AGE = 2.5
# cost from which a cell of the map is occupied: Nav2's lethal_cost_threshold for the raw map
OCCUPIED = 65
# Nav2's path, and wall s after which the last one says nothing of the drive under way
PATH_TOPIC = '/plan'
PATH_MAX_AGE = 10.0
# m along the path, and to either side of it, looked at for a passage only the arms do not fit
# through, and the m between two places; m round a place whose cells may touch the outline
NARROW_AHEAD_M = 1.0
NARROW_ASIDE_M = 0.3
NARROW_STEP_M = 0.1
NEAR_CELLS_M = 1.5
# s between two cancels while the robot stays past the margin
CANCEL_PERIOD = 0.5
# m the robot moves past the planner's limit before the way back in is opened anew from there
WAY_IN_STEP = 0.05
# s between two such openings: each makes the planner refresh its costmap
WAY_IN_PERIOD = 1.0


def yaw_of(q):
    """Return a quaternion's yaw (rad)."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def read_file(path):
    """Return a polygon file's points; ValueError says what is wrong with it."""
    try:
        with open(os.path.expanduser(path)) as source:
            content = yaml.safe_load(source)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f'cannot read {path}: {error}') from None
    if not isinstance(content, dict) or content.get('frame') != MAP_FRAME:
        raise ValueError(f'{path} does not say frame: {MAP_FRAME}')
    points = content.get('polygon')
    error = polygon_error(points if isinstance(points, list) else [])
    if error:
        raise ValueError(f'{path}: {error}')
    return [(float(x), float(y)) for x, y in points]


def pad_mask(origin, data, resolution, fill, cells):
    """Return the mask (origin m, cells) grown on every side to `cells` per side with `fill`."""
    grow = [max(0, cells - n) for n in data.shape]
    before = [n // 2 for n in grow]
    padded = np.pad(data, [(b, g - b) for b, g in zip(before, grow)], constant_values=fill)
    return (origin[0] - before[1] * resolution, origin[1] - before[0] * resolution), padded


def shows_keepout(costmap, workspace, start=None):
    """
    Return whether a costmap (OccupancyGrid in map) forbids what the planner must not use.

    That is every cell within MASK_BORDER of the polygon's extent whose centre is outside the
    workspace or less than its centre_margin from the edge, but for a cell's width at both
    limits. No path crosses that band, so what lies beyond it does not matter. `start`: the
    robot's (x, y) when a way back in is open from there: it may be open there too.
    """
    info = costmap.info
    data = np.array(costmap.data, dtype=np.int8).reshape(info.height, info.width)
    x, y = np.meshgrid(
        info.origin.position.x + (np.arange(info.width) + 0.5) * info.resolution,
        info.origin.position.y + (np.arange(info.height) + 0.5) * info.resolution)
    reach = MASK_BORDER - info.resolution
    low, high = workspace.polygon.min(axis=0) - reach, workspace.polygon.max(axis=0) + reach
    near = (x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1])
    data, x, y = data[near], x[near], y[near]
    margin = workspace.centre_margin - info.resolution
    allowed = contains(workspace.polygon, x, y) & (
        edge_distance(workspace.polygon, x, y) >= margin)
    if start is not None:
        (x0, y0), mask = workspace.mask(workspace.centre_margin, info.resolution / 2, start)
        # one costmap cell round each open one
        opened = ndimage.binary_dilation(mask == NO_SAY, np.ones((5, 5), dtype=bool))
        col = np.floor((x - x0) / (info.resolution / 2)).astype(int)
        row = np.floor((y - y0) / (info.resolution / 2)).astype(int)
        on = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
        allowed[on] |= opened[row[on], col[on]]
    return bool((data[~allowed] == FORBIDDEN).all())


def map_jump(before, after, robot):
    """
    Return how far a change of map -> odom moves the robot in the map: (m, rad).

    before, after: (x, y, yaw) of map -> odom; robot: the robot's (x, y) in odom.
    """
    def place(tf):
        """Return the robot's map (x, y) under one map -> odom."""
        c, s = math.cos(tf[2]), math.sin(tf[2])
        return tf[0] + c * robot[0] - s * robot[1], tf[1] + s * robot[0] + c * robot[1]

    turn = after[2] - before[2]
    return (math.dist(place(before), place(after)),
            abs(math.atan2(math.sin(turn), math.cos(turn))))


def inside_hull(hull, points, margin=0.0):
    """
    Return which (N, 2) points lie in the convex polygon `hull`, counter-clockwise.

    Or up to `margin` (m) outside one of its sides.
    """
    side = np.roll(hull, -1, axis=0) - hull
    off = points[:, None, :] - hull[None]
    out = margin * np.linalg.norm(side, axis=1)
    return (side[:, 0] * off[..., 1] - side[:, 1] * off[..., 0] >= -out).all(axis=1)


def occupied_near(grid, pose):
    """Return the occupied cells of the map as (N, 2) (ahead, left) m of `pose` (x, y, yaw)."""
    info = grid.info
    data = np.array(grid.data, dtype=np.int8).reshape(info.height, info.width)
    rows, cols = np.nonzero(data >= OCCUPIED)
    at = np.stack([info.origin.position.x + (cols + 0.5) * info.resolution - pose[0],
                   info.origin.position.y + (rows + 0.5) * info.resolution - pose[1]], axis=1)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return at @ np.array([[c, -s], [s, c]])


def too_narrow_for_the_arms(grid, path, outline, body):
    """
    Return how far (m) along `path` only the arms keep the robot from going on, or None.

    `path`: (N, 2) places in the map from the robot on, looked at up to NARROW_AHEAD_M; `grid`,
    `outline`, `body`: as under_the_arms has them. Too narrow is a place where the robot, facing
    along the path, fits without its arms and with them does not, wherever it stands up to
    NARROW_ASIDE_M to either side: the path itself may run close to one wall of a wide passage.
    """
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    way = np.concatenate([[0.0], np.cumsum(steps)])
    places = np.arange(0.0, min(way[-1], NARROW_AHEAD_M) + 1e-9, NARROW_STEP_M)
    at = np.stack([np.interp(places, way, path[:, k]) for k in (0, 1)], axis=1)
    toward = np.stack([np.interp(places + NARROW_STEP_M * 2, way, path[:, k])
                       for k in (0, 1)], axis=1) - at
    aside = np.arange(-NARROW_ASIDE_M, NARROW_ASIDE_M + 1e-9, NARROW_STEP_M)
    # as Nav2 judges it, a cell counts wherever the outline touches its square
    edge = grid.info.resolution / 2.0
    for place, xy, ahead in zip(places, at, toward):
        if np.linalg.norm(ahead) < NARROW_STEP_M:
            return None  # the end of the path, where it has no direction
        cells = occupied_near(grid, (*xy, math.atan2(ahead[1], ahead[0])))
        cells = cells[np.linalg.norm(cells, axis=1) < NEAR_CELLS_M]

        def fits(shape):
            """Return whether `shape` is free of every cell in one of the places aside."""
            return any(not inside_hull(shape, cells - [0.0, y], edge).any() for y in aside)
        if not fits(outline):
            # what stops the body as well is not the arms' doing, nor is anything after it
            return float(place) if fits(body) else None
    return None


def under_the_arms(grid, pose, outline, body):
    """
    Return the occupied cells under the arms, (N, 2) (ahead, left) m of the robot, nearest first.

    `grid`: the map (OccupancyGrid); `pose`: the robot's (x, y, yaw) in it; `outline`, `body`:
    the outline with and without the arms, (N, 2) in base_frame, convex, counter-clockwise.
    """
    at = occupied_near(grid, pose)
    under = at[inside_hull(outline, at) & ~inside_hull(body, at)]
    return under[np.argsort(np.linalg.norm(under, axis=1))]


class WorkspaceNode(Node):
    """Hold the draft and the workspace in force, publish the masks, guard the drive."""

    def __init__(self, **node_kwargs):
        """Read the parameters and start with no workspace; ValueError for a bad polygon_file."""
        super().__init__('workspace', **node_kwargs)
        polygon_file = self.declare_parameter('polygon_file', '').value
        confirmed = self.declare_parameter('confirmed', False).value
        self.footprint = parse_polygon(self.declare_parameter(
            'footprint', '[[0.49, 0.28], [0.49, -0.28], [0.41, -0.33], [-0.2, -0.275], '
            '[-0.2, 0.275], [0.41, 0.33]]').value)
        self.stop_margin = float(self.declare_parameter('stop_margin', 0.5).value)
        self.max_speed = float(self.declare_parameter('max_speed', 0.3).value)
        if not (math.isfinite(self.max_speed) and self.max_speed > 0.0):
            raise ValueError(f'max_speed must be a number over 0 m/s, not {self.max_speed}')
        self.resolution = float(self.declare_parameter('resolution', 0.05).value)
        self.reach_max = float(self.declare_parameter('reach_max', 1.0).value)
        tucked = self.declare_parameter('arms_tucked', '').value
        self.arms_tucked = convex_hull(parse_polygon(tucked)) if tucked else None
        rate = float(self.declare_parameter('rate', 10.0).value)
        self.jump_distance = float(self.declare_parameter('jump_distance', 0.3).value)
        self.jump_angle = float(self.declare_parameter('jump_angle', 0.17).value)
        self.map_timeout = float(self.declare_parameter('map_timeout', 5.0).value)
        # SAFETY: at 0.3 m/s the robot walks 0.6 m in it. The map comes some times a second, and
        # on a busy processor up to 1 s late
        self.map_max_age = float(self.declare_parameter('map_max_age', 2.0).value)
        self.base_frame = self.declare_parameter('base_frame', 'base_footprint').value
        if confirmed and not self.get_parameter('use_sim_time').value:
            # SAFETY: on the real robot only an operator who sees the map confirms
            raise ValueError('confirmed:=true is for simulation; call ~/confirm instead')
        self.confirm_file = bool(confirmed)

        self.draft = read_file(polygon_file) if polygon_file else []
        self.workspace = None
        self.doubt = ''
        self.confirmed_at = None  # until the planner's costmap shows the workspace
        self.map_raw = None
        self.map_heard, self.map_came = None, 0.0   # by the node's clock, and monotonic s
        # the local costmap's outline and when it came
        self.outline, self.outline_at = None, None
        self.costmap, self.costmap_sub = None, None
        self.map_to_odom = None
        self.last_cancel = None
        # the robot has been in the map; its pose's last stamp (ns) and when it came (monotonic s)
        self.located, self.pose_stamp, self.pose_came = False, None, 0.0
        # Nav2's commands are held at zero; when it last sent one that moves (monotonic s)
        self.held, self.moved_at = False, -math.inf
        self.held_why = ''
        # Nav2's commands in a row that were no number; when its controller was last reset
        self.invalid, self.reset_at = 0, -math.inf
        # whether held_why is where the arms are
        self.arms_block = False
        # whether the drive under way started with no arm over anything
        self.started = False
        # where Nav2's path is too narrow for the arms alone, and when it said so (monotonic s)
        self.narrow, self.path_came = '', -math.inf
        # the velocity last sent on, (ahead, left) m/s
        self.order = (0.0, 0.0)
        self.odometry = OdometryWatch()
        self.lost = ''  # how the odometry left the robot, until the operator confirms
        # the robot's (x, y) the planner's mask is open round, or None; when it was opened
        self.way_in, self.way_in_at = None, None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.masks, self.infos = {}, {}
        for costmap in COSTMAPS:
            self.masks[costmap] = self.create_publisher(
                OccupancyGrid, f'/workspace/{costmap}_keepout', latched)
            self.infos[costmap] = self.create_publisher(
                CostmapFilterInfo, f'/workspace/{costmap}_keepout_info', latched)
            info = CostmapFilterInfo(type=0, filter_mask_topic=f'/workspace/{costmap}_keepout',
                                     base=0.0, multiplier=1.0)
            info.header.frame_id = MAP_FRAME
            self.infos[costmap].publish(info)
        self.commands = self.create_publisher(Twist, 'cmd_vel_nav', 1)
        self.create_subscription(Twist, 'cmd_vel_unchecked', self._on_command, 1)
        self.state_pub = self.create_publisher(String, STATE_TOPIC, 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/workspace/markers', latched)
        self.cancels = [self.create_client(CancelGoal, f'/{name}/_action/cancel_goal')
                        for name in NAV2_ACTIONS]
        self.read_parameters = self.create_client(GetParameters, f'{RESET_NODE}/get_parameters')
        self.set_parameters_of = self.create_client(SetParameters, f'{RESET_NODE}/set_parameters')
        # raw: read only when a drive starts
        self.create_subscription(OccupancyGrid, MAP_TOPIC, self._on_map, latched, raw=True)
        self.create_subscription(Polygon, OUTLINE_TOPIC, self._on_outline, 1)
        self.create_subscription(Path, PATH_TOPIC, self._on_path, 1)
        self.create_subscription(PointStamped, '/clicked_point', self._on_click, 10)
        self.drives = SignedDrives()
        self.create_subscription(UUID, SIGN_TOPIC, self.drives.on_sign, 10)
        for name in SIGNED_ACTIONS:
            self.create_subscription(
                GoalStatusArray, f'/{name}/_action/status',
                lambda msg, name=name: self.drives.on_status(name, msg), latched)
        self.trigger_services = [
            self.create_service(Trigger, f'~/{name}', self._service(action))
            for name, action in (
                ('save_corner', self.save_corner), ('undo', self.undo),
                ('clear_draft', self.clear_draft), ('confirm', self.confirm),
                ('clear', self.clear))]
        if self.draft:
            self.get_logger().info(f'{polygon_file}: {self._draft_text()}')
        self._publish_masks()
        self._publish_markers()
        # SAFETY: steady, or the guard pauses for as long as the wall clock is set back
        self.create_timer(1.0 / rate, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _service(self, action):
        """Return a Trigger callback that answers with action's text, or its ValueError's."""
        def callback(_request, response):
            """Run the action and report how it went."""
            try:
                response.message, response.success = action(), True
            except ValueError as error:
                response.message, response.success = str(error), False
            self.get_logger().info(response.message)
            self._publish_markers()
            return response
        return callback

    def _lookup(self, parent, child):
        """Return child's (x, y, yaw) in parent and its stamp; ValueError when TF has none."""
        try:
            tf = self.tf_buffer.lookup_transform(parent, child, Time())
        except TransformException as error:
            raise ValueError(f'the robot is not in the map: {error}') from None
        t, q = tf.transform.translation, tf.transform.rotation
        return (t.x, t.y, yaw_of(q)), Time.from_msg(tf.header.stamp)

    def robot_pose(self):
        """Return the robot's (x, y, yaw) in the map; ValueError when it is not known now."""
        pose, stamp = self._lookup(MAP_FRAME, self.base_frame)
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        if age < -CLOCK_SLACK:
            raise ValueError(f"the robot's pose in the map is {-age:.1f} s ahead of the clock")
        if stamp.nanoseconds != self.pose_stamp:
            self.pose_stamp, self.pose_came = stamp.nanoseconds, time.monotonic()
        if not self.get_parameter('use_sim_time').value:
            # a wall clock set back makes a frozen pose look younger than it is
            age = max(age, time.monotonic() - self.pose_came)
        if age > POSE_MAX_AGE:
            raise ValueError(f"the robot's pose in the map is {age:.1f} s old")
        return pose

    def _on_map(self, raw):
        """Keep the map and note that it came."""
        self.map_raw = raw
        self.map_heard, self.map_came = self.get_clock().now(), time.monotonic()

    def map_stopped(self):
        """Return why Nav2 must not drive on the map it has, or ''."""
        if self.map_heard is None:
            return f'no {MAP_TOPIC} has come'
        # sim time stands in a paused simulation, where no map is due; a wall clock can be set
        if self.get_parameter('use_sim_time').value:
            age = (self.get_clock().now() - self.map_heard).nanoseconds * 1e-9
        else:
            age = time.monotonic() - self.map_came
        if age > self.map_max_age:
            return f'no new {MAP_TOPIC} for {age:.1f} s: what stands in the way now is not known'
        return ''

    def _on_outline(self, msg):
        """Keep the outline Nav2 drives with."""
        self.outline = np.array([(p.x, p.y) for p in msg.points]).reshape(-1, 2)
        self.outline_at = self.get_clock().now()

    def _on_path(self, msg):
        """Note whether the next of Nav2's path is too narrow only because of the arms."""
        self.narrow, self.path_came = '', time.monotonic()
        path = np.array([(p.pose.position.x, p.pose.position.y) for p in msg.poses])
        if len(path) < 2 or self.map_raw is None or self.outline_fault():
            return
        body = convex_hull(self.footprint)
        grid = deserialize_message(self.map_raw, OccupancyGrid)
        far = too_narrow_for_the_arms(grid, path, self.outline, body)
        if far is None:
            return
        advice = 'take another way'
        if self.arms_tucked is not None:
            advice = ('draw them in first with tuck_arms, or take another way'
                      if too_narrow_for_the_arms(grid, path, self.arms_tucked, body) is None
                      else 'it is too narrow even with the arms drawn in: take another way')
        self.narrow = (f'the way is too narrow for the arms {far:.1f} m along it: the robot is '
                       f'{np.ptp(self.outline[:, 1]):.2f} m wide with them as they are and '
                       f'{np.ptp(body[:, 1]):.2f} m without; {advice}')

    def outline_fault(self):
        """Return why Nav2 cannot drive with the outline as it is, or ''."""
        age = (None if self.outline_at is None
               else (self.get_clock().now() - self.outline_at).nanoseconds * 1e-9)
        if age is None or not -CLOCK_SLACK <= age <= OUTLINE_MAX_AGE or len(self.outline) < 3:
            return ('the place of an arm is not known (no outline on '
                    f'{OUTLINE_TOPIC}): is dynamic_footprint running?')
        reach = float(np.linalg.norm(self.outline, axis=1).max())
        if reach > self.reach_max:
            return (f'an arm, or what it holds, reaches {reach:.2f} m from the middle of the '
                    f'robot, over {self.reach_max:.2f} m: bring the hands nearer to the body')
        return ''

    def start_fault(self, pose, order):
        """
        Return why no drive may start from `pose` with the arms as they are, or ''.

        `order`: the velocity (ahead, left m/s, turn rad/s). One without a turn that leads away
        from every cell the arms are over is allowed, as Nav2's recoveries drive; the drive after
        it is still asked for.
        """
        if self.map_raw is None:
            return self.map_quiet()
        cells = under_the_arms(deserialize_message(self.map_raw, OccupancyGrid), pose,
                               self.outline, convex_hull(self.footprint))
        self.started = len(cells) == 0
        # SAFETY: from every cell: past the nearest one, a hand could still go along a table
        if self.started or (not order[2] and (cells @ order[:2] < 0.0).all()):
            return ''
        return (f'an arm is over something mapped {cells[0, 0]:+.2f} m ahead and '
                f'{cells[0, 1]:+.2f} m to the left of the robot: step away from it first, or draw '
                'the arms in with tuck_arms')

    def map_quiet(self):
        """Return why the map the costmaps are made from is not live, or ''."""
        if self.map_heard is None:
            return f'no {MAP_TOPIC} has come'
        age = (self.get_clock().now() - self.map_heard).nanoseconds * 1e-9
        if age < -CLOCK_SLACK:
            return f'the clock was set back since the last {MAP_TOPIC}'
        if age > self.map_timeout:
            return f'{MAP_TOPIC} has been quiet for {age:.0f} s: is the lidar running?'
        return ''

    def _watch_costmap(self):
        """Hear the planner's costmap from a confirm until it shows the workspace."""
        if self.confirmed_at is None:
            if self.costmap_sub is not None:
                self.destroy_subscription(self.costmap_sub)
                self.costmap, self.costmap_sub = None, None
            return
        if self.costmap_sub is None:
            self.costmap_sub = self.create_subscription(
                OccupancyGrid, PLANNER_COSTMAP, lambda msg: setattr(self, 'costmap', msg),
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        costmap, self.costmap = self.costmap, None
        if (costmap is not None and Time.from_msg(costmap.header.stamp) >= self.confirmed_at
                and shows_keepout(costmap, self.workspace, self.way_in)):
            self.confirmed_at = None
            self.get_logger().info("the planner's costmap shows the workspace")

    def _on_click(self, msg):
        """Add a point clicked in RViz to the draft; one in another frame is refused."""
        if msg.header.frame_id != MAP_FRAME:
            self.get_logger().error(f'clicked point ignored: it is in {msg.header.frame_id!r}; '
                                    f"set RViz's fixed frame to {MAP_FRAME!r}")
            return
        self.draft.append((msg.point.x, msg.point.y))
        self.get_logger().info(self._draft_text())
        self._publish_markers()

    def _draft_text(self):
        """Return the draft's points and whether they make a workspace."""
        points = ', '.join(f'({x:.2f}, {y:.2f})' for x, y in self.draft) or 'no points'
        return f'draft: {points}; ' + (
            polygon_error(self.draft) or 'ready for ~/confirm once it looks right in RViz')

    def save_corner(self):
        """Add the point the robot stands on to the draft."""
        self.draft.append(self.robot_pose()[:2])
        return self._draft_text()

    def undo(self):
        """Drop the draft's last point."""
        if not self.draft:
            raise ValueError('the draft has no points')
        self.draft.pop()
        return self._draft_text()

    def clear_draft(self):
        """Drop the draft; the workspace in force stays."""
        self.draft = []
        return 'the draft is empty'

    def confirm(self):
        """Put the draft in force, or with no draft clear the doubt about the one in force."""
        polygon = self.draft or (None if self.workspace is None else self.workspace.polygon)
        if polygon is None and self.lost:
            self.robot_pose()
            self.lost = ''
            return 'the position is trusted again; no workspace: Nav2 is NOT bounded'
        if polygon is None:
            raise ValueError('there is no draft to confirm')
        if self.map_quiet():
            raise ValueError(self.map_quiet())
        workspace = Workspace(polygon, self.footprint, self.stop_margin)
        x, y, yaw = self.robot_pose()
        _, mask = workspace.mask(workspace.centre_margin, self.resolution)
        if not (mask == NO_SAY).any():
            raise ValueError(f'the polygon is too small: the robot needs '
                             f'{workspace.centre_margin:.2f} m to the edge on every side')
        ok, why = workspace.fits(x, y, yaw)
        if not ok:
            raise ValueError(f'the robot does not stand inside: {why}')
        self.workspace, self.draft, self.doubt, self.lost = workspace, [], '', ''
        self.confirmed_at = self.get_clock().now()
        self.way_in = (x, y) if self._centre_room(x, y) < 0.0 else None
        self._publish_masks()
        return (f'workspace of {len(workspace.polygon)} points in force: Nav2 keeps the '
                f"robot's centre {workspace.centre_margin:.2f} m inside its edge")

    def clear(self):
        """Take the workspace out of force: Nav2 is unbounded and the search will not drive."""
        self.workspace, self.doubt, self.confirmed_at = None, '', None
        self.way_in = None
        self._publish_masks()
        return 'no workspace: Nav2 is NOT bounded'

    def state(self):
        """Return the WorkspaceState now."""
        now = time.monotonic()
        recent = now - self.moved_at <= STOPPED_SEC
        stopped, arms = (self.held_why, self.arms_block) if recent else ('', False)
        if not stopped and now - self.path_came <= PATH_MAX_AGE:
            stopped = self.narrow
        if self.lost:
            return WorkspaceState(False, self.lost, self.workspace, stopped, arms)
        if self.workspace is None:
            return WorkspaceState(False, 'no workspace polygon is confirmed'
                                  + (' (a draft waits for ~/confirm)' if self.draft else ''),
                                  stopped=stopped, arms_block=arms)
        why = self.doubt or self.map_quiet() or self.map_stopped() or (
            "the planner's costmap does not show the workspace yet" if self.confirmed_at else '')
        return WorkspaceState(not why, why, self.workspace, stopped, arms)

    def _tick(self):
        """Publish the state and stop the drive when must_stop says so."""
        if self.confirm_file:
            self._confirm_from_launch()
        self._watch_map()
        self._watch_odometry()
        self._watch_costmap()
        why, pose = self.must_stop()
        if not why:
            self.located = True
            if self.workspace is not None:
                self._open_way_in(*pose[:2])
        elif self.located:
            # whether commands come or not: a goal may wait for the scan to come back
            self._hold(why)
        self.state_pub.publish(String(data=self.state().to_json()))

    def must_stop(self):
        """Return why Nav2 must not drive now ('' when it may) and the robot's pose, or None."""
        try:
            pose = self.robot_pose()
        except ValueError as error:
            return self.lost or self.doubt or str(error), None
        if self.workspace is None:
            return self.lost or self.map_stopped() or self.drives.abandoned(), pose
        ok, outside = self.workspace.fits(*pose)
        return (self.lost or self.doubt or self.map_stopped() or self.drives.abandoned()
                or ('' if ok else outside)), pose

    def _drive_fault(self, order):
        """Return (why Nav2's velocity `order` must not go on or '', whether the arms are why)."""
        why, pose = self.must_stop()
        if why:
            return why, False
        why = self.outline_fault() or ('' if self.started else self.start_fault(pose, order))
        return why, bool(why)

    def _on_command(self, msg):
        """
        Pass a velocity of Nav2 on, or zero in its place while the drive is held.

        SAFETY: a velocity that is no number becomes zero too. Nav2 computes NaN when it reads an
        outline that is just being replaced, and its smoother would drop that and repeat the last
        velocity.
        """
        now = time.monotonic()
        order = (msg.linear.x, msg.linear.y, msg.angular.z)
        whole = all(map(math.isfinite, order))
        # NaN counts as moving: a drive that is held stays held through it
        moving = any(order)
        if now - self.moved_at > DRIVE_OVER:
            self.held, self.started, self.held_why, self.arms_block = False, False, '', False
        why, arms = (self._drive_fault(order) if moving and whole
                     else (self.must_stop()[0], False))
        if why:
            self._hold(why, arms)
        if moving:
            self.moved_at = now
        self.invalid = 0 if whole else self.invalid + 1
        if self.invalid >= INVALID_IN_A_ROW and now - self.reset_at > RESET_PERIOD:
            self.reset_at = now
            self._reset_controller()
        if not whole:
            self.get_logger().warn('Nav2 sent a velocity that is no number; sent on as zero',
                                   throttle_duration_sec=2.0)
        sent = self._slowed(msg) if whole and not self.held else Twist()
        self.order = (sent.linear.x, sent.linear.y)
        self.commands.publish(sent)

    def _slowed(self, msg):
        """
        Return msg with its velocity over the floor scaled down to max_speed, its turn with it.

        SAFETY: stop_margin is the room to stop from max_speed. Nav2 limits each axis alone, so a
        diagonal order is up to 1.41 times as fast. Scaling the turn too keeps the path's curve.
        """
        speed = math.hypot(msg.linear.x, msg.linear.y)
        if speed <= self.max_speed:
            return msg
        slowed, share = Twist(), self.max_speed / speed
        slowed.linear.x, slowed.linear.y = msg.linear.x * share, msg.linear.y * share
        slowed.angular.z = msg.angular.z * share
        return slowed

    def _reset_controller(self):
        """
        Have Nav2's controller forget its plan of velocities, by setting a parameter to its value.

        One NaN in that plan makes every later one NaN, and MPPI only forgets it when a
        parameter is set or it has not been asked for reset_period.
        """
        def write(future):
            """Set the parameter to what was read."""
            answer = future.result()
            if answer is None or not answer.values or not answer.values[0].type:
                self.get_logger().error(f'{RESET_NODE} has no {RESET_PARAMETER}: not reset')
                return
            self.set_parameters_of.call_async(SetParameters.Request(
                parameters=[Parameter(name=RESET_PARAMETER, value=answer.values[0])]))

        if not (self.read_parameters.service_is_ready()
                and self.set_parameters_of.service_is_ready()):
            self.get_logger().error(f'{RESET_NODE} cannot be reset', throttle_duration_sec=2.0)
            return
        self.get_logger().warn('Nav2 only sends velocities that are no number: resetting it')
        self.read_parameters.call_async(
            GetParameters.Request(names=[RESET_PARAMETER])).add_done_callback(write)

    def _hold(self, why, arms=False):
        """Hold Nav2's commands at zero until its drive is over, and cancel its goals."""
        self.held, self.held_why, self.arms_block = True, why, arms
        self._stop_nav2(why)
        self.state_pub.publish(String(data=self.state().to_json()))

    def _centre_room(self, x, y):
        """Return how far (m) inside the planner's limit a point of the workspace lies."""
        return float(edge_distance(self.workspace.polygon, np.array([x]), np.array([y]))[0]
                     ) - self.workspace.centre_margin

    def _open_way_in(self, x, y):
        """
        Open the planner's mask round a robot past its limit, and close it once it is back.

        SAFETY: only called where the guard allows the robot; what opens is no nearer the
        edge than the robot, but for its own cell.
        """
        room = self._centre_room(x, y)
        if room < 0.0:
            if self.way_in is not None and math.dist(self.way_in, (x, y)) <= WAY_IN_STEP:
                return
            # on its way in, the opening it started with still holds
            if self.way_in is not None and room > self._centre_room(*self.way_in):
                return
        elif self.way_in is None or room < START_RADIUS:
            return
        now = self.get_clock().now()
        if (self.way_in_at is not None
                and Duration() <= now - self.way_in_at < Duration(seconds=WAY_IN_PERIOD)):
            return
        if room < 0.0 and self.way_in is None:
            self.get_logger().warn(
                f"the robot is {-room:.2f} m past the planner's limit: Nav2 may plan from "
                'there, but only inwards')
        self.way_in, self.way_in_at = ((x, y) if room < 0.0 else None), now
        self._publish_masks()

    def _confirm_from_launch(self):
        """Confirm the file's draft once the robot is in a live map (simulation only)."""
        try:
            self.robot_pose()
        except ValueError:
            return
        if self.map_quiet():
            return
        self.confirm_file = False
        try:
            self.get_logger().info(self.confirm())
        except ValueError as error:
            self.get_logger().error(f'the launch asked to confirm the workspace: {error}')
        self._publish_markers()

    def _watch_map(self):
        """Put the workspace in doubt when map -> odom jumps between two ticks."""
        try:
            now, _ = self._lookup(MAP_FRAME, 'odom')
            robot, _ = self._lookup('odom', self.base_frame)
        except ValueError:
            return
        before, self.map_to_odom = self.map_to_odom, now
        if before is None or self.workspace is None:
            return
        distance, turn = map_jump(before, now, robot[:2])
        if distance > self.jump_distance or turn > self.jump_angle:
            self.doubt = (f'the map moved by {distance:.2f} m and {math.degrees(turn):.0f} deg '
                          'under the robot: check the polygon in RViz and call ~/confirm')
            self.get_logger().error(self.doubt)
            self._publish_markers()

    def _watch_odometry(self):
        """Trust the position no longer once the odometry has left the robot."""
        try:
            base, stamp = self._lookup('odom', self.base_frame)
            height = self.tf_buffer.lookup_transform(
                'odom', 'pelvis', Time()).transform.translation.z
        except ValueError:
            return
        except TransformException:
            height = None
        driving = not self.held and time.monotonic() - self.moved_at <= DRIVE_OVER
        why = self.odometry.update(stamp.nanoseconds * 1e-9, base, height,
                                   self.order if driving else None)
        if why and not self.lost:
            self.lost = (f'{why}: the position is not known and the map may be wrong. Restart '
                         'the bringup, or check in RViz that the scan fits the map and call '
                         '~/confirm')
            self.get_logger().error(self.lost)
            self._publish_markers()

    def _stop_nav2(self, why):
        """Cancel every Nav2 goal that drives the base, at most once per CANCEL_PERIOD."""
        now = self.get_clock().now()
        if (self.last_cancel is not None
                and Duration() <= now - self.last_cancel < Duration(seconds=CANCEL_PERIOD)):
            return
        self.last_cancel = now
        self.get_logger().warn(f'Nav2 goals canceled: {why}', throttle_duration_sec=2.0)
        for client in self.cancels:
            if client.service_is_ready():
                # an all-zero goal id and stamp cancel every goal of the action
                client.call_async(CancelGoal.Request())

    def _publish_masks(self):
        """Publish both keepout masks; without a workspace they have no say anywhere."""
        margins = {}
        if self.workspace is not None:
            margins = {'global': self.workspace.centre_margin,
                       'local': self.workspace.stop_margin + BUFFER}
        for costmap, publisher in self.masks.items():
            msg = OccupancyGrid()
            msg.header.frame_id = MAP_FRAME
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.info.resolution = self.resolution
            msg.info.origin.orientation.w = 1.0
            origin, data = (0.0, 0.0), np.array([[NO_SAY]], dtype=np.int8)
            if margins:
                origin, data = self.workspace.mask(
                    margins[costmap], self.resolution,
                    self.way_in if costmap == 'global' else None)
            if costmap == 'global':
                origin, data = pad_mask(origin, data, self.resolution,
                                        FORBIDDEN if margins else NO_SAY, MASK_CELLS)
            msg.info.origin.position.x, msg.info.origin.position.y = map(float, origin)
            msg.info.height, msg.info.width = data.shape
            msg.data = array('b', data.tobytes())
            publisher.publish(msg)

    def _publish_markers(self):
        """Draw the draft and the workspace in force."""
        markers = [Marker(action=Marker.DELETEALL)]
        markers[0].header.frame_id = MAP_FRAME
        force = [] if self.workspace is None else self.workspace.polygon.tolist()
        force_colour = (1.0, 0.1, 0.1) if self.lost or self.doubt else (0.1, 0.9, 0.2)
        for name, points, colour in (('draft', self.draft, (1.0, 0.6, 0.0)),
                                     ('workspace', force, force_colour)):
            if not points:
                continue
            corners = [Point(x=float(x), y=float(y), z=0.05) for x, y in points]
            for index, (kind, line, size) in enumerate((
                    (Marker.LINE_STRIP, corners + corners[:1], 0.05),
                    (Marker.SPHERE_LIST, corners, 0.15))):
                marker = Marker(ns=name, id=index, type=kind, action=Marker.ADD, points=line)
                marker.header.frame_id = MAP_FRAME
                marker.pose.orientation.w = 1.0
                marker.scale.x = marker.scale.y = marker.scale.z = size
                marker.color.r, marker.color.g, marker.color.b = colour
                marker.color.a = 1.0
                markers.append(marker)
        self.marker_pub.publish(MarkerArray(markers=markers))


def main(args=None):
    """Run the workspace node until interrupted."""
    rclpy.init(args=args)
    node = WorkspaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
