"""
Publish level, floor-referenced ``odom`` and ``base_footprint`` frames around FAST-LIO.

FAST-LIO's world frame ``camera_init`` is the IMU frame at startup, so it
carries the MID360's mounting (upside down, pitched ~9 deg on the H1-2) and
sits at lidar height. Anything that thresholds on height (octomap projection,
costmap obstacle bands) needs a frame with +z against gravity and z = 0 on the
floor.

At startup this node:
  1. averages the IMU specific force (``imu``, in FAST-LIO's body frame, the IMU)
     rotated into camera_init through TF, giving the up direction in camera_init. The robot
     must hold still for this window (``samples``, ~2 s): the mean of each of
     ``motion_chunks`` equal slices (~0.5 s) must lie within
     ``max_accel_spread`` of the window's mean (~1 deg of up direction), or
     the window restarts (motion_spread). Averaging each slice first lets the
     leg buzz of a standing policy (tens of Hz) pass, while a sway or a step
     still moves the slice means;
  2. accumulates SEARCH s of self-filtered scans (``cloud``) in
     camera_init and finds the floor plane in them (find_floor_height);
  3. publishes the static transform odom -> camera_init: the smallest rotation
     taking camera_init's up direction to +z (camera_init's heading is kept),
     and a z offset putting the floor at z = 0. With an ``octree`` of a saved place
     it first finds the same scans in it (relocate.py) and gives odom the place's
     origin and heading. SAFETY: while they are not found there is no odom, so
     nothing can drive on a wrong place; it looks again with each new SEARCH s of scans.

The floor comes from the lidar, not the leg kinematics, so it is right even
when the feet are off the ground (gantry) or the legs are bent.

From then on, for every FAST-LIO ``odometry`` message it publishes
odom -> base_footprint: the ``base_frame`` (pelvis) position projected onto the
floor (z = 0) with its yaw only. body -> pelvis moves with the torso joints
(body_to_pelvis.py), so each message takes the one at its own stamp; a message
whose stamp TF has not reached yet is retried every 20 ms until it has, or a
newer message replaces it. The same pose goes out on ``/base_pose``, for a sender that has no
time to follow all of TF. With ``hold_floor`` it also keeps odom level on the floor against
FAST-LIO's drift: each LOOK s of ``cloud`` that show the floor on enough sides turn and lift
odom -> camera_init a little (floor_hold.py). SAFETY: that transform stays a static one. A
new value counts for every stamp at once, so a cloud still on its way lies a few millimetres off
at most, and nothing has to wait for a transform or finds none.

slam_toolbox and Nav2 must use this frame as
their base: slam_toolbox composes map -> odom through its base frame, so a
base that rolls, pitches and sits above the floor makes the map frame bob and
tilt with the robot's sway.
"""

import os

# SAFETY: the floor is fitted ten times a second. With a BLAS thread per core that takes the cores
# the whole-body controller needs, and its ticks come late. Numpy reads this when it is imported.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import PoseStamped, TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from rclpy.time import Time  # noqa: E402
from sensor_msgs.msg import Imu, PointCloud2  # noqa: E402
from tf2_ros import (  # noqa: E402
    Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformException,
    TransformListener)

from golem_slam import relocate  # noqa: E402
from golem_slam.floor_hold import correction, FloorHold  # noqa: E402
from golem_slam.robot_geometry import (  # noqa: E402
    matrix_to_quat, quat_to_matrix, rotation_aligning, transform_to_rt)
from golem_slam.scan_time import Gather, LOOK, seconds_of  # noqa: E402
from golem_slam.self_filter import cloud_points  # noqa: E402


def motion_spread(ups, chunks):
    """
    Return how far the up direction moves across a specific-force window.

    The largest distance between one of `chunks` equal slices' means and the whole
    window's mean, divided by the mean's norm (so units cancel). ups is N x 3.
    """
    ups = np.asarray(ups, dtype=float)
    mean = ups.mean(axis=0)
    slices = np.array([s.mean(axis=0) for s in np.array_split(ups, chunks)])
    return float(np.linalg.norm(slices - mean, axis=1).max() / np.linalg.norm(mean))


def find_floor_height(points, up, sensor_height, min_depth, min_points,
                      bin_size=0.02, band=0.04, max_tilt=np.radians(5.0)):
    """
    Return the height along ``up`` of the floor plane in ``points``, or None.

    Only points at least ``min_depth`` below the sensor (``sensor_height``
    along up) are candidates, which leaves out walls and furniture tops near
    lidar height. Their heights are histogrammed and the floor is the lowest
    bin holding ``min_points`` or more, so a table top with more returns than
    the floor still loses, while a few stray points below the floor (glass and
    mirror reflections) don't qualify. The points within ``band`` of that bin
    are fit with a plane; it is rejected if its normal is more than
    ``max_tilt`` off ``up`` (a ramp, or a wall base).
    """
    h = points @ up
    cand = h[h < sensor_height - min_depth]
    if cand.size < min_points:
        return None
    edges = np.arange(cand.min(), cand.max() + 2 * bin_size, bin_size)
    counts, edges = np.histogram(cand, bins=edges)
    dense = np.flatnonzero(counts >= min_points)
    if dense.size == 0:
        return None
    centre = 0.5 * (edges[dense[0]] + edges[dense[0] + 1])

    inliers = points[np.abs(h - centre) < band]
    mean = inliers.mean(axis=0)
    normal = np.linalg.svd(inliers - mean, full_matrices=False)[2][-1]
    if np.arccos(min(1.0, abs(float(normal @ up)))) > max_tilt:
        return None
    return float(np.median(inliers @ up))


# s without a sure floor from which its return is logged
AWAY = 5.0
# s of scans put together for the search at the start
SEARCH = 1.0


class LevelOdom(Node):
    """
    Publish the static odom -> camera_init, then odom -> base_footprint per odometry.

    Subscribes imu, cloud and odometry (remapped by the launch file); the module
    docstring has the sequence. ROS parameters:
      odom_frame, world_frame (FAST-LIO's camera_init), body_frame (FAST-LIO's IMU),
      base_frame, footprint_frame
                        the frames it reads and publishes
      samples           IMU samples in the stillness window
      max_accel_spread  largest motion_spread of a still window (0.02 is about 1 deg)
      motion_chunks     slices the window is split into for motion_spread
      min_floor_depth   m below the lidar a floor candidate must be
      min_floor_points  points the floor's histogram bin needs
      octree            path of a saved place's octree (.ot) to start in; '': a new map.
                        ValueError when it cannot be read
      hold_floor        true: correct odom -> camera_init while running; false: set it once
    """

    def __init__(self):
        """Declare the parameters and start the subscriptions and the 50 Hz retry timer."""
        super().__init__('level_odom')
        self.odom_frame = self.declare_parameter('odom_frame', 'odom').value
        self.world_frame = self.declare_parameter('world_frame', 'camera_init').value
        self.body_frame = self.declare_parameter('body_frame', 'body').value
        self.base_frame = self.declare_parameter('base_frame', 'pelvis').value
        self.footprint_frame = self.declare_parameter(
            'footprint_frame', 'base_footprint').value
        self.samples = self.declare_parameter('samples', 400).value  # 2 s of the 200 Hz IMU
        self.max_spread = self.declare_parameter('max_accel_spread', 0.02).value
        self.motion_chunks = self.declare_parameter('motion_chunks', 4).value
        # m below the lidar: deeper than table tops, shallower than the floor in
        # every stance; each robot's config/<robot>/pipeline.yaml sets it.
        self.min_depth = self.declare_parameter('min_floor_depth', 1.0).value
        self.min_points = self.declare_parameter('min_floor_points', 300).value

        octree = self.declare_parameter('octree', '').value
        self.octree = relocate.read_octree(octree) if octree else None

        self.hold = (FloorHold() if self.declare_parameter('hold_floor', False).value
                     else None)

        self.up = None
        self.odom_from_world = None  # (rot, trans), set once odom is published
        self.pending_odometry = None  # the latest odometry still waiting for its TF
        self.ups = []
        self.looks = Gather(SEARCH)   # of the floor search, then of the hold
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.broadcaster = StaticTransformBroadcaster(self)
        self.footprint_broadcaster = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(PoseStamped, '/base_pose', qos_profile_sensor_data)

        self.imu_sub = self.create_subscription(Imu, 'imu', self._on_imu,
                                                qos_profile_sensor_data)
        self.cloud_sub = self.create_subscription(PointCloud2, 'cloud', self._on_cloud,
                                                  qos_profile_sensor_data)
        self.create_subscription(Odometry, 'odometry', self._on_odometry, 10)
        self.create_timer(0.02, self._retry_odometry)

    def _world_from_body(self, stamp):
        """Return (rot, trans) of camera_init -> body at stamp, else the latest, else None."""
        try:
            return transform_to_rt(self.tf_buffer.lookup_transform(
                self.world_frame, self.body_frame, stamp).transform)
        except TransformException:
            pass
        try:
            return transform_to_rt(self.tf_buffer.lookup_transform(
                self.world_frame, self.body_frame, Time()).transform)
        except TransformException:
            self.get_logger().info(
                f'waiting for {self.world_frame}->{self.body_frame} (FAST-LIO)',
                throttle_duration_sec=5.0)
            return None

    def _on_imu(self, msg):
        """Collect the up direction in camera_init until a still window sets it."""
        if self.up is not None:
            return
        rt = self._world_from_body(Time())
        if rt is None:
            return
        a = msg.linear_acceleration
        # Specific force at rest points up; units (g or m/s^2) cancel below.
        self.ups.append(rt[0] @ np.array([a.x, a.y, a.z]))
        if len(self.ups) < self.samples:
            return

        ups = np.array(self.ups)
        self.ups = []
        mean = ups.mean(axis=0)
        spread = motion_spread(ups, self.motion_chunks)
        if spread > self.max_spread:
            self.get_logger().warn(
                f'robot moving (accel spread {spread:.2f}); waiting for it to stand still',
                throttle_duration_sec=5.0)
            return
        self.up = mean / np.linalg.norm(mean)
        self.destroy_subscription(self.imu_sub)

    def _on_cloud(self, msg):
        """
        Take a body-frame scan: for the floor search once up is set, then to hold the floor.

        The search collects scans in camera_init until the floor is found.
        """
        if self.up is None:
            return
        if msg.header.frame_id != self.body_frame:
            self.get_logger().error(
                f'cloud frame {msg.header.frame_id!r} is not {self.body_frame!r}',
                throttle_duration_sec=5.0)
            return
        if self.odom_from_world is not None:
            self._hold_floor(msg)
            return
        rt = self._world_from_body(msg.header.stamp)
        if rt is None:
            return
        rot, trans = rt
        _, xyz = cloud_points(msg)
        points = self.looks.add(seconds_of(msg), xyz @ rot.T + trans)
        if points is None:
            return
        self.looks = Gather(SEARCH)   # if this one fails, the next is a full one too
        floor = find_floor_height(points, self.up, float(trans @ self.up),
                                  self.min_depth, self.min_points)
        if floor is None:
            self.get_logger().warn(
                'no level floor plane in view yet; retrying', throttle_duration_sec=5.0)
            return
        self._publish(points, floor, float(trans @ self.up))

    def _publish(self, points, floor, sensor_height):
        """
        Publish the static odom -> camera_init that levels up and puts the floor at z = 0.

        With an octree odom is the place's, and nothing is published until points (N x 3, in
        camera_init) are found in it.
        """
        rot, trans = rotation_aligning(self.up, np.array([0.0, 0.0, 1.0])), np.zeros(3)
        trans[2] = -floor
        if self.octree is not None:
            try:
                found = relocate.find_pose(self.octree, points @ rot.T + trans)
            except ValueError as error:
                self.get_logger().error(f'not found in the loaded map: {error}. Looking again; '
                                        'the robot must stand still in the mapped room',
                                        throttle_duration_sec=5.0)
                return
            c, s = np.cos(found.yaw), np.sin(found.yaw)
            turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            rot, trans = turn @ rot, trans + [found.x, found.y, 0.0]
            self.get_logger().info(
                f'found in the loaded map at ({found.x:.2f}, {found.y:.2f}), '
                f'{np.degrees(found.yaw):.0f} deg: {found.share:.0%} of the scan fits, '
                f'{found.share - found.lead:.0%} at the next best spot')
        self._send(rot, trans)
        self.looks = Gather(LOOK)
        if self.hold is None:
            self.destroy_subscription(self.cloud_sub)
        tilt = np.degrees(np.arccos(np.clip(self.up[2], -1.0, 1.0)))
        self.get_logger().info(
            f'{self.odom_frame}->{self.world_frame}: tilt {tilt:.1f} deg, '
            f'lidar {sensor_height - floor:.3f} m above the floor')

    def _send(self, rot, trans):
        """Publish the static odom -> camera_init and keep it."""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.world_frame
        (t.transform.translation.x, t.transform.translation.y,
         t.transform.translation.z) = (float(v) for v in trans)
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = (float(v) for v in matrix_to_quat(rot))
        self.broadcaster.sendTransform(t)
        self.odom_from_world = (rot, trans)

    def _hold_floor(self, msg):
        """Correct odom -> camera_init by the floor in the last LOOK s of scans, msg the newest."""
        stamp = Time.from_msg(msg.header.stamp)
        try:
            # at the scan's own stamp only: a pose of another moment leans differently
            r_wb, t_wb = transform_to_rt(self.tf_buffer.lookup_transform(
                self.world_frame, self.body_frame, stamp).transform)
            # where odom turns about: the latest will do
            _, t_bp = transform_to_rt(self.tf_buffer.lookup_transform(
                self.body_frame, self.base_frame, Time()).transform)
        except TransformException as error:
            self.get_logger().info(f'a scan without a pose does not hold the floor: {error}',
                                   throttle_duration_sec=30.0)
            return
        r_ow, t_ow = self.odom_from_world
        r_ob, t_ob = r_ow @ r_wb, r_ow @ t_wb + t_ow
        pelvis = r_ob @ t_bp + t_ob
        _, xyz = cloud_points(msg)
        # in odom, which is corrected only when a look ends: all scans of one fit together
        points = self.looks.add(seconds_of(msg), xyz @ r_ob.T + t_ob)
        if points is None:
            return
        step, why = self.hold.add(seconds_of(msg), points - [pelvis[0], pelvis[1], 0.0])
        if not why and self.hold.away > AWAY:
            self.get_logger().info(f'a sure floor again after {self.hold.away:.0f} s without')
        if self.hold.lost:
            self.get_logger().warn(f'odom is not held to the floor: {why}',
                                   throttle_duration_sec=10.0)
        elif why:
            self.get_logger().info(f'no sure floor in this look: {why}',
                                   throttle_duration_sec=60.0)
        if step is None:
            return
        rot, trans = correction(step, pelvis)
        self._send(rot @ r_ow, rot @ t_ow + trans)
        height, tilt = self.hold.total[0], np.degrees(np.hypot(*self.hold.total[1:]))
        self.get_logger().info(f'odom held to the floor: {height:+.3f} m and {tilt:.1f} deg '
                               'corrected since the start', throttle_duration_sec=60.0)

    def _retry_odometry(self):
        """Retry the odometry message still waiting for its body -> pelvis."""
        if self.pending_odometry is not None:
            self._on_odometry(self.pending_odometry)

    def _on_odometry(self, msg):
        """Publish odom -> base_footprint (pelvis on the floor, yaw only) at msg's stamp."""
        if self.odom_from_world is None:
            return
        self.pending_odometry = msg
        try:
            r_bp, t_bp = transform_to_rt(self.tf_buffer.lookup_transform(
                self.body_frame, self.base_frame, Time.from_msg(msg.header.stamp)).transform)
        except TransformException:
            self.get_logger().info(
                f'waiting for {self.body_frame}->{self.base_frame}',
                throttle_duration_sec=5.0)
            return
        self.pending_odometry = None
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        r_wb, t_wb = quat_to_matrix(q.x, q.y, q.z, q.w), np.array([p.x, p.y, p.z])
        r_ow, t_ow = self.odom_from_world
        r_ob, t_ob = r_ow @ r_wb, r_ow @ t_wb + t_ow
        r_op, t_op = r_ob @ r_bp, r_ob @ t_bp + t_ob
        yaw = np.arctan2(r_op[1, 0], r_op[0, 0])

        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.footprint_frame
        t.transform.translation.x = float(t_op[0])
        t.transform.translation.y = float(t_op[1])
        t.transform.rotation.z = float(np.sin(yaw / 2.0))
        t.transform.rotation.w = float(np.cos(yaw / 2.0))
        self.footprint_broadcaster.sendTransform(t)
        pose = PoseStamped(header=t.header)
        pose.pose.position.x, pose.pose.position.y = float(t_op[0]), float(t_op[1])
        pose.pose.orientation = t.transform.rotation
        self.pose_pub.publish(pose)


def main(args=None):
    """Run the level_odom node."""
    rclpy.init(args=args)
    node = LevelOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
