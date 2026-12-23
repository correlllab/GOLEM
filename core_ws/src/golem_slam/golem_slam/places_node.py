"""
Save the running map and the confirmed workspace polygon as a named place.

/places/save (custom_ros_messages/SavePlace) has slam_toolbox write its pose graph, takes the
next /map after it, the polygon in force and where the robot stands (the spot 'saved_here'),
and writes them to <places_dir>/<name> (golem_slam.places describes the folder). It fails,
leaving nothing, when one of these does not come, when the robot's pose in the map changed
meanwhile (a scan added between the graph and the map would be in one of them only), and when
it would replace a place that has a polygon by one without.

/places/list (std_srvs/Trigger) answers with the saved places as text.

ROS parameters: places_dir (path; '' for places.storage_dir()), robot (name stored with a
place), base_frame, graph_timeout and map_timeout (s of wall time to wait for slam_toolbox to
write the graph, and for the next /map: it comes every map_update_interval, 5 s).
"""
import math
import os
import threading
import time

import numpy as np
import rclpy
from custom_ros_messages.srv import SavePlace
from nav_msgs.msg import OccupancyGrid
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from slam_toolbox.srv import SerializePoseGraph
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from golem_slam import places
from golem_slam.workspace import WorkspaceState
from golem_slam.workspace_node import STATE_TOPIC, yaw_of

SERIALIZE_SERVICE = '/slam_toolbox/serialize_map'
# the spot every place has: where the robot stood when it was saved
SAVED_HERE = 'saved_here'
# s: a workspace state older than this is not known, a robot pose neither
STATE_MAX_AGE, POSE_MAX_AGE = 1.0, 0.5
# m and rad the robot's pose in the map may change during a save: a standing robot's sway
STILL_M, STILL_RAD = 0.10, 0.10
# s of wall time between two looks at that pose
LOOK_PERIOD = 0.1


class PlacesNode(Node):
    """Serve /places/save and /places/list; needs a multi-threaded executor."""

    def __init__(self, **node_kwargs):
        """Read the parameters and start listening."""
        super().__init__('places', **node_kwargs)
        self.root = os.path.expanduser(
            self.declare_parameter('places_dir', '').value or places.storage_dir())
        self.robot = self.declare_parameter('robot', '').value
        self.base_frame = self.declare_parameter('base_frame', 'base_footprint').value
        self.graph_timeout = float(self.declare_parameter('graph_timeout', 30.0).value)
        self.map_timeout = float(self.declare_parameter('map_timeout', 15.0).value)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.saving = threading.Lock()
        # a place whose replacing a killed bringup left half done
        try:
            places.recover(self.root)
        except (ValueError, OSError) as error:
            self.get_logger().error(f'an interrupted save could not be put right: {error}')
        self.new_map = threading.Condition()
        self.map, self.map_count = None, 0
        self.workspace, self.workspace_heard = None, None
        # the save waits inside its callback for the others
        group = ReentrantCallbackGroup()
        self.graph_client = self.create_client(SerializePoseGraph, SERIALIZE_SERVICE,
                                               callback_group=group)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, 1, callback_group=group)
        self.create_subscription(String, STATE_TOPIC, self._on_workspace, 1,
                                 callback_group=group)
        self.create_service(SavePlace, '/places/save', self._on_save, callback_group=group)
        self.create_service(Trigger, '/places/list', self._on_list, callback_group=group)

    def _on_map(self, msg):
        """Keep the newest map."""
        with self.new_map:
            self.map, self.map_count = msg, self.map_count + 1
            self.new_map.notify_all()

    def _on_workspace(self, msg):
        """Keep the newest workspace state and when it came."""
        self.workspace = WorkspaceState.from_json(msg.data)
        self.workspace_heard = self.get_clock().now()

    def _on_list(self, _request, response):
        """Answer with the saved places, or why they cannot be read."""
        try:
            response.success, response.message = True, places.describe(self.root)
        except OSError as error:
            response.success, response.message = False, f'cannot read {self.root}: {error}'
        return response

    def _on_save(self, request, response):
        """Save a place and say what is in it, or why nothing was saved."""
        if not self.saving.acquire(blocking=False):
            response.message = 'another save is running'
            return response
        try:
            response.message = self.save(request.name, request.overwrite)
            response.path = os.path.join(self.root, request.name)
            response.success = True
            self.get_logger().info(response.message)
        except (ValueError, OSError) as error:
            response.message = f'not saved: {error}'
            self.get_logger().error(response.message)
        finally:
            self.saving.release()
        return response

    def save(self, name, overwrite):
        """Write the place; return what was saved. ValueError or OSError: nothing was."""
        with places.new_place(self.root, name, overwrite) as (folder, map_id):
            spot = self._robot_pose()
            self._write_graph(folder, spot)
            grid = self._next_map(spot)
            info = grid.info
            origin = info.origin.position
            places.write_map(folder, np.array(grid.data, dtype=np.int16).reshape(
                info.height, info.width), info.resolution,
                (origin.x, origin.y, yaw_of(info.origin.orientation)))
            self._check_still(spot)
            polygon, said = self._polygon()
            if polygon is not None:
                places.write_polygon(folder, map_id, polygon)
            elif os.path.exists(os.path.join(self.root, name, places.POLYGON)):
                raise ValueError(f'{name!r} has a polygon and this save would have none ({said}). '
                                 'Confirm the polygon first, or choose another name')
            places.finish_place(folder, map_id, name, self.robot, info.resolution,
                                {SAVED_HERE: spot})
        return f'saved {name!r} in {self.root}: a {info.width} x {info.height} cell map, {said}'

    def _robot_pose(self):
        """Return the robot's (x, y, yaw) in the map; ValueError when it is not known now."""
        try:
            tf = self.tf_buffer.lookup_transform(places.MAP_FRAME, self.base_frame, Time())
        except TransformException as error:
            raise ValueError(f'the robot is not in the map: {error}') from None
        age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        if age > POSE_MAX_AGE:
            raise ValueError(f"the robot's pose in the map is {age:.1f} s old")
        t = tf.transform.translation
        return t.x, t.y, yaw_of(tf.transform.rotation)

    def _check_still(self, spot):
        """Raise ValueError when the robot's pose in the map is not `spot` (x, y, yaw) any more."""
        here = self._robot_pose()
        if (math.dist(spot[:2], here[:2]) > STILL_M
                or abs(math.remainder(here[2] - spot[2], 2 * math.pi)) > STILL_RAD):
            raise ValueError('the robot moved, or its place in the map changed; let it stand '
                             'still and save again')

    def _wait_still(self, done, timeout, spot):
        """Call done(s to wait) until it is true or `timeout` s are over; return its answer."""
        end = time.monotonic() + timeout
        while not done(LOOK_PERIOD):
            self._check_still(spot)
            if time.monotonic() >= end:
                return False
        return True

    def _write_graph(self, folder, spot):
        """Have slam_toolbox write its pose graph into folder while the robot stays at spot."""
        if not self.graph_client.wait_for_service(timeout_sec=2.0):
            raise ValueError(f'{SERIALIZE_SERVICE} is not available')
        done = threading.Event()
        future = self.graph_client.call_async(
            SerializePoseGraph.Request(filename=os.path.join(folder, places.GRAPH)))
        future.add_done_callback(lambda _: done.set())
        if not self._wait_still(done.wait, self.graph_timeout, spot):
            raise ValueError(f'slam_toolbox did not write the graph in {self.graph_timeout:.0f} s')
        if future.result().result != SerializePoseGraph.Response.RESULT_SUCCESS:
            raise ValueError('slam_toolbox could not write the graph')

    def _next_map(self, spot):
        """Return the next /map to arrive while the robot stays at spot."""
        before = self.map_count

        def arrived(seconds):
            """Wait up to `seconds` for a map after `before`."""
            with self.new_map:
                return self.new_map.wait_for(lambda: self.map_count > before, seconds)
        if not self._wait_still(arrived, self.map_timeout, spot):
            raise ValueError(f'no /map came in {self.map_timeout:.0f} s')
        return self.map

    def _polygon(self):
        """Return (the polygon in force, what to say of it), or (None, why there is none)."""
        heard = self.workspace_heard
        if heard is None or (self.get_clock().now() - heard).nanoseconds * 1e-9 > STATE_MAX_AGE:
            return None, 'NO polygon: the workspace node is silent'
        state = self.workspace
        if not state.ready:
            return None, f'NO polygon: {state.reason}'
        polygon = state.workspace.polygon.tolist()
        return polygon, f'with the polygon of {len(polygon)} points'


def main(args=None):
    """Run the places node until interrupted."""
    rclpy.init(args=args)
    node = PlacesNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
