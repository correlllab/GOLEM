"""
Save the octree, the floor and the confirmed workspace polygon as a named place.

/places/save (custom_ros_messages/SavePlace) has octomap_server's saver write the octree, adds
the floor's heights from /floor_map and the polygon in force, and puts all in <places_dir>/<name>
(golem_slam.places describes the folder). Without a floor map it saves the rest and says so. It
fails, leaving nothing, when no octree comes and when it would replace a place that
has a polygon by one without.

/places/list (std_srvs/Trigger) answers with the saved places as text.

ROS parameters: places_dir (path; '' for places.storage_dir()), robot (name stored with a
place), octree_timeout (s of wall time to wait for the octree).
"""
import os
import subprocess

import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from custom_ros_messages.srv import SavePlace
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger

from golem_slam import places
from golem_slam.floor_map import FLOOR, LOADED
from golem_slam.workspace import WorkspaceState
from golem_slam.workspace_node import STATE_TOPIC

# octomap_server's own saver, which asks /octomap_full for the tree
SAVER = ('octomap_server', 'octomap_saver_node')
# s: a workspace state older than this is not known
STATE_MAX_AGE = 1.0
# s: the floor map comes once a second
FLOOR_MAX_AGE = 5.0


class PlacesNode(Node):
    """Serve /places/save and /places/list; needs a multi-threaded executor."""

    def __init__(self, **node_kwargs):
        """Read the parameters and start listening."""
        super().__init__('places', **node_kwargs)
        self.root = os.path.expanduser(
            self.declare_parameter('places_dir', '').value or places.storage_dir())
        self.robot = self.declare_parameter('robot', '').value
        self.octree_timeout = float(self.declare_parameter('octree_timeout', 30.0).value)
        # a place whose replacing a killed bringup left half done
        try:
            places.recover(self.root)
        except (ValueError, OSError) as error:
            self.get_logger().error(f'an interrupted save could not be put right: {error}')
        self.workspace, self.workspace_heard = None, None
        self.create_subscription(String, STATE_TOPIC, self._on_workspace, 1)
        self.floor, self.floor_heard = None, None
        self.create_subscription(
            PointCloud2, '/floor_map', self._on_floor,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # the workspace state goes on coming while a save waits for the octree
        group = MutuallyExclusiveCallbackGroup()
        self.create_service(SavePlace, '/places/save', self._on_save, callback_group=group)
        self.create_service(Trigger, '/places/list', self._on_list, callback_group=group)

    def _on_workspace(self, msg):
        """Keep the newest workspace state and when it came."""
        self.workspace = WorkspaceState.from_json(msg.data)
        self.workspace_heard = self.get_clock().now()

    def _on_floor(self, msg):
        """Keep the newest floor map and when it came."""
        self.floor, self.floor_heard = msg, self.get_clock().now()

    def _on_list(self, _request, response):
        """Answer with the saved places, or why they cannot be read."""
        try:
            response.success, response.message = True, places.describe(self.root)
        except OSError as error:
            response.success, response.message = False, f'cannot read {self.root}: {error}'
        return response

    def _on_save(self, request, response):
        """Save a place and say what is in it, or why nothing was saved."""
        try:
            response.message = self.save(request.name, request.overwrite)
            response.path = os.path.join(self.root, request.name)
            response.success = True
            self.get_logger().info(response.message)
        except (ValueError, OSError) as error:
            response.message = f'not saved: {error}'
            self.get_logger().error(response.message)
        return response

    def save(self, name, overwrite):
        """Write the place; return what was saved. ValueError or OSError: nothing was."""
        with places.new_place(self.root, name, overwrite) as (folder, map_id):
            self._write_octree(os.path.join(folder, places.OCTREE))
            polygon, said = self._polygon()
            if polygon is not None:
                places.write_polygon(folder, map_id, polygon)
            elif os.path.exists(os.path.join(self.root, name, places.POLYGON)):
                raise ValueError(f'{name!r} has a polygon and this save would have none ({said}). '
                                 'Confirm the polygon first, or choose another name')
            floor, said_floor = self._floor()
            if floor is not None:
                places.write_floor(folder, floor)
            places.finish_place(folder, map_id, name, self.robot)
        return f'saved {name!r} in {self.root}: the octree, {said_floor}, {said}'

    def _write_octree(self, path):
        """Have octomap_server's saver write its tree to path; ValueError when none comes."""
        package, program = SAVER
        try:
            subprocess.run(
                [os.path.join(get_package_prefix(package), 'lib', package, program), '--ros-args',
                 '-p', f'octomap_path:={path}', '-p', 'full:=true'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=self.octree_timeout)
        except subprocess.TimeoutExpired:
            raise ValueError(f'octomap_server gave no octree in {self.octree_timeout:.0f} s'
                             ) from None

    def _floor(self):
        """Return (the floor's cells (n, 3) m, what to say of it), or (None, why there is none)."""
        heard = self.floor_heard
        if heard is None or (self.get_clock().now() - heard).nanoseconds * 1e-9 > FLOOR_MAX_AGE:
            return None, 'NO floor heights: the floor map is silent'
        cells = point_cloud2.read_points_numpy(self.floor, ('x', 'y', 'z', 'kind'))
        cells = cells[np.isin(cells[:, 3], (FLOOR, LOADED)), :3]
        if not len(cells):
            return None, 'NO floor heights: no floor was seen'
        return cells, f'the floor of {len(cells)} cells'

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
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
