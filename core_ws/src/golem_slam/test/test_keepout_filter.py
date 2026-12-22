"""Test that Nav2's planner server takes over a changed workspace, with a map that stays quiet."""
import os
import subprocess
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '98'  # never 0 (the real robots) or 1 (the sim)

from ament_index_python.packages import get_package_prefix  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from lifecycle_msgs.srv import ChangeState  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402

from golem_slam import workspace_node  # noqa: E402

NAV2 = os.path.join(os.path.dirname(__file__), '..', 'config', 'h12', 'nav2.yaml')
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
# m, round the robot at the map's middle, far from the costmap's corner
FIRST = [(-4.0, -3.0), (2.2, -3.0), (2.2, 3.0), (-4.0, 3.0)]
SECOND = [(-2.2, -3.0), (4.0, -3.0), (4.0, 3.0), (-2.2, 3.0)]


class _Planner:
    """Run planner_server with the H1-2's nav2.yaml on an empty square map published once."""

    def __init__(self, tmp_path, size):
        """Start it and the workspace node; `size`: the map's side in m."""
        self.size, self.costmap = size, None
        params = tmp_path / 'nav2.yaml'
        with open(NAV2) as source:
            params.write_text(source.read().replace('${use_sim_time}', 'false'))
        self.helper = rclpy.create_node('keepout_test_world')
        self.tf = TransformBroadcaster(self.helper)
        self.helper.create_timer(0.05, self._broadcast)
        self.maps = self.helper.create_publisher(OccupancyGrid, '/projected_map', LATCHED)
        self.helper.create_subscription(OccupancyGrid, '/global_costmap/costmap',
                                        lambda msg: setattr(self, 'costmap', msg), LATCHED)
        self.node = workspace_node.WorkspaceNode()
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.helper)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        self.log = open(tmp_path / 'planner.log', 'w')
        self.process = subprocess.Popen(
            [os.path.join(get_package_prefix('nav2_planner'), 'lib/nav2_planner/planner_server'),
             '--ros-args', '--params-file', str(params)],
            stdout=self.log, stderr=subprocess.STDOUT)
        change = self.helper.create_client(ChangeState, '/planner_server/change_state')
        assert change.wait_for_service(timeout_sec=20.0)
        self.publish_map()
        for transition in (1, 3):  # configure, activate
            request = ChangeState.Request()
            request.transition.id = transition
            future = change.call_async(request)
            assert self.wait(future.done, 20.0) and future.result().success
        assert self.wait(lambda: self.costmap is not None
                         and self.costmap.info.width == round(size / 0.1))
        # past the refresh the map itself causes, which would take in any mask
        time.sleep(2.0)

    def _broadcast(self):
        """Put the robot at the map's origin."""
        for parent, child in (('map', 'odom'), ('odom', 'base_footprint')):
            t = TransformStamped()
            t.header.stamp = self.helper.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = parent, child
            t.transform.rotation.w = 1.0
            self.tf.sendTransform(t)

    def publish_map(self):
        """Publish the empty map."""
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.info.resolution = 0.1
        msg.info.width = msg.info.height = round(self.size / 0.1)
        msg.info.origin.position.x = msg.info.origin.position.y = -self.size / 2
        msg.info.origin.orientation.w = 1.0
        msg.data = [0] * msg.info.width ** 2
        self.maps.publish(msg)

    @staticmethod
    def wait(predicate, timeout=5.0):
        """Wait up to timeout s for predicate(); return its last value."""
        end = time.monotonic() + timeout
        while time.monotonic() < end and not predicate():
            time.sleep(0.02)
        return predicate()

    def confirm(self, polygon):
        """Confirm a polygon with no new map; the node counts the last one as live."""
        self.node.map_timeout = 1e9
        self.node.draft = list(polygon)
        self.node.confirm()

    def lethal(self):
        """Return how many cells of the planner's costmap are lethal."""
        return int((np.array(self.costmap.data) == 100).sum())

    def close(self):
        """Stop the server and both nodes."""
        self.process.terminate()
        self.process.wait(timeout=15.0)
        self.log.close()
        self.executor.shutdown()
        self.thread.join(timeout=5.0)
        self.node.destroy_node()
        self.helper.destroy_node()


@pytest.fixture(scope='module', autouse=True)
def ros():
    """Initialise rclpy once for the module."""
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def planner(tmp_path, request):
    """Return a _Planner on a map of request.param m, closed after the test."""
    p = _Planner(tmp_path, request.param)
    yield p
    p.close()


@pytest.mark.parametrize('planner', [20.0, 40.0], indirect=True)
def test_a_changed_workspace_reaches_the_planner_without_a_new_map(planner):
    """Confirmed, redrawn and cleared, the costmap follows each time."""
    for polygon in (FIRST, SECOND):
        planner.confirm(polygon)
        assert planner.wait(lambda: planner.node.state().ready), planner.node.state().reason
        assert planner.wait(lambda: workspace_node.shows_keepout(
            planner.costmap, planner.node.workspace))
        free = planner.costmap.info.width ** 2 - planner.lethal()
        room = (6.2 - 2 * planner.node.workspace.centre_margin) * (
            6.0 - 2 * planner.node.workspace.centre_margin)
        assert free * 0.01 == pytest.approx(room, rel=0.15)
    planner.node.clear()
    assert planner.wait(lambda: planner.lethal() == 0)


@pytest.mark.parametrize('planner', [40.0], indirect=True)
def test_a_mask_the_planner_only_partly_takes_is_never_ready(planner, monkeypatch):
    """With the mask's own size Nav2 leaves part of it out, and the node notices."""
    monkeypatch.setattr(workspace_node, 'MASK_CELLS', 1)
    planner.confirm(FIRST)
    time.sleep(3.0)
    assert not planner.node.state().ready and planner.lethal() > 0
    planner.publish_map()
    assert planner.wait(lambda: planner.node.state().ready)
