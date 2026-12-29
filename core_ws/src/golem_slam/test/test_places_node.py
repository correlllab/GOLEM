"""Tests of the places node: what a save takes from the running nodes, and when it refuses."""
from array import array
import os
import struct
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '98'  # never 0 (the real robots) or 1 (the sim)

from custom_ros_messages.srv import SavePlace  # noqa: E402
import numpy as np  # noqa: E402
from octomap_msgs.srv import GetOctomap  # noqa: E402
import pytest  # noqa: E402
import rclpy  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402
from sensor_msgs_py import point_cloud2  # noqa: E402
from std_msgs.msg import Header, String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from golem_slam import place_command, places, relocate  # noqa: E402
from golem_slam.floor_map import ASSUMED, DROP, FLOOR, LOADED  # noqa: E402
from golem_slam.places_node import PlacesNode  # noqa: E402
from golem_slam.workspace import Workspace, WorkspaceState  # noqa: E402

SQUARE = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]
FOOTPRINT = [(0.45, 0.275), (0.45, -0.275), (-0.2, -0.275), (-0.2, 0.275)]
READY = WorkspaceState(True, '', Workspace(SQUARE, FOOTPRINT, 0.5))


class _World:
    """Stand in for octomap_server and the workspace node, beside the places node."""

    def __init__(self, tmp_path):
        """Start everything as in a running bringup, with a confirmed polygon."""
        self.root = str(tmp_path / 'places')
        # whether octomap_server has a tree, and the s it takes to answer
        self.tree, self.delay, self.state = True, 0.0, READY
        self.helper = rclpy.create_node('places_test_world')
        group = ReentrantCallbackGroup()
        self.state_pub = self.helper.create_publisher(String, '/workspace/state', 1)
        self.helper.create_timer(0.05, self._publish, callback_group=group)
        self.helper.create_service(GetOctomap, '/octomap_full', self._octomap,
                                   callback_group=group)
        self.save_client = self.helper.create_client(SavePlace, '/places/save',
                                                     callback_group=group)
        self.list_client = self.helper.create_client(Trigger, '/places/list',
                                                     callback_group=group)
        self.node = PlacesNode(parameter_overrides=[
            Parameter(name, value=value) for name, value in (
                ('places_dir', self.root), ('robot', 'h12'), ('octree_timeout', 2.0))])
        self.executor = MultiThreadedExecutor(num_threads=8)
        self.executor.add_node(self.helper)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        assert self.save_client.wait_for_service(timeout_sec=5.0)
        end = time.monotonic() + 5.0
        while self.node.workspace is None:
            assert time.monotonic() < end
            time.sleep(0.02)

    def _publish(self):
        """Send the workspace state, unless there is none."""
        if self.state is not None:
            self.state_pub.publish(String(data=self.state.to_json()))

    def _octomap(self, _request, response):
        """Answer as octomap_server does, with a tree of one occupied leaf or an empty message."""
        time.sleep(self.delay)
        if self.tree:
            response.map.id, response.map.resolution = 'OcTree', 0.1
            # a node: its log-odds, and which of its eight children it has
            data = struct.pack('<fB', 0.8, 1) * relocate.DEPTH + struct.pack('<fB', 0.8, 0)
            response.map.data = array('b', data)
        return response

    def call(self, client, request, timeout=8.0):
        """Return the service's response."""
        future = client.call_async(request)
        end = time.monotonic() + timeout
        while not future.done():
            assert time.monotonic() < end
            time.sleep(0.01)
        return future.result()

    def save(self, name='kitchen', overwrite=False):
        """Call /places/save."""
        return self.call(self.save_client, SavePlace.Request(name=name, overwrite=overwrite))

    def close(self):
        """Stop the nodes."""
        self.executor.shutdown()
        self.thread.join(5.0)
        self.node.destroy_node()
        self.helper.destroy_node()


@pytest.fixture
def world(tmp_path):
    """Give a running world."""
    rclpy.init()
    w = _World(tmp_path)
    yield w
    w.close()
    rclpy.shutdown()


def test_a_save_holds_the_octree_and_the_polygon(world):
    """The place has both and nothing else, and the octree is one that relocate reads."""
    result = world.save()
    assert result.success, result.message
    assert 'polygon of 4 points' in result.message
    place = places.read_place(world.root, 'kitchen')
    assert result.path == place['path'] and place['robot'] == 'h12'
    assert place['polygon'] == SQUARE
    assert sorted(os.listdir(place['path'])) == ['octree.ot', 'place.yaml', 'polygon.yaml']
    block = relocate.read_octree(os.path.join(place['path'], places.OCTREE))
    assert block.res == 0.1 and block.cells.tolist() == [[[relocate.OCCUPIED]]]
    assert 'kitchen: h12' in world.call(world.list_client, Trigger.Request()).message


def test_a_save_holds_the_floor_that_was_seen_or_loaded(world):
    """What was only assumed, and drops, are not saved; without a floor map the save says so."""
    assert 'NO floor heights' in world.save('before').message
    fields = [PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, name in enumerate(('x', 'y', 'z', 'kind'))]
    cells = [(0.05, 0.05, 0.01, FLOOR), (0.15, 0.05, 0.02, ASSUMED), (0.25, 0.05, 0.03, DROP),
             (0.35, 0.05, 0.04, LOADED)]
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    world.helper.create_publisher(PointCloud2, '/floor_map', latched).publish(
        point_cloud2.create_cloud(Header(frame_id='map'), fields, cells))
    end = time.monotonic() + 5.0
    while world.node.floor is None:
        assert time.monotonic() < end
        time.sleep(0.02)
    result = world.save()
    assert result.success and 'floor of 2 cells' in result.message, result.message
    place = places.read_place(world.root, 'kitchen')
    floor = places.read_floor(os.path.join(place['path'], places.FLOOR))
    assert floor == pytest.approx(np.array([[0.05, 0.05, 0.01], [0.35, 0.05, 0.04]]), abs=1e-4)


def test_an_existing_name_needs_overwrite(world):
    """The second save of a name is refused, and done with overwrite."""
    assert world.save().success
    again = world.save()
    assert not again.success and 'exists' in again.message and again.path == ''
    assert world.save(overwrite=True).success


@pytest.mark.parametrize('state, said', [
    (WorkspaceState(False, 'no workspace polygon is confirmed'), 'is confirmed'),
    (WorkspaceState(False, 'the map moved', READY.workspace), 'the map moved'),
    (None, 'silent')])
def test_a_polygon_not_in_force_is_left_out_and_said(world, state, said):
    """Without a confirmed polygon, or with one in doubt, the octree is saved alone."""
    world.state = state
    time.sleep(1.2)
    result = world.save()
    assert result.success and 'NO polygon' in result.message and said in result.message
    assert places.read_place(world.root, 'kitchen')['polygon'] is None


@pytest.mark.parametrize('broken, said', [
    ({'tree': False}, 'octree.ot was not written'), ({'delay': 3.0}, 'gave no octree')])
def test_a_save_without_an_octree_leaves_nothing(world, broken, said):
    """An octomap_server with nothing to give, or too slow, is refused; nothing is written."""
    for name, value in broken.items():
        setattr(world, name, value)
    result = world.save()
    assert not result.success and said in result.message, result.message
    assert os.listdir(world.root) == []


def test_a_start_puts_an_interrupted_replacement_back_or_goes_on(tmp_path, monkeypatch):
    """The place moved aside is back under its name; a folder that cannot be mended is logged."""
    rclpy.init()
    try:
        (tmp_path / '.replaced-kitchen').mkdir()
        options = {'parameter_overrides': [Parameter('places_dir', value=str(tmp_path))]}
        PlacesNode(**options).destroy_node()
        assert os.listdir(tmp_path) == ['kitchen']

        def refuse(_root):
            """Fail as a folder without permission does."""
            raise PermissionError('no access')
        monkeypatch.setattr(places, 'recover', refuse)
        PlacesNode(**options).destroy_node()
    finally:
        rclpy.shutdown()


def test_a_polygon_is_not_lost_by_overwriting(world):
    """With none in force now, a place that has a polygon stays as it is."""
    assert world.save().success
    first = places.read_place(world.root, 'kitchen')['map_id']
    world.state = WorkspaceState(False, 'the map moved', READY.workspace)
    time.sleep(0.3)
    result = world.save(overwrite=True)
    assert not result.success and 'has a polygon' in result.message, result.message
    assert places.read_place(world.root, 'kitchen')['map_id'] == first
    assert world.save('hall').success


def test_the_command_lists_and_exits_with_the_saves_result(tmp_path, monkeypatch, capsys):
    """'list' reads the folder with no bringup; 'save' exits 1 when nothing was saved."""
    with pytest.raises(SystemExit) as done:
        place_command.main(['list', '--dir', str(tmp_path)])
    assert done.value.code == 0 and 'no places' in capsys.readouterr().out
    asked = []
    for answer, code in ((True, 0), (False, 1)):
        monkeypatch.setattr(place_command, 'save',
                            lambda *given: asked.append(given) or (answer, 'text'))
        with pytest.raises(SystemExit) as done:
            place_command.main(['save', 'kitchen', *(['--overwrite'] if answer else [])])
        assert done.value.code == code
    assert asked == [('kitchen', True), ('kitchen', False)]
