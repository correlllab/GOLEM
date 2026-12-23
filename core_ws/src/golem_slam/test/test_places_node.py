"""Tests of the places node: what a save takes from the running nodes, and when it refuses."""
import os
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '98'  # never 0 (the real robots) or 1 (the sim)

from custom_ros_messages.srv import SavePlace  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import rclpy  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from slam_toolbox.srv import SerializePoseGraph  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402

from golem_slam import place_command, places  # noqa: E402
from golem_slam.places_node import PlacesNode  # noqa: E402
from golem_slam.workspace import Workspace, WorkspaceState  # noqa: E402

SQUARE = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)]
FOOTPRINT = [(0.45, 0.275), (0.45, -0.275), (-0.2, -0.275), (-0.2, 0.275)]
READY = WorkspaceState(True, '', Workspace(SQUARE, FOOTPRINT, 0.5))


class _World:
    """Stand in for slam_toolbox, the workspace node and TF, beside the places node."""

    def __init__(self, tmp_path):
        """Start everything as in a running bringup, with a confirmed polygon."""
        self.root = str(tmp_path / 'places')
        self.graph_result = SerializePoseGraph.Response.RESULT_SUCCESS
        self.graph_delay, self.maps, self.located = 0.0, True, True
        self.state = READY
        # the robot's x, and the step it makes while the graph is written, m
        self.x, self.step = 1.0, 0.0
        # the cell value of the next map; the graph's writing raises it, so a map from
        # before the graph can be told from one after
        self.cell = 0
        self.helper = rclpy.create_node('places_test_world')
        group = ReentrantCallbackGroup()
        self.tf = TransformBroadcaster(self.helper)
        self.map_pub = self.helper.create_publisher(OccupancyGrid, '/map', 1)
        self.state_pub = self.helper.create_publisher(String, '/workspace/state', 1)
        self.helper.create_timer(0.05, self._publish, callback_group=group)
        self.helper.create_service(SerializePoseGraph, '/slam_toolbox/serialize_map',
                                   self._serialize, callback_group=group)
        self.save_client = self.helper.create_client(SavePlace, '/places/save',
                                                     callback_group=group)
        self.list_client = self.helper.create_client(Trigger, '/places/list',
                                                     callback_group=group)
        self.node = PlacesNode(parameter_overrides=[
            Parameter(name, value=value) for name, value in (
                ('places_dir', self.root), ('robot', 'h12'), ('graph_timeout', 1.0),
                ('map_timeout', 1.0))])
        self.executor = MultiThreadedExecutor(num_threads=8)
        self.executor.add_node(self.helper)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        assert self.save_client.wait_for_service(timeout_sec=5.0)
        end = time.monotonic() + 5.0
        while self.node.workspace is None or not self.node.tf_buffer.can_transform(
                'map', 'base_footprint', rclpy.time.Time()):
            assert time.monotonic() < end
            time.sleep(0.02)

    def _publish(self):
        """Send the pose, the map and the workspace state, each unless switched off."""
        now = self.helper.get_clock().now().to_msg()
        if self.located:
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = now, 'map', 'base_footprint'
            t.transform.translation.x, t.transform.translation.y = self.x, 2.0
            t.transform.rotation.w = 1.0
            self.tf.sendTransform(t)
        if self.maps:
            grid = OccupancyGrid()
            grid.header.stamp = now
            grid.info.resolution, grid.info.width, grid.info.height = 0.05, 2, 1
            grid.info.origin.position.x = -3.0
            grid.info.origin.orientation.w = 1.0
            grid.data = [self.cell, -1]
            self.map_pub.publish(grid)
        if self.state is not None:
            self.state_pub.publish(String(data=self.state.to_json()))

    def _serialize(self, request, response):
        """Write the two graph files as slam_toolbox does, then change the map."""
        time.sleep(self.graph_delay)
        if self.graph_result == SerializePoseGraph.Response.RESULT_SUCCESS:
            for extension in ('posegraph', 'data'):
                with open(f'{request.filename}.{extension}', 'w') as target:
                    target.write('graph')
        self.cell, self.x = 100, self.x + self.step
        if self.step:
            time.sleep(0.2)  # the new pose gets around before the next map
        response.result = self.graph_result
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


def test_a_save_holds_the_map_after_the_graph_the_polygon_and_the_spot(world):
    """The place has all of them, and its map is one published after the graph was written."""
    result = world.save()
    assert result.success, result.message
    assert 'polygon of 4 points' in result.message
    place = places.read_place(world.root, 'kitchen')
    assert result.path == place['path'] and place['robot'] == 'h12'
    assert place['polygon'] == SQUARE and place['spots'] == {'saved_here': [1.0, 2.0, 0.0]}
    with open(os.path.join(place['path'], 'map.pgm'), 'rb') as source:
        assert np.frombuffer(source.read()[-2:], np.uint8).tolist() == [0, 205]
    assert 'kitchen: h12' in world.call(world.list_client, Trigger.Request()).message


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
    """Without a confirmed polygon, or with one in doubt, the map is saved alone and says so."""
    world.state = state
    time.sleep(1.2)
    result = world.save()
    assert result.success and 'NO polygon' in result.message and said in result.message
    assert places.read_place(world.root, 'kitchen')['polygon'] is None


@pytest.mark.parametrize('broken, said', [
    ({'graph_result': 255}, 'could not write'), ({'graph_delay': 1.5}, 'did not write'),
    ({'maps': False}, 'no /map'), ({'located': False}, 's old')])
def test_a_save_missing_a_part_leaves_nothing(world, broken, said):
    """A failed or late graph, no map or no robot pose is refused, with nothing written."""
    for name, value in broken.items():
        setattr(world, name, value)
    time.sleep(0.7)
    result = world.save()
    assert not result.success and said in result.message, result.message
    assert os.listdir(world.root) == []


@pytest.mark.parametrize('step, saved', [(0.05, True), (0.3, False)])
def test_a_robot_that_walks_during_the_save_is_refused(world, step, saved):
    """The graph and the map could differ then; the sway of standing is allowed."""
    world.step = step
    result = world.save()
    assert result.success == saved, result.message
    assert saved or ('moved' in result.message and os.listdir(world.root) == [])


def test_a_robot_that_walks_and_comes_back_is_refused(world):
    """The pose is watched all the time, not only at the start and the end."""
    world.graph_delay = 0.8
    saving = world.save_client.call_async(SavePlace.Request(name='kitchen'))
    time.sleep(0.2)
    world.x += 0.5
    time.sleep(0.3)
    world.x -= 0.5
    while not saving.done():
        time.sleep(0.01)
    assert not saving.result().success and 'moved' in saving.result().message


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


def test_only_one_save_runs(world):
    """A save asked for while another runs is refused at once; the first completes."""
    world.graph_delay = 0.7
    first = world.save_client.call_async(SavePlace.Request(name='kitchen'))
    time.sleep(0.3)
    second = world.save('hall')
    assert not second.success and 'another save' in second.message
    while not first.done():
        time.sleep(0.01)
    assert first.result().success and os.listdir(world.root) == ['kitchen']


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
