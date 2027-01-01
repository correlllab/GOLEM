"""Tests of the floor map: tilted floors, steps, drops, the blind ring and clouds without floor."""
from array import array
import time

from nav_msgs.msg import OccupancyGrid
import numpy as np
import pytest
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import TransformStamped

from golem_slam.floor_map import ASSUMED, DROP, FLOOR, FloorMap, LOADED
from golem_slam.scan_time import seconds_of

ROBOT = (0.0, 0.0)


def _map():
    """Return an empty map with the robots' limits."""
    return FloorMap(0.1, 12.0, 0.08, np.radians(8.0))


def _scan(height, blind=1.0, reach=4.0, tilt=(0.0, 0.0), seed=0):
    """Return a cloud of a floor of height(x, y) m, unseen within `blind` m, tilted (slopes)."""
    rng = np.random.default_rng(seed)
    side = np.arange(-reach + 0.02, reach, 0.04)   # some points in every cell
    xy = np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)
    xy = xy[np.hypot(*xy.T) > blind]
    z = height(*xy.T) + rng.normal(0.0, 0.01, len(xy)) + xy @ np.array(tilt)
    return np.column_stack([xy, z])


def _box(x0, x1, y0, y1, z):
    """Return height(x, y): a box or a pit of z m between those m, else the floor."""
    return lambda x, y: np.where((x > x0) & (x < x1) & (y > y0) & (y < y1), z, 0.0)


def _kind(floor, x, y):
    """Return the kind of the cell at (x, y) m, -1 for an unknown one."""
    places, _, kinds = floor.cells()
    here = np.hypot(*(places - [x, y]).T) < 0.06
    return int(kinds[here][0]) if here.any() else -1


def _share(floor, kind, within=3.5):
    """Return the share of the known cells within `within` m of the origin of this kind."""
    places, _, kinds = floor.cells()
    return float((kinds[np.hypot(*places.T) < within] == kind).mean())


def _heights(floor):
    """Return (places, heights) of the cells that are floor, seen or assumed."""
    places, height, kinds = floor.cells()
    return places[kinds != DROP], height[kinds != DROP]


@pytest.mark.parametrize('tilt', [(0.0, 0.0), (0.024, 0.0), (0.03, -0.04), (-0.07, 0.0)])
def test_it_follows_a_tilted_floor_and_not_what_stands_on_it(tilt):
    """Up to 4 deg, where the floor leaves z = 0 by 0.28 m; a box 0.2 m high is not its height."""
    floor = _map()
    for seed in range(3):
        assert floor.add(_scan(_box(2.0, 2.5, -0.3, 0.3, 0.2), tilt=tilt, seed=seed), ROBOT)
    places, height = _heights(floor)
    assert np.abs(height - places @ np.array(tilt)).max() < 0.04
    assert _kind(floor, 2.25, 0.05) == -1, 'nobody saw the floor there'
    assert _share(floor, DROP) == 0.0


@pytest.mark.parametrize('depth', [0.12, 0.3, 1.0])
def test_a_pit_that_is_seen_is_a_drop(depth):
    """SAFETY: a floor that goes on lower is a drop as far as it is seen, and not walkable."""
    floor = _map()
    for seed in range(3):
        floor.add(_scan(_box(1.5, 9.0, -9.0, 9.0, -depth), seed=seed), ROBOT)
    assert _kind(floor, 1.95, 0.05) == DROP
    assert _kind(floor, 1.25, 0.05) == FLOOR
    assert _kind(floor, -1.55, 0.05) == FLOOR


def test_an_edge_without_a_point_below_it_stays_unknown():
    """SAFETY: the map claims nothing where it saw nothing; the caller must not walk there."""
    floor = _map()
    scan = _scan(lambda x, y: 0.0 * x)
    floor.add(scan[scan[:, 0] < 1.5], ROBOT)
    assert _kind(floor, 1.95, 0.05) == -1


def test_one_stray_point_below_the_floor_is_no_drop():
    """A mirror's point under the floor is no edge."""
    floor = _map()
    scan = _scan(lambda x, y: 0.0 * x)
    floor.add(np.vstack([scan, [[2.05, 0.05, -0.6]]]), ROBOT)
    assert _kind(floor, 2.05, 0.05) == FLOOR


def test_the_ring_nobody_sees_is_assumed_until_it_is_seen():
    """SAFETY: it is marked and goes on at the floor's slope, and real floor replaces it."""
    floor = _map()
    floor.add(_scan(lambda x, y: 0.0 * x, blind=0.6, tilt=(0.03, 0.0)), ROBOT)
    assert _kind(floor, 0.05, 0.05) == ASSUMED
    places, height, kinds = floor.cells()
    ring = kinds == ASSUMED
    assert np.abs(height[ring] - 0.03 * places[ring, 0]).max() < 0.02
    floor.add(_scan(lambda x, y: 0.0 * x, blind=0.0, tilt=(0.03, 0.0)), (1.5, 1.5))
    assert _share(floor, ASSUMED) == 0.0


def test_no_ring_is_assumed_towards_a_side_without_floor():
    """SAFETY: with nothing seen on one side, that side of the ring stays unknown."""
    floor = _map()
    scan = _scan(lambda x, y: 0.0 * x)
    floor.add(scan[scan[:, 0] < 0.3], ROBOT)
    assert _kind(floor, -0.55, 0.05) == ASSUMED
    assert _kind(floor, 0.75, 0.15) == -1


def test_a_robot_on_a_ramp_keeps_its_floor():
    """The floor under the robot rises past where the first one was looked for."""
    floor = _map()

    def ramp(x, y):
        """Return a floor that climbs 5 deg from x = 1 m on."""
        return np.tan(np.radians(5.0)) * np.maximum(0.0, x - 1.0)

    for step in range(10):
        x = 0.5 * step
        scan = _scan(ramp, reach=6.0, seed=step)
        near = np.hypot(scan[:, 0] - x, scan[:, 1])
        assert floor.add(scan[(near > 1.0) & (near < 3.0)], (x, 0.0)), x
    places, height = _heights(floor)
    assert np.abs(height - ramp(*places.T)).max() < 0.05
    assert _share(floor, DROP, 5.5) == 0.0


def test_a_person_walking_by_changes_no_floor():
    """Feet and legs over known floor lift it nowhere and leave no drop behind."""
    floor, rng = _map(), np.random.default_rng(3)
    for seed in range(3):
        floor.add(_scan(lambda x, y: 0.0 * x, seed=seed), ROBOT)
    for step in range(12):
        at = np.array([1.6, -1.8 + 0.3 * step])
        scan = _scan(lambda x, y: 0.0 * x, seed=10 + step)
        scan = scan[np.hypot(*(scan[:, :2] - at).T) > 0.2]
        turn, high = rng.uniform(0.0, 2.0 * np.pi, 200), rng.uniform(0.02, 1.8, 200)
        legs = np.column_stack([at[0] + 0.2 * np.cos(turn), at[1] + 0.2 * np.sin(turn), high])
        floor.add(np.vstack([scan, legs]), ROBOT)
        assert np.abs(_heights(floor)[1]).max() < 0.05
        assert _share(floor, DROP) == 0.0


def test_a_floor_that_changed_gives_way_to_what_is_seen():
    """Heights that are no longer true, as FAST-LIO's drift leaves them, are gone in 5 looks."""
    floor = _map()
    for seed in range(5):
        floor.add(_scan(lambda x, y: 0.0 * x + 0.07, seed=seed), ROBOT)
    for seed in range(5):
        floor.add(_scan(lambda x, y: 0.0 * x, seed=seed), ROBOT)
    places, height = _heights(floor)
    seen = (np.hypot(*places.T) > 1.1) & (np.hypot(*places.T) < 3.5)
    assert np.abs(height[seen]).max() < 0.03


def test_a_covered_pit_is_floor_again():
    """A drop is forgotten once floor is seen in its place, after at most 7 looks."""
    floor = _map()
    for seed in range(6):
        floor.add(_scan(_box(1.5, 2.2, -0.4, 0.4, -0.3), seed=seed), ROBOT)
    assert _kind(floor, 1.85, 0.05) == DROP
    for seed in range(7):
        floor.add(_scan(lambda x, y: 0.0 * x, seed=seed), ROBOT)
    assert _kind(floor, 1.85, 0.05) == FLOOR
    assert _share(floor, DROP) == 0.0


def test_a_loaded_floor_is_marked_and_gives_way_at_the_first_look():
    """A saved floor 6 cm wrong is there at once, and where it is seen nothing of it is left."""
    floor = _map()
    side = np.arange(-4.95, 5.0, 0.1)
    xy = np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)
    floor.start_from(np.column_stack([xy, np.full(len(xy), 0.06)]))
    assert _kind(floor, 2.05, 0.05) == LOADED
    floor.add(_scan(lambda x, y: 0.0 * x, reach=3.0), ROBOT)
    places, height, kinds = floor.cells()
    seen = height[kinds == FLOOR]
    assert len(seen) > 2000 and abs(seen.mean()) < 0.015 and np.abs(seen).max() < 0.045
    assert _kind(floor, 4.55, 0.05) == LOADED and _kind(floor, 0.05, 0.05) == LOADED


def _voxels(x0, x1, y0, y1, z0, z1):
    """Return the centres of OctoMap's 0.1 m voxels that a box between those m would fill."""
    def centres(a, b):
        """Return the voxels' centres along one axis."""
        return np.arange(np.floor(a / 0.1 + 1e-6), np.ceil(b / 0.1 - 1e-6)) * 0.1 + 0.05
    return np.stack(np.meshgrid(centres(x0, x1), centres(y0, y1), centres(z0, z1)),
                    axis=-1).reshape(-1, 3)


def _stands(floor, voxels, x, y):
    """Return (whether something stands at (x, y) m, whether the floor there is known)."""
    stands, known = floor.stands_on_floor(voxels, 0.09, 1.9)
    (i, j), = floor.index([[x, y]])[0]
    return bool(stands[i, j]), bool(known[i, j])


def test_floor_that_lies_too_high_is_no_obstacle_and_a_box_on_it_is_one():
    """At 2.5 deg the floor 3 m off fills voxels over 0.15 m, which z alone calls obstacles."""
    floor, slope = _map(), np.tan(np.radians(2.5))
    for seed in range(3):
        floor.add(_scan(_box(2.0, 2.5, -0.3, 0.3, 0.3), tilt=(slope, 0.0), seed=seed), ROBOT)
    ground = _voxels(3.0, 3.8, -1.0, 1.0, 0.13, 0.17)
    assert ground[:, 2].max() > 0.14
    box = _voxels(2.0, 2.5, -0.3, 0.3, 0.1, 0.4)
    everything = np.vstack([ground, box])
    assert _stands(floor, everything, 3.45, 0.05) == (False, True)
    assert _stands(floor, everything, 2.25, 0.05) == (True, True)
    lamp = _voxels(1.5, 1.7, -0.1, 0.1, 2.1, 2.3)
    assert _stands(floor, lamp, 1.55, 0.05) == (False, True)


@pytest.mark.parametrize('high', [0.15, 0.2])
def test_a_low_thing_stays_blocked_where_the_floor_is_known_too_high(high):
    """SAFETY: with the floor 5 cm too high beside it, a thing of 15 to 20 cm still stands."""
    floor = _map()
    for seed in range(3):
        floor.add(_scan(lambda x, y: 0.0 * x + 0.05, seed=seed), ROBOT)
    assert _stands(floor, _voxels(2.0, 2.3, 0.0, 0.3, 0.0, high), 2.15, 0.15) == (True, True)


def test_far_from_known_floor_nothing_is_said():
    """SAFETY: beyond 2 m from floor that was seen, OctoMap's own judgement has to stay."""
    floor = _map()
    assert _stands(floor, _voxels(1.0, 1.2, 0.0, 0.2, 0.0, 1.0), 1.05, 0.05) == (False, False)
    floor.add(_scan(lambda x, y: 0.0 * x, reach=2.0), ROBOT)
    assert _stands(floor, _voxels(3.0, 3.2, 0.0, 0.2, 0.0, 1.0), 3.05, 0.05) == (True, True)
    assert _stands(floor, _voxels(5.0, 5.2, 0.0, 0.2, 0.0, 1.0), 5.05, 0.05) == (False, False)


def test_the_node_judges_octomaps_map_anew():
    """
    Floor blocked by z is free, a thing and a drop are blocked, unknown stays unknown.

    The grid's rows are y and its columns x, and its origin is not the floor map's.
    """
    from golem_slam.floor_map_node import FloorMapNode
    rclpy.init()
    node = FloorMapNode()
    try:
        sent = []
        node.projection.publish = sent.append
        tilt = (0.05, 0.0)
        for seed in range(3):
            node.map.add(_scan(_box(-2.5, -1.5, 1.0, 2.0, -0.3), tilt=tilt, seed=seed), ROBOT)
        voxels = np.vstack([_voxels(3.0, 3.5, -1.0, 1.0, 0.13, 0.17),
                            _voxels(1.5, 1.8, -1.5, -1.2, 0.1, 0.6)])
        grid = OccupancyGrid()
        grid.header.stamp.sec = 7
        grid.info.resolution, grid.info.width, grid.info.height = 0.1, 80, 60
        grid.info.origin.position.x, grid.info.origin.position.y = -4.0, -3.0
        old = np.zeros((60, 80), np.int8)
        old[:, :5] = -1
        for x, y, _ in voxels:
            old[int(np.floor((y + 3.0) / 0.1)), int(np.floor((x + 4.0) / 0.1))] = 100
        grid.data = array('b', old.tobytes())
        cloud = point_cloud2.create_cloud_xyz32(Header(frame_id='map'), voxels)
        node.pair(voxels=cloud)
        node.pair(grid=grid)
        node.project()
        assert not sent, 'the voxels of another update'
        cloud.header.stamp.sec = 7
        node.pair(voxels=cloud)
        node.project()
        node.project()
        assert len(sent) == 1, 'once per update'
        new = np.array(sent[0].data, np.int8).reshape(60, 80)

        def at(x, y):
            """Return what the new map says of a place in m."""
            return new[int(np.floor((y + 3.0) / 0.1)), int(np.floor((x + 4.0) / 0.1))]

        assert at(3.25, 0.05) == 0 and at(1.65, -1.35) == 100 and at(-1.95, 1.55) == 100
        assert at(1.05, -0.05) == 0 and (new[:, :5] == -1).all()
        assert (new == 100).sum() < 9 + 120
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize('hz', [10, 20, 30])
def test_a_look_is_a_tenth_of_a_second_of_scans(hz):
    """
    The map sees as many points at any scan rate, each scan from its own pose.

    The newest scan whose pose is known counts, also when the poses come 0.4 s late.
    """
    from golem_slam.floor_map_node import FloorMapNode
    rclpy.init()
    node = FloorMapNode()
    try:
        looks = []
        node.map.add = lambda points, robot: looks.append((points, robot)) or True
        for k in range(hz):
            stamp = rclpy.time.Time(nanoseconds=10 * 10**9 + k * 10**9 // hz).to_msg()
            node.hear(point_cloud2.create_cloud_xyz32(
                Header(stamp=stamp, frame_id='body'), [(k / hz, 0.0, 0.0)] * (600 // hz)))
            for child in ('body', 'base_footprint') if k / hz < 0.6 else ():
                t = TransformStamped(header=Header(stamp=stamp, frame_id='map'),
                                     child_frame_id=child)
                t.transform.translation.x, t.transform.rotation.w = -k / hz, 1.0
                node.buffer.set_transform(t, 'test')
        node.take()
        (points, robot), = looks
        assert len(points) == 60 and np.allclose(points, 0.0, atol=1e-6)
        assert -0.6 < robot[0] < -0.45
        assert all(seconds_of(msg) > 10.55 for msg in node.waiting)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_before_any_floor_is_known_the_map_is_octomaps():
    """SAFETY: at the start there is no map or OctoMap's own, never an empty or a free one."""
    from golem_slam.floor_map_node import FloorMapNode
    rclpy.init()
    node = FloorMapNode()
    try:
        sent = []
        node.projection.publish = sent.append
        node.project()
        voxels = _voxels(1.5, 1.8, -1.5, -1.2, 0.1, 0.6)
        grid = OccupancyGrid()
        grid.info.resolution, grid.info.width, grid.info.height = 0.1, 40, 40
        grid.info.origin.position.x = grid.info.origin.position.y = -2.0
        old = np.random.default_rng(0).choice([-1, 0, 100], (40, 40)).astype(np.int8)
        grid.data = array('b', old.tobytes())
        node.pair(grid=grid)
        node.project()
        assert not sent
        node.pair(voxels=point_cloud2.create_cloud_xyz32(Header(frame_id='map'), voxels))
        node.project()
        assert len(sent) == 1 and (np.array(sent[0].data, np.int8).reshape(40, 40) == old).all()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_one_look_below_the_floor_blocks_nothing_and_three_do():
    """SAFETY: a real edge blocks from the third cloud on, and until its floor is seen again."""
    floor = _map()
    pit = _box(1.5, 2.0, -0.5, 0.5, -0.3)
    floor.add(_scan(lambda x, y: 0.0 * x), ROBOT)
    here = tuple(floor.index(np.array([[1.75, 0.05]]))[0][0])
    looks = []
    for seed in range(4):
        floor.add(_scan(pit, seed=seed), ROBOT)
        looks.append(bool(floor.edges()[here]))
    assert not looks[0] and not looks[1] and looks[3]
    floor.add(_scan(lambda x, y: 0.0 * x, seed=9), ROBOT)
    assert floor.edges()[here], 'one look at floor does not clear an edge'
    for seed in range(8):
        floor.add(_scan(lambda x, y: 0.0 * x, seed=20 + seed), ROBOT)
    assert not floor.edges().any()
    floor.edge[here] = True
    assert not floor.edges().any(), 'one cell alone'


def test_batches_lose_no_message_and_hide_no_error():
    """All of a burst on one topic is handled, and what a callback raises ends the node."""
    from golem_slam.floor_map_node import spin
    rclpy.init()
    node, other = rclpy.create_node('batches'), rclpy.create_node('other')
    try:
        heard = []

        def on_message(msg):
            """Keep it, and fail at the last one."""
            heard.append(msg.frame_id)
            if msg.frame_id == '29':
                raise ValueError('the last one')

        node.create_subscription(Header, 'burst', on_message, 100)
        burst = other.create_publisher(Header, 'burst', 100)
        end = time.monotonic() + 10.0
        while not burst.get_subscription_count() and time.monotonic() < end:
            time.sleep(0.05)
        for k in range(30):
            burst.publish(Header(frame_id=str(k)))
        with pytest.raises(ValueError, match='the last one'):
            spin(node)
        assert heard == [str(k) for k in range(30)]
    finally:
        node.destroy_node()
        other.destroy_node()
        rclpy.try_shutdown()


def test_the_node_publishes_what_it_saw():
    """A cloud in the body's frame goes through TF at its stamp and comes out as cells in map."""
    from golem_slam.floor_map_node import FloorMapNode
    rclpy.init()
    node, other = FloorMapNode(), rclpy.create_node('other')
    try:
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        heard = []
        other.create_subscription(PointCloud2, 'floor_map', heard.append, latched)
        poses, clouds = other.create_publisher(TFMessage, '/tf', 10), \
            other.create_publisher(PointCloud2, 'cloud', 10)
        tf = []
        for child, z in (('body', 1.5), ('base_footprint', 0.0)):
            t = TransformStamped(header=Header(frame_id='map'), child_frame_id=child)
            t.transform.translation.z, t.transform.rotation.w = z, 1.0
            tf.append(t)
        scan = _scan(_box(2.0, 2.5, -0.3, 0.3, 0.5)) - [0.0, 0.0, 1.5]
        cloud = point_cloud2.create_cloud_xyz32(Header(frame_id='body'), scan)
        end, due = time.monotonic() + 20.0, 0.0
        while not heard and time.monotonic() < end:
            if time.monotonic() >= due:   # ten scans a second
                due = time.monotonic() + 0.1
                for msg in (*tf, cloud):
                    msg.header.stamp = other.get_clock().now().to_msg()
                poses.publish(TFMessage(transforms=tf))
                clouds.publish(cloud)
            rclpy.spin_once(node, timeout_sec=0.01)
            rclpy.spin_once(other, timeout_sec=0.01)
        assert heard and heard[0].header.frame_id == 'map'
        cells = point_cloud2.read_points_numpy(heard[0], ('x', 'y', 'z', 'kind'))
        assert {FLOOR, ASSUMED} == set(cells[:, 3].astype(int))
        seen = cells[cells[:, 3] == FLOOR]
        assert np.abs(seen[:, 2]).max() < 0.05
    finally:
        node.destroy_node()
        other.destroy_node()
        rclpy.try_shutdown()
