"""Tests of the floor map: tilted floors, steps, drops, the blind ring and clouds without floor."""
import time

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
        stamp = other.get_clock().now().to_msg()
        tf = []
        for child, z in (('body', 1.5), ('base_footprint', 0.0)):
            t = TransformStamped(header=Header(stamp=stamp, frame_id='map'), child_frame_id=child)
            t.transform.translation.z, t.transform.rotation.w = z, 1.0
            tf.append(t)
        scan = _scan(_box(2.0, 2.5, -0.3, 0.3, 0.5)) - [0.0, 0.0, 1.5]
        cloud = point_cloud2.create_cloud_xyz32(Header(stamp=stamp, frame_id='body'), scan)
        end = time.monotonic() + 20.0
        while not heard and time.monotonic() < end:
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
