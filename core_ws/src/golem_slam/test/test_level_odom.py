"""Test level_odom's floor search, stillness check and odom -> base_footprint."""
import numpy as np
import pytest
import rclpy.time

from golem_slam.level_odom import find_floor_height, motion_spread
from golem_slam.robot_geometry import rpy_to_matrix

RNG = np.random.default_rng(0)


def plane(n, z, half=4.0, noise=0.01):
    """Return n points of a horizontal square (half-width half, m) at height z with noise."""
    xy = RNG.uniform(-half, half, (n, 2))
    return np.column_stack([xy, z + RNG.normal(0.0, noise, n)])


def test_floor_below_denser_table_and_sparse_reflections():
    """The floor wins over a denser seat above it and sparse reflections below it."""
    # Lidar at the origin, 1.7 m above the floor.
    floor = plane(3000, -1.7)
    seat = plane(8000, -1.25, half=0.5)        # denser than the floor, below min_depth
    reflections = plane(100, -2.4)             # stray points below the floor
    wall = np.column_stack([np.full(2000, 3.0), RNG.uniform(-3, 3, 2000),
                            RNG.uniform(-1.7, 1.0, 2000)])
    pts = np.vstack([floor, seat, reflections, wall])
    h = find_floor_height(pts, np.array([0.0, 0.0, 1.0]), 0.0, 1.0, 300)
    assert abs(h - (-1.7)) < 0.01


def test_floor_in_tilted_frame():
    """The floor is found along up in a pitched frame like camera_init."""
    # Points expressed in a frame pitched 0.24 rad, like camera_init.
    rot = rpy_to_matrix(0.0, 0.24, 0.0)
    pts = plane(5000, -1.6) @ rot            # world -> tilted: p_t = R^T p_w
    up = rot.T @ np.array([0.0, 0.0, 1.0])
    h = find_floor_height(pts, up, 0.0, 1.0, 300)
    assert abs(h - (-1.6)) < 0.01


def test_ramp_rejected_and_no_floor():
    """A sloped plane and too few points both give no floor."""
    ramp = plane(5000, 0.0)
    ramp[:, 2] += 0.3 * ramp[:, 0] - 1.7     # ~17 deg slope
    assert find_floor_height(ramp, np.array([0.0, 0.0, 1.0]), 0.0, 0.5, 300) is None
    assert find_floor_height(plane(100, -1.7), np.array([0.0, 0.0, 1.0]),
                             0.0, 1.0, 300) is None


# level_odom's defaults: a 2 s window at the MID-360's 200 Hz in 4 slices, 0.02 of the mean.
WINDOW, CHUNKS, MAX_SPREAD = 400, 4, 0.02


def _specific_force(tilt_rad, rate=200.0):
    """Return (specific force window, times) for a body tilting by tilt_rad(t) (rad)."""
    t = np.arange(WINDOW) / rate
    tilt = np.asarray(tilt_rad(t))
    return np.column_stack([9.81 * np.sin(tilt), np.zeros(WINDOW), 9.81 * np.cos(tilt)]), t


def test_motion_spread_ignores_standing_buzz():
    """A standing policy's leg buzz passes the stillness check."""
    # About 2 m/s^2 lateral at 12-30 Hz (the H1-2 sim's: 22 Hz).
    for freq in (12.0, 22.0, 30.0):
        ups, t = _specific_force(lambda t: 0.0 * t)
        ups[:, 1] += 2.7 * np.sin(2 * np.pi * freq * t + 0.7) + RNG.normal(0.0, 0.3, WINDOW)
        assert motion_spread(ups, CHUNKS) < MAX_SPREAD / 2


def test_motion_spread_sees_swaying():
    """A +-2 deg sway moves the up direction itself and fails the stillness check."""
    for freq in (0.3, 0.5, 1.0):
        ups, _ = _specific_force(lambda t: np.radians(2.0) * np.sin(2 * np.pi * freq * t))
        assert motion_spread(ups, CHUNKS) > MAX_SPREAD


def test_motion_spread_still():
    """A still window has no spread."""
    ups, _ = _specific_force(lambda t: 0.0 * t)
    assert motion_spread(ups, CHUNKS) < 1e-9


def test_g1_floor_with_upside_down_sensor():
    """The floor is found in an upside-down sensor frame, as on the G1."""
    points = plane(5000, -0.9)
    rotation = rpy_to_matrix(np.pi, 0.0, 0.0)
    up = rotation.T @ np.array([0.0, 0.0, 1.0])
    floor = find_floor_height(points @ rotation, up, 0.0, 0.5, 300)
    assert abs(floor + 0.9) < 0.01


def test_level_odom_follows_base():
    """Each odometry sample uses body -> pelvis at its own stamp, retried until TF has it."""
    from types import SimpleNamespace
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from tf2_ros import Buffer
    from golem_slam.level_odom import LevelOdom

    buffer = Buffer()
    published, poses = [], []
    node = SimpleNamespace(
        pose_pub=SimpleNamespace(publish=poses.append),
        odom_from_world=(np.eye(3), np.zeros(3)), pending_odometry=None,
        tf_buffer=buffer, body_frame='body',
        base_frame='pelvis', odom_frame='odom', footprint_frame='base_footprint',
        footprint_broadcaster=SimpleNamespace(sendTransform=published.append),
        get_logger=lambda: SimpleNamespace(info=lambda *a, **kw: None))
    for second, offset in [(1, 0.1), (2, 0.3)]:
        transform = TransformStamped()
        transform.header.frame_id = 'body'
        transform.child_frame_id = 'pelvis'
        transform.header.stamp.sec = second
        transform.transform.rotation.w = 1.0
        transform.transform.translation.x = offset
        buffer.set_transform(transform, 'test')
        msg = Odometry()
        msg.header.stamp.sec = second
        msg.pose.pose.position.x = 2.0
        msg.pose.pose.orientation.w = 1.0
        LevelOdom._on_odometry(node, msg)
    assert np.allclose([t.transform.translation.x for t in published], [2.1, 2.3])
    msg.header.stamp.sec = 3  # TF has no body -> pelvis at this stamp yet
    LevelOdom._on_odometry(node, msg)
    assert len(published) == 2
    # The transform arrives after the odometry callback; the retry publishes without
    # a new odometry message.
    transform.header.stamp.sec = 3
    transform.transform.translation.x = 0.4
    buffer.set_transform(transform, 'test')
    node._on_odometry = lambda sample: LevelOdom._on_odometry(node, sample)
    LevelOdom._retry_odometry(node)
    assert len(published) == 3
    assert published[-1].transform.translation.x == 2.4
    assert published[-1].header.stamp.sec == 3
    LevelOdom._retry_odometry(node)  # nothing pending once published
    assert len(published) == 3
    # /base_pose says the same, with the same stamps
    assert [(p.header.frame_id, p.header.stamp.sec, p.pose.position.x, p.pose.orientation.w)
            for p in poses] == [('odom', t.header.stamp.sec, t.transform.translation.x,
                                 t.transform.rotation.w) for t in published]


def test_motion_spread_accepts_sample_lists():
    """motion_spread takes a plain list of samples."""
    assert motion_spread([[0, 0, 9.81]] * 8, 4) == 0.0


def test_a_loaded_octree_gives_odom_its_origin_or_no_odom(monkeypatch):
    """
    With an octree odom -> camera_init carries the pose found in it.

    SAFETY: a robot that is not found gets no odom, so nothing drives on a wrong place.
    """
    from types import SimpleNamespace
    from golem_slam import relocate
    from golem_slam.level_odom import LevelOdom

    sent, clouds = [], []

    def find(_octree, cloud):
        """Refuse the first cloud and find the second."""
        clouds.append(cloud)
        if len(clouds) == 1:
            raise ValueError('two spots look alike')
        return relocate.Found(1.0, 2.0, np.pi / 2, 0.98, 0.3)
    monkeypatch.setattr(relocate, 'find_pose', find)
    log = SimpleNamespace(info=lambda *a, **kw: None, error=lambda *a, **kw: None)
    stamp = rclpy.time.Time().to_msg()
    node = SimpleNamespace(
        up=np.array([0.0, 0.0, 1.0]), octree=object(), odom_from_world=None, cloud_sub=None,
        hold=None,
        odom_frame='odom', world_frame='camera_init', get_logger=lambda: log,
        broadcaster=SimpleNamespace(sendTransform=sent.append),
        destroy_subscription=lambda _sub: None,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: stamp)))
    node._send = lambda *a: LevelOdom._send(node, *a)
    points = np.array([[1.0, 0.0, 0.5]])
    LevelOdom._publish(node, points, -1.2, 0.0)
    assert not sent and node.odom_from_world is None
    LevelOdom._publish(node, points, -1.2, 0.0)
    assert np.allclose(clouds[1], [[1.0, 0.0, 1.7]])  # level, on the floor
    rot, trans = node.odom_from_world
    assert np.allclose(rot @ points[0] + trans, [1.0, 3.0, 1.7])
    moved = sent[0].transform
    assert np.allclose([moved.translation.x, moved.translation.y, moved.translation.z],
                       [1.0, 2.0, 1.2])
    assert np.isclose(moved.rotation.z, np.sqrt(0.5))


def _floor_node(**attributes):
    """Return (a stand-in for LevelOdom, the transforms it sends); the lidar is 1.4 m up."""
    from types import SimpleNamespace
    from golem_slam.level_odom import LevelOdom
    from tf2_ros import Buffer

    sent = []
    log = SimpleNamespace(info=lambda *a, **kw: None, warn=lambda *a, **kw: None)
    node = SimpleNamespace(
        up=np.array([0.0, 0.0, 1.0]), tf_buffer=Buffer(), octree=None, cloud_sub=None,
        odom_frame='odom', world_frame='camera_init', body_frame='body', base_frame='pelvis',
        broadcaster=SimpleNamespace(sendTransform=sent.append), get_logger=lambda: log,
        destroy_subscription=lambda _sub: None, get_clock=lambda: rclpy.clock.Clock(),
        **attributes)
    for name in ('_send', '_hold_floor', '_publish', '_world_from_body'):
        setattr(node, name, lambda *a, name=name: getattr(LevelOdom, name)(node, *a))
    return node, sent


def _scan_at(node, stamp, points=1500, pose=True):
    """Give the node a scan of this many floor points at stamp (s), after its pose if `pose`."""
    from geometry_msgs.msg import TransformStamped
    from golem_slam.level_odom import LevelOdom
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header

    stamp = rclpy.time.Time(nanoseconds=round(stamp * 1e9)).to_msg()
    for parent, child in (('camera_init', 'body'), ('body', 'pelvis')) if pose else ():
        t = TransformStamped(header=Header(stamp=stamp, frame_id=parent), child_frame_id=child)
        t.transform.rotation.w = 1.0
        node.tf_buffer.set_transform(t, 'test')
    r, a = RNG.uniform(1.0, 3.5, points), RNG.uniform(-np.pi, np.pi, points)
    cloud = np.column_stack([r * np.cos(a), r * np.sin(a), RNG.normal(-1.4, 0.01, points)])
    LevelOdom._on_cloud(node, point_cloud2.create_cloud_xyz32(
        Header(stamp=stamp, frame_id='body'), cloud.astype(np.float32)))


@pytest.mark.parametrize('lost', [0.0, 1.0 / 3.0])
@pytest.mark.parametrize('hz', [10, 20, 30])
def test_level_odom_holds_the_floor(hz, lost):
    """
    A floor 5 cm off lifts odom -> camera_init back, slowly, whatever the lidar's scan rate is.

    The lidar gives 6000 floor points a second: one scan of 30 a second shows too little. The
    frame sent stays the one static transform; without the scan's own pose nothing is sent.
    """
    from golem_slam.floor_hold import FloorHold, PAUSE, RATE
    from golem_slam.scan_time import Gather, LOOK

    node, sent = _floor_node(hold=FloorHold(), looks=Gather(LOOK),
                             odom_from_world=(np.eye(3), np.array([0.0, 0.0, 1.45])))
    _scan_at(node, 1.0, pose=False)
    assert not sent
    come = np.random.default_rng(1).random(30 * hz) >= lost
    for k in np.flatnonzero(come):
        _scan_at(node, 2.0 + k / hz, 6000 // hz)
    heights = [t.transform.translation.z for t in sent]
    assert abs(heights[-1] - 1.4) < 0.005
    assert np.abs(np.diff(heights)).max() <= RATE * PAUSE + 1e-9
    assert {(t.header.frame_id, t.child_frame_id) for t in sent} == {('odom', 'camera_init')}


@pytest.mark.parametrize('hz', [10, 20, 30])
def test_the_floor_is_looked_for_in_a_second_of_scans(hz):
    """The search at the start sees as much floor at any scan rate, and takes as long."""
    from golem_slam.level_odom import SEARCH
    from golem_slam.scan_time import Gather

    node, sent = _floor_node(hold=None, looks=Gather(SEARCH), odom_from_world=None,
                             min_depth=1.0, min_points=300)
    seen = []
    publish = node._publish
    node._publish = lambda points, *a: (seen.append(len(points)), publish(points, *a))
    for k in range(2 * hz):
        if not sent:
            _scan_at(node, 5.0 + k / hz, 6000 // hz)
            last = k / hz
    assert len(sent) == 1 and abs(sent[0].transform.translation.z - 1.4) < 0.01
    assert abs(last - 1.0) < 0.06 and abs(seen[0] - 6000) <= 1.5 * 6000 / hz


def test_each_search_for_the_place_has_a_second_of_its_own():
    """
    SAFETY: a robot not found in a loaded map is looked for again in a full second of scans.

    The search takes its time and the scans that come meanwhile are lost.
    """
    from golem_slam.level_odom import SEARCH
    from golem_slam.scan_time import Gather

    node, _ = _floor_node(hold=None, looks=Gather(SEARCH), odom_from_world=None,
                          min_depth=1.0, min_points=300)
    seen, now = [], 5.0
    node._publish = lambda points, *_: seen.append(len(points))   # never found
    while len(seen) < 4:
        count = len(seen)
        _scan_at(node, now, 1500)
        now += 1.0 / 30 + (1.5 if len(seen) > count else 0.0)
    assert min(seen) >= 29 * 1500
