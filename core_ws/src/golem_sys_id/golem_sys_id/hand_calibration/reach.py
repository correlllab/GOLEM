"""
Check a move of one hand against the arm's reach, the board, its post and any surface.

The arm servers know neither a board nor its post, and stop a move that closes on the robot's own
body only when it is under way. So nothing moves before RouteChecker has passed it:

- the hand follows the straight line of each hop with golem_control's IK
  (golem_skills.reach_model.ReachModel), which must reach every hop's end;
- the gripper, its fingers and the arm stay clear of the Scene along that line, and along the
  straight joint motion between the hops' ends, which is how the whole-body controller goes;
- golem_control's arm guard would let every hop pass (body_moves.BodyMoves).

Building the model holds the GIL for seconds, which would stall the heartbeat's callback, so
ReachProcess runs the checker in a child process (serve()).

Poses are 4x4 matrices, lengths metres, angles radians. This module imports no ROS package.
"""

from dataclasses import dataclass
import math
import multiprocessing
import signal
import time
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

# The hand's volume in the grasp frame's axes (+X the approach, +Y the fingers' closing axis),
# as boxes (x0, x1, y0, y1, z0, z1) in m, from the Magpie meshes in CL_Assets/meshes/magpie on
# the URDF's joints. The finger box holds both fingers at every opening, and reaches 0.15 m
# ahead of the camera.
HAND_BOXES_M = {
    'gripper': (-0.153, -0.066, -0.067, 0.067, -0.025, 0.032),
    'fingers': (-0.097, 0.047, -0.110, 0.110, -0.021, 0.021),
}
# (part, link at each end without the arm's prefix, radius m): capsules a little wider than
# the spheres of golem_control's self-collision model
ARM_CAPSULES = (
    ('upper arm', 'shoulder_yaw_link', 'elbow_link', 0.055),
    ('forearm', 'elbow_link', 'wrist_roll_link', 0.055),
    ('wrist', 'wrist_roll_link', 'wrist_yaw_link', 0.055),
    ('wrist', 'wrist_yaw_link', 'mount', 0.055),
)
ARM_LINKS = ('shoulder_yaw_link', 'elbow_link', 'wrist_roll_link', 'wrist_yaw_link')
# m from the grasp frame back to the gripper's mount, the last capsule's end
MOUNT_BEHIND_GRASP_M = 0.153
# m between the points a part is sampled at
SAMPLE_M = 0.01
# m a sampled face may be nearer to an obstacle than its nearest point says
SAMPLE_SLACK_M = SAMPLE_M / math.sqrt(2.0)

# m, rad between the poses a line is checked at
LINE_STEP_M = 0.02
LINE_STEP_RAD = 0.10
# rad between the joint positions a straight joint motion is checked at
JOINT_STEP_RAD = 0.05
# m a route that starts nearer than required may lose again of what it has gained: the IK's
# steps are not exact. The second is for a hand nearer than the floor under every move
START_SLACK_M = 0.002
LEAVE_SLACK_M = 0.0005

# m a post reaches down when no surface is given: below any reach of the arm
POST_DOWN_M = 2.0
# the least level part of the board's normal that says which side is behind it
LEVEL_MIN = 0.3
# m the surface's box reaches down, so a hand far below it still counts as inside
SURFACE_DEEP_M = 1.0

# s of steady time the child process may take to build the model, and to answer one request
BUILD_TIMEOUT_S = 90.0
ANSWER_TIMEOUT_S = 30.0
POLL_S = 0.05


class ReachError(Exception):
    """Say why a move cannot be checked. SAFETY: an unchecked move is never sent."""


def translation(xyz):
    """Return the 4x4 pose at `xyz` without a rotation."""
    T = np.eye(4)
    T[:3, 3] = xyz
    return T


def inverse(T):
    """Return the inverse of 4x4 pose `T`."""
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def pose_gap(A, B):
    """Return (m, rad) between 4x4 poses `A` and `B`."""
    turn = np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), float(np.arccos(turn))


def line(A, B, step_m, step_rad):
    """Return the poses after `A` on the straight way to `B`, at most a step apart, `B` last."""
    distance, _ = pose_gap(A, B)
    turn = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
    count = max(1, math.ceil(distance / step_m - 1e-9),
                math.ceil(np.linalg.norm(turn) / step_rad - 1e-9))
    poses = []
    for share in np.arange(1, count) / count:
        T = np.eye(4)
        T[:3, :3] = A[:3, :3] @ Rotation.from_rotvec(share * turn).as_matrix()
        T[:3, 3] = A[:3, 3] + share * (B[:3, 3] - A[:3, 3])
        poses.append(T)
    return poses + [np.array(B, dtype=float)]


def route(start, goal, approach, back_off_m, hop_m, hop_rad):
    """
    Return the hops of grasp-frame poses from `start` to `goal`.

    With `back_off_m` the hand first backs off that far along `approach` (a unit vector in the
    grasp frame, the camera's optical axis), crosses there, and comes in on the goal, so it
    goes round the board rather than past its face. No hop is longer than `hop_m` and `hop_rad`.
    """
    corners = [goal]
    if back_off_m > 0.0:
        back = translation(-back_off_m * np.asarray(approach, dtype=float))
        corners = [start @ back, goal @ back, goal]
    hops, last = [], start
    for corner in corners:
        hops += line(last, corner, hop_m, hop_rad)
        last = corner
    return hops


@dataclass(frozen=True)
class Scene:
    """Hold the volumes the arm must stay out of, as named boxes in one frame."""

    names: tuple
    # (K, 4, 4): each box's centre and axes
    poses: np.ndarray
    # (K, 3): each box's half sides, m
    halves: np.ndarray

    def moved(self, T):
        """Return the scene in the frame that 4x4 `T` maps this one's into."""
        return Scene(self.names, np.asarray(T) @ self.poses, self.halves)

    def clearance(self, points):
        """Return (m, name) of the box nearest (N, 3) `points`; negative inside one."""
        points = np.asarray(points, dtype=float)
        best = (math.inf, '')
        for name, T, half in zip(self.names, self.poses, self.halves):
            beyond = np.abs((points - T[:3, 3]) @ T[:3, :3]) - half
            outside = np.linalg.norm(np.maximum(beyond, 0.0), axis=1)
            distance = float((outside + np.minimum(beyond.max(axis=1), 0.0)).min())
            if distance < best[0]:
                best = (distance, name)
        return best


def plate_half(cols, rows, square_m, settings):
    """
    Return half the board's plate (m) along its +X, +Y and +Z.

    `cols`, `rows`, `square_m`: its inner corners and squares. `settings`: a SceneSettings.
    """
    margin = settings.plate_margin_m + settings.plate_margin_squares * square_m
    return np.array([(cols + 1) * square_m / 2.0 + margin, (rows + 1) * square_m / 2.0 + margin,
                     settings.plate_depth_m / 2.0])


def board_scene(T_board, cols, rows, square_m, settings):
    """
    Return the Scene of a board at 4x4 `T_board`, in a frame whose +Z is up.

    The other arguments are plate_half()'s. The board is a plate behind its printed face (its +Z
    points into it), on an upright square post that rises behind it to its centre, from the
    surface or, with surface_below_m None, from far below: then no surface is an obstacle.
    """
    half = plate_half(cols, rows, square_m, settings)
    plate = T_board @ translation((0.0, 0.0, half[2]))
    centre = T_board[:3, 3]
    below = POST_DOWN_M if settings.surface_below_m is None else settings.surface_below_m
    # behind the board, or right under one that lies flat; it starts at the printed face
    behind = T_board[:2, 2]
    level = np.linalg.norm(behind)
    turn = np.eye(4)
    if level > LEVEL_MIN:
        x, y = behind / level
        turn[:2, :2] = [[x, -y], [y, x]]
    side = settings.post_side_m
    post = translation((centre[0], centre[1], centre[2] - below / 2.0)) @ turn @ translation(
        (side / 2.0 if level > LEVEL_MIN else 0.0, 0.0, 0.0))
    boxes = [('board', plate, half), ('post', post, np.array([side, side, below]) / 2.0)]
    if settings.surface_below_m is not None:
        boxes.append(('surface', translation(centre - (0.0, 0.0, below + SURFACE_DEEP_M / 2.0)),
                      np.array([settings.surface_extent_m, settings.surface_extent_m,
                                SURFACE_DEEP_M / 2.0])))
    names, poses, halves = zip(*boxes)
    return Scene(names, np.array(poses), np.array(halves))


def _box_surface(box):
    """Return points on the faces of a (x0, x1, y0, y1, z0, z1) box, SAMPLE_M apart or less."""
    lower, upper = np.array(box[0::2]), np.array(box[1::2])
    axes = [np.linspace(lo, hi, math.ceil((hi - lo) / SAMPLE_M) + 1)
            for lo, hi in zip(lower, upper)]
    grid = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing='ij')], axis=-1)
    return grid[np.any((grid == lower) | (grid == upper), axis=1)]


HAND_POINTS = {part: _box_surface(box) for part, box in HAND_BOXES_M.items()}


def arm_clearance(scene, T_grasp, links):
    """
    Return (m, 'part to obstacle') of the arm's nearest approach to `scene`.

    `T_grasp`: the grasp frame's 4x4 pose, and `links`: {name in ARM_LINKS: position}, both in
    the scene's frame. Negative inside an obstacle; never more than the true distance.
    """
    best = (math.inf, '')
    for part, points in HAND_POINTS.items():
        distance, name = scene.clearance(points @ T_grasp[:3, :3].T + T_grasp[:3, 3])
        if distance - SAMPLE_SLACK_M < best[0]:
            best = (distance - SAMPLE_SLACK_M, f'{part} to {name}')
    ends = dict(links, mount=T_grasp[:3, 3] - MOUNT_BEHIND_GRASP_M * T_grasp[:3, 0])
    for part, a, b, radius in ARM_CAPSULES:
        a, b = np.asarray(ends[a], dtype=float), np.asarray(ends[b], dtype=float)
        count = max(2, math.ceil(np.linalg.norm(b - a) / SAMPLE_M) + 1)
        distance, name = scene.clearance(np.linspace(a, b, count))
        if distance - radius - SAMPLE_SLACK_M < best[0]:
            best = (distance - radius - SAMPLE_SLACK_M, f'{part} to {name}')
    return best


def clearance_limit(required_m, least_m, best_m):
    """
    Return the least clearance (m) a route may have next, whose best one so far is `best_m`.

    SAFETY: a hand nearer than `required_m` may move, or it could never leave, but only away:
    its clearance may not fall until it has what is required, and then never below that.
    Nearer than `least_m`, the floor under every move, only the IK's noise is allowed.
    """
    if best_m >= required_m:
        return required_m
    return best_m - (START_SLACK_M if best_m >= least_m else LEAVE_SLACK_M)


@dataclass(frozen=True)
class RouteRequest:
    """Ask for one route's check; every pose is in the pelvis frame."""

    arm: str
    # the measured joints: names, and rad
    names: tuple
    positions: tuple
    # the grasp frame's 4x4 poses in order
    hops: tuple
    scene: Scene
    required_m: float
    least_m: float
    reach_m: float
    reach_rad: float
    joint_margin_rad: float


@dataclass(frozen=True)
class RouteCheck:
    """Say whether a route may be taken."""

    # why not, or None when it may
    why: Optional[str] = None
    # what refused it: 'reach', 'limit', 'clearance', 'body' (the robot's own) or 'start' (the
    # hand is inside already)
    kind: Optional[str] = None
    # the least clearance found, m, and between what
    clearance_m: float = math.inf
    nearest: str = ''
    # the clearance at the start, m
    start_m: float = math.inf
    # rad between the joint nearest a position limit and that limit, at the end
    margin_rad: Optional[float] = None
    # the least distance between the arms and the robot's own body, m, and between what
    body_m: float = math.inf
    body_nearest: str = ''
    # the joints at the end, rad, in the request's order; None when it was not predicted
    positions: Optional[tuple] = None


class RouteChecker:
    """Check routes on a ReachModel (~15 s to build)."""

    def __init__(self, robot, model=None, body=None):
        """Build `robot`'s ReachModel and BodyMoves, or take those already built."""
        if model is None:
            from golem_skills.reach_model import ReachModel
            model = ReachModel(robot)
        if body is None:
            from golem_sys_id.hand_calibration.body_moves import BodyMoves
            body = BodyMoves(robot)
        self.model, self.body = model, body

    def home(self, config_name):
        """
        Return {arm: the grasp frame's 4x4 pelvis pose} at golem_control's named config.

        Every joint the IK does not solve (the torso, the legs) is at 0. KeyError for a config
        the robot does not have.
        """
        profile = self.model.profile
        q = self.model.body_q(profile.enabled_joints, profile.named_configs[config_name])
        self.model.start(q)
        return {arm: np.array(self.model.frame_pose(frame))
                for arm, frame in self.model.robot.pinch_frames.items()}

    def _clearance(self, request, frame, q):
        """Return (m, between what) for the request's arm at IK joints `q`."""
        def pose(name):
            """Return the 4x4 pelvis pose of model frame `name` at `q`."""
            return np.asarray(self.model.model.get_frame_transformation_reduced(name, q))
        links = {link: pose(f'{request.arm}_{link}')[:3, 3] for link in ARM_LINKS}
        return arm_clearance(request.scene, pose(frame), links)

    def check(self, request):
        """Return the RouteCheck of a RouteRequest."""
        model = self.model
        frame = model.robot.pinch_frames[request.arm]
        model.start(model.body_q(request.names, request.positions))
        start = lowest = self._clearance(request, frame, model.ik.q_reduced)
        if start[0] <= 0.0:
            return RouteCheck(f'the arm is already inside what must be kept clear '
                              f'({start[1]}, {start[0] * 1e3:.0f} mm)', 'start', *start, start[0])
        best, last = start[0], np.array(model.frame_pose(frame))

        def refused(kind, why, margin=None):
            """Return the RouteCheck of a route that is not clear."""
            return RouteCheck(why, kind, *lowest, start[0], margin)

        for number, hop in enumerate(request.hops, 1):
            q_start = np.array(model.ik.q_reduced, dtype=float)
            line_m = []
            for T in line(last, hop, LINE_STEP_M, LINE_STEP_RAD):
                error = model.follow(frame, T)
                line_m.append(self._clearance(request, frame, model.ik.q_reduced))
            last = hop
            if error[0] > request.reach_m or error[1] > request.reach_rad:
                return refused('reach', f'the arm stops {error[0] * 1e3:.0f} mm / '
                                        f'{math.degrees(error[1]):.0f} deg short of hop {number} '
                                        f'of {len(request.hops)}')
            q_end = np.array(model.ik.q_reduced, dtype=float)
            steps = max(2, math.ceil(np.abs(q_end - q_start).max() / JOINT_STEP_RAD) + 1)
            joint_m = [self._clearance(request, frame, q)
                       for q in np.linspace(q_start, q_end, steps)[1:-1]]
            # two ways to one end: each is judged from the hop's start on
            reached = []
            for way in (line_m, joint_m + line_m[-1:]):
                highest = best
                for clearance in way:
                    lowest = min(lowest, clearance)
                    limit = clearance_limit(request.required_m, request.least_m, highest)
                    if clearance[0] < limit:
                        return refused('clearance', f'{clearance[1]} would be '
                                                    f'{clearance[0] * 1e3:.0f} mm on hop {number} '
                                                    f'of {len(request.hops)}, less than '
                                                    f'{limit * 1e3:.0f} mm')
                    highest = max(highest, clearance[0])
                reached.append(highest)
            best = min(reached)
        margin, joint = model.joint_margin(request.arm)
        if margin < request.joint_margin_rad:
            return refused('limit', f'{joint} would be {margin:.3f} rad from its limit', margin)
        body = self.body_check(request.names, request.positions,
                               [{request.arm: hop} for hop in request.hops])
        return RouteCheck(body.why, body.kind, *lowest, start[0], margin, body.body_m,
                          body.body_nearest, body.positions)

    def body_check(self, names, positions, goals):
        """
        Return the RouteCheck of `goals`, {arm: pelvis pose} each, against the robot's body only.

        `names`, `positions`: the measured joints.
        """
        body = self.body.check(names, positions, goals)
        return RouteCheck(body.why, None if body.why is None else 'body',
                          body_m=body.distance_m, body_nearest=body.nearest,
                          positions=body.positions)


def serve(conn, robot, make_checker=RouteChecker):
    """
    Build `robot`'s checker and answer requests on `conn` until its other end closes.

    Sends ('ready', None) or ('error', reason) once. A request is ('home', config name),
    ('route', RouteRequest) or ('body', body_check()'s arguments); its answer ('ok', result) or
    ('error', reason).
    """
    # Ctrl-C reaches the whole process group; the parent ends this process itself
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        checker = make_checker(robot)
    except Exception as error:  # whatever stops the model is the parent's to tell
        conn.send(('error', f'{type(error).__name__}: {error}'))
        return
    conn.send(('ready', None))
    while True:
        try:
            kind, argument = conn.recv()
        except (EOFError, OSError):
            return
        try:
            reply = ('ok', {'home': checker.home, 'route': checker.check,
                            'body': lambda goals: checker.body_check(*goals)}[kind](argument))
        except Exception as error:  # one bad request leaves the checker serving
            reply = ('error', f'{type(error).__name__}: {error}')
        conn.send(reply)


class ReachProcess:
    """Run a RouteChecker in a child process. SAFETY: any failure raises, so nothing moves."""

    def __init__(self, robot, poll=lambda: None, make_checker=RouteChecker):
        """Start building the model; `poll()` runs while waiting and may raise to stop it."""
        self._poll = poll
        self._built = False
        self._started = time.monotonic()
        # spawn: a forked child would inherit the ROS threads
        context = multiprocessing.get_context('spawn')
        self._conn, child = context.Pipe()
        self._process = context.Process(target=serve, args=(child, robot, make_checker),
                                        name='hand_calibration_reach', daemon=True)
        self._process.start()
        child.close()

    def _receive(self, deadline, what):
        """Return the child's next message; ReachError once steady time passes `deadline`."""
        try:
            while not self._conn.poll(POLL_S):
                self._poll()
                if time.monotonic() > deadline:
                    raise ReachError(f'{what} took too long')
            kind, value = self._conn.recv()
        except (EOFError, OSError):
            raise ReachError(f'the reach process ended during {what}') from None
        if kind == 'error':
            raise ReachError(f'{what} failed: {value}')
        return value

    def wait_ready(self):
        """Wait until the model is built; ReachError when it fails."""
        if not self._built:
            self._receive(self._started + BUILD_TIMEOUT_S, "building the arm's model")
            self._built = True

    def _ask(self, kind, argument, what):
        """Send one request and return its result."""
        self.wait_ready()
        try:
            self._conn.send((kind, argument))
        except OSError:
            raise ReachError('the reach process has ended') from None
        return self._receive(time.monotonic() + ANSWER_TIMEOUT_S, what)

    def home(self, config_name):
        """Return each arm's home pose, as RouteChecker does."""
        return self._ask('home', config_name, f"the '{config_name}' posture")

    def check(self, request):
        """Return the RouteCheck of a RouteRequest, as RouteChecker does."""
        return self._ask('route', request, "a route's check")

    def body_check(self, names, positions, goals):
        """Return the RouteCheck of goals against the robot's own body, as RouteChecker does."""
        return self._ask('body', (names, positions, goals), "a move's check")

    def close(self):
        """End the child process."""
        self._conn.close()
        self._process.join(timeout=1.0)
        if self._process.is_alive():
            self._process.kill()
