"""
Replay a grasp approach on golem_upper_ik's IK model and test the hand against the scene.

ReachModel.check() steps the same differential IK golem_upper_ik's frame_task_server steps,
on the frame it drives (the arm's grasp frame, the skills' pinch frame), from a measured
joint state, along the approach's waypoints, and tests the hand against the
head-camera scene: the points it would sit in, and the support surface extended toward
the robot where the camera does not see (support_edges). serve() runs it in a child
process for the grasp skill (skills/grasp_reach.py): pinocchio's URDF parse holds the GIL
for seconds at a time, which would stall every callback of the skills node, the safety
heartbeat's included.

This module imports no ROS package, so the child process starts without the node's.
"""

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pinocchio as pin

from golem_upper_ik.core.ik_solver import IKSolver
from golem_upper_ik.core.robot_model import FixedState, RobotModel
from golem_upper_ik.profile import load_profile

from .robots import arm_of, robot_profile


# m golem_upper_ik's self-collision barrier keeps between sphere pairs (controller.d_min of
# every H1-2 and G1 controller config)
REACH_D_MIN_M = 0.02
# s per simulated IK step; frame_task_server steps faster, but the path it follows
# is the same, and a coarser step keeps a check near a second
REACH_IK_DT_S = 0.05
# steps a waypoint may take before its error is judged
REACH_STEPS_MAX = 200
# a waypoint is judged once its position error improves less than this [m] over
# REACH_STABLE_STEPS steps, as the executor stops a move whose feedback is stable
REACH_STABLE_M = 0.0005
REACH_STABLE_STEPS = 20
# s of steady time each IK seed gets in ReachModel.seeded_goal (one pass, as
# solve_ik_reduced runs a budget of SEED_FIRST_PASS or less). golem_ompl gives each seed
# controller.timeout (5 s on the H1-2), so a seed that converges only after 1 s is
# missed here: the check errs toward refusing. Four seeds keep a check under 5 s.
SEEDED_IK_TIMEOUT_S = 1.0

# Each hand's volume in its grasp frame (the GraspGenX gripper-base convention: +Z the
# approach, +X the finger-closing axis), as axis-aligned boxes (x0, x1, y0, y1, z0, z1)
# [m], back to the contact plane (common.GRIPPER_BASE_TO_CONTACT_M). Beyond that plane
# the fingers straddle the part and a close stops on whatever they meet, so they are not
# tested.
HAND_BOXES_M = {
    # the base (base_top, base_bot) and the open fingers, from the magpie meshes in
    # CL_Assets/graspgenx/assets/meshes/magpie
    'magpie': (
        (-0.067, 0.067, -0.019, 0.015, 0.002, 0.085),
        (-0.108, -0.054, -0.021, 0.016, 0.066, 0.1146),
        (0.054, 0.108, -0.021, 0.016, 0.066, 0.1146),
    ),
    # the Dex3-1 open, in robots.py's grasp frame: the palm, the index and middle fingers
    # standing straight along +X, and the thumb standing out of the palm toward the part.
    # From the URDF's joint origins with links about 25 mm thick, not from the meshes;
    # unmeasured on the real G1.
    'dex3': (
        (-0.080, 0.000, -0.045, 0.045, 0.0496, 0.0846),
        (-0.010, 0.095, -0.042, 0.042, 0.0626, 0.0866),
        (-0.070, -0.040, -0.012, 0.012, 0.0846, 0.1146),
    ),
}
# m each box is shrunk by on every side, so depth noise on a surface the hand only
# touches does not count
HAND_MARGIN_M = 0.003
# scene points inside the hand that make a waypoint a collision
HAND_HIT_POINTS = 10

# The head camera does not see the space just in front of the robot at table height (on
# the H1-2 at the battery, nothing nearer than ~0.38 m ahead of the pelvis), where a low
# pre-grasp puts the hand. There the scene is taken to continue as first seen: in each
# pelvis-y slice, everything nearer the robot than the slice's nearest scene point is
# solid up to the height of the scene at that near edge. A hand reaching below a surface
# whose near edge the camera does see (a table edge) is rejected too.
# m: width of the pelvis-y slices
SUPPORT_SLICE_M = 0.02
# m: depth behind a slice's nearest point whose points give the slice's height
SUPPORT_BAND_M = 0.03
# percentile of those points' height taken as the slice's height (above the noise of the
# few highest points)
SUPPORT_TOP_PERCENTILE = 90
# scene points a slice needs to be extended
SUPPORT_MIN_POINTS = 5
# m: spacing of the points the hand's boxes are sampled at for the support test
HAND_SAMPLE_M = 0.005
# m the hand may sit below an extended support before a waypoint is a collision
SUPPORT_DEPTH_M = 0.005


def hand_hits(obstacles, T, hand):
    """Return how many `obstacles` points lie in `hand` (a HAND_BOXES_M key) at grasp pose `T`."""
    if obstacles is None or len(obstacles) == 0:
        return 0
    local = (obstacles - T[:3, 3]) @ T[:3, :3]
    m = HAND_MARGIN_M
    inside = np.zeros(len(local), dtype=bool)
    for x0, x1, y0, y1, z0, z1 in HAND_BOXES_M[hand]:
        inside |= ((local[:, 0] > x0 + m) & (local[:, 0] < x1 - m)
                   & (local[:, 1] > y0 + m) & (local[:, 1] < y1 - m)
                   & (local[:, 2] > z0 + m) & (local[:, 2] < z1 - m))
    return int(inside.sum())


def _hand_samples(boxes):
    """Return points filling `boxes`, each shrunk by HAND_MARGIN_M (grasp frame)."""
    m = HAND_MARGIN_M
    out = []
    for box in boxes:
        axes = [np.linspace(lo + m, hi - m, int(np.ceil((hi - lo - 2 * m) / HAND_SAMPLE_M)) + 1)
                for lo, hi in zip(box[0::2], box[1::2])]
        out.append(np.stack([a.ravel() for a in np.meshgrid(*axes, indexing='ij')], axis=-1))
    return np.concatenate(out)


HAND_SAMPLES = {hand: _hand_samples(boxes) for hand, boxes in HAND_BOXES_M.items()}


def support_edges(obstacles):
    """
    Return {pelvis-y slice index: (near x, height)} of the scene's near edge [m, pelvis].

    A slice's near x is its scene point nearest the robot, and its height the
    SUPPORT_TOP_PERCENTILE height of the points within SUPPORT_BAND_M behind it. Slices
    with fewer than SUPPORT_MIN_POINTS points are left out.
    """
    if obstacles is None or len(obstacles) == 0:
        return {}
    pts = np.asarray(obstacles, dtype=float)
    idx = np.floor(pts[:, 1] / SUPPORT_SLICE_M).astype(int)
    edges = {}
    for i in np.unique(idx):
        s = pts[idx == i]
        if len(s) < SUPPORT_MIN_POINTS:
            continue
        near = float(s[:, 0].min())
        band = s[s[:, 0] < near + SUPPORT_BAND_M, 2]
        edges[int(i)] = (near, float(np.percentile(band, SUPPORT_TOP_PERCENTILE)))
    return edges


def support_depth(edges, T, hand):
    """Return how far [m] `hand` at grasp pose `T` sits below the extended support."""
    if not edges:
        return 0.0
    p = HAND_SAMPLES[hand] @ T[:3, :3].T + T[:3, 3]
    idx = np.floor(p[:, 1] / SUPPORT_SLICE_M).astype(int)
    depth = 0.0
    for i in np.unique(idx):
        edge = edges.get(int(i))
        if edge is None:
            continue
        s = p[idx == i]
        ahead = s[s[:, 0] < edge[0], 2]
        if len(ahead):
            depth = max(depth, edge[1] - float(ahead.min()))
    return depth


@dataclass
class ReachResult:
    """Carry ReachModel.assess's verdict on one approach."""

    # why the approach fails, or None when it passes
    why: Optional[str] = None
    # rad: the smallest distance of the arm's IK joints to a position limit at the
    # waypoints asked for (ReachModel.joint_margin); None when the approach fails
    margin: Optional[float] = None
    # the joint nearest its limit there; None with `margin`
    joint: Optional[str] = None
    # (m, rad) the IK stopped short of the waypoint it failed at; None when it passes
    # or a scene test failed it
    residual: Optional[tuple] = None
    # rad: the largest change of one of the arm's IK joints from the start to the end
    # of the waypoints (the IK steps from the start, as a direct move does); None when
    # the approach fails
    travel: Optional[float] = None
    # the joint that changes most; None with `travel`
    travel_joint: Optional[str] = None
    # the IK seed whose solution the waypoints were followed from (assess_seeded), or None
    seed: Optional[str] = None


class ReachModel:
    """Follow pelvis-frame waypoints with golem_upper_ik's IK from a measured pose."""

    def __init__(self, robot):
        """Build `robot`'s IK model (~15 s: the URDF and self-collision model)."""
        # the skills' profile (robots.py): its hand and tool frames
        self.robot = robot_profile(robot)
        self.profile = load_profile(self.robot.name)
        self.model = RobotModel(self.profile)
        self.joints = list(self.profile.body_joints)
        q = np.zeros(self.model.num_motor)
        self.model.state_subscriber = FixedState(q)
        self.ik = IKSolver(self.model, self.profile.named_configs, dt=REACH_IK_DT_S,
                           d_min=REACH_D_MIN_M)
        # body q the frozen (held) joints are locked at in the reduced model
        self._locked_q = q

    def body_q(self, names, positions):
        """Return body q (rad, profile order) from a JointState's names and positions."""
        q = np.zeros(self.model.num_motor)
        index = {n: i for i, n in enumerate(self.joints)}
        for name, value in zip(names, positions):
            if name in index:
                q[index[name]] = float(value)
        return q

    def start(self, q_body):
        """Set the IK at body q; re-lock the held joints where they are when they moved."""
        held = ~self.model.reduced_mask
        if np.any(np.abs(q_body[held] - self._locked_q[held]) > 0.01):
            self.model.state_subscriber = FixedState(q_body)
            self.model.rebuild_reduced_model(q_body)
            self.ik.rebuild_reduced()
            self._locked_q = q_body.copy()
        self.ik.update_configurations(q_body)

    def frame_pose(self, frame):
        """Return `frame`'s 4x4 pose (pelvis) at the IK's current configuration."""
        return np.asarray(self.model.get_frame_transformation_reduced(frame, self.ik.q_reduced))

    def pinch_target(self, frame, T):
        """
        Return (`frame`'s arm's pinch frame, its 4x4 target that puts `frame` at `T`).

        The pinch frame is the one the arm controller drives (/grasp_frame_target).
        A tool frame of the profile is fixed on a model frame; any other frame is a
        model frame. Both are rigid on the hand, so their transform to the pinch
        frame is read at the IK's current configuration.
        """
        pinch = self.robot.pinch_frames[arm_of(self.robot, frame)]
        if frame == pinch:
            return pinch, T
        tool = self.robot.tool_frames.get(frame)
        if tool is None:
            offset = np.linalg.inv(self.frame_pose(frame)) @ self.frame_pose(pinch)
        else:
            offset = (np.linalg.inv(tool.matrix())
                      @ np.linalg.inv(self.frame_pose(tool.parent)) @ self.frame_pose(pinch))
        return pinch, T @ offset

    def follow(self, frame, T):
        """Step the IK toward 4x4 pose `T` until it stops improving; return (m, rad) left."""
        self.ik.clear_frame_tasks()
        self.ik.add_frame_task('reach', frame, target=pin.SE3(T[:3, :3], T[:3, 3]))
        task = self.ik.frame_tasks['reach']
        history = []
        for _ in range(REACH_STEPS_MAX):
            err = task.compute_error(self.ik.configuration_reduced)
            lin = float(np.linalg.norm(err[:3]))
            history.append(lin)
            if (lin < REACH_STABLE_M and float(np.linalg.norm(err[3:])) < 0.002) or (
                    len(history) > REACH_STABLE_STEPS
                    and history[-REACH_STABLE_STEPS - 1] - lin < REACH_STABLE_M):
                break
            self.ik.integrate(self.ik.ik_step_reduced())
        err = task.compute_error(self.ik.configuration_reduced)
        return float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))

    def joint_margin(self, arm):
        """
        Return (rad, joint name): `arm`'s IK joint nearest a position limit, and how near.

        At the IK's current configuration; the arm's joints are the reduced model's
        joints named `<arm>_...` (both robots' profiles name them so).
        """
        model = self.model.model_body_reduced
        q = self.ik.q_reduced
        best = (float('inf'), None)
        for j, name in enumerate(model.names):
            if not name.startswith(f'{arm}_'):
                continue
            i = model.joints[j].idx_q
            d = float(min(q[i] - model.lowerPositionLimit[i],
                          model.upperPositionLimit[i] - q[i]))
            if d < best[0]:
                best = (d, name)
        return best

    def check(self, q_body, frame, waypoints, obstacles):
        """Return why the approach along `waypoints` fails, or None (assess's verdict)."""
        return self.assess(q_body, frame, waypoints, obstacles).why

    def assess(self, q_body, frame, waypoints, obstacles, margin_at=()):
        """
        Return the ReachResult of the approach along `waypoints` from body q `q_body`.

        `waypoints`: (4x4 pose, label, (lin_tol, ang_tol) or None, scene) in execution
        order, pelvis frame, for the grasp or pinch frame `frame`, which the IK follows
        through its arm's pinch frame, as the arm controller does (pinch_target); a
        waypoint with tolerances must be reached within them (the pinch frame's error,
        as the executor judges it), one without only
        steers the IK, and one with `scene` set must leave the hand out of `obstacles`
        ((N, 3) pelvis-frame points, or None) and above the support extended toward the
        robot (support_depth). The margin is the smallest joint_margin of `frame`'s
        arm after the waypoints whose indices are in `margin_at`.
        """
        self.start(q_body)
        q0 = np.array(self.ik.q_reduced, dtype=float)
        edges = support_edges(obstacles)
        hand = self.robot.hand
        arm = arm_of(self.robot, frame)
        margin, joint = float('inf'), None
        for k, (T, label, tol, scene) in enumerate(waypoints):
            if scene:
                hits = hand_hits(obstacles, T, hand)
                if hits >= HAND_HIT_POINTS:
                    return ReachResult(
                        f'the hand would be in the scene at the {label} ({hits} points)')
                below = support_depth(edges, T, hand)
                if below > SUPPORT_DEPTH_M:
                    return ReachResult(
                        f'the hand would be {below * 1000:.0f} mm below the support seen '
                        f'ahead of it at the {label}')
            lin, ang = self.follow(*self.pinch_target(frame, T))
            if tol is not None and (lin > tol[0] or ang > tol[1]):
                return ReachResult(
                    f'the IK stops {lin * 1000:.0f} mm / {np.degrees(ang):.0f} deg '
                    f'short of the {label}', residual=(lin, ang))
            if k in margin_at:
                m, name = self.joint_margin(arm)
                if m < margin:
                    margin, joint = m, name
        travel, travel_joint = self.joint_travel(arm, q0)
        return ReachResult(None, margin if joint is not None else None, joint,
                           travel=travel, travel_joint=travel_joint)

    def seeded_goal(self, q_body, frame, T):
        """
        Return (seed name, body q) of the IK solution golem_ompl would plan to for `frame` at `T`.

        `T`: 4x4 pose, pelvis frame, of the grasp or pinch frame `frame`, reached through
        its arm's pinch frame (pinch_target). The seeds and their order are
        golem_ompl's goal IK (arm_planner.plan_pose_goal): the measured pose
        ('current', `q_body`), then golem_upper_ik's SEED_CONFIGS, the first that
        converges taken, each given SEEDED_IK_TIMEOUT_S. Returns (None, `q_body`)
        when no seed converges or an IK step has no QP solution.
        """
        from pink.exceptions import NoSolutionFound
        self.start(q_body)
        # the 'current' seed is the robot model's state (IKSolver._default_seed_items)
        self.model.state_subscriber = FixedState(q_body)
        pinch, Tp = self.pinch_target(frame, T)
        self.ik.clear_frame_tasks()
        self.ik.add_frame_task('seeded', pinch, target=pin.SE3(Tp[:3, :3], Tp[:3, 3]))
        try:
            result = self.ik.solve_ik_reduced(timeout=SEEDED_IK_TIMEOUT_S)
        except NoSolutionFound:
            return None, q_body
        if not result.success:
            return None, q_body
        q = np.asarray(q_body, dtype=float).copy()
        mask = self.model.reduced_mask
        q[mask] = np.asarray(result.q, dtype=float)[mask]
        return result.seed_name, q

    def assess_seeded(self, q_body, frame, waypoints, obstacles, margin_at=()):
        """
        Return the ReachResult of `waypoints` followed from golem_ompl's goal IK for the first.

        As assess, but the IK starts at seeded_goal's solution for the first waypoint's
        pose instead of at `q_body`: the arm reaches that waypoint by a planned move,
        which goes to that solution, and follows the rest from there. The result names
        the seed; no converged seed fails it.
        """
        T0, label = waypoints[0][0], waypoints[0][1]
        seed, q = self.seeded_goal(q_body, frame, T0)
        if seed is None:
            return ReachResult(f'no IK seed converges on the {label}')
        result = self.assess(q, frame, waypoints, obstacles, margin_at)
        result.seed = seed
        return result

    def joint_travel(self, arm, q0):
        """
        Return (rad, joint name): how far `arm`'s IK joint that moved most is from `q0`.

        `q0`: the reduced model's configuration at the start; the arm's joints are the
        reduced model's joints named `<arm>_...` (as joint_margin).
        """
        model = self.model.model_body_reduced
        q = self.ik.q_reduced
        best = (0.0, None)
        for j, name in enumerate(model.names):
            if not name.startswith(f'{arm}_'):
                continue
            i = model.joints[j].idx_q
            d = float(abs(q[i] - q0[i]))
            if best[1] is None or d > best[0]:
                best = (d, name)
        return best


def serve(conn, robot):
    """
    Build `robot`'s ReachModel and answer check requests on `conn` until the other end closes.

    Sends ('ready', build s) or ('error', reason) once, then for each request
    (joint names, positions, frame, waypoints, obstacles) one ('ok', ReachModel.check's
    answer), for each one with margin_at appended one ('ok', ReachModel.assess's
    ReachResult), for each one with margin_at and 'seeded' appended one ('ok',
    ReachModel.assess_seeded's ReachResult), or ('error', reason).
    """
    try:
        t0 = time.monotonic()
        model = ReachModel(robot)
        conn.send(('ready', time.monotonic() - t0))
    except Exception as e:  # noqa: BLE001 - any failure is reported to the node
        conn.send(('error', f'{type(e).__name__}: {e}'))
        return
    while True:
        try:
            request = conn.recv()
        except (EOFError, OSError):
            return
        try:
            names, positions, frame, waypoints, obstacles = request[:5]
            q = model.body_q(names, positions)
            if len(request) == 5:
                reply = ('ok', model.check(q, frame, waypoints, obstacles))
            elif len(request) > 6 and request[6] == 'seeded':
                reply = ('ok', model.assess_seeded(q, frame, waypoints, obstacles, request[5]))
            else:
                reply = ('ok', model.assess(q, frame, waypoints, obstacles, request[5]))
        except Exception as e:  # noqa: BLE001 - one bad request leaves the model serving
            reply = ('error', f'{type(e).__name__}: {e}')
        conn.send(reply)
