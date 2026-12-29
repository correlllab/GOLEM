"""
Plan collision-free upper-body paths via golem_ompl and turn them into pose waypoints.

ArmPlanClient calls /plan_arm_trajectory (custom_ros_messages/srv/PlanArmTrajectory) from
golem_skills, computes grasp-frame poses along the planned joint trajectory via forward
kinematics, and subsamples them into spaced pelvis-frame waypoints that any arm controller
(golem_control's upper_control_node or whole_body_control_node) tracks identically through
/grasp_frame_target.
"""

from dataclasses import dataclass, field
import math
import threading
import time

from custom_ros_messages.srv import PlanArmTrajectory
from geometry_msgs.msg import PoseStamped
import numpy as np

from .perception_utils import matrix_to_pose, pose_quat, pose_xyz, quat_geodesic

PLAN_SERVICE = '/plan_arm_trajectory'
# s of steady time to wait for /plan_arm_trajectory to appear
PLAN_SERVICE_WAIT_SEC = 5.0
# s of steady time between polls while waiting for the planner service or reply
PLAN_POLL_SEC = 0.02
# s of robot time before retrying once after an obstacles-unknown refusal
PLAN_RETRY_WAIT_SEC = 1.0
# Default waypoint spacing (s) and joint acceleration cap (rad/s^2) sent to golem_ompl
PLAN_DT_SEC = 1.0 / 30.0
PLAN_MAX_ACCEL = 5.0

# Prefix golem_ompl starts a refusal with when obstacle clouds are missing, stale, or lack TF
OBSTACLES_UNKNOWN = 'obstacles: '
# Substrings indicating no planner checked the path against obstacles
NO_PLANNER = (
    'the planner service',
    'planner shut down',
    'Planning is unavailable',
    'the planner failed',
)


def obstacles_unknown(message):
    """Return whether a planner refusal means obstacle clouds are unavailable right now."""
    return OBSTACLES_UNKNOWN in str(message)


def no_planner(message):
    """Return whether a planner refusal means no planner checked the path at all."""
    text = str(message)
    return any(token in text for token in NO_PLANNER)


def goal_blocked(message):
    """
    Return whether a planner refusal names an obstacle at the goal pose itself.

    golem_ompl reports 'goal brings <link> within <d> m of an obstacle' when the goal is
    too close to an observed obstacle, which changing the start pose will not fix.
    """
    text = str(message)
    return 'goal brings' in text and 'obstacle' in text


@dataclass(frozen=True)
class PlanOutcome:
    """Hold the result of planning one grasp-frame move via /plan_arm_trajectory."""

    ok: bool
    poses: list
    approximate: bool = False
    message: str = ''
    way_unchecked: bool = False
    goal_blocked: bool = False
    # s from the path's start, one per pose: when the plan has the hands there
    times: tuple = ()
    # rad, arm -> how far the path takes the joint of that arm that moves most from its start
    travel: dict = field(default_factory=dict)


def joint_travel(joint_names, points, arms):
    """
    Return {arm: rad}: the farthest any joint of `arm` gets from the path's first point.

    A joint of neither arm (the torso) moves both hands and counts for each of `arms`.
    """
    q = np.array([point.positions for point in points], dtype=float)
    far = np.abs(q - q[0]).max(axis=0)
    other = {'left': 'right_', 'right': 'left_'}
    return {arm: max((float(rad) for name, rad in zip(joint_names, far)
                      if not name.startswith(other[arm])), default=0.0) for arm in arms}


def sample_trajectory_poses(waypoints, max_lin, max_ang):
    """
    Subsample a dense sequence of {arm: Pose} waypoints into spaced pose targets.

    Always keeps the final waypoint and avoids consecutive poses jumping by more than
    `max_lin` (m) or `max_ang` (rad) whenever the dense trajectory has an intermediate point
    within bounds.
    """
    if len(waypoints) <= 1:
        return list(waypoints)
    sampled = []
    anchor = waypoints[0]
    for i in range(1, len(waypoints) - 1):
        cand = waypoints[i]
        exceeded = any(
            float(np.linalg.norm(pose_xyz(cand[arm]) - pose_xyz(anchor[arm]))) > max_lin
            or quat_geodesic(pose_quat(anchor[arm]), pose_quat(cand[arm])) > max_ang
            for arm in cand
        )
        if exceeded:
            pick = waypoints[i - 1] if i > 1 and waypoints[i - 1] is not anchor else cand
            sampled.append(pick)
            anchor = pick
    sampled.append(waypoints[-1])
    return sampled


def trajectory_to_poses(model, measured_q, joint_names, points, arms, grasp_frames):
    """
    Convert planned joint waypoints to pelvis-frame grasp-frame poses via forward kinematics.

    `model`: a golem_control RobotModel. `measured_q`: full body joint vector (rad) in
    `model.body_joints` order. `joint_names` / `points`: from JointTrajectory. Returns a list
    of {arm: Pose} dicts in the pelvis frame, one per trajectory point.
    """
    body_index = {name: i for i, name in enumerate(model.body_joints)}
    plan_slots = [body_index[name] for name in joint_names]
    base_q = np.asarray(measured_q, dtype=float)
    out = []
    for point in points:
        q = base_q.copy()
        for slot, val in zip(plan_slots, point.positions):
            q[slot] = float(val)
        out.append({
            arm: matrix_to_pose(model.get_frame_transformation_body(grasp_frames[arm], q))
            for arm in arms
        })
    return out


def _extract_body_q(joint_state, body_joints):
    """Return full body positions (rad) matching `body_joints` order, or None if incomplete."""
    if joint_state is None:
        return None
    by_name = dict(zip(joint_state.name, joint_state.position))
    q = []
    for name in body_joints:
        if name not in by_name:
            return None
        val = float(by_name[name])
        if not math.isfinite(val):
            return None
        q.append(val)
    return np.asarray(q, dtype=float)


class ArmPlanClient:
    """Call /plan_arm_trajectory and convert planned trajectories into grasp-frame poses."""

    def __init__(self, node, robot_name, callback_group=None, model=None, profile=None):
        """Create the /plan_arm_trajectory service client for `robot_name` on `node`."""
        self._node = node
        self._robot_name = robot_name
        self._client = node.create_client(
            PlanArmTrajectory, PLAN_SERVICE, callback_group=callback_group)
        self._profile = profile
        self._model = model
        self._model_lock = threading.Lock()

    def _ensure_model(self):
        """Load and cache the robot profile and Pinocchio RobotModel on first use."""
        if self._model is not None and self._profile is not None:
            return self._profile, self._model
        with self._model_lock:
            if self._profile is None:
                from golem_control.model.profile import load_profile
                self._profile = load_profile(self._robot_name)
            if self._model is None:
                from golem_control.model.robot_model import RobotModel
                self._model = RobotModel(self._profile)
            return self._profile, self._model

    def _build_request(self, targets, profile, measured_q):
        """Build a PlanArmTrajectory request from `measured_q` to pelvis `targets`."""
        req = PlanArmTrajectory.Request()
        req.measured.header.stamp = self._node.get_clock().now().to_msg()
        req.measured.name = list(profile.body_joints)
        req.measured.position = [float(v) for v in measured_q]

        body_index = {name: i for i, name in enumerate(profile.body_joints)}
        start_joints = list(profile.enabled_joints)
        req.start.name = start_joints
        req.start.position = [float(measured_q[body_index[name]]) for name in start_joints]

        for arm, pose in targets.items():
            stamped = PoseStamped()
            stamped.header.frame_id = 'pelvis'
            stamped.pose = pose
            setattr(req, f'{arm}_pose', stamped)

        req.dt = PLAN_DT_SEC
        req.frame_speed = 0.0
        req.max_acceleration = PLAN_MAX_ACCEL
        req.ik_timeout = 0.0
        req.plan_timeout = 0.0
        return req

    def _wait_ready(self, deadline, outer_gh, halt_check):
        """Wait for /plan_arm_trajectory to be ready; return an error reason or None."""
        wait_until = time.monotonic() + PLAN_SERVICE_WAIT_SEC
        while not self._client.service_is_ready():
            if halt_check is not None:
                halt = halt_check()
                if halt is not None:
                    return f'halted while waiting for planner: {halt}'
            if outer_gh is not None and outer_gh.is_cancel_requested:
                return 'canceled while waiting for planner'
            if self._node.robot_now() >= deadline:
                return 'timed out waiting for planner'
            if time.monotonic() >= wait_until:
                return f'the planner service {PLAN_SERVICE} did not appear within ' \
                       f'{PLAN_SERVICE_WAIT_SEC:.0f} s'
            time.sleep(PLAN_POLL_SEC)
        return None

    def _call_once(self, req, deadline, outer_gh, halt_check):
        """Send one /plan_arm_trajectory request; return (response, error_reason)."""
        future = self._client.call_async(req)
        replied = threading.Event()
        future.add_done_callback(lambda _: replied.set())
        while not replied.wait(PLAN_POLL_SEC):
            if halt_check is not None:
                halt = halt_check()
                if halt is not None:
                    self._client.remove_pending_request(future)
                    return None, f'halted while planning: {halt}'
            if outer_gh is not None and outer_gh.is_cancel_requested:
                self._client.remove_pending_request(future)
                return None, 'canceled while planning'
            if self._node.robot_now() >= deadline:
                self._client.remove_pending_request(future)
                return None, 'timed out while planning'
            if not self._client.service_is_ready():
                self._client.remove_pending_request(future)
                return None, f'the planner service {PLAN_SERVICE} went away before replying'
        try:
            return future.result(), None
        except Exception as error:  # noqa: BLE001 - treat RPC failure as planner failure
            return None, f'the planner failed: {error!r}'

    def plan(self, targets, joint_state, deadline, max_lin, max_ang,
             outer_gh=None, halt_check=None):
        """
        Plan a collision-free path to `targets` ({arm: Pose} in pelvis) and return PlanOutcome.

        Retries once after PLAN_RETRY_WAIT_SEC when golem_ompl reports missing/stale obstacle
        clouds (OBSTACLES_UNKNOWN).
        """
        try:
            profile, model = self._ensure_model()
        except Exception as error:  # noqa: BLE001
            return PlanOutcome(
                ok=False, poses=[], message=f'the planner failed: {error!r}',
                way_unchecked=True)

        measured_q = _extract_body_q(joint_state, profile.body_joints)
        if measured_q is None:
            return PlanOutcome(
                ok=False, poses=[],
                message='the planner failed: no complete finite /joint_states sample yet',
                way_unchecked=True)

        wait_err = self._wait_ready(deadline, outer_gh, halt_check)
        if wait_err is not None:
            return PlanOutcome(
                ok=False, poses=[], message=wait_err,
                way_unchecked=no_planner(wait_err))

        req = self._build_request(targets, profile, measured_q)
        response, err = self._call_once(req, deadline, outer_gh, halt_check)
        if err is not None:
            return PlanOutcome(
                ok=False, poses=[], message=err, way_unchecked=no_planner(err))

        Resp = PlanArmTrajectory.Response
        if (response.outcome not in (Resp.PLANNED, Resp.PLANNED_APPROXIMATE)
                and obstacles_unknown(response.message)):
            self._node.get_logger().warn(
                f'arm planner: {response.message}; retrying once')
            self._node._sleep_robot(PLAN_RETRY_WAIT_SEC, threading.Event())
            canceled = outer_gh is not None and outer_gh.is_cancel_requested
            halted = halt_check is not None and halt_check() is not None
            if not canceled and not halted and self._node.robot_now() < deadline:
                response, err = self._call_once(req, deadline, outer_gh, halt_check)
                if err is not None:
                    return PlanOutcome(
                        ok=False, poses=[], message=err, way_unchecked=no_planner(err))

        if response.outcome not in (Resp.PLANNED, Resp.PLANNED_APPROXIMATE):
            msg = str(response.message)
            return PlanOutcome(
                ok=False,
                poses=[],
                message=msg,
                way_unchecked=(
                    response.outcome == Resp.ERROR
                    or obstacles_unknown(msg)
                    or no_planner(msg)),
                goal_blocked=goal_blocked(msg),
            )

        grasp_frames = {
            arm: frame.name for arm, frame in zip(('left', 'right'), profile.grasp_frames)}
        dense = trajectory_to_poses(
            model, measured_q, list(response.trajectory.joint_names),
            response.trajectory.points, tuple(targets), grasp_frames)
        if not dense:
            return PlanOutcome(
                ok=False, poses=[], message='the planner failed: empty trajectory',
                way_unchecked=True)
        waypoints = sample_trajectory_poses(dense, max_lin, max_ang)
        at = {id(pose): k * PLAN_DT_SEC for k, pose in enumerate(dense)}
        times = tuple(at[id(pose)] for pose in waypoints)
        approximate = response.outcome == Resp.PLANNED_APPROXIMATE
        if not approximate:
            # Keep the exact caller target as the final pose (avoid minor FK rounding drift).
            waypoints[-1] = {arm: targets[arm] for arm in targets}
        return PlanOutcome(
            ok=True, poses=waypoints, approximate=approximate,
            message=str(response.message), times=times,
            travel=joint_travel(response.trajectory.joint_names, response.trajectory.points,
                                tuple(targets)))
