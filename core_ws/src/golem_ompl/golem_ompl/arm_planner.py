"""Plan one robot's upper-body (torso/waist + arms) trajectories: ArmPlanner.

ArmPlanner builds one unified upper-body planner over upper_joints (torso_joints + arm_joints)
and serves one plan at a time (it is not thread-safe): a pose goal (each moving arm's
grasp-frame target in the pelvis frame) or a joint goal, from a start at the caller's last
command, in the caller's position range, timed at the caller's waypoint period, frame speed
and acceleration bound.

When a caller's start names upper_joints (torso/waist + arms), the torso/waist participates in
both pose goals (IK + OMPL) and joint goals, and the returned trajectory carries upper_joints.
When a caller's start names arm_joints only (for example G1 with a stiff waist for HOMIE, or
an arms-only controller), the same upper-body planner runs with the torso/waist pinned at its
measured angle via active_mask, and the returned trajectory carries arm_joints only.

Self-collision spheres (ArmSpheres) and ReducedJointPlanner (direct smoothstep check, then
OMPL RRTConnect) always run on the upper_joints model, so self-collision follows the actual
torso/waist angle on every plan.

When no IK seed converges for a pose goal (a target out of reach), the goal is planned instead
to the closest pose the IK reached: the seeds' last attempts in order of least error, the first
the planner reaches ('planned_approximate', with each arm's remaining error). SAFETY: those
plans keep off obstacles with no clearance around the requested targets, so the hand cannot
end inside an obstacle the target's clearance excused.

A pose goal can be planned for a stream (stream=True): the arms will follow the path's hand
poses, not its joints. SAFETY: the joint path returned is then the one the arms will take
(StreamPredictor), and that path has passed every check a planned one has; a plan whose
prediction fails a check is planned up to STREAM_TRIES times, then the next seed is tried; one
in which a hand gets stuck goes to the next seed at once.
"""
from dataclasses import dataclass, fields, replace
import time

import numpy as np
from pink.exceptions import NoSolutionFound
import pinocchio as pin

from golem_ompl.reduced_joint_planner import PlannerConfig, ReducedJointPlanner
from golem_ompl.stream_path import farthest_apart, StreamPredictor
from golem_ompl.voxel_obstacles import ArmSpheres, ObstacleChecker
from golem_control.ik.solver import IKSolver
from golem_control.model.profile import RobotProfile, robot_config
from golem_control.model.robot_model import FixedState, RobotModel

__all__ = ['ARMS', 'ArmPlan', 'ArmPlanner', 'NO_IK_SOLUTION', 'NoSolutionFound', 'PlanRefused',
           'planner_config_of', 'unavailable_reason']

# the arms, in the order of the profile's (left, right) grasp frames
ARMS = ('left', 'right')
# why a robot without a self-collision model cannot plan: {robot} is its display name and
# {module} its name
PLANNER_UNAVAILABLE = (
    'Planning is unavailable: the {robot} has no self-collision model (its profile, '
    'golem_control/config/{module}/robot.yaml, names no sphere URDF and SRDF); send the '
    'goal with plan=false'
)
# plans to one goal for a stream: the first as ever, later ones by OMPL's random search
STREAM_TRIES = 3
# the arms' way is itself streamed, up to STREAM_ROUNDS times, until they repeat it this closely
STREAM_REPEAT_M = 0.02
STREAM_ROUNDS = 3
# parts each control period of the arms' way is cut into for its checks: at their speed limits
# the hands move about 2 cm a period, so an arm is looked at every centimetre
STREAM_CHECK_STEPS = 2
# s of steady time after which no further way to a streamed goal is looked for
STREAM_PLAN_S = 10.0
# a pose goal's reason when no IK seed converged
NO_IK_SOLUTION = 'IK failed to resolve current targets'

_PLANNER_CONFIG_FIELDS = {field.name for field in fields(PlannerConfig)}


class PlanRefused(ValueError):
    """Signal a request ArmPlanner cannot serve; its message says why."""


@dataclass
class ArmPlan:
    """Hold how a plan ended.

    outcome: 'planned', 'planned_approximate', 'no_ik_solution' or 'no_path'. path:
    (waypoints, len(start)) rad, one waypoint per dt, empty unless planned or
    planned_approximate. message: the planner's reason ('direct path' or 'success' when
    planned; then each arm's remaining error when planned_approximate). seed: a pose goal's IK
    seed whose solution (or closest attempt) was planned to, or ''. errors: planned_approximate
    only, {arm: (m, rad)} each targeted grasp frame's distance and rotation angle from its
    target at the path's end.
    """

    outcome: str
    path: np.ndarray
    message: str
    seed: str = ''
    errors: dict = None


def unavailable_reason(profile: RobotProfile) -> str:
    """Return why a robot without a self-collision model cannot plan."""
    return PLANNER_UNAVAILABLE.format(robot=robot_config(profile.robot)['display_name'],
                                      module=profile.robot)


def planner_config_of(config: dict) -> PlannerConfig:
    """Return the PlannerConfig of a controller config's planner section.

    Ignores legacy mode switches (enabled, planner, range, try_direct, simplify, shortcut)
    since ReducedJointPlanner always runs the single direct-then-RRTConnect pipeline.
    """
    settings = {key: value for key, value in config['planner'].items()
                if key in _PLANNER_CONFIG_FIELDS and key != 'frame_names'}
    settings.setdefault('dt', 1.0 / float(config['frequency']['ctrl_hz']))
    return PlannerConfig(**settings, frame_names=tuple(config['planner']['frame_names']))


class ArmPlanner:
    """Solve and plan one robot's upper-body (torso/waist + arms) goals (module doc)."""

    def __init__(self, profile: RobotProfile, config: dict):
        """Build the IK model and the unified upper-body planner in the config's clip range.

        config: the robot's IK config (golem_control.lifecycle.ik_config.load_ik_config).
        Raises PlanRefused when the robot has no self-collision model.
        """
        if config['robot'] != profile.robot:
            raise ValueError(f"the controller config is for robot {config['robot']}, not "
                             f'{profile.robot}')
        if profile.collision is None:
            raise PlanRefused(unavailable_reason(profile))
        self.profile = profile
        self.config = config
        controller = config['controller']
        self.default_ik_timeout = float(controller['timeout'])
        self.base_planner_config = planner_config_of(config)
        # the position range both models are narrowed to, until a request gives another
        self.limits = np.asarray(config['limits']['q_clip_limits'], dtype=float)

        self.ik_model = RobotModel(profile, imu_frame=controller['imu_frame'])
        # (body joints, 2) rad: the URDF's limits, the range of a request that gives none
        self.urdf_limits = np.column_stack((self.ik_model.model_body.lowerPositionLimit,
                                            self.ik_model.model_body.upperPositionLimit))
        self.ik_model.set_position_limits(self.limits)
        self.ik_model.state_subscriber = FixedState(self.ik_model.zero_q_body)

        body = list(profile.body_joints)
        self.arm_mask = self.ik_model.reduced_mask.copy()
        self.arm_joints = tuple(name for name, kept in zip(body, self.arm_mask) if kept)
        self.grasp_frames = {arm: frame.name for arm, frame in zip(ARMS, profile.grasp_frames)}
        self.arm_joint_names = {arm: tuple(name for name in self.arm_joints
                                           if name.startswith(f'{arm}_')) for arm in ARMS}
        self.torso_joints = self._carrying_joints()
        self.upper_joints = self.torso_joints + self.arm_joints
        self.upper_index = np.array([body.index(name) for name in self.upper_joints])
        self.torso_index = np.array([body.index(name) for name in self.torso_joints])
        self._n_torso = len(self.torso_joints)
        self._arm_slice = slice(self._n_torso, len(self.upper_joints))

        # Full-body named seeds so IKSolver automatically adapts when torso joints are
        # included or pinned on ik_model.
        body_seeds = {}
        for name, arm_q in profile.named_configs.items():
            full = np.zeros(len(body), dtype=float)
            full[self.arm_mask] = arm_q
            body_seeds[name] = full
        self.ik_solver = IKSolver(self.ik_model, body_seeds,
                                  dt=1.0 / float(config['frequency']['ctrl_hz']),
                                  d_min=controller['d_min'])

        # Precompute the two reduced layouts of ik_model (arms-only vs torso+arms) so pose IK
        # reuses one RobotModel and one IKSolver.
        self._ik_layouts = {
            False: (list(self.ik_model.frozen_ids_body), self.arm_mask.copy()),
            True: self._reduced_layout(self.ik_model, self.upper_joints),
        }

        # Unified upper-body planner model and collision spheres over torso + arms.
        self.upper_profile = replace(profile, enabled_joints=self.upper_joints)
        self.plan_model = RobotModel(self.upper_profile, q_limits=self.limits)
        self.planner = ReducedJointPlanner(self.plan_model, config=self.base_planner_config)
        self.spheres = ArmSpheres(self.upper_profile)
        self._predictor = None  # built by the first plan for a stream
        self._stream_until = 0.0  # s of steady time, STREAM_PLAN_S after a streamed plan began

    def _carrying_joints(self):
        """Return the body joints that carry both arms and do not plan by themselves, in order."""
        model = self.ik_model.model_body
        carrying = []
        for arm in ARMS:
            joint_id = model.parents[model.getJointId(self.arm_joint_names[arm][0])]
            chain = []
            while joint_id > 0:
                chain.insert(0, model.names[joint_id])
                joint_id = model.parents[joint_id]
            carrying.append(chain)
        return tuple(name for name in carrying[0] if name in carrying[1])

    @staticmethod
    def _reduced_layout(robot_model, enabled_joints):
        """Return (frozen_ids_body, reduced_mask) for keeping enabled_joints unfrozen."""
        frozen_joints = [j for j in robot_model.body_joints if j not in enabled_joints]
        frozen_ids = [robot_model.model_body.getJointId(name) for name in frozen_joints]
        frozen_q_ids = [robot_model.model_body.joints[jid].idx_q for jid in frozen_ids]
        mask = np.ones(robot_model.num_motor, dtype=bool)
        mask[frozen_q_ids] = False
        return frozen_ids, mask

    def _select_ik_layout(self, include_torso: bool):
        """Configure ik_model's unfrozen joints for either torso+arms or arms-only pose IK."""
        frozen_ids, mask = self._ik_layouts[include_torso]
        self.ik_model.frozen_ids_body = list(frozen_ids)
        self.ik_model.reduced_mask = mask.copy()

    def _drop_non_arm_collision_pairs(self):
        """Remove pelvis/hip vs torso/head pairs from ik_model's reduced collision model.

        SAFETY: on the G1, g1_sphere_collision.srdf keeps pelvis vs torso_link active (15 mm
        apart at neutral, below controller.d_min = 25 mm) because it assumed a frozen waist.
        With torso/waist unfrozen in IK, that pair makes Pink's SelfCollisionBarrier
        infeasible; arm-vs-body and arm-vs-arm pairs remain active.
        """
        model = self.ik_model.model_body_reduced
        cm = self.ik_model.collision_model_body_reduced
        arm_ids = {model.getJointId(name) for name in self.arm_joints}

        def on_arm(joint_id):
            """Return whether joint_id is an arm joint or descended from one."""
            while joint_id > 0:
                if joint_id in arm_ids:
                    return True
                joint_id = model.parents[joint_id]
            return False

        # Copy (first, second) indices by value: Pinocchio's collisionPairs yields C++
        # references into the vector, which shift when removeCollisionPair mutates it.
        to_remove = [
            (pair.first, pair.second) for pair in cm.collisionPairs
            if not on_arm(cm.geometryObjects[pair.first].parentJoint)
            and not on_arm(cm.geometryObjects[pair.second].parentJoint)
        ]
        for first, second in to_remove:
            cm.removeCollisionPair(pin.CollisionPair(first, second))
        if to_remove:
            self.ik_model.collision_data_body_reduced = pin.GeometryData(cm)
            self.ik_model.collision_data_body_reduced.enable_contact = True

    def _is_upper(self, joints_q) -> bool:
        """Return whether joints_q spans upper_joints (True) or arm_joints (False)."""
        length = len(joints_q)
        if length == len(self.upper_joints):
            return True
        if length == len(self.arm_joints):
            return False
        raise ValueError(f'expected {len(self.arm_joints)} arm joints or '
                         f'{len(self.upper_joints)} upper joints, got {length}')

    def _to_upper(self, measured_q, joints_q):
        """Lift arm_joints to upper_joints using measured torso angles; pass upper_joints as-is."""
        joints_q = np.asarray(joints_q, dtype=float)
        if self._is_upper(joints_q):
            return joints_q.copy()
        upper = np.empty(len(self.upper_joints), dtype=float)
        upper[:self._n_torso] = np.asarray(measured_q, dtype=float)[self.torso_index]
        upper[self._arm_slice] = joints_q
        return upper

    def _from_upper_path(self, path, include_torso: bool):
        """Slice a planned upper_joints path to arm_joints when include_torso is False."""
        path = np.asarray(path, dtype=float)
        if include_torso or len(path) == 0:
            return path if include_torso else np.empty((0, len(self.arm_joints)), dtype=float)
        return path[:, self._arm_slice]

    def body_q(self, measured_q, joints_q):
        """Return measured_q with joints_q (rad, per arm_joint or per upper_joint) put in."""
        body_q = np.asarray(measured_q, dtype=float).copy()
        body_q[self.upper_index if self._is_upper(joints_q) else self.arm_mask] = joints_q
        return body_q

    def set_limits(self, limits):
        """Narrow both models to limits ((body joints, 2) rad, within the URDF's limits).

        Nothing is rebuilt when the range is the last one's; otherwise the IK rebinds to the
        IK model's rebuilt reduced model and the unified planner is rebuilt. PlanRefused for a
        range RobotModel refuses (both models then keep the previous range).
        """
        limits = np.asarray(limits, dtype=float)
        if limits.shape == self.limits.shape and np.array_equal(limits, self.limits):
            return
        try:
            self.ik_model.set_position_limits(limits)
            self.plan_model.set_position_limits(limits)
        except ValueError as error:
            self.ik_model.set_position_limits(self.limits)
            self.plan_model.set_position_limits(self.limits)
            raise PlanRefused(str(error)) from None
        self.ik_solver.rebuild_reduced()
        self.planner = ReducedJointPlanner(self.plan_model, config=self.planner.config)
        self.limits = limits

    def _set_timing(self, dt, frame_speed, max_acceleration, plan_timeout):
        """Set the planner's waypoint period, speed, acceleration bound and OMPL budget."""
        base = self.base_planner_config
        config = replace(
            base, dt=float(dt),
            moving_speed=base.moving_speed if frame_speed is None else float(frame_speed),
            max_acceleration=None if max_acceleration is None else float(max_acceleration),
            timeout=base.timeout if plan_timeout is None else float(plan_timeout))
        self.planner.config = config
        self.planner._check_planner_config()

    def _set_measured(self, measured_q):
        """Hold measured_q (rad, per body joint) as both models' state."""
        measured_q = np.asarray(measured_q, dtype=float)
        self.plan_model.state_subscriber = FixedState(measured_q)
        self.plan_model.update_kinematics()
        self.ik_model.state_subscriber = FixedState(measured_q)
        self.ik_model.update_kinematics()

    def _active_mask(self, arms, include_torso: bool):
        """Return the upper_joints mask for moving arms (and torso/waist if include_torso)."""
        model = self.plan_model.model_body_reduced
        mask = np.zeros(model.nq, dtype=bool)
        for arm in arms:
            joint_id = model.frames[model.getFrameId(self.grasp_frames[arm])].parentJoint
            while joint_id > 0:
                idx_q = model.joints[joint_id].idx_q
                mask[idx_q:idx_q + model.joints[joint_id].nq] = True
                joint_id = model.parents[joint_id]
        if not include_torso:
            mask[:self._n_torso] = False
        return mask

    def grasp_positions(self, measured_q, joints_q):
        """Return both grasp frames' positions ((2, 3) m, pelvis frame) at joints_q (body_q)."""
        body_q = self.body_q(measured_q, joints_q)
        return np.array([self.plan_model.get_frame_transformation_body(frame, body_q)[:3, 3]
                         for frame in self.grasp_frames.values()])

    def obstacle_checker(self, sources, measured_q, start, goal_points, settings):
        """Return an ObstacleChecker for one plan; None when sources is None (no check).

        sources: [(name, (N, 3) points in the pelvis frame, inflation m)]; measured_q: rad per
        body joint; start: rad per arm_joint or upper_joint; goal_points: (P, 3) m, the grasp
        frames' goal positions. The grasp frames at start and at goal_points are kept clear.
        """
        if sources is None:
            return None
        clear = list(self.grasp_positions(measured_q, start))
        clear.extend(np.asarray(goal_points, dtype=float).reshape(-1, 3))
        return ObstacleChecker(self.spheres, sources, measured_q, clear, settings)

    def plan_pose_goal(self, measured_q, start, targets, timing, ik_timeout=None, log=None,
                       obstacles=None, approximate_obstacles=None, stream=False):
        """Return an ArmPlan to an IK solution of targets ({arm: 4x4 in the pelvis frame}).

        start: rad per upper_joint (torso/waist participates in IK and OMPL) or per arm_joint
        (torso/waist stays locked at measured_q). timing: (dt, frame_speed, max_acceleration,
        plan_timeout). Only the joints moving the targeted grasp frames plan; the other arm
        stays at start. stream: plan for a streamed goal (module doc); PlanRefused with the
        torso/waist or at a dt other than the controller's. Raises NoSolutionFound when an IK
        iteration has no QP solution.
        """
        include_torso = self._is_upper(start)
        if stream:
            self._check_stream(include_torso, timing[0])
            self._stream_until = time.monotonic() + STREAM_PLAN_S
        start_upper = self._to_upper(measured_q, start)
        self._set_timing(*timing)
        self.planner.obstacles = obstacles
        self._set_measured(measured_q)

        ik_model, solver = self.ik_model, self.ik_solver
        self._select_ik_layout(include_torso)
        # re-lock the frozen joints at their measured angles so IK FK agrees with the robot
        ik_model.rebuild_reduced_model()
        if include_torso and ik_model.has_collision:
            self._drop_non_arm_collision_pairs()
        solver.rebuild_reduced()
        q_seed = self.body_q(measured_q, start)
        solver.update_configurations(q_seed)
        solver.clear_frame_tasks()
        for arm, target in targets.items():
            solver.add_frame_task(f'{self.grasp_frames[arm]}_task', self.grasp_frames[arm],
                                  target=pin.SE3(np.asarray(target, dtype=float)))

        active_mask = self._active_mask(targets, include_torso)
        planned = {'late': False}

        def plannable(ik_result):
            """Plan to a converged seed's solution; return whether a path was found."""
            if stream and 'result' in planned and time.monotonic() > self._stream_until:
                if not planned['late']:
                    planned['late'] = True
                    planned['result'] = replace(planned['result'], reason=(
                        f'no way the arms can follow found within {STREAM_PLAN_S:.0f} s; the '
                        f"last: {planned['result'].reason}"))
                return False
            goal_upper = self._to_upper(measured_q, ik_result.q[ik_model.reduced_mask])
            result = self._plan(measured_q, start_upper, goal_upper, active_mask,
                                targets if stream else None)
            planned['result'], planned['seed'] = result, ik_result.seed_name
            if not result.success and log is not None:
                log(f"The IK converged from seed '{ik_result.seed_name}', but planning to it "
                    f'failed: {result.reason}; trying the next seed')
            return result.success

        timeout = self.default_ik_timeout if ik_timeout is None else float(ik_timeout)
        solver.solve_ik_reduced(timeout=timeout, accept=plannable)
        if 'result' in planned:
            return self._arm_plan(planned['result'], include_torso, planned['seed'])
        return self._plan_closest(measured_q, start_upper, targets, active_mask, include_torso,
                                  log, obstacles, approximate_obstacles, stream)

    def _check_stream(self, include_torso: bool, dt):
        """Raise PlanRefused for a stream the arm controller could not be sent."""
        if self._predictor is None:
            self._predictor = StreamPredictor(self.profile, self.config)
        if include_torso:
            raise PlanRefused('a path to stream moves the arms alone: leave the torso/waist '
                              'out of start')
        if abs(float(dt) - self._predictor.dt) > 1e-6:
            raise PlanRefused(f'a path to stream needs dt = {self._predictor.dt:.4f} s, the '
                              f"arm controller's period, not {float(dt):.4f}")

    def _plan(self, measured_q, start_upper, goal_upper, active_mask, streamed_arms=None):
        """Return the planner's PlanResult; with streamed_arms, of the path the arms take."""
        if streamed_arms is None:
            return self.planner.plan(start_upper, goal_upper, active_mask=active_mask)
        for attempt in range(STREAM_TRIES):
            if attempt and time.monotonic() > self._stream_until:
                break
            result = self.planner.plan(start_upper, goal_upper, active_mask=active_mask,
                                       direct=attempt == 0)
            if not result.success:
                if attempt == 0:
                    break
                continue
            body_path = np.array([self.body_q(measured_q, q) for q in result.path])
            way, failure, stuck = self._streamed_way(body_path, streamed_arms)
            path = way[:, self.upper_index]
            if not failure:
                return replace(result, path=path, reason=(
                    f'{result.reason}, followed in {(len(path) - 1) * self._predictor.dt:.1f} s'))
            result = replace(result, success=False, path=path[:0],
                             reason=f'the arms following the path: {failure}')
            if stuck:  # another way to the same posture seldom frees the hand
                break
        return result

    def _streamed_way(self, body_path, arms):
        """Return (way, failure, stuck): a way (N, body joints) the arms repeat when streamed.

        Following body_path's hand poses the arms take a way of their own, and following that
        way's hand poses yet another; each is followed in turn until two agree. failure: '' or
        why the arms must not be sent the way's poses; stuck: because a hand stays behind.
        SAFETY: the arms take the second of the two, not the first, so every way is checked.
        """
        way = points = None
        for _ in range(1 + STREAM_ROUNDS):
            again, failure = self._predictor.follow(body_path if way is None else way, arms)
            if failure:
                return again, failure, True
            failure = self.planner._path_validity_failure(
                again[:, self.upper_index], steps=STREAM_CHECK_STEPS)
            if failure:
                return again, failure, False
            points_again = np.array([self.spheres.centers(q)[self.spheres.arm] for q in again])
            if way is not None:
                apart = farthest_apart(points_again, points)
                if apart <= STREAM_REPEAT_M:
                    return way, '', False
            way, points = again, points_again
        return way, f'they do not repeat their way, {apart:.3f} m apart', False

    def _plan_closest(self, measured_q, start_upper, targets, active_mask, include_torso,
                      log, obstacles, approximate_obstacles, stream=False):
        """Return an ArmPlan to the closest IK attempt the planner reaches (plan_pose_goal)."""
        mask = self.ik_model.reduced_mask
        self.planner.obstacles = None
        if obstacles is not None and approximate_obstacles is not None:
            self.planner.obstacles = approximate_obstacles()
        elif obstacles is not None:
            raise ValueError('an obstacle check needs approximate_obstacles for the closest '
                             "attempts: the goal's clearance must not excuse them")
        reasons = []
        for attempt in self.ik_solver.attempts_by_error():
            if stream and reasons and time.monotonic() > self._stream_until:
                reasons.append(f'no way the arms can follow found within {STREAM_PLAN_S:.0f} s')
                break
            goal_upper = self._to_upper(measured_q, attempt.q[mask])
            result = self._plan(measured_q, start_upper, goal_upper, active_mask,
                                targets if stream else None)
            if result.success:
                path = self._from_upper_path(result.path, include_torso)
                errors = self.frame_errors(measured_q, path[-1], targets)
                text = ', '.join(f'{arm} {distance:.3f} m {angle:.3f} rad'
                                 for arm, (distance, angle) in errors.items())
                return ArmPlan('planned_approximate', path,
                               f'{result.reason}; the target is out of reach, the path ends '
                               f'at the closest pose the IK reached ({text} from the target)',
                               attempt.seed_name, errors)
            # 'closest pose', not the planner's 'goal': golem_skills reads 'goal brings ...
            # obstacle' as an obstacle at the requested goal itself (its goal_blocked)
            reason = result.reason.replace('goal ', 'closest pose ', 1)
            reasons.append(f"'{attempt.seed_name}': {reason}")
            if log is not None:
                log(f"No IK seed converged; planning to the closest attempt, from seed "
                    f"'{attempt.seed_name}', failed: {reason}; trying the next")
        return ArmPlan('no_ik_solution', self._empty_path(include_torso),
                       f'{NO_IK_SOLUTION}; no closest attempt could be planned to ('
                       + '; '.join(reasons) + ')')

    def frame_errors(self, measured_q, joints_q, targets):
        """Return {arm: (m, rad)}: each target's grasp frame at joints_q from its target."""
        body_q = self.body_q(measured_q, joints_q)
        errors = {}
        for arm, target in targets.items():
            pose = self.ik_model.get_frame_transformation_body(self.grasp_frames[arm], body_q)
            target = np.asarray(target, dtype=float)
            rotation = target[:3, :3].T @ pose[:3, :3]
            errors[arm] = (float(np.linalg.norm(pose[:3, 3] - target[:3, 3])),
                           float(np.linalg.norm(pin.log3(rotation))))
        return errors

    def plan_joint_goal(self, measured_q, start, goal, timing, arms=None, obstacles=None):
        """Return an ArmPlan from start to goal (rad per arm_joint or per upper_joint).

        When start and goal span upper_joints, any joint whose goal differs from its start
        moves (and the rest stay pinned). When they span arm_joints, only `arms` move (or any
        joint that differs if arms is None) and the torso/waist stays pinned at measured_q.
        """
        include_torso = self._is_upper(start)
        if len(goal) != len(start):
            raise ValueError(f'goal length {len(goal)} does not match start length {len(start)}')
        start_upper = self._to_upper(measured_q, start)
        goal_upper = self._to_upper(measured_q, goal)
        if include_torso:
            active_mask = start_upper != goal_upper
        elif arms is not None:
            active_mask = self._active_mask(arms, include_torso=False)
        else:
            active_mask = start_upper != goal_upper
        self._set_timing(*timing)
        self.planner.obstacles = obstacles
        self._set_measured(measured_q)
        return self._arm_plan(
            self.planner.plan(start_upper, goal_upper, active_mask=active_mask),
            include_torso,
        )

    def _arm_plan(self, result, include_torso: bool, seed=''):
        """Return the ArmPlan of a planner PlanResult."""
        if result.success:
            return ArmPlan('planned', self._from_upper_path(result.path, include_torso),
                           result.reason, seed)
        return ArmPlan('no_path', self._empty_path(include_torso), result.reason, seed)

    def _empty_path(self, include_torso: bool):
        """Return a path with no waypoints matching the requested joint space."""
        width = len(self.upper_joints if include_torso else self.arm_joints)
        return np.empty((0, width), dtype=float)
