"""
Solve Pink QP differential IK on a RobotModel's reduced model (arms or torso+arms).

This is GOLEM's single IK solver across split upper control (upper_control_node),
whole-body control (whole_body_control_node), and collision-free path planning
(golem_ompl).

Features:
- SelfCollisionBarrier over the BARRIER_PAIRS closest sphere pairs (d_min separation).
- ConfigurationLimit braking (LIMIT_APPROACH_TIME), VelocityLimit, and AccelerationLimit.
- Optional weighted torso-centering PostureTask when torso/waist joints are unlocked, so
  the arms take up reachable motion before twisting the torso.
- Multi-seed full solve (solve_ik_reduced), single differential step (ik_step_reduced),
  fast warm-started tracking (solve_steps), startup posture stepping
  (goto_reduced_configuration), and acceleration-limited QP projection (limited_step).
"""

from dataclasses import dataclass
import time

import numpy as np
import pink
import pinocchio as pin
import qpsolvers

from golem_control.model.robot_model import RobotModel

__all__ = [
    'ANGULAR_THRESHOLD',
    'BARRIER_PAIRS',
    'IKResult',
    'IKSolver',
    'JOINT_SPEED_CAP',
    'LIMIT_APPROACH_TIME',
    'LIMITED_STEP_SLACK_WEIGHT',
    'LINEAR_THRESHOLD',
    'SEED_CONFIGS',
    'SEED_FIRST_PASS',
]

SEED_CONFIGS = ('home', 't_pose', 'arms_front_45')
SEED_FIRST_PASS = 2.0  # s of steady time per seed in pass 1
LINEAR_THRESHOLD = 1e-3  # m
ANGULAR_THRESHOLD = 1e-2  # rad
BARRIER_PAIRS = 32  # closest self-collision sphere pairs constrained per QP step
LIMIT_APPROACH_TIME = 0.2  # s braking time constant into position limits
JOINT_SPEED_CAP = 0.83  # rad/s startup per-joint cap
LIMITED_STEP_SLACK_WEIGHT = 1e6
KEEP_COST = 0.1  # weight of a held goal's posture, beside the frame tasks' 50 and 30


@dataclass
class IKResult:
    """Hold the outcome of one IK solve attempt."""

    q: np.ndarray  # per body joint (frozen joints 0), rad
    success: bool
    linear_error: float  # m summed across frame tasks
    angular_error: float  # rad summed across frame tasks
    seed_name: str


class NoIKSolution(RuntimeError):
    """Signal an IK step whose QP has no finite solution."""


class IKSolver:
    """Step and solve Pink QP IK on a RobotModel's reduced model."""

    def __init__(
        self,
        robot_model: RobotModel,
        named_configs: dict,
        dt: float = 0.02,
        d_min: float = 0.05,
        torso_center_cost: float = 0.0,
    ):
        """
        Configure tasks, limits, self-collision barrier, and QP solver.

        torso_center_cost: when > 0 and torso/waist joints are active in robot_model's
        reduced model, adds a PostureTask pulling those torso/waist joints toward 0 so
        arms absorb reachable motion before rotating the torso.
        """
        missing = [name for name in SEED_CONFIGS if name not in named_configs]
        if missing:
            raise ValueError(f'the IK seeds {missing} are not named configs')
        self.robot_model = robot_model
        self.named_configs = named_configs
        self.dt = float(dt)
        self.d_min = float(d_min)
        self.torso_center_cost = float(torso_center_cost)

        self.frame_tasks: dict[str, pink.tasks.FrameTask] = {}
        self.last_attempts: list[IKResult] = []
        self.posture_task = pink.tasks.PostureTask(cost=1e-3)
        self.config_task = pink.tasks.PostureTask(cost=30.0)
        self.keep_task = pink.tasks.PostureTask(cost=KEEP_COST)
        self.torso_task: pink.tasks.PostureTask | None = None

        self.configuration = pink.Configuration(
            robot_model.model_body,
            robot_model.data_body,
            robot_model.state['q'],
        )
        self.rebuild_reduced()

        self.solver = qpsolvers.available_solvers[0]
        for preferred in ('daqp', 'proxqp', 'quadprog', 'osqp'):
            if preferred in qpsolvers.available_solvers:
                self.solver = preferred
                break

    def rebuild_reduced(self) -> None:
        """Rebind reduced configuration, limits, barrier, and optional torso centering."""
        robot_model = self.robot_model
        collision_kwargs = {}
        self.collision_barrier_reduced = None
        if robot_model.has_collision:
            collision_kwargs = {
                'collision_model': robot_model.collision_model_body_reduced,
                'collision_data': robot_model.collision_data_body_reduced,
            }
            self.collision_barrier_reduced = pink.barriers.SelfCollisionBarrier(
                n_collision_pairs=min(
                    BARRIER_PAIRS,
                    len(robot_model.collision_model_body_reduced.collisionPairs),
                ),
                gain=20.0,
                safe_displacement_gain=1.0,
                d_min=self.d_min,
            )
        self.configuration_reduced = pink.Configuration(
            robot_model.model_body_reduced,
            robot_model.data_body_reduced,
            robot_model.state_reduced['q'],
            **collision_kwargs,
        )
        model = robot_model.model_body_reduced
        self.limits_reduced = [
            pink.limits.ConfigurationLimit(model),
            pink.limits.VelocityLimit(model),
            pink.limits.AccelerationLimit(model, 25.0 * np.ones(model.nv)),
        ]
        brake = pink.limits.ConfigurationLimit(
            model, config_limit_gain=-np.expm1(-self.dt / LIMIT_APPROACH_TIME)
        )
        self.step_limits_reduced = [brake, pink.limits.VelocityLimit(model)]
        self.capped_step_limits_reduced = [
            brake,
            pink.limits.VelocityLimit(model, np.minimum(model.velocityLimit, JOINT_SPEED_CAP)),
        ]

        # Optional torso/waist centering task when torso/waist joints are unlocked
        self.torso_task = None
        if self.torso_center_cost > 0.0:
            active_names = [
                robot_model.body_joints[i]
                for i in np.flatnonzero(robot_model.reduced_mask)
            ]
            held_set = set(robot_model.profile.held_joints)
            weights = np.array(
                [self.torso_center_cost if j in held_set else 0.0 for j in active_names],
                dtype=np.float64,
            )
            if np.any(weights > 0.0):
                self.torso_task = pink.tasks.PostureTask(cost=weights)
                self.torso_task.set_target(np.zeros(model.nq, dtype=np.float64))

    @property
    def q(self) -> np.ndarray:
        """Return a copy of the body configuration angles, one per body joint."""
        return np.copy(self.configuration.q)

    @property
    def q_reduced(self) -> np.ndarray:
        """Return a copy of the reduced configuration q (one value per reduced joint)."""
        return np.copy(self.configuration_reduced.q)

    def add_frame_task(
        self,
        task_name: str,
        frame_name: str,
        position_cost: float = 50.0,
        orientation_cost: float = 30.0,
        lm_damping: float = 3.0,
        target=None,
    ) -> None:
        """Add or replace a Pink FrameTask for frame_name toward pin.SE3 target."""
        task = pink.tasks.FrameTask(
            frame_name,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
            lm_damping=lm_damping,
        )
        if target is not None:
            task.transform_target_to_world = target
        self.frame_tasks[task_name] = task

    def set_frame_target(self, task_name: str, target: pin.SE3) -> None:
        """Update an existing frame task's SE3 target in place."""
        self.frame_tasks[task_name].transform_target_to_world = target

    def clear_frame_tasks(self) -> None:
        """Remove every frame task."""
        for task_name in list(self.frame_tasks.keys()):
            del self.frame_tasks[task_name]

    def _clamp_reduced(self, q_reduced: np.ndarray) -> np.ndarray:
        """Clamp reduced q into reduced model's position limits."""
        model = self.robot_model.model_body_reduced
        return np.clip(q_reduced, model.lowerPositionLimit, model.upperPositionLimit)

    def update_configurations(self, q=None) -> None:
        """Set body and reduced configurations from body q (default: measured state)."""
        if q is None:
            q = self.robot_model.state['q']
        q = np.array(q, dtype=float)
        q[self.robot_model.reduced_mask] = self._clamp_reduced(q[self.robot_model.reduced_mask])
        self.configuration.update(q)
        self.configuration_reduced.update(q[self.robot_model.reduced_mask])

    def integrate(self, vel: np.ndarray) -> None:
        """Advance body and reduced configurations by body velocity vel over dt."""
        mask = self.robot_model.reduced_mask
        q = self.configuration.integrate(vel, self.dt)
        q[mask] = self._clamp_reduced(q[mask])
        self.configuration.update(q)
        self.configuration_reduced.update(
            self._clamp_reduced(self.configuration_reduced.integrate(vel[mask], self.dt))
        )

    def _active_tasks(self, include_posture: bool = True) -> list:
        """Return frame tasks + optional regularization and torso-centering tasks."""
        tasks = list(self.frame_tasks.values())
        if include_posture:
            tasks.append(self.posture_task)
        if self.torso_task is not None:
            tasks.append(self.torso_task)
        return tasks

    def _ik_reduced(self, tasks, dt: float, limits=None) -> np.ndarray:
        """Solve one Pink QP step on the reduced model with self-collision barrier."""
        barriers = (
            [self.collision_barrier_reduced]
            if self.collision_barrier_reduced is not None
            else []
        )
        return pink.solve_ik(
            self.configuration_reduced,
            tasks,
            dt=dt,
            solver=self.solver,
            limits=self.limits_reduced if limits is None else limits,
            barriers=barriers,
            safety_break=False,
        )

    def _frame_task_errors(self, configuration) -> tuple[float, float]:
        """Return summed position (m) and orientation (rad) errors across frame tasks."""
        linear_err = 0.0
        angular_err = 0.0
        for task in self.frame_tasks.values():
            err = task.compute_error(configuration)
            linear_err += float(np.linalg.norm(err[:3]))
            angular_err += float(np.linalg.norm(err[3:]))
        return linear_err, angular_err

    @staticmethod
    def _task_error_score(attempt: IKResult) -> float:
        """Return normalized error score in units of convergence thresholds."""
        return (
            attempt.linear_error / LINEAR_THRESHOLD
            + attempt.angular_error / ANGULAR_THRESHOLD
        )

    def _reduced_q_to_full(self, q_reduced: np.ndarray) -> np.ndarray:
        """Scatter reduced q into a body-joint vector (frozen joints 0)."""
        q = np.copy(self.robot_model.zero_q_body)
        q[self.robot_model.reduced_mask] = q_reduced
        return q

    def _default_seed_items(self) -> list[tuple[str, np.ndarray]]:
        """Return (name, seed) list starting with measured 'current', then SEED_CONFIGS."""
        return [('current', self.robot_model.state['q'])] + [
            (name, self.named_configs[name]) for name in SEED_CONFIGS
        ]

    def _normalize_reduced_seed(self, seed, seed_name: str) -> np.ndarray:
        """Normalize body, reduced, or profile-arm seed into reduced model shape."""
        q = np.asarray(seed, dtype=float).reshape(-1)
        nq_red = self.robot_model.model_body_reduced.nq
        nq_body = self.robot_model.model_body.nq
        if q.shape == (nq_red,):
            normalized = q
        elif q.shape == (nq_body,):
            normalized = q[self.robot_model.reduced_mask]
        elif q.shape == (len(self.robot_model.profile.enabled_joints),):
            # Named posture defined over profile.enabled_joints (arms) when torso is unlocked
            full = np.zeros(nq_body, dtype=float)
            arm_slots = self.robot_model.profile.slots(self.robot_model.profile.enabled_joints)
            full[arm_slots] = q
            normalized = full[self.robot_model.reduced_mask]
        else:
            raise ValueError(
                f'{seed_name} seed must have shape ({nq_red},) or ({nq_body},), got {q.shape}'
            )
        if not np.all(np.isfinite(normalized)):
            raise ValueError(f'{seed_name} seed must contain only finite values')
        return normalized

    def seeds(self) -> list[tuple[str, np.ndarray]]:
        """Return (name, reduced q) of every start posture, the measured one first."""
        return self._seed_list()

    def error_score(self, attempt: IKResult) -> float:
        """Return attempt's pose errors in units of the convergence thresholds."""
        return self._task_error_score(attempt)

    def _seed_list(self) -> list[tuple[str, np.ndarray]]:
        """Return seeds clamped into reduced position limits."""
        return [
            (name, self._clamp_reduced(self._normalize_reduced_seed(seed, name)))
            for name, seed in self._default_seed_items()
        ]

    def _best_attempt(self, attempts: list[IKResult]) -> IKResult:
        """Return best converged attempt, else lowest-error attempt."""
        candidates = [attempt for attempt in attempts if attempt.success] or attempts
        return min(candidates, key=self._task_error_score)

    def attempts_by_error(self) -> list[IKResult]:
        """Return last_attempts sorted by lowest normalized error."""
        return sorted(self.last_attempts, key=self._task_error_score)

    def _solve_ik_reduced_attempt(
        self, seed_name: str, q_seed: np.ndarray, alpha: float, timeout: float
    ) -> IKResult:
        """Iterate Pink QP from q_seed in steps of alpha until converged or timeout."""
        self.configuration_reduced.update(q_seed)
        linear_err, angular_err = self._frame_task_errors(self.configuration_reduced)
        start_time = time.monotonic()

        while (
            (linear_err >= LINEAR_THRESHOLD or angular_err >= ANGULAR_THRESHOLD)
            and time.monotonic() - start_time < timeout
        ):
            self.posture_task.set_target_from_configuration(self.configuration_reduced)
            vel = self._ik_reduced(self._active_tasks(), alpha)
            self.configuration_reduced.update(
                self._clamp_reduced(self.configuration_reduced.integrate(vel, alpha))
            )
            linear_err, angular_err = self._frame_task_errors(self.configuration_reduced)

        return IKResult(
            q=self._reduced_q_to_full(self.configuration_reduced.q),
            success=(linear_err < LINEAR_THRESHOLD and angular_err < ANGULAR_THRESHOLD),
            linear_error=linear_err,
            angular_error=angular_err,
            seed_name=seed_name,
        )

    def solve_steps(
        self, q_seed: np.ndarray, iters: int = 3, alpha: float = 0.05, posture=None
    ) -> IKResult:
        """
        Run a fixed number of warm-started Pink QP iterations from q_seed.

        Used by whole-body control for fast bounded-latency tracking per tick while
        enforcing SelfCollisionBarrier, position limits, and optional torso centering.
        posture: reduced q (rad) the free motion stays at, without torso centering; None: q_seed's
        own, which each iteration moves on.
        Raises NoIKSolution when the QP has no finite solution.
        """
        q_red = self._clamp_reduced(self._normalize_reduced_seed(q_seed, 'warm'))
        self.configuration_reduced.update(q_red)
        tasks = self._active_tasks()
        if posture is not None:
            self.keep_task.set_target(self._clamp_reduced(posture))
            tasks = [*self.frame_tasks.values(), self.keep_task]
        for _ in range(max(1, int(iters))):
            self.posture_task.set_target_from_configuration(self.configuration_reduced)
            try:
                vel = self._ik_reduced(tasks, alpha)
            except (
                pink.exceptions.PinkError,
                qpsolvers.exceptions.QPError,
                np.linalg.LinAlgError,
                ValueError,
            ) as error:
                raise NoIKSolution(f'{type(error).__name__}: {error}') from error
            if not np.isfinite(vel).all():
                raise NoIKSolution('the QP returned a non-finite velocity')
            self.configuration_reduced.update(
                self._clamp_reduced(self.configuration_reduced.integrate(vel, alpha))
            )
        linear_err, angular_err = self._frame_task_errors(self.configuration_reduced)
        return IKResult(
            q=self._reduced_q_to_full(self.configuration_reduced.q),
            success=(linear_err < LINEAR_THRESHOLD and angular_err < ANGULAR_THRESHOLD),
            linear_error=linear_err,
            angular_error=angular_err,
            seed_name='warm',
        )

    def ik_step_reduced(self) -> np.ndarray:
        """Return one stepped Pink IK body velocity (rad/s) for active frame tasks."""
        self.posture_task.set_target_from_configuration(self.configuration_reduced)
        vel = self._ik_reduced(self._active_tasks(), self.dt, self.step_limits_reduced)
        vel_full = self.robot_model.zero_q_body
        vel_full[self.robot_model.reduced_mask] = vel
        return vel_full

    def solve_ik_reduced(self, alpha: float = 0.1, timeout: float = 1.0, accept=None) -> IKResult:
        """Iterate Pink IK to convergence across seeds in up to two passes."""
        mask = self.robot_model.reduced_mask
        seeds = self._seed_list()
        resume = dict(seeds)
        spent = dict.fromkeys(resume, 0.0)
        attempts = {}
        self.last_attempts = []
        passes = (timeout,) if timeout <= SEED_FIRST_PASS else (SEED_FIRST_PASS, timeout)
        for budget in passes:
            for seed_name, _ in seeds:
                attempt = attempts.get(seed_name)
                if attempt is not None and (attempt.success or spent[seed_name] >= budget):
                    continue
                start = time.monotonic()
                attempt = self._solve_ik_reduced_attempt(
                    seed_name, resume[seed_name], alpha, budget - spent[seed_name]
                )
                spent[seed_name] += time.monotonic() - start
                resume[seed_name] = attempt.q[mask]
                attempts[seed_name] = attempt
                if attempt.success and (accept is None or accept(attempt)):
                    return attempt

        self.last_attempts = [attempts[name] for name, _ in seeds if name in attempts]
        result = self._best_attempt(self.last_attempts)
        self.configuration_reduced.update(result.q[mask])
        return result

    def limited_step(self, step, low, high, capped: bool = False) -> np.ndarray | None:
        """Return reduced step (rad) nearest step in [low, high] keeping limits & barrier."""
        barriers = (
            [self.collision_barrier_reduced]
            if self.collision_barrier_reduced is not None
            else []
        )
        limits = self.capped_step_limits_reduced if capped else self.step_limits_reduced
        problem = pink.build_ik(
            self.configuration_reduced, [], self.dt, limits=limits, barriers=barriers
        )
        step = np.asarray(step, dtype=np.float64)
        low = np.asarray(low, dtype=np.float64)
        high = np.asarray(high, dtype=np.float64)
        n = step.size
        within = qpsolvers.solve_qp(
            np.eye(n), -step, problem.G, problem.h, lb=low, ub=high, solver=self.solver
        )
        if within is not None:
            return within
        eye, zero = np.eye(n), np.zeros((n, n))
        g_mat = np.vstack([
            np.hstack([problem.G, np.zeros((problem.G.shape[0], n))]),
            np.hstack([eye, -eye]),
            np.hstack([-eye, -eye]),
        ])
        h_vec = np.concatenate([problem.h, high, -low])
        p_mat = np.block([[eye, zero], [zero, LIMITED_STEP_SLACK_WEIGHT * eye]])
        q_vec = np.concatenate([-step, np.zeros(n)])
        lb = np.concatenate([np.full(n, -np.inf), np.zeros(n)])
        out = qpsolvers.solve_qp(p_mat, q_vec, g_mat, h_vec, lb=lb, solver=self.solver)
        return None if out is None else out[:n]

    def goto_reduced_configuration(self, q_reduced: np.ndarray, capped: bool = True) -> np.ndarray:
        """Return one Pink IK body velocity (rad/s) moving reduced joints toward q_reduced."""
        self.config_task.set_target(q_reduced)
        vel = self._ik_reduced(
            [self.config_task],
            self.dt,
            self.capped_step_limits_reduced if capped else self.step_limits_reduced,
        )
        vel_full = self.robot_model.zero_q_body
        vel_full[self.robot_model.reduced_mask] = vel
        return vel_full
