"""
Search the joint solution of a whole-body arm goal, away from the control tick.

One iteration of the shared Pink solver with its self-collision barrier takes about as long as
the policy's whole tick, and a search up to a few hundred. GoalSearchProcess runs it in a process
of its own: a thread would still stop the tick for Python's lock. InlineGoalSearch answers at once
for tests and offline use.
"""

from dataclasses import dataclass
import multiprocessing
import os
import signal
import time

import numpy as np
import pinocchio as pin

from golem_control.controllers.arm_guard import ABORT_PREFIX, load_guard
from golem_control.ik.solver import IKSolver, NoIKSolution
from golem_control.model.profile import load_profile
from golem_control.model.robot_model import FixedState, RobotModel

__all__ = [
    'GoalSearchProcess', 'InlineGoalSearch', 'SearchResult', 'SolverSpec', 'add_wrist_tasks',
    'search_goal',
]

# The most iterations from one start posture. With a wrist at its limit the error can stand still
# for 40 of them before the elbow has turned far enough, so a pause is no reason to stop
SEARCH_ITERS = 100
SEARCH_ALPHA = 0.1
# A near goal, as golem_skills sends them one after another: this many iterations from the present
# posture, whose result is taken as it is. Another start swings the arm between two waypoints
NEAR_ITERS = 20
# A far goal's solution has every wrist within this (m, rad)
REACHED_M = 0.015
REACHED_RAD = 0.1
WAY_OUT_M = 0.05
# A solution may be this much (m) nearer to the body than the arms if those are too near already
NEARER_M = 0.002
NICE = 5   # the search gives way to the control tick on a shared core


@dataclass(frozen=True)
class SearchResult:
    """
    Hold what a search found: the upper joints (rad), or None and why.

    broken: whether the search itself failed, which says nothing about the goal.
    """

    q: np.ndarray | None
    failure: str = ''
    broken: bool = False


@dataclass(frozen=True)
class SolverSpec:
    """Hold what a solver is built from, to build the same one in another process."""

    robot: str
    imu_frame: str
    q_limits: np.ndarray               # (body joints, 2) rad: the solutions' ranges
    enabled_joints: tuple[str, ...]
    ee_frames: tuple[str, ...]
    dt: float                          # s
    d_min: float                       # m, the self-collision barrier's distance
    torso_center_cost: float

    def build(self) -> IKSolver:
        """Return the solver on a robot model of its own."""
        profile = load_profile(self.robot)
        model = RobotModel(
            profile,
            imu_frame=self.imu_frame,
            q_limits=self.q_limits,
            enabled_joints=self.enabled_joints,
        )
        solver = IKSolver(
            model,
            profile.named_configs,
            dt=self.dt,
            d_min=self.d_min,
            torso_center_cost=self.torso_center_cost,
        )
        add_wrist_tasks(solver, self.ee_frames)
        return solver


def _se3(pose: np.ndarray) -> pin.SE3:
    """Return pose (7: m and wxyz) as pinocchio's placement."""
    quat = pin.Quaternion(*(float(v) for v in pose[3:]))
    quat.normalize()
    return pin.SE3(quat, np.array(pose[:3], dtype=np.float64))


def add_wrist_tasks(solver: IKSolver, ee_frames) -> None:
    """Add the frame tasks search_goal() sets, one for each arm's wrist."""
    for arm, frame in enumerate(ee_frames):
        solver.add_frame_task(f'arm_{arm}', frame)


def _farthest(solver: IKSolver) -> tuple[float, float]:
    """Return how far (m, rad) the worst wrist is from its target after the solver's last step."""
    errors = [task.compute_error(solver.configuration_reduced)
              for task in solver.frame_tasks.values()]
    return (max(float(np.linalg.norm(error[:3])) for error in errors),
            max(float(np.linalg.norm(error[3:])) for error in errors))


def _descend(solver: IKSolver, start: np.ndarray, iters: int, given_up):
    """
    Return (upper joints, worst wrist's m and rad off) after up to iters iterations from start.

    Returns None if given_up(); raises NoIKSolution.
    """
    now = start
    for _ in range(iters):
        if given_up():
            return None
        result = solver.solve_steps(now, iters=1, alpha=SEARCH_ALPHA)
        now = result.q[solver.robot_model.reduced_mask].copy()
        if result.success:
            break
    return now, *_farthest(solver)


def _touching(guard, solver: IKSolver, q: np.ndarray, solution: np.ndarray) -> str:
    """Name the links that solution brings too near, by the arm guard's spheres; empty if none."""
    there = q.copy()
    there[solver.robot_model.reduced_mask] = solution
    room = guard.room(there)
    worse = np.where(room < np.minimum(0.0, guard.room(q) - NEARER_M), room, np.inf)
    worst = int(np.argmin(worse))
    if np.isinf(worse[worst]):
        return ''
    return ABORT_PREFIX + '{} would touch {}'.format(*guard.links(worst))


def search_goal(solver: IKSolver, targets: np.ndarray, q: np.ndarray, near: bool,
                given_up=lambda: False, guard=None) -> SearchResult | None:
    """
    Return the upper joints that bring the wrists to targets, or why not; None if given_up().

    targets: (arms, 7) wrist poses in the pelvis frame, m and wxyz. q: measured body joints (rad),
    the first start posture. near: whether every hand has only a short way to go; then what the
    present posture gives is taken as it is. A far goal is searched from the other starts too.
    SAFETY: a far goal that no start reaches fails: its closest solution can take the other hand
    along, into the robot's own body. Close to the body the present posture may have no solution
    at all; then the arms get away with another start's, at most WAY_OUT_M off.
    guard: the ArmGuard that watches the arms. SAFETY: a solution it would stop is none: the
    solver's own spheres leave out up to 5 cm of hand and torso.
    """
    for arm, pose in enumerate(targets):
        solver.set_frame_target(f'arm_{arm}', _se3(pose))
    solver.robot_model.state_subscriber = FixedState(q)
    stuck, best, failure = False, None, ''
    for number, (_, start) in enumerate(solver.seeds()):
        first = number == 0
        try:
            found = _descend(
                solver, start, NEAR_ITERS if near and first else SEARCH_ITERS, given_up)
        except NoIKSolution as reason:
            stuck, failure = stuck or first, str(reason)
            continue
        if found is None:
            return None
        now, metres, radians = found
        touching = '' if guard is None else _touching(guard, solver, q, now)
        if touching:
            failure = touching
            if near and first:
                return SearchResult(None, failure)
            continue
        if (near and first) or (metres <= REACHED_M and radians <= REACHED_RAD):
            return SearchResult(now)
        if best is None or metres < best[1]:
            best = found
    if best is None:
        return SearchResult(None, failure)
    if stuck and best[1] <= WAY_OUT_M:
        return SearchResult(best[0])
    return SearchResult(None, f'out of reach, at best {best[1] * 1e3:.0f} mm off')


class InlineGoalSearch:
    """Search in the caller's thread, which waits for it."""

    def __init__(self, solver: IKSolver, guard=None) -> None:
        """Search with solver, whose wrist tasks are set, and guard (search_goal)."""
        self.solver, self.guard = solver, guard
        self._result: SearchResult | None = None

    def start(self, targets: np.ndarray, q: np.ndarray, near: bool) -> None:
        """Search the solution for targets from body q (search_goal)."""
        self._result = search_goal(self.solver, targets, q, near, guard=self.guard)

    def poll(self) -> SearchResult | None:
        """Return the result of the search started last, once; None without one."""
        result, self._result = self._result, None
        return result

    def cancel(self) -> None:
        """Forget the search."""
        self._result = None

    def close(self) -> None:
        """Do nothing."""


def _serve(spec: SolverSpec, pipe) -> None:
    """Answer the searches that come through pipe until its other end closes."""
    # Ctrl-C goes to the node, which closes the pipe when it has ended
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.nice(NICE)
    try:
        solver, guard = spec.build(), load_guard(load_profile(spec.robot))
        pipe.send('ready')
        while True:
            number, *goal = pipe.recv()
            result = None
            if goal:
                try:
                    result = search_goal(solver, *goal, given_up=pipe.poll, guard=guard)
                except Exception as error:
                    result = SearchResult(None, f'{type(error).__name__}: {error}', broken=True)
            if result is not None:
                pipe.send((number, result))
    except (EOFError, OSError):
        pass


class GoalSearchProcess:
    """Search in a process of its own; poll() never waits."""

    def __init__(self, spec: SolverSpec) -> None:
        """Start the process, which loads the robot model for a few seconds (wait_ready())."""
        context = multiprocessing.get_context('spawn')
        self._pipe, theirs = context.Pipe()
        self._process = context.Process(
            target=_serve, args=(spec, theirs), name='goal_search', daemon=True
        )
        self._process.start()
        theirs.close()
        self._number = 0
        self._waiting = False

    def wait_ready(self, timeout: float) -> None:
        """Wait up to timeout s until searches are answered; RuntimeError if they are not."""
        end = time.monotonic() + timeout
        while not self._pipe.poll(0.05):
            if not self._process.is_alive() or time.monotonic() > end:
                raise RuntimeError('the process that searches arm goals did not start')
        try:
            self._pipe.recv()
        except EOFError as error:
            raise RuntimeError('the process that searches arm goals ended') from error

    def _send(self, *goal) -> None:
        """Send a search, or nothing to give the last one up; poll() notes a process that ended."""
        self._number += 1
        try:
            self._pipe.send((self._number, *goal))
        except OSError:
            pass

    def start(self, targets: np.ndarray, q: np.ndarray, near: bool) -> None:
        """Start the search for targets from body q (search_goal), giving up the last one."""
        self._send(np.array(targets), np.array(q), near)
        self._waiting = True

    def poll(self) -> SearchResult | None:
        """
        Return the result of the search started last, once; None while there is none.

        SAFETY: a process that has ended gives a failure, which ends the goal; the legs go on.
        """
        if not self._waiting:
            return None
        try:
            while self._pipe.poll():
                number, result = self._pipe.recv()
                if number == self._number:
                    self._waiting = False
                    return result
        except (EOFError, OSError):
            self._waiting = False
            return SearchResult(
                None, 'the process that searches arm goals has ended', broken=True)
        return None

    def cancel(self) -> None:
        """Give the search up."""
        if self._waiting:
            self._waiting = False
            self._send()

    def close(self) -> None:
        """End the process."""
        self._pipe.close()
        self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.kill()
