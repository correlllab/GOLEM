"""Turn an arm goal into a checked motion before the arms move: GoalPlanner, used by grasp_server's goal threads.

A goal is solved for the upper body's joints (the torso and both arms) from several starts, as the controller itself
would solve it, and each solution is checked on the arm guard's body model. A planned goal then asks golem_ompl's
arm_planner_server for a joint path to the best clear solution; a direct goal (plan false) moves to it along a straight
line in joint space, which is checked too. A goal without a clear solution or path is refused, and the arms stay still;
a direct goal that is only out of reach goes as near as it can on a clear line instead (Motion.aims).

SAFETY: only the robot's own body is checked here (the planner server adds the obstacles it is launched with), and at
the standing height the pelvis has now: a goal that only a deeper crouch would reach is refused.

All of it runs in a process of its own (Solver, started by GoalPlanner), the talk with the planner server included: on a
thread of the control node the solving, and reading a path's message, would take the interpreter from the 100 Hz tick.
"""

import multiprocessing
import signal
import threading
import time
from concurrent.futures import ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass

import numpy as np

from lmg_deploy.arm_guard import ArmGuard
from lmg_deploy.grasp_goal import GRASP_FRAMES, GraspFrames, pose_error
from lmg_deploy.rotations import axis_angle_from_quat, quat_conjugate, quat_from_rotvec, quat_mul, quat_unique

# what starts the message of every goal refused here, and of those among them that may pass if sent again unchanged (the
# planner was not there or too slow, or the robot kept moving); callers match on both, the rest is for people
REFUSED = "arm planner: "
REFUSED_RETRY = REFUSED + "try again: "
# s of steady time a goal's whole search may take, for a planned goal (True: the planner's searches too) or a direct one
ANSWER_TIMEOUT_S = {True: 16.0, False: 3.0}
DONE_POLL_S = 0.02                # s of steady time between looks at whether a goal being solved has ended
# m of room beyond the arm guard's own margin (ArmGuard.room): a solution or a path that leaves a pair of links less is
# refused, unless the pair starts with less and comes no nearer than START_SLACK_M (Solver._floors).
# Measured on 167 planned goals in pelvis-fixed MuJoCo (PaperV3_100Hz agent_124800): with the arm residual off the arms
# lost at most 14 mm of the plan's least room (p99 10) and the guard stopped none; with it on up to 56 mm (p90 18) and
# one stop.
MIN_ROOM_M = 0.010
START_SLACK_M = 0.002
STRAIGHT_STEP = 0.05             # rad: the joint step at which a straight motion is checked
# goal pool rows per arm a goal is solved from, beside the last and the default joints: a planned goal takes more to find
# a clear one, a direct goal must start at once
CANDIDATES = {True: 4, False: 1}
FAR_RAD = 1.0                    # rad: a direct goal that moves a joint by more is logged, and one out of reach never does
PATHS_TRIED = 3                  # clear solutions a planned goal asks the planner for a path to
# the shares of the way to a direct goal out of reach that are solved for
NEAR_SHARES = (1.0, 0.75, 0.5, 0.25)
NEARER_M = 0.002                 # m (Solver._left): a pose this much nearer such a goal is worth going to
# rad: how far a hand that gets to such a goal's place may stay turned from it (the caller hears by how much), and the
# solves that move the wrist so that the pinch point, 0.23 m from it, is what gets there
NEAR_TURN_RAD = 0.35
PINCH_SOLVES = 8
SHOULDER_Y_M = 0.148             # m: each shoulder's distance from the pelvis's middle, as golem_skills' balance guard has it


class GoalRefused(Exception):
    """Say why a goal has no checked motion; its message starts with REFUSED, or REFUSED_RETRY."""

    def __init__(self, reason: str, retry: bool = False):
        """reason: what is wrong, for people; retry: the same goal may pass if it is sent again."""
        super().__init__((REFUSED_RETRY if retry else REFUSED) + reason)


class OutOfReach(GoalRefused):
    """Say that no joint solution comes within tolerance of a goal."""


@dataclass
class Snapshot:
    """Hold what the control tick knows when a goal is solved (rad and m; joints: the upper body's 15)."""

    joints: np.ndarray           # the trajectory's commanded joints, where a motion starts
    believed: np.ndarray         # (arms, 7) the wrists' commands, pelvis frame
    stance: tuple                # the stance frame in the pelvis frame: (position, quaternion wxyz)
    measured: np.ndarray         # (27,) every measured joint
    walking: bool = False        # the robot has a velocity command


@dataclass
class Motion:
    """Hold a checked motion: (N, 15) rad, a waypoint every dt s of robot time; its first is where it starts."""

    path: np.ndarray
    dt: float
    aims: np.ndarray | None = None   # (arms, 7) the wrist poses it goes to instead of a goal out of reach, pelvis frame


class Solver:
    """Solve goals and check motions on kinematics and a body model of its own."""

    def __init__(self, cfg: dict, urdf_path: str, sphere_urdf: str, srdf: str, spheres_file: str, margin_m: float,
                 calibration: dict, connect):
        """Take the control node's config, robot files, the arm guard's margin and the IMU calibration.

        connect(controller): return request(start, goal, measured) -> Motion, golem_ompl's path between two upper-body
        joint solutions, GoalRefused when it has none (path_client.connect).
        """
        from lmg_deploy.controller import ARM_START, FEET, UPPER_START, MarlController
        from lmg_deploy.kinematics import ArmKinematics
        names = cfg["joint_names"]
        kin = ArmKinematics(urdf_path, joint_names=names, ee_frames=cfg["arms"]["ee_frames"],
                            arm_joint_names=[names[ARM_START:ARM_START + 7], names[ARM_START + 7:]],
                            extra_frames=[cfg["imu"]["frame"], *FEET, *GRASP_FRAMES])
        kin.update(np.zeros(len(names)))
        self._frames = GraspFrames(kin)
        # the networks are never run here
        self.controller = MarlController(cfg, kin, None, None, imu_calibration=calibration)
        self.guard = ArmGuard(sphere_urdf, srdf, names, margin_m, 0.0, 1.0, spheres_file)
        self._upper = slice(UPPER_START, len(names))
        self._request_path = connect(self.controller)

    def room(self, path: np.ndarray, measured: np.ndarray) -> tuple[float, str]:
        """Return the least room (m) along a path ((n, 15)) with the legs as measured, and the two links that have it."""
        return self._spare(path, measured, np.zeros(1))

    def solve(self, poses: np.ndarray, snapshot: Snapshot, tolerance: tuple[float, float],
              planned: bool = True) -> list[np.ndarray]:
        """Return the clear joint solutions of the wrists' goals poses ((arms, 7), pelvis frame), the nearest first.

        Nearest: by the largest joint move from the snapshot, so a short step stays a short move of every joint, and the
        torso does not swing to another solution. OutOfReach when none is within tolerance (m, rad) of the goals,
        GoalRefused when none has room enough (_clear).
        """
        found = self.controller.solve_candidates(poses, snapshot.stance, snapshot.joints,
                                                CANDIDATES[planned])
        reached = [joints for joints, (distance, angle) in found if distance <= tolerance[0] and angle <= tolerance[1]]
        if not reached:
            distance, angle = min((error for _, error in found), key=lambda error: error[0] + 0.1 * error[1])
            raise OutOfReach(f"out of reach at this standing height (at best {1e3 * distance:.0f} mm and "
                             f"{angle:.2f} rad off)")
        return self._clear(reached, snapshot)

    def _clear(self, reached: list[np.ndarray], snapshot: Snapshot) -> list[np.ndarray]:
        """Return the joint solutions with room enough (_floors), the nearest first; GoalRefused when none has."""
        floors = self._floors(snapshot.joints, snapshot.measured)
        spare = [self._spare([joints], snapshot.measured, floors) for joints in reached]
        if max(value for value, _ in spare) < 0.0:
            raise GoalRefused(f"every way to reach it touches the robot itself ({max(spare)[1]})")
        order = sorted((float(np.abs(joints - snapshot.joints).max()), index)
                       for index, ((value, _), joints) in enumerate(zip(spare, reached)) if value >= 0.0)
        return [reached[index] for *_, index in order]

    def _floors(self, start: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """Return the least room (m) each pair of links must keep on a motion from start (15,): MIN_ROOM_M, or for a pair
        nearer than that already, what it has, so one hand resting near the body does not block the other arm.

        SAFETY: START_SLACK_M of that is let go, but never below the arm guard's own margin, or goals sent one after the
        other could bring the pair together step by step.
        """
        room = self._rooms(start, measured)
        return np.minimum(MIN_ROOM_M, np.maximum(room - START_SLACK_M, np.minimum(room, 0.0)))

    def _rooms(self, joints: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """Return every pair's room (m) at the upper body's joints (15,), the legs as measured."""
        q = measured.copy()
        q[self._upper] = joints
        return self.guard.room(q)

    def _spare(self, path: np.ndarray, measured: np.ndarray, floors: np.ndarray) -> tuple[float, str]:
        """Return the least room beyond floors (m) along a path ((n, 15)), and the two links that have it."""
        least, links = np.inf, ("", "")
        for joints in path:
            spare = self._rooms(joints, measured) - floors
            pair = int(np.argmin(spare))
            if spare[pair] < least:
                least, links = float(spare[pair]), self.guard.links(pair)
        return least, f"{links[0]} and {links[1]}"

    def check_path(self, path: np.ndarray, measured: np.ndarray) -> None:
        """Raise GoalRefused when a pair of links gets nearer along a path than it may from the path's start (_floors)."""
        spare, links = self._spare(path, measured, self._floors(path[0], measured))
        if spare < 0.0:
            raise GoalRefused(f"the arms would touch the robot itself on the way ({links})")

    def straight(self, start: np.ndarray, goals: list[np.ndarray], measured: np.ndarray) -> np.ndarray:
        """Return the first of goals whose straight joint motion from start is clear; GoalRefused when none is."""
        refusal = None
        for goal in goals:
            steps = max(2, int(np.ceil(np.abs(goal - start).max() / STRAIGHT_STEP)) + 1)
            try:
                self.check_path(np.linspace(start, goal, steps), measured)
                return goal
            except GoalRefused as error:
                refusal = refusal or error
        raise refusal

    def motion(self, poses: np.ndarray, snapshot: Snapshot, tolerance: tuple[float, float], planned: bool) -> Motion:
        """Return the checked motion to the wrists' goals poses ((arms, 7), pelvis frame), or raise GoalRefused."""
        try:
            goals = self.solve(poses, snapshot, tolerance, planned)
        except OutOfReach as error:
            if planned:
                raise
            return self.near(poses, snapshot, tolerance, error)
        if not planned:
            return Motion(np.stack([snapshot.joints, self.straight(snapshot.joints, goals, snapshot.measured)]), 0.0)
        refusal = None
        for goal in goals[:PATHS_TRIED]:
            if search_ended():
                break
            try:
                motion = self._request_path(snapshot.joints, goal, snapshot.measured)
                self.check_path(motion.path, snapshot.measured)
                return motion
            except GoalRefused as error:
                refusal = refusal or error
        raise refusal or GoalRefused("its search was ended", retry=True)

    def near(self, poses: np.ndarray, snapshot: Snapshot, tolerance: tuple[float, float], refusal: OutOfReach) -> Motion:
        """Return a straight checked motion to the wrist poses found nearest the goals poses, which are out of reach.

        They are solved for on the straight way there (NEAR_SHARES), and at the goals with the hand's place before its
        turn (_place_first), and sorted by what is left to the goals (_left); no joint moves by over FAR_RAD. Raises refusal when none is nearer than the start, GoalRefused when the nearer ones
        have no room or no clear line.

        SAFETY: the skills pull a hand in with such goals when the robot leans too far, so no hand ends farther from its
        goal, or farther out from its shoulder than its start and its goal are.
        """
        start = self._hands(snapshot.joints)
        found, tried = [], []
        for share in NEAR_SHARES:
            aims = np.stack([_between(pose, goal, share) for pose, goal in zip(start, poses)])
            tried += [joints for joints, _ in self.controller.solve_candidates(aims, snapshot.stance, snapshot.joints,
                                                                               CANDIDATES[False])]
        for joints in [self._place_first(snapshot.joints, poses, tolerance)] + tried:
            if self._nearer(joints, snapshot, start, poses, tolerance):
                found.append((self._left(self._hands(joints), poses), len(found), joints))
        if not found:
            raise refusal
        clear = {id(joints) for joints in self._clear([joints for *_, joints in found], snapshot)}
        end = self.straight(snapshot.joints, [joints for *_, joints in sorted(found, key=lambda item: item[:2])
                                              if id(joints) in clear], snapshot.measured)
        return Motion(np.stack([snapshot.joints, end]), 0.0, self._hands(end))

    def _nearer(self, joints: np.ndarray, snapshot: Snapshot, start: np.ndarray, poses: np.ndarray,
                tolerance: tuple[float, float]) -> bool:
        """Return whether the joints (15,) bring the hands from start nearer the goals poses, as near() may."""
        end = self._hands(joints)
        return (np.abs(joints - snapshot.joints).max() <= FAR_RAD and self._no_farther(start, end, poses, tolerance)
                and self._left(end, poses) < self._left(start, poses) - NEARER_M)

    def _place_first(self, joints: np.ndarray, poses: np.ndarray, tolerance: tuple[float, float]) -> np.ndarray:
        """Return a joint solution from joints (15,) that puts the pinch points where poses do and lets the turn go.

        The solve weighs the wrist's place against its turn; turned by 0.24 rad there, the pinch point is 56 mm off. So a
        wrist that misses its goal by over tolerance (m, rad) gets a new one: the turn it has, placed for the pinch point.
        """
        controller, goals = self.controller, poses.copy()
        q = controller.default.copy()
        q[self._upper] = joints
        for _ in range(PINCH_SOLVES):
            controller.believed[:] = goals
            q[self._upper] = np.clip(controller._solve(q, int(controller.arm_ik["solve"]["draw_iters"]), center_torso=False),
                                     controller.ik_lower, controller.ik_upper)
            for arm, wrist in enumerate(self._hands(q[self._upper])):
                distance, turn = pose_error(wrist[:3], wrist[3:], poses[arm, :3], poses[arm, 3:])
                if distance > tolerance[0] or turn > tolerance[1]:
                    place, _ = self._frames.grasp_pose(arm, poses[arm, :3], poses[arm, 3:])
                    reach, _ = self._frames.grasp_pose(arm, np.zeros(3), wrist[3:])
                    goals[arm] = np.concatenate([place - reach, wrist[3:]])
        return q[self._upper].copy()

    def _left(self, hands: np.ndarray, goal: np.ndarray) -> float:
        """Return what is left from the wrist poses hands to goal ((arms, 7)): the grasp frames' distances (m) summed over
        the arms, and 0.02 m per rad of their turns, which _no_farther bounds."""
        left = 0.0
        for arm in range(len(hands)):
            distance, angle = pose_error(*self._frames.grasp_pose(arm, hands[arm, :3], hands[arm, 3:]),
                                         *self._frames.grasp_pose(arm, goal[arm, :3], goal[arm, 3:]))
            left += distance + 0.02 * angle
        return left

    def _hands(self, joints: np.ndarray) -> np.ndarray:
        """Return both wrists' poses ((arms, 7), pelvis frame) at the upper body's joints (15,)."""
        q = self.controller.default.copy()
        q[self._upper] = joints
        return self.controller.kin.wrist_poses_at(q)

    def _no_farther(self, start: np.ndarray, end: np.ndarray, goal: np.ndarray,
                    tolerance: tuple[float, float]) -> bool:
        """Return whether each grasp frame ends no farther from its goal than it starts, in place and turn (or within
        tolerance (m, rad) of it), and no farther out from its shoulder than its start and its goal are (wrist
        poses (arms, 7)). One that gets to its goal's place may be turned by NEAR_TURN_RAD, or by more if that is less
        than it was, and on the way out it may end tolerance beyond the goal."""
        for arm, side in enumerate((1.0, -1.0)):
            a, b, g = (self._frames.grasp_pose(arm, pose[arm, :3], pose[arm, 3:]) for pose in (start, end, goal))
            before, after = pose_error(*a, *g), pose_error(*b, *g)
            out = [float(np.hypot(p[0], p[1] - side * SHOULDER_Y_M)) for p, _ in (a, b, g)]
            there = after[0] <= tolerance[0]
            # strictly less past NEAR_TURN_RAD, or a chain of goals could turn the hand on and on
            turn = max(before[1] - 1e-2, NEAR_TURN_RAD) if there else max(before[1], tolerance[1])
            beyond = tolerance[0] if there and out[2] > out[0] else 1e-3
            if after[0] > max(before[0], tolerance[0]) or after[1] > turn or out[1] > max(out[0], out[2]) + beyond:
                return False
        return True


def _between(start: np.ndarray, goal: np.ndarray, share: float) -> np.ndarray:
    """Return the pose (7,; x y z qw qx qy qz) share of the way from start to goal, along the line and the shortest turn."""
    turn = axis_angle_from_quat(quat_unique(quat_mul(goal[3:], quat_conjugate(start[3:]))))
    return np.concatenate([start[:3] + share * (goal[:3] - start[:3]),
                           quat_unique(quat_mul(quat_from_rotvec(share * turn), start[3:]))])


_solver: Solver | None = None    # the solver process's
_ended = None                    # its shared number of the last search GoalPlanner gave up
_search = 0                      # the number of the search it runs


def search_ended() -> bool:
    """Return whether nobody waits for the search the solver process runs any more."""
    return _ended is not None and _ended.value >= _search


def _start_solver(ended, *args) -> None:
    """Build the solver process's Solver; ended: the shared number search_ended() reads."""
    global _solver, _ended
    _ended = ended
    # the launch's SIGINT reaches this process too: it ends when the control node closes the pool
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _solver = Solver(*args)


def _ready() -> bool:
    """Return whether the solver process has its Solver."""
    return _solver is not None


def _motion(search: int, *args):
    """Run Solver.motion() in the solver process as search number search; return (its Motion, None) or (None, (why, worth
    a retry))."""
    global _search
    _search = search
    try:
        if search_ended():
            raise GoalRefused("its search was ended", retry=True)
        return _solver.motion(*args), None
    except GoalRefused as error:
        text = str(error)
        retry = text.startswith(REFUSED_RETRY)
        return None, (text[len(REFUSED_RETRY if retry else REFUSED):], retry)


class GoalPlanner:
    """Give a goal's checked Motion, or say why it has none (module doc)."""

    def __init__(self, solver_args: tuple, tolerance: tuple[float, float], log):
        """Start the solver process.

        solver_args: Solver's. tolerance: (m, rad) a wrist may be off its goal and count as reached. log(text): told of a
        direct goal that moves far.
        """
        self._solver_args = solver_args
        self._tolerance = tolerance
        self._log = log
        self._lock = threading.Lock()
        self._searches = 0
        self._start()

    def _start(self) -> None:
        """Start a solver process."""
        context = multiprocessing.get_context("spawn")
        # without a lock: the solver process may die holding one
        self._ended = context.RawValue("q", 0)
        self._pool = ProcessPoolExecutor(1, mp_context=context, initializer=_start_solver,
                                         initargs=(self._ended, *self._solver_args))
        # it loads now, not with the first goal; what stops it is told at once, and every goal is refused until it runs
        self._pool.submit(_ready).add_done_callback(self._loaded)

    def _loaded(self, ready) -> None:
        """Log what kept the solver process from starting."""
        if not ready.cancelled() and ready.exception() is not None:
            self._log(f"the arm goals' solver did not start: {ready.exception()!r}")

    def _restart(self, broken: ProcessPoolExecutor) -> None:
        """Replace the broken pool, once, whichever goal's thread comes first."""
        with self._lock:
            if self._pool is not broken:
                return
            broken.shutdown(wait=False)
            self._start()

    def _give_up(self, search: int) -> None:
        """End search number search, and any before it, in the solver process."""
        with self._lock:
            self._ended.value = max(self._ended.value, search)

    def warm_up(self) -> None:
        """Wait for the solver process to be ready; raises what stopped it."""
        self._pool.submit(_ready).result()

    def shutdown(self) -> None:
        """Stop the solver process."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def motion(self, poses: np.ndarray, snapshot: Snapshot, planned: bool, until: float,
               ended: threading.Event) -> Motion | None:
        """Return the checked motion to the wrists' goals poses ((arms, 7), pelvis frame) from snapshot.

        until: monotonic s, when to give up. ended: set when the goal has ended (canceled, aborted); None is returned
        then at once, and the solver process drops that search. A solver process that died is started again; the goal
        that finds it dead is refused.

        A planned goal is refused while the robot walks: the pelvis moves on during the path, and in sim none was
        reached.
        """
        if planned and snapshot.walking:
            raise GoalRefused("a planned goal needs the robot standing still", retry=True)
        with self._lock:
            self._searches += 1
            search, pool = self._searches, self._pool
        try:
            answer = pool.submit(_motion, search, poses, snapshot, self._tolerance, planned)
            while not wait([answer], DONE_POLL_S).done:
                if ended.is_set():
                    answer.cancel()
                    self._give_up(search)
                    return None
                if time.monotonic() > until:
                    answer.cancel()
                    self._give_up(search)
                    raise GoalRefused(f"the goal solver did not answer within {ANSWER_TIMEOUT_S[planned]:.0f} s",
                                      retry=True)
            motion, refusal = answer.result()
        except GoalRefused:
            raise
        except BrokenProcessPool:
            self._restart(pool)
            raise GoalRefused("the goal solver stopped; it is starting again", retry=True) from None
        except Exception as error:   # the goal is refused, the legs go on
            raise GoalRefused(f"the goal solver failed: {error!r}", retry=True) from None
        if refusal is not None:
            raise GoalRefused(*refusal)
        far = float(np.abs(motion.path[-1] - snapshot.joints).max())
        if not planned and far > FAR_RAD:
            self._log(f"a goal with plan false moves a joint by {far:.1f} rad: plan it (plan true) for a path that goes "
                      "round the body")
        return motion
