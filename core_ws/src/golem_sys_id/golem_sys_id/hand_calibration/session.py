"""
Decide what a hand-camera calibration run does next.

The board is one that both hands see from home and that nobody touches, or, with move_board, one
that the operator moves from one hand to the other while both arms are at home. Every arm has its
own belief and planner either way.

Session moves both arms to the home posture, then works one arm at a time: look from home, and
while the view planner wants more, pick the best view whose route is clear and from which the arm
can get home, go there, look again, and fold what was seen into the belief of where the board
is. It returns the arm home before the other one starts and at the end.

What it does after each outcome:

- the arm got there, stopped short, or was stopped by the clearance watch: it looks, and the
  view is judged by the measured pose;
- the arm guard would stop a move by its prediction (reach.py): the move is not sent, and another
  view is tried;
- the arm server refused the goal before moving: another view is tried, and refusals_in_a_row
  of them end the arm; a refused way back is tried again after a wait;
- the goal failed: nothing is looked at, and faults_in_a_row of them stop the run;
- the body sways too much: it waits for a quiet spell, then asks whether to wait again;
- a board far from where this arm's views put it (it may be another one): as no board;
- no board from home: the arm ends. No board later: back to the last pose that saw it, then
  home, before the arm ends;
- no clear way home because of the arm's reach: home by way of the poses it has been at.

With real_robot both arms have to be within one hop of home at the start, since that move is
checked against nothing. The board is placed only once they are there, the second arm starts only
when that is confirmed, and the first goal that the clearance watch ends, or that ends far from its
target, stops the run, as the first failed one does by the settings.

SAFETY: whatever raises Stop (a lost heartbeat, Ctrl-C, the operator, faults, a board whose
place is no longer known) leaves the arms where they are. Nothing moves home after it.

The robot, the operator and the route checker are given to Session, which imports no ROS
package: collector.py has the real ones, the tests simulated ones.
"""

from collections import Counter
from dataclasses import dataclass, field, replace
import math
import traceback
from typing import Optional

import cv2
from golem_sys_id.hand_calibration.dataset import transform
from golem_sys_id.hand_calibration.reach import (
    board_scene, inverse, plate_half, pose_gap, ReachError, route, RouteRequest)
import numpy as np

# How a move ended (Moved.outcome). The first two are GraspFrameTarget's outcomes.
REACHED = 'REACHED'
NOT_REACHED = 'NOT_REACHED'
# the collector ended it: it came too near an obstacle, or a foot moved
STOPPED = 'STOPPED'
# the arm server refused it before any motion
REFUSED = 'REFUSED'
# anything else: a fault
FAILED = 'FAILED'
# the outcomes after which the hand is somewhere worth looking from
LOOK_AFTER = (REACHED, NOT_REACHED, STOPPED)

GO, SKIP, STOP = 'go', 'skip', 'stop'
# the purpose of a look that only checks where the board was put
PLACEMENT = 'placement'

# m, rad: a hand this near its target is there already, and is not sent
THERE_M = 0.01
THERE_RAD = 0.05
# SAFETY: m a hand that starts below the floor may lose under way of the best clearance it has
# measured, and what no hand may come to: above contact
LEAVING_SLACK_M = 0.003
CONTACT_M = 0.001
# looks in a row that the body's sway may spoil before the operator is asked
SPOILED_LOOKS = 3

# whether the odometry can tell a slip: Robot.foot_in_odom()
ODOM_OK, ODOM_NONE, ODOM_FROZEN = 'ok', 'none', 'frozen'


class Stop(Exception):
    """End the run with the arms held where they are."""

    def __init__(self, kind, reason):
        """`kind`: setup, operator, interrupted, heartbeat, robot_state, sway, fault or error."""
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


@dataclass(frozen=True)
class Camera:
    """Hold one hand camera's intrinsics."""

    K: np.ndarray
    D: np.ndarray
    # (width, height), px
    size: tuple
    # camera_info.yaml's contents
    info: dict


@dataclass(frozen=True)
class ArmState:
    """Hold where one arm is, all at one stamp."""

    # the measured joints: names, and rad
    names: tuple
    positions: tuple
    T_fixed_pelvis: np.ndarray
    T_fixed_grasp: np.ndarray
    # the camera's nominal optical frame in the grasp frame
    T_grasp_cam: np.ndarray


@dataclass(frozen=True)
class Frame:
    """Hold one image with the poses at its own stamp."""

    image: bytes
    extension: str
    # (s, ns) of the image's header
    stamp: tuple
    T_pelvis_mount: np.ndarray
    T_mount_optical: np.ndarray
    # {'left', 'right'}: the feet's poses in the pelvis frame
    T_pelvis_feet: dict
    T_fixed_optical: np.ndarray
    # None without odometry
    T_odom_pelvis: Optional[np.ndarray]
    # joint name -> rad
    joints: dict


@dataclass(frozen=True)
class Look:
    """Hold the frames of one stop."""

    frames: tuple = ()
    # why frames were dropped, one text each
    dropped: tuple = ()
    # why there is no frame at all, when that is not the frames' own fault
    problem: Optional[str] = None


@dataclass(frozen=True)
class Moved:
    """Say how a move ended."""

    outcome: str
    message: str


@dataclass(frozen=True)
class Watch:
    """Tell the robot what to keep the moving arm clear of, in the fixed frame."""

    arm: str
    scene: object
    # m: the goal is canceled below this
    floor_m: float

    def limit(self, best_m):
        """
        Return the clearance (m) below which to cancel, after `best_m` was the best measured.

        SAFETY: the floor, always above contact. A hand that starts nearer than it has to keep
        what it gains instead.
        """
        return min(self.floor_m, max(CONTACT_M, best_m - LEAVING_SLACK_M))


@dataclass(frozen=True)
class _Expected:
    """Stand in for the board.Detection of a view that was not taken."""

    T_cam_board: np.ndarray


@dataclass
class ArmRun:
    """Hold what is known about one arm's run."""

    arm: str
    camera: Camera
    belief: object
    planner: object
    # times a foot moved: views of different epochs do not share one board pose
    epoch: int = 0
    # whether the operator has to put the board in front of this arm's hand
    handed_over: bool = False
    # the right foot in the left foot's frame when the belief was started
    T_feet: Optional[np.ndarray] = None
    # the left foot in the odometry frame at the epoch's first view with odometry, and at its
    # newest, None without
    T_odom_start: Optional[np.ndarray] = None
    T_odom_foot: Optional[np.ndarray] = None
    # the grasp frame in the fixed frame where the board was seen, oldest first
    T_seen: list = field(default_factory=list)
    looks: int = 0


@dataclass
class ArmReport:
    """Say how one arm ended."""

    # 'covered', 'attempts used up', 'no clear view left', 'moves refused', 'board not found',
    # 'board lost', 'skipped by the operator' or 'stopped'
    end: str
    detail: str = ''
    # looks saved, kept ones and others
    looks: int = 0
    # ViewPlanner.attempts, coverage() and gaps(): its `views` leaves out repeats
    attempts: int = 0
    coverage: dict = field(default_factory=dict)
    gaps: list = field(default_factory=list)


def feet_gap(T_pelvis_feet):
    """Return the right foot's 4x4 pose in the left foot's frame."""
    return inverse(T_pelvis_feet['left']) @ T_pelvis_feet['right']


def there(gap):
    """Return whether a (m, rad) gap to a target is none worth a move."""
    return gap[0] <= THERE_M and gap[1] <= THERE_RAD


def tally(reasons):
    """Return `reasons` as text, each with how often it came."""
    return '; '.join(f'{count} x {reason}' for reason, count in Counter(reasons).most_common())


def coverage_text(report):
    """Return an ArmReport's counts as one line."""
    have = report.coverage
    sides = ', '.join(f'{name} {count}' for name, count in have['sides'].items())
    epochs = ', '.join(f'{epoch["views"]}{"" if epoch["counts"] else " (too few to count)"}'
                       for epoch in have['epochs']) or 'none'
    return (f'{have["views"]} different views of {report.looks} looks in {report.attempts} '
            f'attempts; tilted to {sides}; axes over {have["axis_span_deg"]:.0f} deg; '
            f'rolls over {have["roll_span_deg"]:.0f} deg; {have["near"]} near, '
            f'{have["far"]} far; views per board epoch: {epochs}')


class Session:
    """Run one collection (module doc)."""

    def __init__(self, robot, checker, operator, dataset, settings, spec, arms, *,
                 detect, make_belief, make_planner, move_board=False, real_robot=False,
                 say=print):
        """
        Take the parts of a run.

        `robot`: check(), camera(arm), arm_state(arm), feet(), foot_in_odom(), move(targets,
        timeout_s, watch), quiet(), swaying(), look(arm) and goals_ended, as
        collector.Robot has them. `checker`: home() and check(), as reach.ReachProcess has
        them. `operator`: ask(text, always) -> GO, SKIP or STOP. `spec`: the board.BoardSpec.
        `arms`: the arms in order. `detect`: board.detect. `make_belief()`: a BoardBelief.
        `make_planner(camera)`: a ViewPlanner for a Camera. `move_board`: the operator moves the
        board to each further arm's hand; otherwise it stays where every hand sees it from home.
        `real_robot`: keep the real robot's rules (module doc); not with `move_board`.
        """
        self.robot, self.checker, self.operator = robot, checker, operator
        self.dataset, self.settings, self.spec, self.arms = dataset, settings, spec, arms
        self._detect, self._make_belief, self._make_planner = detect, make_belief, make_planner
        self.move_board, self.real_robot, self.say = move_board, real_robot, say
        # m from the board's centre to its corners, which a turn of the belief moves
        self._lever_m = float(np.linalg.norm(plate_half(
            spec.cols, spec.rows, spec.square_m, settings.scene)[:2]))
        self._odometry = ODOM_OK
        self.reports = {}
        self.home = {}
        # every arm's ArmRun
        self.runs = {}
        self._faults = 0
        self._refusals = 0

    # -- the run ----------------------------------------------------------------------

    def run(self):
        """Collect with every arm; write how it ended to the dataset and return it."""
        outcome = {'state': 'incomplete'}
        try:
            self._prepare()
            self.home = self.checker.home(self.settings.home_config)
            # SAFETY: nobody comes near an arm unless the program has asked for it
            self.say("STAY OUT OF BOTH ARMS' REACH UNTIL THE RUN ENDS. " + (
                'Come near only when you are asked to move the board to the other hand.'
                if self.move_board and len(self.arms) > 1 else
                'The board must NOT be there yet: you are asked for it once both arms are home.'
                if self.real_robot else
                'The board stays where it is: nobody has to touch or move it.'))
            scene = self.settings.scene
            self.say('No table or other surface is checked: keep the reach of both arms free'
                     if scene.surface_below_m is None else
                     f"The surface {scene.surface_below_m:.3f} m below the board's centre is "
                     f'checked up to {scene.surface_extent_m:.2f} m from it, and nothing beyond')
            self._start_at_home()
            # SAFETY: the way home is not checked against a board, so there is none until now
            self.runs[self.arms[0]].handed_over = self.real_robot
            for number, arm in enumerate(self.arms):
                if number and self.move_board:
                    self._both_home()
                    self.runs[arm].handed_over = True
                elif number and self.real_robot:
                    self._ask_for_arm(arm)
                self._collect(arm)
            if all(report.end == 'covered' for report in self.reports.values()):
                outcome = {'state': 'complete'}
        except Stop as stop:
            outcome = {'state': 'stopped', 'kind': stop.kind, 'reason': stop.reason}
        except ReachError as error:
            outcome = {'state': 'stopped', 'kind': 'error', 'reason': str(error)}
        except Exception as error:  # whatever it is, the dataset says how the run ended
            outcome = {'state': 'stopped', 'kind': 'error',
                       'reason': f'{type(error).__name__}: {error}',
                       'traceback': traceback.format_exc()}
        # SAFETY: an arm whose goal was not seen to end may still move
        outcome['goals_ended'] = self.robot.goals_ended
        outcome['arms_held'] = outcome['state'] == 'stopped' and self.robot.goals_ended
        outcome['arms'] = {arm: vars(report) for arm, report in self.reports.items()}
        self.dataset.finish(outcome)
        return outcome

    def _prepare(self):
        """Make every arm's ArmRun; Stop, before any move, when a camera cannot do the views."""
        for arm in self.arms:
            camera = self.robot.camera(arm)
            self.dataset.camera(arm, camera.info)
            try:
                planner = self._make_planner(camera)
            except ValueError as error:
                raise Stop('setup', f'the {arm} hand camera: {error}') from None
            self.runs[arm] = ArmRun(arm, camera, self._make_belief(), planner)

    def _start_at_home(self):
        """Send both arms home in one goal; Stop unless both get there."""
        away = {arm: self._from_home(arm) for arm in self.home}
        if all(there(gap) for gap in away.values()):
            return
        text = ', '.join(f'{arm} {gap[0]:.3f} m and {math.degrees(gap[1]):.0f} deg'
                         for arm, gap in away.items())
        move = self.settings.move
        # SAFETY: only the robot's own body is checked, so on the real robot it is no longer than
        # one hop
        if self.real_robot and any(gap[0] > move.hop_m or gap[1] > move.hop_rad
                                   for gap in away.values()):
            raise Stop('setup', f'the arms are not near home ({text} away), and the way there is '
                                f'not checked: only up to {move.hop_m:.2f} m and '
                                f'{math.degrees(move.hop_rad):.0f} deg are allowed. Nothing was '
                                'moved. Support the robot and restart the bringup, which takes '
                                'the arms to their start pose, then start again')
        body = self._body_check({arm: self.home[arm] for arm in self.home})
        if body.why is not None:
            raise Stop('setup', f'the arms cannot go home from here ({text} away): {body.why}. '
                                'Nothing was moved. Support the robot and restart the bringup')
        answer = self.operator.ask(
            f'Both arms go home (away by {text}). The board has not been seen yet, so this '
            'move is NOT checked against the board, its stand or any table: confirm only if the '
            'way is clear.')
        if answer != GO:
            raise Stop('operator', 'the first move home was not confirmed')
        moved = self.robot.move(dict(self.home), self.settings.move.home_timeout_s, None)
        if moved.outcome not in LOOK_AFTER or not all(
                self._near(self._from_home(arm)) for arm in self.home):
            raise Stop('fault', f'the arms did not get home: {moved.outcome}, {moved.message}')

    def _body_check(self, goal):
        """Return the RouteCheck of one `goal`, {arm: pelvis pose}, against the robot's body."""
        self.robot.check()
        state = self.robot.arm_state(next(iter(goal)))
        return self.checker.body_check(state.names, state.positions, [goal])

    def _both_home(self):
        """Stop unless both arms are at home, before the operator reaches in."""
        for arm in self.home:
            gap = self._from_home(arm)
            if not self._near(gap):
                raise Stop('fault', f'the {arm} arm is {gap[0]:.3f} m from home: the board cannot '
                                    'be moved')

    def _ask_for_board(self, run, tried):
        """
        Have the operator put the board in front of `run`'s hand; return GO or SKIP.

        SAFETY: it is asked even with --auto and no goal is sent while it waits; what is asked
        goes on watching the robot. `tried`: why the last look did not find it, or None.
        """
        place = (
            '*** Put the board on its marked spot, where the hand cameras see it whole. ***\n'
            'Carry it in from the far side: never step between the board and the robot. Somebody '
            'else stays at the estop.\n' if self.real_robot else
            f'*** Put the board in front of the {run.arm.upper()} hand, where its camera sees it '
            'whole. ***\n')
        hint = (
            'Look at the newest picture of that hand in the images folder: every square has to '
            'show, none behind a finger. Move the board to the middle between the two hands, or '
            'farther away.\n' if self.real_robot else '')
        answer = self.operator.ask(
            (f'The board is not in view ({tried}).\n{hint}' if tried else '') + place
            + 'Both arms are at home and hold there. THEIR MOTORS STAY ON. Then step back, out '
              'of both arms\' reach.\n'
              f'go: the {run.arm} arm looks for the board, and may move as soon as it sees it. '
              f'skip: end without the {run.arm} arm.', always=True)
        if answer == STOP:
            raise Stop('operator', 'the operator said stop')
        return answer

    def _ask_for_arm(self, arm):
        """Have the operator confirm that `arm` starts; Stop without that."""
        if self.operator.ask(f'*** The {arm.upper()} arm is next. ***\nThe board stays where it '
                             "is; stay out of both arms' reach.", always=True) != GO:
            raise Stop('operator', f'the start of the {arm} arm was not confirmed')

    def _from_home(self, arm):
        """Return (m, rad) between `arm`'s measured grasp frame and its home pose."""
        state = self.robot.arm_state(arm)
        return pose_gap(inverse(state.T_fixed_pelvis) @ state.T_fixed_grasp, self.home[arm])

    def _near(self, gap):
        """Return whether a (m, rad) gap is small enough to go on from."""
        move = self.settings.move
        return gap[0] <= move.near_enough_m and gap[1] <= move.near_enough_rad

    # -- one arm ----------------------------------------------------------------------

    def _collect(self, arm):
        """Collect with `arm` from home and take it back home; its report is in self.reports."""
        run = self.runs[arm]
        report = self.reports[arm] = ArmReport('stopped')
        self._refusals = 0
        try:
            report.end, report.detail = self._views(run)
        finally:
            report.looks, report.attempts = run.looks, run.planner.attempts
            report.coverage, report.gaps = run.planner.coverage(), list(run.planner.gaps())
        self.say(f'{arm} arm: {report.end}' + (f' ({report.detail})' if report.detail else ''))
        self.say(f'  {coverage_text(report)}')
        for gap in report.gaps:
            self.say(f'  missing: {gap}')
        self._go_home(run)

    def _views(self, run):
        """Take views until something ends the arm; return (ArmReport.end, detail)."""
        found, tried = False, None
        while not found:
            if run.handed_over and self._ask_for_board(run, tried) == SKIP:
                return 'skipped by the operator', tried or ''
            tried = self._not_seen_by_others(run) if run.handed_over else None
            if tried is None:
                self.say(f'{run.arm} arm: looking for the board from home')
                found, tried = self._look_at_home(run)
            if not found and not run.handed_over:
                return 'board not found', f'from home, {tried}'
        self._tell_reach(run)
        while True:
            self.robot.check()
            if run.planner.done:
                return 'covered', ''
            if run.planner.exhausted:
                return 'attempts used up', f'{run.planner.attempts} attempts'
            self._feet_still(run)
            chosen, tried = self._choose(run)
            if chosen is None:
                return 'no clear view left', tried
            candidate, hops, scene, check = chosen
            answer = self.operator.ask(self._describe(run, candidate, hops, check))
            if answer == STOP:
                raise Stop('operator', 'the operator said stop')
            if answer == SKIP:
                run.planner.add_refusal(candidate, 'skipped by the operator')
                continue
            moved, command = self._go(run, hops, scene, check)
            if moved.outcome not in LOOK_AFTER:
                run.planner.add_refusal(candidate, moved.message)
                if self._refusals >= self.settings.limits.refusals_in_a_row:
                    return 'moves refused', f'{self._refusals} in a row, last: {moved.message}'
                continue
            seen, why = self._look(run, 'view', moved, command, candidate)
            if not seen:
                run.planner.add_refusal(candidate, why)
                self.say(f'{run.arm} arm: no usable view there ({why})')
                if not self._find_again(run):
                    return 'board lost', why

    def _tell_reach(self, run):
        """
        Say, before `run`'s arm moves, how many views each arm still to come can take.

        The first arm speaks for all when the board stays where it is. With fewer views than
        asked for the operator decides, with --auto too; Stop unless the answer is GO.
        """
        first = self.move_board or run.arm == self.arms[0]
        if not first:
            return
        short = []
        self.say('Counting the views within reach, up to three minutes. Nothing moves.')
        for arm in (run.arm,) if self.move_board else self.arms:
            planner, tried = self._rehearse(run, arm)
            views, needed = planner.coverage()['views'], planner.config.min_views
            self.say(f'{arm} arm: {views} of {needed} views are within reach'
                     + ('' if planner.done else f' ({"; ".join(planner.gaps())}; {tried})'))
            if views < needed:
                short.append(f'{views} of {needed} views for the {arm} arm')
        if short and self.operator.ask(
                f'*** The board stands badly: only {" and ".join(short)} are within reach. ***\n'
                'The arms are still at home. go: take what there is. stop: end the run, then '
                'start again with the board elsewhere.', always=True) != GO:
            raise Stop('operator', 'too few views are within reach of the board')

    def _rehearse(self, run, arm):
        """
        Return (`arm`'s planner after every view it could take from home, _choose()'s last text).

        `run` knows where the board is. Nothing moves: each view's joints are the predicted ones.
        """
        there = self.runs[arm]
        state = self.robot.arm_state(arm)
        T_home = state.T_fixed_pelvis @ self.home[arm]
        trial = ArmRun(arm, there.camera, run.belief, self._make_planner(there.camera))

        def see(T_fixed_grasp, candidate):
            """Have the trial's planner see the board from the grasp frame's pose."""
            trial.planner.add_view(_Expected(
                inverse(T_fixed_grasp @ state.T_grasp_cam) @ run.belief.pose), 0, candidate)
            trial.T_seen.append(T_fixed_grasp)

        see(T_home, None)
        tried = ''
        while not (trial.planner.done or trial.planner.exhausted):
            chosen, tried = self._choose(trial, state)
            if chosen is None:
                break
            candidate, hops, _, check = chosen
            state = replace(state, T_fixed_grasp=hops[-1],
                            positions=check.positions or state.positions)
            see(hops[-1], candidate)
        return trial.planner, tried

    def _not_seen_by_others(self, run):
        """
        Return why another arm's camera does not see the board from home, or None.

        Only with real_robot, where the board is placed once for every arm: before the first
        arm moves it can still be moved, and afterwards the views would not fit together.
        """
        for arm in self.arms if self.real_robot else ():
            if arm != run.arm:
                self.say(f'{arm} arm: checking that its camera sees the board too')
                seen, why = self._look(self.runs[arm], PLACEMENT, None, None, None)
                if not seen:
                    return f'{arm} hand: {why}'
        return None

    def _look_at_home(self, run):
        """Look from home until the board is seen, home_looks times; return (seen, tried)."""
        reasons = []
        for _ in range(self.settings.capture.home_looks):
            seen, why = self._look(run, 'home', None, None, None)
            if seen:
                return True, ''
            reasons.append(why)
        return False, f'{len(reasons)} looks: {tally(reasons)}'

    def _find_again(self, run):
        """Go back to the last pose that saw the board, then home, until it is seen again."""
        for name, target in (('the last pose that saw it', run.T_seen[-1]), ('home', None)):
            self.say(f'{run.arm} arm: back to {name}')
            moved, command = self._return(run, target, name)
            if moved.outcome in LOOK_AFTER and self._look(run, 'return', moved, command, None)[0]:
                return True
        return False

    # -- moving -----------------------------------------------------------------------

    def _required(self, run):
        """Return the clearance (m) asked for, padded by what the belief is unsure of."""
        clearance = self.settings.clearance
        spread_m, spread_rad = run.belief.spread()
        return (clearance.clearance_m + clearance.mount_error_m + spread_m
                + self._lever_m * spread_rad)

    def _scene(self, run):
        """Return the Scene of the board, in the fixed frame."""
        spec = self.spec
        return board_scene(run.belief.pose, spec.cols, spec.rows, spec.square_m,
                           self.settings.scene)

    def _check(self, run, state, hops, scene):
        """Return the RouteCheck of fixed-frame `hops` from ArmState `state`."""
        self.robot.check()
        move = self.settings.move
        T = inverse(state.T_fixed_pelvis)
        return self.checker.check(RouteRequest(
            run.arm, state.names, state.positions, tuple(T @ hop for hop in hops),
            scene.moved(T), self._required(run), self.settings.clearance.clearance_m,
            move.reach_m, move.reach_rad, move.joint_margin_rad))

    def _way(self, run, T_goal, state=None):
        """
        Return (hops, scene, RouteCheck) of the first clear route to fixed-frame `T_goal`.

        `state`: the ArmState it starts from; the measured one without it.

        The straight one is tried first. One that comes too near is tried with each back-off,
        and one the arm cannot follow by way of home, since the IK that follows it may get
        there from another posture. Without a clear one the check is the first that failed.
        """
        move = self.settings.move
        state, scene = state or self.robot.arm_state(run.arm), self._scene(run)
        T_home = state.T_fixed_pelvis @ self.home[run.arm]
        axis, step = state.T_grasp_cam[:3, 2], (move.hop_m, move.hop_rad)
        check = None
        for back_off in (*move.back_off_m, None):
            if back_off is None:
                if check.kind == 'clearance' or there(pose_gap(state.T_fixed_grasp, T_home)):
                    break
                hops = (route(state.T_fixed_grasp, T_home, axis, 0.0, *step)
                        + route(T_home, T_goal, axis, 0.0, *step))
            elif check is None or check.kind == 'clearance':
                hops = route(state.T_fixed_grasp, T_goal, axis, back_off, *step)
            else:
                continue
            tried = self._check(run, state, hops, scene)
            if tried.why is None:
                return hops, scene, tried
            if tried.kind == 'start':
                # SAFETY: what is assumed there is not where the hand is
                raise Stop('fault', f'{tried.why}. Check the scene settings against the stand')
            check = check or tried
        return None, scene, check

    def _way_back(self, run, refused):
        """
        Return _way()'s result for home by way of the poses the arm has seen the board from.

        The IK that follows a route home may stop short, or end in another posture than the one
        the arm left home with, nearer a joint's limit; back the way it came it is led to that
        one. Each pose, newest first, is added to the way when the arm gets there, and home is
        tried from it. Every route is checked whole, from where the arm is. `refused`: the check
        returned when none is clear.
        """
        move = self.settings.move
        state, scene = self.robot.arm_state(run.arm), self._scene(run)
        axis, step = state.T_grasp_cam[:3, 2], (move.hop_m, move.hop_rad)
        hops, last = [], state.T_fixed_grasp
        for T in reversed(run.T_seen):
            if there(pose_gap(last, T)):
                continue
            further = hops + route(last, T, axis, 0.0, *step)
            if self._check(run, state, further, scene).why is not None:
                continue
            hops, last = further, T
            home = hops + self._line_home(run, state, last)
            tried = self._check(run, state, home, scene)
            if tried.why is None:
                return home, scene, tried
        return None, scene, refused

    def _line_home(self, run, state, T_from):
        """Return the hops straight home from fixed-frame `T_from`."""
        move = self.settings.move
        return route(T_from, state.T_fixed_pelvis @ self.home[run.arm],
                     state.T_grasp_cam[:3, 2], 0.0, move.hop_m, move.hop_rad)

    def _choose(self, run, start=None):
        """
        Return ((candidate, hops, scene, check) of the best clear view or None, tried).

        A view whose posture the arm cannot get home from is refused like one out of its reach.
        `start`: the ArmState the arm is taken to be in; the measured one without it.
        """
        limits = self.settings.limits
        reasons = []
        for _ in range(limits.proposal_rounds):
            state = start or self.robot.arm_state(run.arm)
            candidates = run.planner.propose(
                run.belief.pose, run.belief.spread(), state.T_fixed_grasp @ state.T_grasp_cam,
                state.T_fixed_pelvis @ self.home[run.arm] @ state.T_grasp_cam, limits.candidates)
            if not candidates:
                break
            for candidate in candidates:
                hops, scene, check = self._way(
                    run, candidate.T_fixed_cam @ inverse(state.T_grasp_cam), start)
                if check.why is None:
                    found = candidate, hops, scene, check
                    way = hops + self._line_home(run, state, hops[-1])
                    check = self._check(run, state, way, scene)
                    if check.kind == 'clearance':
                        # one that is only too near the board can be tried with a back-off
                        T = inverse(state.T_fixed_pelvis)
                        check = self.checker.body_check(
                            state.names, state.positions, [{run.arm: T @ hop} for hop in way])
                    if check.why is None:
                        return found, ''
                run.planner.add_refusal(candidate, check.why, tried=False)
                reasons.append(check.kind)
        return None, f'{len(reasons)} views checked, refused for: {tally(reasons)}'

    def _describe(self, run, candidate, hops, check):
        """Return what the operator is asked before a move to a view."""
        start = self.robot.arm_state(run.arm).T_fixed_grasp
        view, views = candidate.view, run.planner.coverage()['views']
        return (f'{self._describe_way(run.arm, start, hops, check)}\n'
                f'  view: {view.distance_m:.2f} m from the board, tilt '
                f'{math.degrees(view.tilt_rad):.0f} deg towards '
                f'{math.degrees(view.azimuth_rad):.0f} deg, roll '
                f'{math.degrees(view.roll_rad):.0f} deg; {views} views so far')

    @staticmethod
    def _describe_way(arm, start, hops, check):
        """Return which arm moves, how far and its closest clearance."""
        distance, turn = pose_gap(start, hops[-1])
        path, last = 0.0, start
        for hop in hops:
            path += pose_gap(last, hop)[0]
            last = hop
        return (f'{arm} arm: {distance:.3f} m and {math.degrees(turn):.0f} deg away, by a '
                f'{path:.3f} m path in {len(hops)} hops; closest clearance '
                f'{check.clearance_m * 1e3:.0f} mm ({check.nearest})'
                + (f", {check.body_m * 1e3:.0f} mm on the robot itself ({check.body_nearest})"
                   if check.body_nearest else ''))

    def _go(self, run, hops, scene, check):
        """
        Send fixed-frame `hops` one by one; return (Moved, the last target sent, pelvis frame).

        A hop that ends short is gone on from when it is near enough and the rest is still
        clear; otherwise the route ends there. Counts refusals and faults in a row, and raises
        Stop at the limit of faults, and with real_robot for a goal that the watch ended or that
        ended far from its target.
        """
        settings = self.settings
        # SAFETY: the hand may leave the checked line; the watch cancels the goal there. The
        # slack below what the check found keeps ordinary tracking errors from tripping it, and
        # clearance_m is the floor, so that stops in a row cannot lead down to contact.
        least = settings.clearance.clearance_m
        watch = Watch(run.arm, scene, max(least, min(
            self._required(run), check.clearance_m) - settings.clearance.watch_slack_m))
        moved, target = None, None
        for number, hop in enumerate(hops):
            # SAFETY: the operator may have taken minutes to answer, and hops take seconds
            if self._foot_off(run):
                return Moved(STOPPED, f'a foot moved before hop {number + 1} of '
                                      f'{len(hops)}'), target
            state = self.robot.arm_state(run.arm)
            left = hops[number:]
            if number and moved.outcome != REACHED:
                again = self._check(run, state, left, scene)
                if again.why is not None:
                    return Moved(moved.outcome, f'{moved.message}; stopped at hop {number} of '
                                                f'{len(hops)}: {again.why}'), target
            target = inverse(state.T_fixed_pelvis) @ hop
            # SAFETY: the arm stands a little off where the route's check had it
            body = self._body_check({run.arm: target})
            if body.why is not None:
                if number:
                    return Moved(moved.outcome, f'{moved.message}; stopped at hop {number} of '
                                                f'{len(hops)}: {body.why}'), target
                moved = Moved(REFUSED, body.why)
                self._count(moved)
                break
            moved = self.robot.move({run.arm: target}, settings.move.hop_timeout_s, watch)
            self._count(moved)
            if moved.outcome == STOPPED and check.start_m < least:
                raise Stop('fault', f'the hand was {check.start_m * 1e3:.0f} mm from an obstacle '
                                    f'and did not get away from it: {moved.message}')
            if moved.outcome in (REFUSED, FAILED):
                break
            if moved.outcome == STOPPED or (moved.outcome != REACHED and not self._near(
                    pose_gap(self.robot.arm_state(run.arm).T_fixed_grasp, hop))):
                if self.real_robot:
                    raise Stop('fault', f'the move did not go as planned: {moved.outcome}, '
                                        f'{moved.message}')
                break
        return moved, target

    def _count(self, moved):
        """Count `moved` towards the refusals and faults in a row; Stop at the fault limit."""
        self._refusals = self._refusals + 1 if moved.outcome == REFUSED else 0
        self._faults = self._faults + 1 if moved.outcome == FAILED else 0
        if moved.outcome in (REFUSED, FAILED):
            self.say(f'move {moved.outcome.lower()}: {moved.message}')
        if self._faults >= self.settings.limits.faults_in_a_row:
            raise Stop('fault', f'{self._faults} faults in a row, last: {moved.message}')

    def _return(self, run, T_goal, name):
        """
        Go to fixed-frame `T_goal`, or home for None; return (Moved, the last target sent).

        A refused way is tried again after a wait, up to return_retries times, each time from
        where the arm is by a route checked anew. Stop when no way there is clear or the
        operator does not confirm it: there is no other view to try instead.
        """
        limits = self.settings.limits
        moved, target = self._return_once(run, T_goal, name)
        for _ in range(limits.return_retries):
            if moved.outcome != REFUSED:
                break
            # the arm server solves it anew from where the body stands by then
            self.say(f'{run.arm} arm: refused, trying again in {limits.return_wait_s:g} s')
            self.robot.pause(limits.return_wait_s)
            moved, target = self._return_once(run, T_goal, name)
        return moved, target

    def _return_once(self, run, T_goal, name):
        """Do _return() with a single try."""
        state, home = self.robot.arm_state(run.arm), T_goal is None
        if home:
            T_goal = state.T_fixed_pelvis @ self.home[run.arm]
        if there(pose_gap(state.T_fixed_grasp, T_goal)):
            return Moved(REACHED, 'already there'), None
        self._feet_still(run)
        hops, scene, check = self._way(run, T_goal)
        if hops is None and home and check.kind != 'clearance':
            hops, scene, check = self._way_back(run, check)
        if hops is None:
            raise Stop('fault', f'no clear way back to {name}: {check.why}')
        text = self._describe_way(run.arm, state.T_fixed_grasp, hops, check)
        if self.operator.ask(f'{text}\n  back to {name}') != GO:
            raise Stop('operator', f'the way back to {name} was not confirmed')
        return self._go(run, hops, scene, check)

    def _go_home(self, run):
        """Take `run`'s arm home; Stop when it does not get there."""
        if run.belief.pose is None:
            # it never left home
            return
        moved, _ = self._return(run, None, 'home')
        gap = self._from_home(run.arm)
        if not self._near(gap):
            raise Stop('fault', f'the {run.arm} arm did not get home ({gap[0]:.3f} m away): '
                                f'{moved.outcome}, {moved.message}')

    # -- looking ----------------------------------------------------------------------

    def _feet_moved(self, run, T_feet):
        """Return whether the feet have moved against each other since the belief was started."""
        if run.T_feet is None:
            return False
        distance, turn = pose_gap(run.T_feet, T_feet)
        move = self.settings.move
        return distance > move.foot_moved_m or turn > move.foot_moved_rad

    def _foot_in_odom(self):
        """Return the left foot's 4x4 pose in the odometry, or None; tell when it cannot be."""
        T, state = self.robot.foot_in_odom()
        if state != self._odometry:
            self.say({ODOM_OK: 'The odometry is back',
                      ODOM_NONE: 'No odometry: both feet slipping together goes unnoticed',
                      ODOM_FROZEN: 'THE ODOMETRY IS FROZEN: both feet slipping together goes '
                                   'unnoticed'}[state])
            self._odometry = state
        return T

    def _slipped(self, run):
        """
        Return whether the left foot has moved in the odometry.

        Since the newest view, which the belief leans on, or since the epoch's first one: slow
        slip would add up unnoticed between views.
        """
        T, move = self._foot_in_odom(), self.settings.move
        gaps = [pose_gap(before, T) for before in (run.T_odom_start, run.T_odom_foot)
                if T is not None and before is not None]
        return any(distance > move.foot_slipped_m or turn > move.foot_slipped_rad
                   for distance, turn in gaps)

    def _slip(self, run):
        """Return what a view's yaml says about the slip since its epoch's first view."""
        slip = {'odometry': self._odometry, 'since_epoch_start': None}
        if self._odometry == ODOM_OK and run.T_odom_start is not None:
            distance, turn = pose_gap(run.T_odom_start, run.T_odom_foot)
            slip['since_epoch_start'] = {
                'm': distance, 'rad': turn,
                'T_foot_at_start_foot': transform(inverse(run.T_odom_start) @ run.T_odom_foot)}
        return slip

    def _foot_off(self, run):
        """Return whether a foot has moved in either way since `run`'s belief was good."""
        return self._feet_moved(run, feet_gap(self.robot.feet())) or self._slipped(run)

    def _feet_still(self, run):
        """
        Find the board again where the arm is when a foot has moved or both have slipped.

        SAFETY: the belief is fixed to a foot. Once one has moved nobody knows where the board
        is, so Stop unless it is in view right here.
        """
        if self._foot_off(run):
            self.say(f'{run.arm} arm: a foot moved, looking for the board again')
            if not self._look(run, 'foot moved', None, None, None)[0]:
                raise Stop('fault', 'a foot moved and the board is not in view: its place is no '
                                    'longer known')

    def _steady_look(self, run):
        """
        Return the robot's Look of `run`'s arm, taken while the body stands quietly.

        Without a quiet spell the operator is asked, with --auto too, whether to wait again; Stop
        unless the answer is GO.
        """
        spoiled = 0
        while True:
            swaying = self.robot.quiet()
            if swaying is None:
                look = self.robot.look(run.arm)
                swaying = self.robot.swaying()
                if swaying is None:
                    return look
                spoiled += 1
                if spoiled < SPOILED_LOOKS:
                    continue
            spoiled = 0
            if self.operator.ask(
                    f'*** The robot sways too much for the {run.arm} camera: {swaying}. ***\n'
                    'The arms hold. go: wait for a quiet spell again. stop: end the run.',
                    always=True) != GO:
                raise Stop('sway', f'the robot sways too much to look: {swaying}')

    def _look(self, run, purpose, moved, command, candidate):
        """
        Take a burst, detect the board, save it all; return (whether it is a view, why not).

        `purpose`: what the look is for; a PLACEMENT one is no view for the belief, and its
        first value says whether the board was seen. `moved`, `command`: the move before it and
        its target in the pelvis frame. `candidate`: the view it was meant to be.
        """
        self.robot.check()
        look = self._steady_look(run)
        run.looks += 1
        capture = self.settings.capture
        frames, good, reasons = [], [], []
        for frame in look.frames:
            detection, reason = self._detection(run, frame)
            if reason is None:
                good.append((frame, detection))
            else:
                reasons.append(reason)
            frames.append((frame.image, frame.extension, frame_dict(frame, detection, reason)))
        why = None
        if len(good) < capture.min_frames:
            why = look.problem or (f'{len(good)} of {len(look.frames)} frames show the board: '
                                   f'{tally(reasons + list(look.dropped))}')
        best = min(good, key=lambda item: item[1].rms_px) if good else None
        seen = why is None
        if seen:
            why = ("seen; only the board's place was checked" if purpose == PLACEMENT else
                   self._believe(run, *best, candidate))
        if why is None:
            run.T_seen.append(np.array(self.robot.arm_state(run.arm).T_fixed_grasp))
        number = self.dataset.add_view(run.arm, {
            'accepted': why is None, 'reason': why, 'purpose': purpose, 'board_epoch': run.epoch,
            'slip': self._slip(run) if why is None else None,
            'commanded': None if command is None else {'frame': self.settings.base_frame,
                                                       'grasp_frame': transform(command)},
            'intended_view': None if candidate is None else vars(candidate.view),
            'action': None if moved is None else vars(moved),
            'dropped_frames': list(look.dropped)}, frames)
        self.say(f'{run.arm} arm: look {number}: ' + ('kept' if why is None else why))
        return (seen if purpose == PLACEMENT else why is None), why

    def _detection(self, run, frame):
        """Return (Detection or None, why the frame is no good or None) of one Frame."""
        gray = cv2.imdecode(np.frombuffer(frame.image, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None, 'the image does not decode'
        width, height = run.camera.size
        if gray.shape != (height, width):
            return None, (f'the image is {gray.shape[1]}x{gray.shape[0]}, camera_info says '
                          f'{width}x{height}')
        detection, reason = self._detect(gray, run.camera.K, run.camera.D, self.spec)
        return detection, None if detection is not None else reason or 'no board found'

    def _believe(self, run, frame, detection, candidate):
        """
        Give a view, taken for `candidate` or None, to the belief and the planner.

        Return why it is refused, or None.

        SAFETY: a board far from the belief is never adopted, however often it is seen: it may
        be another one. Only a foot that moved starts a new belief and board epoch.
        """
        T_feet = feet_gap(frame.T_pelvis_feet)
        T_board = frame.T_fixed_optical @ detection.T_cam_board
        if self._feet_moved(run, T_feet) or self._slipped(run):
            self._forget(run)
        if not run.belief.add(T_board, float(np.linalg.norm(detection.T_cam_board[:3, 3]))):
            return 'a board far from where the views before put it'
        run.T_odom_foot = self._foot_in_odom()
        if run.T_odom_start is None:
            run.T_odom_start = run.T_odom_foot
        if run.T_feet is None:
            run.T_feet = T_feet
        run.planner.add_view(detection, run.epoch, candidate)
        return None

    def _forget(self, run):
        """Start a new belief and board epoch."""
        self.say(f'{run.arm} arm: a foot moved, starting a new belief')
        run.belief = self._make_belief()
        run.T_feet = run.T_odom_start = run.T_odom_foot = None
        run.epoch += 1


def frame_dict(frame, detection, reason):
    """Return what a view's yaml says about one Frame, its Detection or None, and `reason`."""
    seen = {'corners': None, 'T_cam_board': None, 'rms_px': None, 'ambiguity': None}
    if detection is not None:
        seen = {'corners': detection.corners, 'T_cam_board': transform(detection.T_cam_board),
                'rms_px': detection.rms_px, 'ambiguity': detection.ambiguity}
    return {'stamp': {'sec': frame.stamp[0], 'nanosec': frame.stamp[1]},
            'reason': reason,
            'T_pelvis_mount': transform(frame.T_pelvis_mount),
            'T_mount_optical': transform(frame.T_mount_optical),
            'T_pelvis_feet': {side: transform(T) for side, T in frame.T_pelvis_feet.items()},
            'T_odom_pelvis': transform(frame.T_odom_pelvis),
            'joints_rad': frame.joints, **seen}
