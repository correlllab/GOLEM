"""
Push, pull or turn with one hand until a wanted wrench is reached (/skill/apply_wrench).

ApplyWrenchSkill is a mixin of SkillsNode. The feet stay; the arm's goal moves ahead of the hand
along the wrench (push_law.PushLaw) while golem_safety's estimate of the wrench on that hand
rises to the wanted one. However it ends, the goal then goes back to where the hand is measured,
because the force comes from the distance between the two. Both arm controllers get the same
goals.

SAFETY: the estimate is a report and the wrench tips the robot. The skill lets go when the
estimate goes silent or invalid, which a hard push can cause by itself, when it shows another
contact, when the pelvis moves with the push or the robot walks off any way, and on the balance
guard's leg check. The release has no balance check of its own, because stopping it would keep
the load that tips the robot. It orders the hand no farther than it is, and never past where it
began. Unmeasured on the real H1-2.
"""

from dataclasses import dataclass
import time

import numpy as np
from action_msgs.msg import GoalStatus
from custom_ros_messages.action import GraspFrameTarget, SkillApplyWrench
from custom_ros_messages.msg import HandWrench
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException

from ..actions.execution import MotionRun
from ..perception_utils import matrix_to_pose, pose_to_matrix, transform_to_matrix
from ..push_law import (GONE_SHARE, OTHER_SIGMA, PushLaw, REACHED_SHARE, felt_shares, refusal,
                        split_wrench)
from ..robots import ARMS
from .step import ODOM_FRAME

R = SkillApplyWrench.Result
# m, rad: how far the hand may go, by default and at most
WAY_DEFAULT, WAY_MOST = 0.05, 0.20
TURN_DEFAULT, TURN_MOST = 0.35, 0.80
# s: the law's period, and the least time between two goals to the arm controller
PERIOD_SEC = 0.05
GOAL_PERIOD_SEC = 0.15
# m, rad: a goal nearer than this to the last one is not sent
GOAL_STEP = np.array([0.0005, 0.005])
# s, readings: the estimate at rest, taken before the push and subtracted from every later one
TARE_SEC, TARE_READINGS = 1.0, 20
# s: older than this an estimate or a hand's pose is lost
READING_MAX_AGE_SEC = 0.25
# s: how long the wrench must be there to count, or another contact to end the push
LASTING_SEC = 0.2
# m: the pelvis moved this far with the push: the robot leans. A fall under 20 N took 1.9 s and
# was 1 cm along after 0.5 s, 4 cm after 1 s
LEAN_M = 0.02
# m: the pelvis moved this far any way: the robot walks off. In the simulator the falls under a
# steady force began so, at least 2.5 s before
WALK_M = 0.05
# s: the longest release; without an estimate the goal is back well before it
RELEASE_SEC = 4.0


@dataclass
class Push:
    """Hold one push: where the hand and the pelvis began, and where the goal is now (4x4)."""

    arm: str
    frame: str
    asked: np.ndarray   # (6,) N, N*m, in frame's axes
    tare: np.ndarray    # (6,) the estimate at rest, in the hand's axes
    start: np.ndarray   # the hand in the pelvis frame
    goal: np.ndarray    # the hand's goal in the pelvis frame
    pelvis: np.ndarray  # the pelvis in odom
    max_way: float
    max_turn: float
    law: PushLaw
    axes: np.ndarray = None     # (6,) unit force and torque directions in the pelvis frame
    room: np.ndarray = None     # the hand in odom, now
    shares: np.ndarray = None   # felt_shares' values now; None: no estimate
    error: float = float('nan')
    rest: float = 0.0           # what else touches the hand, standard deviations
    best: float = 0.0           # the largest share felt
    now: np.ndarray = None      # the pelvis in odom, now
    hand: np.ndarray = None     # the hand in the pelvis frame, now

    def moved(self):
        """Return how far the hand has gone in the room, (m, rad)."""
        began = self.pelvis @ self.start
        turn = Rotation.from_matrix(self.room[:3, :3] @ began[:3, :3].T).magnitude()
        return float(np.linalg.norm(self.room[:3, 3] - began[:3, 3])), float(turn)

    def ahead(self):
        """Return how far the goal lies ahead of the hand along the wrench, (m, rad)."""
        turn = Rotation.from_matrix(self.goal[:3, :3] @ self.hand[:3, :3].T).as_rotvec()
        return np.array([self.axes[:3] @ (self.goal[:3, 3] - self.hand[:3, 3]),
                         self.axes[3:] @ turn])

    def beyond_start(self):
        """Return how far the goal lies past where the hand began along the wrench, (m, rad)."""
        turn = Rotation.from_matrix(self.goal[:3, :3] @ self.start[:3, :3].T).as_rotvec()
        return np.array([self.axes[:3] @ (self.goal[:3, 3] - self.start[:3, 3]),
                         self.axes[3:] @ turn])

    def move_goal(self, move):
        """Move the goal by move[0] m along the force and move[1] rad about the torque."""
        self.goal = self.goal.copy()
        self.goal[:3, 3] += move[0] * self.axes[:3]
        turn = Rotation.from_rotvec(move[1] * self.axes[3:]).as_matrix()
        self.goal[:3, :3] = turn @ self.goal[:3, :3]

    def walked(self):
        """Return how far (m) the pelvis is from where the push began, on the level."""
        return float(np.linalg.norm(self.now[:2, 3] - self.pelvis[:2, 3]))

    def leaned(self):
        """Return how far (m) the pelvis has moved the way the push drives it."""
        went = self.now[:2, 3] - self.pelvis[:2, 3]
        driven = -(self.pelvis[:3, :3] @ self.axes[:3])[:2]
        size = float(np.linalg.norm(driven))
        # a wrench with no level force drives it nowhere in particular
        return float(np.linalg.norm(went)) if size < 0.1 else float(went @ driven) / size


class ApplyWrenchSkill:
    """Provide /skill/apply_wrench's execute callback to SkillsNode."""

    def _wrench_init(self):
        """Follow golem_safety's wrench estimate of both hands."""
        self._hand_wrenches = {}
        self.hand_wrench_subs = {
            arm: self.create_subscription(
                HandWrench, f'/safety/{arm}_hand_wrench',
                lambda msg, a=arm: self._on_hand_wrench(a, msg), 10,
                callback_group=self._cb_group)
            for arm in ARMS
        }

    def _on_hand_wrench(self, arm, msg):
        """Keep `arm`'s latest valid estimate, and why the last one was not valid."""
        got = self._hand_wrenches.get(arm, (None, None, None, ''))
        if not msg.valid:
            self._hand_wrenches[arm] = (*got[:3], msg.reason or 'not valid')
            return
        f, t = msg.wrench.force, msg.wrench.torque
        self._hand_wrenches[arm] = (np.array([f.x, f.y, f.z, t.x, t.y, t.z]),
                                    np.array(msg.covariance).reshape(6, 6), self.robot_now(), '')

    def _hand_wrench(self, arm):
        """Return (wrench, covariance, robot time s) of a fresh valid estimate, or (None, why)."""
        got = self._hand_wrenches.get(arm)
        if got is None:
            return None, f'/safety/{arm}_hand_wrench is silent'
        if got[2] is None or self.robot_now() - got[2] > READING_MAX_AGE_SEC:
            return None, got[3] or f'/safety/{arm}_hand_wrench is silent'
        return got[:3], ''

    def _tare(self, arm, gh):
        """Return (the mean estimate over TARE_SEC at rest, ''), or (None, why)."""
        readings, last, end = [], None, self.robot_now() + TARE_SEC
        while self.robot_now() < end and not gh.is_cancel_requested and self.context.ok():
            got, why = self._hand_wrench(arm)
            if got is None and readings:
                return None, why
            if got is not None and got[2] != last:
                readings.append(got[0])
                last = got[2]
            time.sleep(0.01)
        if len(readings) < TARE_READINGS:
            return None, self._hand_wrench(arm)[1] or f'only {len(readings)} readings came'
        return np.mean(readings, axis=0), ''

    def _pelvis_in_room(self):
        """Return the pelvis in odom (4x4), or None without fresh odometry."""
        got, _ = self._step_base_pose()
        if got is None or got[1] > self._step_config().odom_timeout:
            return None
        return self._axes_of('pelvis', ODOM_FRAME)

    def _axes_of(self, frame, parent):
        """Return `frame` in `parent` (4x4) as TF last had it, or None."""
        try:
            return transform_to_matrix(
                self.tf_buffer.lookup_transform(parent, frame, Time()).transform)
        except TransformException:
            return None

    def _look_at_push(self, push):
        """Bring the push up to date; return (outcome, why) when something it needs is missing."""
        pose = self._grasp_poses.get(push.arm)
        if pose is None or self.robot_now() - pose[1] > READING_MAX_AGE_SEC:
            return R.HALTED, f'no fresh /{push.arm}_grasp_frame_pose: is the arm controller up?'
        hand, axes = pose_to_matrix(pose[0]), self._axes_of(push.frame, 'pelvis')
        if axes is None:
            return R.HALTED, f'no transform from {push.frame!r} to the pelvis any more'
        push.hand = hand
        asked = np.concatenate([axes[:3, :3] @ push.asked[:3], axes[:3, :3] @ push.asked[3:]])
        push.axes = np.concatenate([unit for _, unit in split_wrench(asked)])
        got, why = self._hand_wrench(push.arm)
        push.shares = None
        if got is not None:
            # what the outside does to the hand is the opposite of what the hand does
            felt = push.tare - got[0]
            back = hand[:3, :3].T
            in_hand = np.concatenate([back @ asked[:3], back @ asked[3:]])
            push.shares, errors, push.rest = felt_shares(felt, got[1], in_hand)
            push.error = float(np.nanmax(errors))
            push.best = max(push.best, push.law.share(push.shares))
        pelvis = self._pelvis_in_room()
        if pelvis is None:
            return R.UNSTEADY, 'no fresh odometry, so a lean would not be seen'
        push.now, push.room = pelvis, pelvis @ hand
        if push.shares is None:
            return R.ESTIMATE_LOST, f'the estimate was lost: {why}'
        return None

    def _exec_apply_wrench(self, gh):
        """Push until the wrench is reached and held, or something ends it; always let go."""
        run = MotionRun(self, gh, SkillApplyWrench, 'apply_wrench')
        push, why = self._new_push(gh)
        if push is None:
            run.result.outcome = R.CANCELED if gh.is_cancel_requested else R.REFUSED
            return run.abort(why)
        self._wrench_goal, self._wrench_sent = None, (0.0, None)
        try:
            outcome, why = self._raise_wrench(run, gh, push)
        except Exception:
            self._release_wrench(run, gh, push, True)
            raise
        # the hand's way and turn are the push's, before the release moves it back
        way, turn = push.moved() if push.room is not None else (0.0, 0.0)
        still = self._release_wrench(run, gh, push, outcome not in (
            R.REACHED, R.WAY_USED, R.TIMEOUT, R.CANCELED))
        res = run.result
        res.outcome, res.way, res.turn, res.error = outcome, way, turn, push.error
        res.reached.header.frame_id = push.frame
        res.reached.header.stamp = self.get_clock().now().to_msg()
        for part, values in ((res.reached.wrench.force, push.asked[:3]),
                             (res.reached.wrench.torque, push.asked[3:])):
            part.x, part.y, part.z = (float(v) * push.best for v in values)
        told = (f'{why}; {100 * push.best:.0f} % of the wrench reached, the hand moved '
                f'{1000 * way:.0f} mm and {turn:.2f} rad{still}')
        if gh.is_cancel_requested:
            res.outcome = R.CANCELED
            return run.abort(told)
        return run.succeed(told) if outcome == R.REACHED else run.abort(told)

    def _new_push(self, gh):
        """Check the goal and take the estimate at rest; return (Push, '') or (None, why)."""
        # SAFETY: a wrench tips the robot, and this skill is unmeasured on the real H1-2
        if not self._sim_time:
            return None, 'not on the real robot: tried in the simulator only'
        goal = gh.request
        arm, frame = goal.arm.strip().lower(), goal.wrench.header.frame_id.strip().lstrip('/')
        f, t = goal.wrench.wrench.force, goal.wrench.wrench.torque
        asked = np.array([f.x, f.y, f.z, t.x, t.y, t.z])
        if arm not in ARMS:
            return None, f'invalid arm {goal.arm!r}'
        if not frame:
            return None, 'wrench.header.frame_id is empty: say whose axes the wrench is in'
        why = refusal(asked)
        if why is not None:
            return None, why
        limits = []
        for name, value, default, most in (('max_way', goal.max_way, WAY_DEFAULT, WAY_MOST),
                                           ('max_turn', goal.max_turn, TURN_DEFAULT, TURN_MOST)):
            if not 0.0 <= value <= most:
                return None, f'{name} must be from 0 to {most}, not {value}'
            limits.append(float(value) or default)
        why = self.arm_halt_reason() or self.balance_halt_reason()
        if why is not None:
            return None, why
        if self._axes_of(frame, 'pelvis') is None:
            return None, f'no transform from {frame!r} to the pelvis'
        tare, why = self._tare(arm, gh)
        if tare is None:
            return None, f'no estimate of the wrench at rest: {why}'
        pelvis, pose = self._pelvis_in_room(), self.measured_frame_pose(
            self.robot.pinch_frames[arm])
        if pelvis is None or pose is None:
            return None, 'no fresh odometry' if pelvis is None else 'the hand\'s pose is not known'
        start = pose_to_matrix(pose)
        return Push(arm, frame, asked, tare, start, start.copy(), pelvis, *limits,
                    PushLaw(asked)), ''

    def _raise_wrench(self, run, gh, push):
        """Lead the goal on until the wrench was held or something ends it; say (outcome, why)."""
        hold = gh.request.hold_time.sec + gh.request.hold_time.nanosec * 1e-9
        last, reached_at, held_at, other_at = self.robot_now(), None, None, None
        while True:
            time.sleep(PERIOD_SEC)
            now = self.robot_now()
            if gh.is_cancel_requested or not self.context.ok():
                return R.CANCELED, 'canceled'
            halt = self.arm_halt_reason() or self._arm_goal_fault()
            if halt is not None:
                return R.HALTED, halt
            if now <= last:
                continue   # the sim's clock stands still
            lost = self._look_at_push(push)
            if lost is not None:
                return lost
            lean = self.balance_halt_reason()
            if lean is None and push.leaned() > LEAN_M:
                lean = f'the pelvis moved {1000 * push.leaned():.0f} mm with the push'
            if lean is None and push.walked() > WALK_M:
                lean = (f'the robot moved {1000 * push.walked():.0f} mm from where the push '
                        'began: it does not stand still under it')
            if lean is not None:
                return R.UNSTEADY, lean
            other_at = None if push.rest <= OTHER_SIGMA else other_at or now
            if other_at is not None and now - other_at >= LASTING_SEC:
                return R.ESTIMATE_LOST, (
                    f'something else touches the hand or the arm ({push.rest:.1f} standard '
                    'deviations beside the wrench)')
            share = push.law.share(push.shares)
            reached_at = None if share < REACHED_SHARE else reached_at or now
            if reached_at is not None and now - reached_at >= LASTING_SEC:
                held_at = held_at or now
            if held_at is not None and now - held_at >= hold:
                return R.REACHED, 'reached' + (f' and held for {hold:.1f} s' if hold else '')
            way, turn = push.moved()
            if way > push.max_way or turn > push.max_turn:
                return R.WAY_USED, 'the hand used up its way before the wrench was reached'
            if run.remaining() <= 0.0:
                return R.TIMEOUT, 'skill timeout'
            self._tell_push(run, gh, 'raise' if held_at is None else 'hold', share, way)
            push.move_goal(push.law.step(now - last, push.shares, push.ahead()))
            last = now
            self._send_push(push)

    def _release_wrench(self, run, gh, push, at_once):
        """
        Move the goal back until the hand carries nothing, then end it; return what is left, told.

        at_once: at full speed, instead of lowering the wrench evenly.

        SAFETY: only an arm halt or a fault of the arm controller stops it (see the module).
        """
        last = self.robot_now()
        end, gone = last + RELEASE_SEC, False
        while self._wrench_goal is not None and self.context.ok():
            time.sleep(PERIOD_SEC)
            now = self.robot_now()
            if now >= end or self.arm_halt_reason() or self._arm_goal_fault():
                break
            if now <= last:
                continue
            self._look_at_push(push)
            if push.hand is None or push.axes is None:
                break
            gone = push.shares is not None and push.law.share(np.abs(push.shares)) < GONE_SHARE
            past = push.beyond_start()
            if gone or not (past[push.law.used] > 0.0).any():
                break
            move = push.law.back(now - last, None if at_once else push.shares,
                                 push.ahead())
            push.move_goal(np.maximum(move, -np.maximum(past, 0.0)))
            last = now
            self._tell_push(run, gh, 'release', 0.0 if push.shares is None
                            else push.law.share(push.shares), 0.0)
            self._send_push(push)
        self._end_push()
        if self._wrench_goal is None or gone:
            return ''
        time.sleep(LASTING_SEC)
        self._look_at_push(push)
        if push.shares is None:
            return '. SAFETY: no estimate after letting go: the hand may still press'
        share = push.law.share(np.abs(push.shares))
        return ('' if share < 2 * GONE_SHARE else
                f'. SAFETY: the hand still carries {100 * share:.0f} % of the wrench')

    def _tell_push(self, run, gh, phase, share, way):
        """Publish the feedback, and log every new phase."""
        if run.feedback.phase != phase:
            self.get_logger().info(f'[apply_wrench] phase={phase}')
        run.feedback.phase, run.feedback.progress, run.feedback.way = phase, share, way
        gh.publish_feedback(run.feedback)

    def _send_push(self, push):
        """Send the goal to the arm controller when it moved enough and the last one is old."""
        at, sent = self._wrench_sent
        if self.robot_now() - at < GOAL_PERIOD_SEC:
            return
        if sent is not None:
            turn = Rotation.from_matrix(push.goal[:3, :3] @ sent[:3, :3].T).magnitude()
            if (np.linalg.norm(push.goal[:3, 3] - sent[:3, 3]) < GOAL_STEP[0]
                    and turn < GOAL_STEP[1]):
                return
        goal = self._grasp_goal({push.arm: matrix_to_pose(push.goal)}, RELEASE_SEC * 5)
        handle = self._start_action(self.grasp_target_cli, goal, accept_timeout=1.0,
                                    halt_check=self.arm_halt_reason)
        if handle is not None:
            # the one before it ends by itself, replaced by this one
            self._wrench_goal = (handle, handle.get_result_async())
            self._wrench_sent = (self.robot_now(), push.goal.copy())

    def _arm_goal_fault(self):
        """Return why the arm controller ended the newest goal, or None while the hand follows."""
        if self._wrench_goal is None or not self._wrench_goal[1].done():
            return None
        response = self._wrench_goal[1].result()
        outcome = response.result.outcome
        if (response.status == GoalStatus.STATUS_SUCCEEDED
                or outcome == GraspFrameTarget.Result.NOT_REACHED):
            return None   # it holds there until the next goal
        return f'the arm controller ended the push: {response.result.message}'

    def _end_push(self):
        """End the running goal: the controller then holds the arm where it is."""
        if self._wrench_goal is not None and not self._wrench_goal[1].done():
            self._cancel_action(self._wrench_goal[0])
