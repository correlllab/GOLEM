"""
Draw both arms in to the body so that the robot fits through a narrow way (/skill/tuck_arms).

TuckArmsSkill is a mixin of SkillsNode. The arms go to golem_control's named posture 'tucked',
whose hand poses are the robot's tuck_posture (robots.py), by one planned move, which keeps clear
of the robot and of what is mapped; without a path nothing moves. A person or the agent calls it:
no walk does.

A hand that holds something, or may, never opens. The hand keeps the tilt it has and only turns
about the vertical, and the sphere that takes in what it holds (`_hand_extent`) stays clear of the
chest, of the other hand and of the map. If both arms do not fit, the empty one is drawn in alone.

SAFETY: the planned path ends in the posture's joints, but the arm controllers take hand poses
only, so an elbow can end out to the side with the hand in place. Then the hands go by the robot's
tuck_unwind and back, which brings the elbow in. The skill succeeds only once it has measured both
hands and both elbows; the width it tells is that of the outline Nav2 drives with (golem_slam's
/nav_outline).
Unmeasured on the real H1-2.
"""

import math
import threading

from custom_ros_messages.action import SkillTuckArms
from geometry_msgs.msg import Polygon
from golem_control.model.profile import load_profile
import numpy as np
from scipy.spatial.transform import Rotation

from ..actions.execution import MotionRun
from ..base import POSTURE_ANG_TOL, POSTURE_LIN_TOL, POSTURE_TIMEOUT_SEC
from ..perception_utils import pose_quat, pose_xyz, quat_geodesic
from ..robots import ARMS

OUTLINE_TOPIC = '/nav_outline'
# m between what one hand holds and the other hand, the chest or a thing in the map
GAP_M = 0.03
# m a hand may go farther out than in the tuck posture, to make room for what the other one holds
ASIDE_MOST_M = 0.07
# m an elbow may stand farther out than in the tuck posture
ELBOW_OUT_M = 0.05
# the most times the hands go by tuck_unwind and back to bring an elbow in
UNWIND_MOST = 2
# s of robot time: the outline grows with the arms at once and shrinks once they have been still
# for 1 s, and a loaded arm settles slowly. It is read STAYS after it shrank last, or after SETTLE
# if it does not shrink
OUTLINE_STAYS_SEC, OUTLINE_SETTLE_SEC = 1.2, 4.0
# m a side of the outline has to come in to count as that
OUTLINE_SHRANK_M = 0.005
# s of robot time: the most the outline may be old, and is waited for
OUTLINE_MAX_AGE_SEC, OUTLINE_WAIT_SEC = 1.0, 5.0
# m what a hand holds may come nearer to a thing it is already near at the start: the map's cells
NEARER_M = 0.02
# m from the pinch point within which a mapped cell is taken for the held object itself
OWN_M = 0.08
# m over the floor from which a mapped cell counts, as for the step skill
FLOOR_M = 0.10


def other(arm):
    """Return the other arm's name."""
    return ARMS[1 - ARMS.index(arm)]


def keeping_tilt(now, quat):
    """Return the orientation `now` (qx, qy, qz, qw) turned about the vertical to `quat`'s yaw."""
    def yaw(q):
        """Return where the hand's x axis points, seen from above (rad)."""
        x, y, _ = Rotation.from_quat(q).apply((1.0, 0.0, 0.0))
        return math.atan2(y, x)
    turn = Rotation.from_euler('z', yaw(quat) - yaw(now))
    return tuple((turn * Rotation.from_quat(now)).as_quat())


def tucked(posture, hands, reach, size, chest_x):
    """
    Return (arm -> pinch pose with both arms drawn in, None), or (None, why there is no room).

    `posture`: the robot's tuck_posture; `hands`: arm -> the pinch pose now; poses are
    (x, y, z, qx, qy, qz, qw), pelvis frame. `reach`: arm -> m what the hand holds reaches from the
    pinch point, None for a hand that is surely empty; `size`: m an empty hand reaches; `chest_x`:
    m the chest reaches ahead.
    """
    goals = {}
    for arm in ARMS:
        x, y, z, *quat = posture[arm]
        if reach[arm] is not None:
            x = max(x, chest_x + GAP_M + reach[arm])
            quat = keeping_tilt(hands[arm][3:], quat)
        goals[arm] = [x, y, z, *quat]
    need = sum(size if reach[arm] is None else reach[arm] for arm in ARMS) + GAP_M
    lacking = need - abs(goals['left'][1] - goals['right'][1])
    if lacking > 0.0 and any(r is not None for r in reach.values()):
        # the empty hand makes room; with both full each does half
        aside = [arm for arm in ARMS if reach[arm] is None] or list(ARMS)
        each = lacking / len(aside)
        if each > ASIDE_MOST_M:
            held = ' and '.join(f'the {arm} hand holds something that reaches {reach[arm]:.2f} m'
                                for arm in ARMS if reach[arm] is not None)
            return None, f'{held}: there is no room for both hands before the chest'
        for arm in aside:
            goals[arm][1] += math.copysign(each, goals[arm][1])
    return {arm: tuple(map(float, goal)) for arm, goal in goals.items()}, None


def way_fault(poses, start, reach, size, chest_x, cells):
    """
    Return why a path must not be taken with what the hands hold, or None.

    The planner knows the hands but not what is in them. `poses`: the path, each arm -> (x, y, z)
    m in the pelvis frame; `start`: the same now; `reach`, `size`, `chest_x`: as in tucked;
    `cells`: (n, 3) m, the mapped things, pelvis frame.

    SAFETY: what lies inside that sphere at the start, as a counter under the hand, may come
    NEARER_M nearer and no more.
    """
    for arm in (a for a in ARMS if reach[a] is not None):
        rest = reach[other(arm)]

        def room(at):
            """Return the m the sphere at `at` is clear of the other hand, the chest, each cell."""
            hand = np.asarray(at[arm])
            free = np.linalg.norm(np.asarray(at[other(arm)]) - hand)
            return np.concatenate([
                [free - reach[arm] - (size if rest is None else rest),
                 hand[0] - chest_x - reach[arm]],
                np.linalg.norm(cells - hand, axis=1) - reach[arm]])
        began = room(start)
        least = np.minimum(began - NEARER_M, 0.0)
        least[2:][began[2:] < OWN_M - reach[arm]] = -math.inf
        for at in poses:
            hits = np.flatnonzero(room(at) < least)
            if len(hits):
                what = (f'the {other(arm)} hand', 'the chest', 'something mapped')[min(hits[0], 2)]
                return (f'on the way what the {arm} hand holds comes too near to {what}, at '
                        '({:.2f}, {:.2f}, {:.2f}) m from the pelvis'.format(*at[arm]))
    return None


class TuckArmsSkill:
    """Provide /skill/tuck_arms' execute callback to SkillsNode."""

    def _tuck_init(self):
        """Follow the outline Nav2 drives with."""
        self._outline = None   # ((n, 2) m in base_footprint, robot time s it came)
        self._outline_shrank = -math.inf   # robot time s
        self._tuck_wake = threading.Event()
        self.create_subscription(Polygon, OUTLINE_TOPIC, self._on_outline, 1,
                                 callback_group=self._cb_group)

    def _on_outline(self, msg):
        """Keep the newest outline, and when it shrank last."""
        points = np.array([(p.x, p.y) for p in msg.points]).reshape(-1, 2)
        if len(points):
            now, last = self.robot_now(), self._outline
            if last is not None and max((points.min(axis=0) - last[0].min(axis=0)).max(),
                                        (last[0].max(axis=0) - points.max(axis=0)).max()
                                        ) > OUTLINE_SHRANK_M:
                self._outline_shrank = now
            self._outline = points, now

    def _wait_for_the_outline(self):
        """Wait until the outline has followed the arms, which have just stopped."""
        moved = self.robot_now()
        while self.context.ok():
            now, shrank = self.robot_now(), self._outline_shrank
            if now - moved >= OUTLINE_SETTLE_SEC or (
                    shrank > moved and now - shrank >= OUTLINE_STAYS_SEC):
                return
            self._sleep_robot(0.1, self._tuck_wake)

    def _outline_width(self, since=-math.inf):
        """Return the width (m) of an outline from after `since` (robot time s), waited for."""
        end = self.robot_now() + OUTLINE_WAIT_SEC
        while self.robot_now() < end and self.context.ok():
            got, now = self._outline, self.robot_now()
            if got is not None and got[1] >= since and now - got[1] <= OUTLINE_MAX_AGE_SEC:
                return float(np.ptp(got[0][:, 1]))
            self._sleep_robot(0.1, self._tuck_wake)
        return None

    def _elbows_out(self, arms):
        """Return arm -> m its elbow stands farther out than it may, None if not measured."""
        elbows = dict(zip(ARMS, self._step_elbows()))
        aside = {arm: None if elbows[arm] is None
                 else abs(elbows[arm][1]) - self.robot.tuck_elbow_y for arm in arms}
        return {arm: m for arm, m in aside.items() if m is None or m > ELBOW_OUT_M}

    def _stands_out(self, arms, goals):
        """Return which of `arms` is not drawn in to `goals` (arm -> pinch pose), or None."""
        out, elbows = [], self._elbows_out(arms)
        for arm in arms:
            at = self.measured_frame_pose(self.robot.pinch_frames[arm])
            if at is None or elbows.get(arm, 0.0) is None:
                out.append(f'where the {arm} arm is, is not measured')
                continue
            off = math.dist(pose_xyz(at), goals[arm][:3])
            turned = quat_geodesic(pose_quat(at), goals[arm][3:])
            if off > POSTURE_LIN_TOL or turned > POSTURE_ANG_TOL:
                out.append(f'the {arm} hand is {100 * off:.0f} cm and {math.degrees(turned):.0f} '
                           'deg off its place')
            if arm in elbows:
                out.append(f'the {arm} elbow stands {100 * elbows[arm]:.0f} cm out')
        return '; '.join(out) or None

    def _tuck_goals(self):
        """
        Return ([(arms to draw in, arm -> pinch pose)] to try, reach, why both arms cannot).

        First both arms; when a hand holds something, then the empty one alone. `reach`: as in
        tucked.
        """
        reach = {arm: self._hand_extent(arm) if self._hand_full(arm) else None for arm in ARMS}
        hands = self.hand_poses()
        lost = [arm for arm in ARMS if hands[arm] is None]
        if lost:
            return [], reach, f'where the {" and the ".join(lost)} hand is, is not measured'
        robot = self.robot
        both, why = tucked(robot.tuck_posture, hands, reach, robot.hand_size, robot.tuck_chest_x)
        tries = [] if both is None else [(ARMS, both)]
        empty = [arm for arm in ARMS if reach[arm] is None]
        if len(empty) == 1:
            arm, full = empty[0], other(empty[0])
            goal = robot.tuck_posture[arm]
            if math.dist(goal[:3], hands[full][:3]) >= robot.hand_size + reach[full] + GAP_M:
                # the full arm is named too, so that the planner leaves it where it is
                tries.append(((arm,), {arm: goal, full: hands[full]}))
        return tries, reach, why

    def _tuck_joints(self, arms, reach):
        """Return the joints (rad) of `arms` in 'tucked', or None where a hand holds something."""
        if any(reach[arm] is not None for arm in arms):
            return None
        profile = load_profile(self.robot.name)
        return {name: float(rad) for name, rad in zip(
            profile.enabled_joints, profile.named_configs['tucked']) if name.startswith(arms)}

    def _tuck_way_check(self, reach):
        """Return way_check for goto_posture (why a path must not be taken, or None)."""
        if all(r is None for r in reach.values()):
            return None
        hands = self.hand_poses()

        def check(poses):
            """Judge the plan's poses with what the hands hold."""
            cells = self._map_cells_from_the_pelvis()
            if cells is None or any(pose is None for pose in hands.values()):
                return 'what is near is not known (no fresh map), and a hand holds something'
            start = {arm: hands[arm][:3] for arm in ARMS}
            way = [{**start, **{arm: pose_xyz(pose) for arm, pose in at.items()}} for at in poses]
            return way_fault(way, start, reach, self.robot.hand_size, self.robot.tuck_chest_x,
                             cells)
        return check

    def _map_cells_from_the_pelvis(self):
        """Return the mapped things over the floor, (n, 3) m in the pelvis frame, or None."""
        cfg = self._step_config()
        got = self._step_map_cells() if self._step_map_fault(cfg) is None else None
        base = self._axes_of('base_footprint', 'pelvis')
        if got is None or base is None:
            return None
        cells = got[0][got[0][:, 2] > FLOOR_M]
        return cells @ base[:3, :3].T + base[:3, 3]

    def _unwind_elbows(self, arms, goals, reach, move):
        """
        Bring in the elbows of `arms`, hands at `goals`; return why it was given up, or None.

        `move`: sends the hands to (name, goals, joints) and returns reached. The caller measures
        what came of it, and ends a goal that was canceled on the way.
        """
        robot = self.robot
        for _ in range(UNWIND_MOST):
            if not self._elbows_out(arms):
                return None
            by, why = tucked(robot.tuck_unwind, self.hand_poses(), reach, robot.hand_size,
                             robot.tuck_chest_x)
            if by is None:
                return why
            # an arm that is not drawn in is named with its place, so that it stays there
            by = {arm: by[arm] if arm in arms else goal for arm, goal in goals.items()}
            for name, to, joints in (('tuck_unwind', by, None),
                                     ('tucked', goals, self._tuck_joints(arms, reach))):
                if not move(name, to, joints):
                    return self._last_plan_message or f'the hands did not reach {name}'
        return None

    def _exec_tuck_arms(self, gh):
        """Draw the arms in; return the SkillTuckArms result."""
        run = MotionRun(self, gh, SkillTuckArms, 'tuck_arms')
        if self.robot.tuck_posture is None:
            return run.abort(f'refused: the {self.robot.name} has no tucked posture')
        halt = self.arm_halt_reason() or self.balance_halt_reason()
        if halt is not None:
            return run.abort(f'refused, the arms did not move: {halt}')
        before = self._outline_width()
        run.result.width_before = before or 0.0
        if not run.phase('plan_and_move', 0.1):
            return run.result
        tries, reach, why = self._tuck_goals()
        whys = [f'both arms: {why}'] if why else []
        moved = None

        def move(name, goals, joints):
            """Send the hands to `goals` by a planned path; return reached."""
            return self.goto_posture(name, goals, outer_gh=gh, joints=joints,
                                     timeout_sec=min(run.remaining(), POSTURE_TIMEOUT_SEC),
                                     way_check=self._tuck_way_check(reach))
        for arms, goals in tries:
            done = move('tucked', goals, self._tuck_joints(arms, reach))
            if not run.check():
                return run.result
            if done or not self._last_planning_failed:
                moved = arms, goals
                break
            whys.append(f'{" and ".join(arms)} arm: {self._last_plan_message}')
        if moved is None:
            return run.abort('refused, the arms did not move: '
                             + ('; '.join(whys) or 'there is no room for the hands'))
        arms, goals = moved
        stuck = self._unwind_elbows(arms, goals, reach, move) if done else None
        if not run.phase('measure', 0.8):
            return run.result
        self._wait_for_the_outline()
        after = self._outline_width(since=self.robot_now() - OUTLINE_MAX_AGE_SEC)
        run.result.width_after = after or 0.0
        wide = ("Nav2's outline is not known" if after is None else
                f'the robot is {after:.2f} m wide now'
                + ('' if before is None else f', {before:.2f} m before'))
        out = self._stands_out(arms, goals)
        if out is not None:
            return run.abort(f'the arms are not drawn in: {out}'
                             + (f' ({stuck})' if stuck else '') + f'; {wide}')
        if arms != ARMS:
            return run.abort(f'only the {arms[0]} arm is drawn in ({"; ".join(whys)}); {wide}')
        if after is None:
            return run.abort(f'both arms are drawn in, but {wide}: is golem_slam running?')
        return run.succeed(f'both arms are drawn in: {wide}')
