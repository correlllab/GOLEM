"""
Servo /skill/place's descent on the free hand's camera (the node's visual_servoing).

PlaceServo is a mixin of PlaceSkill. With the holding hand at the pre-release pose,
the free hand goes to an aimed look at the target (HandLook.aimed_look), then the
holding hand steps down toward the release pose, and before each step the target's
top-face centre is measured again in the free hand's camera and the release pose is
moved by how far it lies from where the carry aimed (servo_shift). The measuring
stops once the held object's bottom is within PLACE_SERVO_LOOK_GAP_M of the target's
top (the held object then hides the top face from the side); the place's own
straight descent and world-frame drift fixes finish on the corrected pose. The
holding hand's own camera is not used: the held object fills its view.

Every arm move goes through SkillsBase's goal path, so the balance guard, the
heartbeat halt and the split of direct moves apply as to any other move.
"""

import copy
import math

import numpy as np

from ..hand_camera import stamp_tuple
from ..perception_utils import pose_xyz
from ..robots import ARMS
from .grasp import moved_points
from .grasp_servo import footprint_yaw_error

# s of robot time the whole servo may take before it hands over with its last estimate
PLACE_SERVO_TIMEOUT_SEC = 45.0
# measurements of the target at most (the aimed look's own included)
PLACE_SERVO_MAX_ITER = 8
# m the holding hand descends per step
PLACE_SERVO_STEP_DOWN_M = 0.02
# m above the release pose below which the target is no longer measured: the held
# object then hides the target's top face from the free hand's oblique view
PLACE_SERVO_LOOK_GAP_M = 0.03
# m: a measured target farther than this from where the carry aimed is not the target
# (a misdetection), and counts as a miss
PLACE_SERVO_MAX_SHIFT_M = 0.08
# misses in a row before the holding hand climbs PLACE_SERVO_LIFT_M and the free hand
# looks again (once); a second run of misses hands over with the last estimate
PLACE_SERVO_MISSES = 2
PLACE_SERVO_LIFT_M = 0.02
# m: the least distance between the two pinch frames the servo keeps; nearer, it hands
# over at once (the hands would touch over the tower)
PLACE_SERVO_MIN_HAND_GAP_M = 0.10
# s per descent step
PLACE_SERVO_STEP_SEC = 6.0
# m / rad: a descent step counts as reached within these
PLACE_SERVO_STEP_LIN_TOL = 0.01
PLACE_SERVO_STEP_ANG_TOL = 0.10


def servo_shift(measured_xy, aimed_xy, max_shift=PLACE_SERVO_MAX_SHIFT_M):
    """
    Return the (dx, dy) m that moves the release onto the measured target, or None.

    `measured_xy`: the target's top-face centre now, `aimed_xy`: where the carry
    aimed it, both pelvis frame; None when they lie more than `max_shift` apart
    (not the target).
    """
    d = np.asarray(measured_xy, dtype=float)[:2] - np.asarray(aimed_xy, dtype=float)[:2]
    if float(np.hypot(d[0], d[1])) > max_shift:
        return None
    return float(d[0]), float(d[1])


def next_step(hand_z, release, shift, step_down=PLACE_SERVO_STEP_DOWN_M):
    """
    Return the holding hand's next pose (pelvis): the shifted release's xy, one step lower.

    `hand_z`: the hand's measured z (m, pelvis); `release`: the release Pose; `shift`:
    (dx, dy) m. Never below the release pose.
    """
    p = copy.deepcopy(release)
    p.position.x += shift[0]
    p.position.y += shift[1]
    p.position.z = max(release.position.z, hand_z - step_down)
    return p


class PlaceServo:
    """Servo the place's descent on the free hand's camera."""

    def _place_servo(self, run, gh, arm, place, frame, release, top_w):
        """
        Measure `place` with the free hand while `frame` descends; return the corrected release.

        `release`: (pose in the live pelvis frame, the same in self.world_frame) of the
        release pose the carry aimed at; `top_w`: the target's top-face centre it aimed
        at, a Pose in self.world_frame. Runs with `frame` at the pre-release pose and
        leaves it at most PLACE_SERVO_LOOK_GAP_M above the release (on the last
        estimate). Returns (pose_p, pose_w) moved by the last good measurement, or
        `release` unchanged when nothing was measured; None when the arms halted or the
        goal ended (the caller backs up).
        """
        t0 = self.robot_now()
        pose_p, pose_w = release
        free = next(a for a in ARMS if a != arm)
        if (top_w is None or pose_w is None or free not in self.robot.look_postures
                or self.object_memory.held_by(free) is not None):
            self.get_logger().info(
                f'place: servo: not run (no world anchor, or the {free} hand is not free to '
                'look)')
            return release
        aim_p = self._world_point_in_pelvis(top_w)
        if aim_p is None:
            return release
        sight, why = self.aimed_look(place, aim_p, [free], run, gh)
        stats = {'min_gap': None, 'min_tower': None, 'iters': 0, 'shift': None}
        if sight is None:
            self.get_logger().warn(f'place: servo: the {free} hand did not see {place!r} ({why}); '
                                   'the release stays as aimed')
            return self._servo_done(t0, stats, release, 'no first sighting')
        shift, misses, lifted = None, 0, False
        after = stamp_tuple(self.get_clock().now().to_msg())
        for it in range(PLACE_SERVO_MAX_ITER):
            stats['iters'] = it + 1
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None
            if self.arm_halt_reason() is not None or self.balance_halt_reason() is not None:
                return None
            if self.robot_now() - t0 > PLACE_SERVO_TIMEOUT_SEC:
                return self._servo_done(t0, stats, self._shifted(release, shift),
                                        f'out of time after {it} measurement(s)')
            gap = self._servo_gaps(arm, free, aim_p, stats)
            if gap is not None and gap < PLACE_SERVO_MIN_HAND_GAP_M:
                return self._servo_done(t0, stats, self._shifted(release, shift),
                                        f'the hands {gap * 100:.1f} cm apart')
            if sight is None:
                fr = self._wait_frame(free, after)
                if fr is not None:
                    sight, _ = self._sight(place, free, fr, after, gh, ref=np.asarray(aim_p))
            if sight is None:
                misses += 1
                self.get_logger().info(f'place: servo {it}: no sighting ({misses} in a row)')
                if misses >= PLACE_SERVO_MISSES:
                    if lifted:
                        return self._servo_done(t0, stats, self._shifted(release, shift),
                                                'lost the target twice')
                    lifted, misses = True, 0
                    self._servo_lift(frame, gh)
                    sight, _ = self.aimed_look(place, aim_p, [free], run, gh)
                    after = stamp_tuple(self.get_clock().now().to_msg())
                continue
            from .place import top_face_centre, TOP_FACE_BAND
            # measured against the aim in the pelvis now, which the base swayed from since
            cloud = moved_points(np.asarray(sight.obj_cloud, dtype=float),
                                 self._pelvis_moved_since(sight.seen_from))
            top = top_face_centre(cloud)
            yaw = footprint_yaw_error(cloud[cloud[:, 2] > top[2] - TOP_FACE_BAND][:, :2], 0.0)
            aim_now = self._world_point_in_pelvis(top_w)
            got = None if aim_now is None else servo_shift(top, aim_now)
            sight = None
            if got is None:
                misses += 1
                self.get_logger().info(
                    f'place: servo {it}: target top at pelvis ({top[0]:.3f}, {top[1]:.3f}) is '
                    f'over {PLACE_SERVO_MAX_SHIFT_M * 100:.0f} cm from the aim; not used')
                continue
            misses = 0
            shift = got
            stats['shift'] = shift
            rel_p = self._world_pose_in_pelvis(pose_w)
            hand = self.measured_frame_pose(frame)
            if rel_p is None or hand is None:
                return self._servo_done(t0, stats, self._shifted(release, shift), 'TF lost')
            err = pose_xyz(hand)[:2] - (pose_xyz(rel_p)[:2] + np.asarray(shift))
            above = hand.position.z - rel_p.position.z
            self.get_logger().info(
                f'place: servo {it}: target top at pelvis ({top[0]:.3f}, {top[1]:.3f}, '
                f'{top[2]:.3f}), yaw '
                + (f'{math.degrees(yaw):+.1f} deg' if yaw is not None else 'unknown')
                + f' (pelvis, mod 90), {math.hypot(*shift) * 100:.1f} cm from the aim '
                f'({shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}); hand off the corrected '
                f'release by ({err[0] * 100:+.1f}, {err[1] * 100:+.1f}) cm, '
                f'{above * 100:.1f} cm above it')
            if above - PLACE_SERVO_STEP_DOWN_M < PLACE_SERVO_LOOK_GAP_M:
                return self._servo_done(t0, stats, self._shifted(release, shift),
                                        f'{above * 100:.1f} cm above the release')
            step = next_step(hand.position.z, rel_p, shift)
            self.move_frame_to(
                frame, step, outer_gh=gh, duration_sec=PLACE_SERVO_STEP_SEC, do_plan=False,
                label=f'place servo step {it}', lin_tol=PLACE_SERVO_STEP_LIN_TOL,
                ang_tol=PLACE_SERVO_STEP_ANG_TOL)
            after = stamp_tuple(self.get_clock().now().to_msg())
        return self._servo_done(t0, stats, self._shifted(release, shift),
                                f'{PLACE_SERVO_MAX_ITER} measurements')

    def _shifted(self, release, shift):
        """Return `release` (pose_p, pose_w) moved by `shift` (dx, dy) m in the pelvis frame."""
        if shift is None:
            return release
        pose_p, pose_w = release
        p = self._world_pose_in_pelvis(pose_w) if pose_w is not None else None
        p = copy.deepcopy(p if p is not None else pose_p)
        p.position.x += shift[0]
        p.position.y += shift[1]
        w = self._transform_pose(p, 'pelvis', self.world_frame) if pose_w is not None else None
        return p, w

    def _servo_done(self, t0, stats, result, why):
        """Log the servo's end (time, measurements, shift, nearest distances); return `result`."""
        shift = stats['shift']
        self.get_logger().info(
            f'place: servo done ({why}) after {self.robot_now() - t0:.1f} s, '
            f'{stats["iters"]} measurement(s); release moved '
            + (f'({shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}) cm' if shift else 'not at all')
            + '; free hand nearest the holding hand '
            + (f'{stats["min_gap"] * 100:.1f} cm' if stats['min_gap'] is not None else '-')
            + ', nearest the target top '
            + (f'{stats["min_tower"] * 100:.1f} cm' if stats['min_tower'] is not None else '-'))
        return result

    def _servo_gaps(self, arm, free, aim_p, stats):
        """Update the nearest free-hand distances in `stats`; return the hands' gap (m) or None."""
        a = self.measured_frame_pose(self.robot.pinch_frames[arm])
        f = self.measured_frame_pose(self.robot.pinch_frames[free])
        if a is None or f is None:
            return None
        gap = float(np.linalg.norm(pose_xyz(a) - pose_xyz(f)))
        tower = float(np.linalg.norm(pose_xyz(f) - np.asarray(aim_p, dtype=float)))
        stats['min_gap'] = gap if stats['min_gap'] is None else min(stats['min_gap'], gap)
        stats['min_tower'] = (tower if stats['min_tower'] is None
                              else min(stats['min_tower'], tower))
        return gap

    def _servo_lift(self, frame, gh):
        """Climb `frame` PLACE_SERVO_LIFT_M straight up (pelvis +Z), best-effort."""
        hand = self.measured_frame_pose(frame)
        if hand is None:
            return
        up = copy.deepcopy(hand)
        up.position.z += PLACE_SERVO_LIFT_M
        self.move_frame_to(frame, up, outer_gh=gh, duration_sec=PLACE_SERVO_STEP_SEC,
                           do_plan=False, label='place servo lift to look again',
                           lin_tol=PLACE_SERVO_STEP_LIN_TOL, ang_tol=PLACE_SERVO_STEP_ANG_TOL)

    def _world_point_in_pelvis(self, pose_w):
        """Return the position of Pose `pose_w` (self.world_frame) in the pelvis frame, or None."""
        p = self._world_pose_in_pelvis(pose_w)
        return None if p is None else np.array([p.position.x, p.position.y, p.position.z])

    def _world_pose_in_pelvis(self, pose_w):
        """Return Pose `pose_w` (self.world_frame) in the live pelvis frame, or None."""
        return self._transform_pose(pose_w, self.world_frame, 'pelvis')
