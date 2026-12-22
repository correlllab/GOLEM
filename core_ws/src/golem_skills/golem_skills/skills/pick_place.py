"""
Execute /skill/pick_place: grasp an object, carry it above a place target and drop it.

prep -> detect the place target -> grasp the object (in-process /skill/grasp,
which lifts it clear) -> park the graspgenx frame top-down above the place target
-> open the gripper.

The place has no orientation search and no descent to a rest height: the place
pose is the top_down grasp orientation (grasp_synthesis.top_down.top_down_pose:
forward azimuth, level wrist, pitched TOP_DOWN_PITCH_DEG down) with the finger
contact point PLACE_HEIGHT above the place target's top face, and the object
is dropped from there.

The place point is detected BEFORE the long grasp and anchored in self.world_frame,
so pelvis drift during the grasp does not move it; at place time it is
re-resolved into the live pelvis frame and the pose is driven with
servo_frame_to_world's drift compensation. Without a world TF the skill uses
the detect-time pelvis point, uncompensated, as the grasp skill does without
odometry.

The inner grasp lifts the object itself (GraspSkill._lift_grasped), world-anchored
the same way; a lift that did not finish fails the goal.
"""

import numpy as np

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration

from custom_ros_messages.action import SkillGrasp, SkillPickPlace

from ..actions.execution import MotionRun
from ..grasp_synthesis.common import pose_at
from ..grasp_synthesis.top_down import top_down_pose
from .grasp import (SERVO_MAX_ITER, SERVO_LIN_TOL, SERVO_ANG_TOL,
                    APPROACH_DURATION_SEC)
from .grasp_markers import approach_target_tf


# m, the drop height: the released object's contact point above the place
# target's top face
PLACE_HEIGHT = 0.10
# m below the place cloud's top percentile counted as its top face when
# averaging the drop point; excludes side-face points that would skew it
TOP_FACE_BAND = 0.015
# s of the skill budget kept for the place: the inner grasp's timeout is the
# remaining budget minus this, so a slow Gemini detection cannot starve the place
PLACE_RESERVE_SEC = 60.0
# debug TF (RViz) of the detected place point, then the commanded place pose
PLACE_TARGET_FRAME = 'pick_place_target_frame'


class PickPlaceSkill:
    """Provide /skill/pick_place's execute callback to SkillsNode."""

    def _exec_pick_place(self, gh):
        """
        Pick goal.target_object and drop it on goal.place_target; return the result.

        Optional goal fields (SkillPickPlace.action; zero / empty = off):
          arm: '' or 'none' lets the grasp skill pick the nearest arm, which
            the GraspOutcome reports back;
          top_down, visual_servo: forwarded to /skill/grasp, which also reads
            this node's `grasp_method` parameter.

        PLACE_TARGET_FRAME is broadcast while the goal runs and dropped when
        it ends, however it ends.
        """
        try:
            return self._pick_place(gh)
        finally:
            self.drop_tf(PLACE_TARGET_FRAME)

    def _pick_place(self, gh):
        """Run the pick_place goal's body (see _exec_pick_place)."""
        goal = gh.request
        run = MotionRun(self, gh, SkillPickPlace, 'pick_place')
        arm = self._validated_arm(goal)
        if arm is None and goal.arm.strip().lower() not in ('', 'none'):
            return run.abort(f'invalid arm {goal.arm!r}')
        obj, place = goal.target_object, goal.place_target
        if not place.strip():
            return run.abort('empty place_target')

        def fail(message):
            """
            Lift the hand clear (mid-carry, over the target), then abort with `message`.

            `arm` is read at call time: it stays None until the inner grasp
            reports which hand it used.
            """
            self._retreat_after_failure(arm, gh)
            return run.abort(message)

        if not run.phase('detect_place_target', 0.0):
            return run.result
        # Arms out of the head camera's view before the detection image (the
        # grasp skill's own move to prep is then a no-op). The skill has not
        # moved the arm yet, so there is no retreat.
        if not self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh):
            return run.abort("move to 'prep' before detection failed")
        # an object out of view is walked to (memory_navigate) before the place target is
        # anchored, so the target is found from where the grasp happens
        err = self.bring_into_view(obj, run, gh)
        if err:
            return fail(f'object: {err}')
        place_cloud, _, err = self.detect_object_cloud(place, run, gh)
        if err:
            return fail(f'place target: {err}')
        # (x, y, z_top), pelvis frame
        top_p = _top_face_point(place_cloud)
        top_w = self._transform_pose(pose_at(top_p), 'pelvis', self.world_frame)
        self.publish_tf(approach_target_tf(
            self.world_frame if top_w is not None else 'pelvis',
            top_w if top_w is not None else pose_at(top_p),
            self.get_clock().now().to_msg(), child=PLACE_TARGET_FRAME))
        self.get_logger().info(
            f'pick_place: {place!r} top face at pelvis '
            f'({top_p[0]:.3f}, {top_p[1]:.3f}, {top_p[2]:.3f}), '
            f'world anchor {"ok" if top_w is not None else "UNAVAILABLE"}')

        if not run.phase('grasp_object', 0.2):
            return run.result
        outcome, err = self._grasp_via_skill(goal, obj, arm, run, gh)
        if err:
            return fail(err)
        # the hand that grasped drives the rest
        arm = outcome.arm

        # the grasp lifts the object itself; carrying it off unlifted would
        # drag it across what it stood on
        if outcome.lift_error:
            return fail(outcome.lift_error)

        if not run.phase('place', 0.7):
            return run.result
        # The world-anchored place point, re-resolved into the live pelvis
        # frame (the pelvis has drifted since detection); the place pose puts
        # the contact point PLACE_HEIGHT above it.
        top_now = top_p
        if top_w is not None:
            p = self._transform_pose(top_w, self.world_frame, 'pelvis')
            if p is None:
                return fail(f'{self.world_frame} -> pelvis TF lost before the place')
            top_now = np.array([p.position.x, p.position.y, p.position.z])
        else:
            self.get_logger().warn(
                'pick_place: no world anchor; placing in the pelvis frame '
                'with NO drift compensation')
        place_p = top_down_pose(top_now + [0.0, 0.0, PLACE_HEIGHT])
        place_w = (self._transform_pose(place_p, 'pelvis', self.world_frame)
                   if top_w is not None else None)
        self.publish_tf(approach_target_tf(
            self.world_frame if place_w is not None else 'pelvis',
            place_w if place_w is not None else place_p,
            self.get_clock().now().to_msg(), child=PLACE_TARGET_FRAME))
        self.get_logger().info(
            f'pick_place: {self.robot.grasp_frames[arm]} to the top-down release pose '
            f'{PLACE_HEIGHT * 100:.0f}cm above {place!r}')
        # planned: the hand carries the object across the workspace
        if not self.servo_frame_to_world(
                self.robot.grasp_frames[arm], place_w, place_p, outer_gh=gh,
                duration_sec=APPROACH_DURATION_SEC, max_iter=SERVO_MAX_ITER,
                lin_tol=SERVO_LIN_TOL, ang_tol=SERVO_ANG_TOL,
                label='carry to release pose above place target'):
            return fail(f'release pose above {place!r} unreachable')
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return fail('canceled or timed out during place')

        if not run.phase('release', 0.9):
            return run.result
        if not self.open_gripper(arm):
            return fail('gripper open failed')
        return run.succeed(
            f'placed {obj!r} on {place!r} (released {PLACE_HEIGHT * 100:.0f}cm '
            f'above, grasp score {outcome.score:.2f})')

    def _grasp_via_skill(self, goal, obj, arm, run, gh):
        """
        Grasp `obj` through this node's own /skill/grasp: (GraspOutcome, None) or (None, reason).

        top_down and visual_servo are copied explicitly from the pick_place
        goal (an unset field defaults to false). `arm` None lets the grasp
        skill choose and report it on the outcome. The inner feedback is
        proxied into the 'grasp_object' phase, and canceling this goal cancels
        the inner one (_send_action's outer_gh).
        """
        inner_timeout = max(10.0, run.remaining() - PLACE_RESERVE_SEC)
        inner = SkillGrasp.Goal()
        inner.target_object = obj
        inner.arm = arm or ''
        inner.top_down = goal.top_down
        inner.visual_servo = goal.visual_servo
        if inner_timeout == float('inf'):
            # this goal has no deadline (timeout 0), and a zero inner Duration
            # means the same
            inner.timeout = Duration(sec=0, nanosec=0)
        else:
            whole = int(inner_timeout)
            inner.timeout = Duration(
                sec=whole, nanosec=int(round((inner_timeout - whole) * 1e9)))

        def _proxy(feedback_msg):
            """Republish the inner grasp's progress as this goal's 0.2-0.7 'grasp_object' phase."""
            run.feedback.phase = 'grasp_object'
            run.feedback.progress = (
                0.2 + 0.5 * float(feedback_msg.feedback.progress))
            gh.publish_feedback(run.feedback)

        # the inner grasp may not walk off from the place target found above
        self._grasp_in_place = True
        try:
            resp = self._send_action(self.grasp_skill_cli, inner, feedback_cb=_proxy,
                                     result_timeout=inner_timeout + 15.0, outer_gh=gh)
        finally:
            self._grasp_in_place = False
        if (resp is None or resp.status != GoalStatus.STATUS_SUCCEEDED
                or not resp.result.success):
            msg = (resp.result.message if resp is not None
                   else 'goal failed or timed out')
            return None, f'grasp failed: {msg}'
        outcome = getattr(self, '_last_grasp_outcome', None)
        if outcome is None:
            return None, f'grasp of {obj!r} returned no outcome for placement'
        return outcome, None


def _top_face_point(cloud):
    """
    Return (x, y, z_top) of `cloud`'s top face, in the cloud's own (z-up) frame.

    z_top is the 95th-percentile z (robust to depth speckle); x and y average
    only the points within TOP_FACE_BAND below it, so side-face points do not
    skew the drop point. An empty band falls back to the whole cloud.
    """
    z = cloud[:, 2]
    z_top = float(np.percentile(z, 95))
    top = cloud[z > z_top - TOP_FACE_BAND]
    if len(top) == 0:
        top = cloud
    return np.array([float(np.mean(top[:, 0])), float(np.mean(top[:, 1])), z_top])
