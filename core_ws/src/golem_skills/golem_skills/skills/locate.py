"""
Find a named object and remember where it is, without moving toward it (/skill/locate).

LocateSkill is a mixin of SkillsNode. The goal runs the grasp's detection order
(HandLook.find_target): the arms to 'prep', the head camera, then a hand camera aimed
where the object memory last saw it, then the fixed look postures: goal.arm's hand
only, or with no arm a sweep of both hands' look postures, leaving out a hand the
memory says holds something. Every hand frame also refreshes the memory for the
other objects it knows (memory_refresh). What it finds is written to the memory, so a
caller fills it before a grasp or place: from a step back, where the head camera sees a
table's whole top, or at the table with both hands free and open; a grasp or place
then starts from the memory. The result's `pose` also says which way the object's surface
faces, in the memory's frame, so that it stays true while the robot walks.
"""

from geometry_msgs.msg import PointStamped, PoseStamped
import numpy as np

from custom_ros_messages.action import SkillLocate

from ..actions.execution import MotionRun
from ..grasp_synthesis.common import pose_at
from ..perception_utils import matrix_to_pose, pose_to_matrix
from .hand_look import picked_by
from ..robots import ARMS
from ..surface import surface_axes


class LocateSkill:
    """Provide /skill/locate's execute callback to SkillsNode."""

    def _exec_locate(self, gh):
        """Find goal.target_object and remember it; the result carries where it is."""
        run = MotionRun(self, gh, SkillLocate, 'locate')
        obj = gh.request.target_object.strip()
        if not obj:
            return run.abort('empty target_object')
        from .grasp_detection import perception_name
        obj = perception_name(obj)
        if not run.phase('detect', 0.0):
            return run.result
        # arms out of the head camera's view when it may see the object, as the
        # grasp does before it looks (clear_head_view)
        if not self.clear_head_view(obj, gh):
            return run.abort("move to 'prep' before detection failed")
        arm = gh.request.arm.strip().lower()
        if arm not in ('', 'none') + ARMS:
            return run.abort(f'invalid arm {gh.request.arm!r}')
        arms = [arm] if arm in ARMS else list(ARMS)
        found, err = self.find_target(
            obj, run, gh, [a for a in arms if self.object_memory.held_by(a) is None],
            lambda: self.detect_object_cloud(obj, run, gh))
        if err:
            return run.abort(err)
        c = found.obj_cloud.mean(axis=0)
        stamp = self.get_clock().now().to_msg()
        run.result.position = point_stamped('pelvis', c, stamp)
        e = found.entry
        if e.frame != 'pelvis':
            run.result.anchored = point_stamped(e.frame, e.point, stamp)
        run.result.camera = found.camera
        axes, why = self._surface_of(found, c)
        if axes is not None:
            run.result.pose = PoseStamped(header=run.result.anchored.header,
                                          pose=matrix_to_pose(axes[0]))
            run.result.surface_error = float(axes[1])
        facing = 'which way it faces is known' if axes is not None else f'no direction: {why}'
        return run.succeed(
            f'found {obj!r} with the {found.camera.replace("_", " ")} camera at pelvis '
            f'({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) m, {len(found.obj_cloud)} points; '
            f'remembered in {e.frame}' + (f'; found{picked_by(e)}' if e.by_name else '')
            + f'; {facing}')

    def _surface_of(self, found, centre):
        """
        Return ((4x4 pose, error in rad), None) of a Found's surface, or (None, why).

        The pose is SkillLocate's: at the entry's point and in its frame. `centre`: the middle
        of the found points, pelvis frame, where the surface is looked at.
        """
        entry = found.entry
        if entry.frame == 'pelvis':
            return None, 'no frame that stays while the robot walks'
        if found.arm is None:
            info = self.latest_caminfo()
        else:
            frame = self.hand_frame(found.arm)
            info = None if frame is None else frame.info
        eye = (None if info is None else
               self._transform_pose(pose_at((0.0, 0.0, 0.0)), info.header.frame_id, 'pelvis'))
        if eye is None:
            return None, 'where the camera was is unknown'
        eye = (eye.position.x, eye.position.y, eye.position.z)
        axes, why = surface_axes(found.obj_cloud, centre, eye)
        if axes is None:
            return None, why
        seen_from = found.seen_from
        if seen_from is None:
            here = self._transform_pose(pose_at((0.0, 0.0, 0.0)), 'pelvis', entry.frame)
            if here is None:
                return None, f'TF pelvis -> {entry.frame} unavailable'
            seen_from = pose_to_matrix(here)
        pose = np.eye(4)
        pose[:3, :3] = seen_from[:3, :3] @ axes[0]
        pose[:3, 3] = entry.point
        return (pose, axes[1]), None


def point_stamped(frame, p, stamp):
    """Build a geometry_msgs/PointStamped at (x, y, z) `p` in `frame`."""
    msg = PointStamped()
    msg.header.frame_id = frame
    msg.header.stamp = stamp
    msg.point.x, msg.point.y, msg.point.z = (float(v) for v in p[:3])
    return msg
