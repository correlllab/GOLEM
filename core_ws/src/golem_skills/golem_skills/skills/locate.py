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
then starts from the memory.
"""

from geometry_msgs.msg import PointStamped

from custom_ros_messages.action import SkillLocate

from ..actions.execution import MotionRun
from .hand_look import picked_by
from ..robots import ARMS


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
        return run.succeed(
            f'found {obj!r} with the {found.camera.replace("_", " ")} camera at pelvis '
            f'({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}) m, {len(found.obj_cloud)} points; '
            f'remembered in {e.frame}' + (f'; found{picked_by(e)}' if e.by_name else ''))


def point_stamped(frame, p, stamp):
    """Build a geometry_msgs/PointStamped at (x, y, z) `p` in `frame`."""
    msg = PointStamped()
    msg.header.frame_id = frame
    msg.header.stamp = stamp
    msg.point.x, msg.point.y, msg.point.z = (float(v) for v in p[:3])
    return msg
