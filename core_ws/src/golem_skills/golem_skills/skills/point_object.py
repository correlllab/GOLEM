"""
Remember the object, or the free spot, that a caller boxes in a camera picture.

PointObject is a mixin of SkillsNode that serves ~/point_object (PointObject.srv). A name
does not tell two like objects apart; a box drawn around one of them in a picture does.
The request brings the picture with its depth and the camera's and the pelvis's poses in
the world frame when it was taken, so the answer does not depend on where the robot stands
now. SAM masks what the box marks, the mask is lifted with the depth, and the object memory
gets the object as from any sighting (HandLook.remember_seen), marked as pointed at. Of a
free spot to place on (`surface`) only the point is kept, for /skill/place's use_pointing.
"""

from geometry_msgs.msg import Vector3
import numpy as np

from .hand_look import LOOK_MIN_DEPTH_M
from .locate import point_stamped
from ..hand_camera import (
    box_quarter_mask, cut_sides, lift, make_hand_frame, mask_array, mask_box,
    own_pixels)
from ..perception import (
    DEPTH_MAX_M, DEPTH_MIN_M, MIN_GRASP_POINTS, MIN_POINT_PATCH_SAMPLES)
from ..perception_utils import pose_to_matrix
from ..target_view import corners_size

# s, the oldest picture taken: things may have been moved since
MAX_PICTURE_AGE_SEC = 120.0
# the sources (target_memory.SOURCES) a picture may come from
CAMERAS = ('head', 'left_hand', 'right_hand')


class PointObject:
    """Provide ~/point_object's callback to SkillsNode."""

    def _on_point_object(self, request, response):
        """Remember what `request` boxes; refuse while a skill runs, which reads the memory."""
        refusal = self._skill_slot.enter('point_object')
        if refusal is not None:
            why = f'refused: {refusal}; point when it has ended'
        else:
            try:
                why = self._point_object(request, response)
            finally:
                self._skill_slot.leave()
        response.success = why is None
        response.message = why or response.message
        self.get_logger().info(f'point_object {request.name!r}: {response.message}')
        return response

    def _point_object(self, req, response):
        """Write the boxed object or spot to the memory and `response`; return why not, or None."""
        name = req.name.strip()
        stamp = req.image.header.stamp
        now = self.get_clock().now().to_msg()
        age = (now.sec - stamp.sec) + (now.nanosec - stamp.nanosec) * 1e-9
        if not name:
            return 'empty name'
        if req.camera not in CAMERAS:
            return f'unknown camera {req.camera!r}, not one of {CAMERAS}'
        if age > MAX_PICTURE_AGE_SEC:
            return (f'the picture is {age:.0f} s old (at most {MAX_PICTURE_AGE_SEC:.0f}); '
                    'look again')
        for pose in (req.camera_pose, req.pelvis_pose):
            if pose.header.frame_id != self.world_frame:
                return f'poses must be in {self.world_frame!r}, not {pose.header.frame_id!r}'
        jumped = self._step_look_at_odom()
        if jumped is not None:
            return f'the robot does not know where it is: {jumped}'
        frame, why = make_hand_frame(req.image, req.depth, req.camera_info)
        if frame is None:
            return why
        box = [float(v) for v in req.box]
        drawn = np.all(np.isfinite(box)) and box[2] > box[0] and box[3] > box[1]
        quarter = box_quarter_mask(frame.depth.shape, box) if drawn else None
        if quarter is None:
            return f'the box {box} marks nothing in the picture'
        seen_from = pose_to_matrix(req.pelvis_pose.pose)
        in_pelvis = np.linalg.inv(seen_from) @ pose_to_matrix(req.camera_pose.pose)
        nearest = DEPTH_MIN_M if req.camera == 'head' else LOOK_MIN_DEPTH_M
        taken = self.robot_now() - age
        if req.surface:
            return self._point_spot(name, lift(frame, quarter, in_pelvis, nearest, DEPTH_MAX_M),
                                    seen_from, taken, response)
        mask, why = self.segment_one(name, box, req.image)
        if mask is None:
            return why
        mask = mask_array(mask)
        around = mask_box(mask)
        cut = cut_sides(around, mask.shape[1], mask.shape[0]) if around else []
        if cut:
            # its middle and size would be those of the part in view
            return (f'{name!r} is cut off at the {" and ".join(cut)} edge of the picture; step '
                    'back or use another camera so that all of it shows, or box a free spot on '
                    'it with surface')
        own, why = own_pixels(frame, mask, nearest, DEPTH_MAX_M, MIN_GRASP_POINTS)
        if own is None:
            return (f'{name!r}: {why}; look from another side, or move what stands in front '
                    'of it')
        cloud = lift(frame, own, in_pelvis, nearest, DEPTH_MAX_M)
        if cloud is None or len(cloud) < MIN_GRASP_POINTS:
            return (f'only {0 if cloud is None else len(cloud)} points of it have depth, fewer '
                    f'than {MIN_GRASP_POINTS}; look from nearer or from another side')
        entry = self.remember_seen(
            name, cloud, req.camera, lift(frame, None, in_pelvis, nearest, DEPTH_MAX_M),
            seen_from, by_name=False, stamp=taken)
        centre, size = np.mean(entry.corners, axis=0), corners_size(entry.corners)
        response.position = point_stamped(entry.frame, centre, stamp)
        response.size = Vector3(x=size[0], y=size[1], z=size[2])
        response.message = (f'remembered {name!r}, {size[0] * 100:.0f} x {size[1] * 100:.0f} x '
                            f'{size[2] * 100:.0f} cm, {len(cloud)} points')
        return None

    def _point_spot(self, name, points, seen_from, taken, response):
        """Write the middle of the surface `points` (pelvis frame) to the memory as `name`."""
        if points is None or len(points) < MIN_POINT_PATCH_SAMPLES:
            return 'the middle of the box has no depth; box another spot'
        spot = np.median(points, axis=0)
        w = self.pelvis_point_in_world(spot, seen_from).position
        at = (w.x, w.y, w.z)
        self.object_memory.remember(name, at, self.world_frame, taken, 'pointed',
                                    seen_from[:3, 3], top=at, by_name=False)
        response.position = point_stamped(self.world_frame, at, self.get_clock().now().to_msg())
        response.message = f'remembered the spot {name!r}'
        return None
