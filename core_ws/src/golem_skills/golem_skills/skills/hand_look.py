"""
Find a grasp or place target with a hand camera when the head camera cannot see it.

HandLook is a mixin of GraspSkill, which /skill/place and /skill/locate reach
through SkillsNode too. find_target() is the detection order they share: the head
camera, then a hand camera aimed at where the object memory last saw the target
(aimed_look(): poses solved for that point on each rung of the profile's aim
ladder at several rolls about the optical axis, and the hand's pose now shifted
without turning, the one whose IK solution is nearest the arm's configuration
first, look_aim.py),
then a sweep (hand_look(): a few steps, both hands at once, solved for the
support's height, stopping at the first that finds the target), writing what it
finds to the memory (target_memory.py). Each look moves the looking arms in one
planned move, the looks whose IK solution is near the arm's configuration now first
(an arm that does not look keeps its pose), takes each looking hand
camera's first frame captured after the arms settled, and runs the head
camera's pipeline on it: the node's box source (box_sources.py, boxes():
where the memory places the object, else what its name fits), SAM's mask of
that box on that frame, and the mask lifted with the frame's aligned depth into
the object cloud; the whole frame is the scene cloud. Both are in the pelvis
frame at the frame's stamp (SkillsBase.frame_to_cloud).

What a hand-camera cloud holds, looking down from 0.26-0.48 m with the hand
pitched 35-75 deg below horizontal: the target's top face and the side faces
turned toward the camera (the one toward the robot and, with the hand turned
toward the midline, the outer one), at 30-55 deg; the support around it, except
where the target and the fingers shade it. The side faces lie within the top
face's footprint, so place.top_face_centre (its top band's extent midpoint) and
the footprint fit hold; the support beside the near face gives the bottom
(grasp.held_object_bottom). The head camera, further and lower, sees the sides facing the robot and
not much of the top. The scene is narrower (the band the finger links leave,
look_aim.VISIBLE_X) and nearer, so it holds the table near the
target, which the support and reach checks read, and little else. Points
nearer than LOOK_MIN_DEPTH_M are the hand's own fingers and are dropped.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from geometry_msgs.msg import Point, Pose, Quaternion
from rclpy.duration import Duration as RclpyDuration

from ..perception import DEPTH_MAX_M, DEPTH_MIN_M, MIN_GRASP_POINTS
from ..grasp_synthesis.common import pose_at
from ..hand_camera import (
    box_quarter_mask, cut_sides, EDGE_MARGIN_PX, mask_array, own_pixels, stamp_tuple)
from ..look_aim import (
    aim_pose, aimed_poses, look_rotation, min_area_px, support_height, sweep_targets,
    visible_u)
from ..perception_utils import pose_to_matrix, quat_geodesic
from ..robots import ARMS
from ..target_memory import memory_key
from ..target_view import cloud_corners


# m, nearest depth a look keeps: beyond the Magpie pads' deepest reach ahead of
# the hand camera (150 mm, grasp_servo.FINGERTIP_REACH_M), so the fingers are
# never object or scene; the targets lie 0.2-0.4 m away
LOOK_MIN_DEPTH_M = 0.16
# s of robot time after the look posture is reached before a frame counts, so
# the hand (and the pelvis swaying under the arm move) has stopped
LOOK_SETTLE_SEC = 0.5
# s of robot time to wait for a hand frame captured after the settle
LOOK_FRAME_WAIT_SEC = 3.0
# other known objects a look frame refreshes in the memory at most (one box query and
# one mask each), so a long-running node does not make every look slow
MEMORY_REFRESH_MAX = 8
# (m, rad) the reach check must bring an aimed look's pinch pose within: looser than a
# posture's, since the camera only needs to be near the pose (the frame's TF places
# what it sees)
AIM_REACH_TOL = (0.03, 0.15)
# aimed poses moved to at most, the nearest in joint space first: each costs about 5 s
AIM_MAX_MOVES = 3
# deg about the optical axis each look pose is tried at: the camera's position and axis
# fix what it sees, the roll only turns the image, so the reach model picks the roll
# whose IK solution is nearest the arm's configuration now
LOOK_ROLLS_DEG = (0.0, 90.0, -90.0, 180.0)
# rad: a look whose IK solution moves no arm joint further than this from where it is
# now is near: near looks go first, and only they go while a hand holds. On golem_upper_ik's IK
# model from 'prep', the nearest roll of every Blocks look (both tables' stance
# bands) moved its joint that moved most 1.23 rad at most (an elbow), where the
# planner's IK for the hand-down looks swung the wrist roll about 3 rad and the
# shoulder 1.7-2.5 rad and leaned the robot over.
LOOK_NEAR_TRAVEL_RAD = 1.5
# rad: the reach model's assessments stop at the first passing look this near
LOOK_TRAVEL_ENOUGH_RAD = 0.8
# looks the reach model assesses at most for one choice (about 0.1-0.3 s each): an aimed
# look has up to 32 per arm (7 rungs at 4 rolls, 4 no-turn tries), and in the Blocks sim
# the first 12 by the hand's turn were all refused while a later one was near
LOOK_ASSESS_MAX = 40
# rad: the same for an arm that does not look: it stays, but for the planner's own rounding
LOOK_STAY_TRAVEL_RAD = 0.2
# rad: a near look keeps every arm joint at least this far inside its limits
LOOK_MIN_MARGIN_RAD = 0.05
# m: a look keeps the pinch point this far above the support at both ends of its way
LOOK_SUPPORT_CLEARANCE_M = 0.08
# m ahead of the pelvis: the least a looking hand's pinch point keeps while a hand holds
# something. SAFETY: with one hand loaded and the other 0.01 m ahead, beside the body, the
# split stack ran backwards in 3 of 4 Blocks sim runs and fell in one, without a warning of
# the balance guard; at 0.08 m the pelvis moved 4 cm at most (5 runs). Unmeasured on the
# real H1-2.
LOOK_LOADED_MIN_X_M = 0.05
# m: half the side of the object the looks frame whole (the Blocks task's 5 cm cubes);
# a larger object is cut sooner and found by a step further from it
LOOK_HALF_SIZE_M = 0.025
# s of robot time the sweep may take; a step that would start later is not taken
# (a step takes about 5-8 s: the planned move, the settle, a frame and the masks)
LOOK_SWEEP_MAX_SEC = 60.0
# the scene region (pelvis frame, m) whose most populated layer is the support under
# the sweep: ahead of the robot within the arms' reach, from 0.40 m below the pelvis
# to its height
SUPPORT_X_M = (0.25, 0.75)
SUPPORT_Y_M = (-0.40, 0.40)
SUPPORT_Z_M = (-0.40, 0.0)

# fraction of the image width and height a remembered point may lie outside the head
# image and still count as in view: half a 5 cm cube at 0.5 m is about 0.1 of the image
HEAD_VIEW_MARGIN = 0.10


def in_head_view(p_cam, k, width, height, margin=HEAD_VIEW_MARGIN, min_depth=DEPTH_MIN_M):
    """
    Return whether a point (x, y, z) in the camera's optical frame projects into its image.

    `k`: the 3x3 intrinsics as 9 numbers (CameraInfo.k); `width`, `height` in px.
    The image is widened by `margin` of its size on each side; a point nearer than
    `min_depth` (m, along the optical axis) or behind the camera is not in view.
    """
    x, y, z = (float(v) for v in p_cam)
    if z < min_depth:
        return False
    u = k[0] * x / z + k[2]
    v = k[4] * y / z + k[5]
    return (-margin * width <= u <= (1.0 + margin) * width
            and -margin * height <= v <= (1.0 + margin) * height)


@dataclass
class Found:
    """Hold a found target: its clouds, the camera that saw it and the memory entry."""

    # (N, 3) pelvis frame, m
    obj_cloud: np.ndarray
    # (M, 3) pelvis frame, m, or None
    scene: Optional[np.ndarray]
    # 'head', 'left_hand' or 'right_hand'
    camera: str
    # the arm whose camera saw it, None for the head
    arm: Optional[str]
    # target_memory.Entry written for it
    entry: object
    # the pelvis's world pose the clouds are expressed in (4x4), None when unknown
    seen_from: Optional[np.ndarray] = None


@dataclass
class Sighting:
    """Hold what one hand camera found of a target."""

    arm: str
    # (N, 3) pelvis frame, m: the target's masked points
    obj_cloud: np.ndarray
    # (M, 3) pelvis frame, m: every point of the frame
    scene: np.ndarray
    # px [x1, y1, x2, y2] on the hand image
    box: list
    # instances the box source returned
    instances: int
    # the pelvis's world pose the clouds are expressed in (4x4), None when unknown
    seen_from: Optional[np.ndarray] = None


def look_arms(requested, camera_arms):
    """
    Return the arms that look for a target: the requested one, else every arm with a camera.

    `requested`: 'left', 'right' or None; `camera_arms`: the arms whose hand has
    a camera and a look posture. A requested arm without one looks with none.
    """
    if requested is not None:
        return [requested] if requested in camera_arms else []
    return [a for a in ARMS if a in camera_arms]


def pick_sighting(sightings, hands):
    """
    Return the arm whose sighting is used: the only one, else the one whose hand is nearest.

    `sightings`: arm -> Sighting; `hands`: arm -> its grasp frame's (x, y, z),
    pelvis frame. Nearest is to the target's centroid. None without a sighting.
    """
    if not sightings:
        return None
    if len(sightings) == 1:
        return next(iter(sightings))

    def dist(arm):
        """Return the arm's hand distance [m] to its target's centroid (inf when unknown)."""
        hand = hands.get(arm)
        if hand is None:
            return float('inf')
        return float(np.linalg.norm(sightings[arm].obj_cloud.mean(axis=0) - np.asarray(hand)))

    return min(sightings, key=dist)


def nearest_index(points, ref):
    """Return the index of the point of `points` (None allowed) nearest `ref`, or None."""
    best, best_d = None, None
    for i, p in enumerate(points):
        if p is None:
            continue
        d = float(np.linalg.norm(np.asarray(p) - np.asarray(ref)))
        if best_d is None or d < best_d:
            best, best_d = i, d
    return best


def posture_pose(p):
    """Return a posture entry (x, y, z, qx, qy, qz, qw) as a geometry_msgs Pose."""
    return Pose(position=Point(x=float(p[0]), y=float(p[1]), z=float(p[2])),
                orientation=Quaternion(x=float(p[3]), y=float(p[4]), z=float(p[5]),
                                       w=float(p[6])))


class HandLook:
    """Look for a target with the hand cameras."""

    def find_target(self, obj, run, gh, arms, head, fresh_ok=False, fresh_last=False):
        """
        Find `obj` (_find_in_order); return (Found, None) or (None, why).

        SAFETY: an object the memory knows is never replaced by another of its name in the
        search that misses it: the reason then says where it was expected. Later searches
        go by the name alone until someone points at the object again.
        """
        known = self.known_object(obj)
        found, why = self._find_in_order(obj, run, gh, arms, head, fresh_ok, fresh_last)
        if (found is not None or known is None or gh.is_cancel_requested
                or run.remaining() <= 0.0 or self.arm_halt_reason() is not None):
            return found, why
        self.object_memory.doubt(obj)
        p = self.memory_point_in_pelvis(known)
        at = '' if p is None else f' at pelvis ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})'
        return None, (f'expected {obj!r}{at}, its place '
                      f'{self.robot_now() - known.stamp:.0f} s ago '
                      f'({known.source.replace("_", " ")}), and did not find it there; '
                      f'look there with the head or a hand camera and point at it again ({why})')

    def _find_in_order(self, obj, run, gh, arms, head, fresh_ok, fresh_last):
        """
        Find `obj` by the detection order; return (Found, None) or (None, why).

        `arms`: the arms whose hand cameras may look (hands that hold nothing);
        `head`: a callable returning the head camera's (obj_cloud, scene, error, seen_from,
        cut) (perception.head_sighting).
        The order: an object the memory says is held is refused at once; the head
        camera; with `fresh_ok`, a fresh memory entry (target_memory's fresh(): a
        Found whose obj_cloud is None and whose entry carries the top); when the
        memory hints where it is, a hand camera aimed there (aimed_look); then the
        sweep of hand looks over the table (hand_look). What is found is written to the memory
        (remember_seen). With `fresh_last`, when every camera failed, a fresh
        entry is the answer after all (the grasp's coarse target). Found.camera
        says which rule found it ('memory' for a fresh entry).
        """
        self.object_memory.note(obj)
        entry = self.object_memory.recall(obj)
        if entry is not None and entry.held_by is not None:
            if not self._hand_empty(entry.held_by):
                return None, (f'{obj!r} is held in the {entry.held_by} hand; release it '
                              'first (the memory says so)')
            self.get_logger().info(
                f'look: the {entry.held_by} gripper holds nothing now; {obj!r} is no '
                'longer held')
            self.object_memory.let_go(obj)
        obj_cloud, scene, err, seen_from, cut = head()
        if err is None:
            return Found(obj_cloud, scene, 'head', None, self.remember_seen(
                obj, obj_cloud, 'head', scene, seen_from, cut=bool(cut)), seen_from), None
        why = [f'head camera: {err}']
        if gh.is_cancel_requested or run.remaining() <= 0.0 or not self.robot.look_postures:
            return None, why[0]
        if fresh_ok:
            fresh, stale = self.object_memory.fresh(obj, self.robot_now(),
                                                    self.pelvis_in_world())
            if fresh is not None:
                self.get_logger().info(
                    f'look: {obj!r} from a fresh memory entry ({fresh.source}, '
                    f'{self.robot_now() - fresh.stamp:.0f} s ago); no look needed')
                return Found(None, None, 'memory', None, fresh), None
            why.append(f'memory not fresh: {stale}')
        hint, no_hint = self.object_memory.hint(obj, self.robot_now(), self.pelvis_in_world())
        sight, point_p = None, None
        if hint is not None:
            point_p = self.memory_point_in_pelvis(hint)
            if point_p is None:
                why.append(f'memory: TF {hint.frame} -> pelvis unavailable')
            else:
                self.get_logger().info(
                    f'look: {obj!r} is remembered at pelvis ({point_p[0]:.3f}, '
                    f'{point_p[1]:.3f}, {point_p[2]:.3f}) ({hint.source}, '
                    f'{self.robot_now() - hint.stamp:.0f} s ago); aiming a hand camera there')
                sight, reason = self.aimed_look(obj, point_p, arms, run, gh)
                if sight is None:
                    # where the memory places it and which way it is likely out of
                    # reach, so the caller can step (the memory keeps it)
                    from .place import reach_hint
                    side = 'left' if point_p[1] >= 0.0 else 'right'
                    why.append(f'aimed look: {reason} '
                               f'({reach_hint(point_p, side, what="remembered point")})')
        else:
            why.append(f'memory: {no_hint}')
        if sight is None:
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, '; '.join(why)
            sight, reason = self.hand_look(obj, arms, run, gh)
            if sight is None:
                why.append(reason)
                sight, reason = self.holding_look(obj, point_p, arms, run, gh)
                if reason is not None:
                    why.append(reason)
            if sight is None:
                if fresh_last:
                    fresh, _ = self.object_memory.fresh(obj, self.robot_now(),
                                                        self.pelvis_in_world())
                    if fresh is not None:
                        self.get_logger().warn(
                            f'look: no camera sees {obj!r} now ({"; ".join(why)}); '
                            f'using a fresh memory entry ({fresh.source}, '
                            f'{self.robot_now() - fresh.stamp:.0f} s ago) as its coarse '
                            'position')
                        return Found(None, None, 'memory', None, fresh), None
                return None, '; '.join(why)
        camera = f'{sight.arm}_hand'
        return Found(sight.obj_cloud, sight.scene, camera, sight.arm,
                     self.remember_seen(obj, sight.obj_cloud, camera, sight.scene,
                                        sight.seen_from), sight.seen_from), None

    def _hand_empty(self, arm):
        """Return whether `arm`'s Magpie gripper reads empty or open (False when unknown)."""
        from .grasp import grip_failure
        if self.robot.hand != 'magpie':
            return False
        aperture = self.gripper_aperture(arm)
        return aperture is not None and grip_failure(aperture) is not None

    def remember_seen(self, obj, obj_cloud, source, scene=None, seen_from=None,
                      by_name=None, doubted=False, stamp=None, cut=False):
        """
        Write `obj`'s cloud centroid and top-face centre to the memory, anchored; return the Entry.

        The top-face centre is place's (place.top_face_centre), so a fresh entry can
        stand in for the place target's detection. With the frame's `scene` cloud,
        the bottom found under the object (grasp.held_object_bottom) too, so a
        grasp from a fresh entry knows how tall what it holds is. `seen_from`: the
        pelvis's world pose the clouds are expressed in (None: the latest). `by_name`:
        whether the name alone picked the object (None: as in the entry it was looked for
        with); `doubted`: whether that name fitted several; `stamp`: s of robot time it was
        seen (None: now). `cut`: the picture's edge cut the object, so the cloud is a part of
        it; such a sighting is written only while the memory knows no whole one, else the
        whole one stays and is returned.
        """
        from .grasp import held_object_bottom
        from .place import top_face_centre
        old = (self.object_memory.known(obj, self.robot_now(), self.pelvis_in_world())
               if cut or by_name is None else None)
        if cut and old is not None and not old.cut:
            return old
        cloud = np.asarray(obj_cloud, dtype=float)
        c, top = cloud.mean(axis=0), top_face_centre(cloud)
        bottom = held_object_bottom(cloud, scene) if scene is not None else None
        corners = cloud_corners(cloud, None if bottom is None else bottom[2])
        pts = [c, top, *corners] + ([bottom] if bottom is not None else [])
        ws = [self.pelvis_point_in_world(p, seen_from) for p in pts]
        if all(w is not None for w in ws):
            anchored, frame = [_xyz(w) for w in ws], self.world_frame
        else:
            anchored, frame = [tuple(p) for p in pts], 'pelvis'
        if by_name is None:
            by_name = old is None or old.by_name
        return self.object_memory.remember(
            obj, anchored[0], frame, self.robot_now() if stamp is None else stamp, source,
            self.pelvis_in_world() if seen_from is None else seen_from[:3, 3],
            top=anchored[1], bottom=anchored[10] if bottom is not None else None,
            corners=anchored[2:10], by_name=by_name, doubted=doubted, cut=cut)

    def pelvis_point_in_world(self, p, seen_from=None):
        """
        Return the pelvis-frame point `p` as a Pose in the world frame, or None without its TF.

        `seen_from`: the pelvis's world pose `p` is expressed in (None: the latest).
        """
        if seen_from is None:
            return self._transform_pose(pose_at(p), 'pelvis', self.world_frame)
        return pose_at(seen_from[:3, :3] @ np.asarray(p, dtype=float) + seen_from[:3, 3])

    def pelvis_in_world(self):
        """Return the pelvis origin's (x, y, z) in the world frame, or None."""
        w = self._transform_pose(pose_at((0.0, 0.0, 0.0)), 'pelvis', self.world_frame)
        return None if w is None else (w.position.x, w.position.y, w.position.z)

    def head_may_see(self, obj):
        """
        Return (may_see, why): whether the head camera can plausibly see `obj` now.

        False only when the memory has a usable entry for it (hint()) and that point
        does not project into the head image (in_head_view): at a table the head
        sees over the blocks. Without an entry, the head's intrinsics or a TF, True.
        """
        entry, no_hint = self.object_memory.hint(obj, self.robot_now(), self.pelvis_in_world())
        if entry is None:
            return True, no_hint
        info = self.latest_caminfo()
        point_p = self.memory_point_in_pelvis(entry)
        if info is None or point_p is None or not info.header.frame_id:
            return True, 'no head intrinsics or TF to project the remembered point'
        cam = self._transform_pose(pose_at(point_p), 'pelvis', info.header.frame_id)
        if cam is None:
            return True, f'TF pelvis -> {info.header.frame_id} unavailable'
        p_cam = (cam.position.x, cam.position.y, cam.position.z)
        if in_head_view(p_cam, list(info.k), info.width, info.height):
            return True, 'the remembered point is in the head image'
        return False, (f'the remembered point (pelvis {point_p[0]:.2f}, {point_p[1]:.2f}, '
                       f'{point_p[2]:.2f}) lies outside the head image')

    def clear_head_view(self, obj, gh):
        """
        Move the arms to 'prep' (out of the head camera's view) when the head may see `obj`.

        Returns whether the arms may go on to the detection: True also when the
        prep is skipped because the head cannot see `obj` (head_may_see), so the
        hand look starts from where the arms are.
        """
        may_see, why = self.head_may_see(obj)
        if not may_see:
            self.get_logger().info(f"look: no 'prep' before detecting {obj!r}: {why}")
            return True
        return self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh)

    def memory_point_in_pelvis(self, entry, point=None):
        """Return a memory Entry's point (or `point`, in its frame) in the pelvis frame now."""
        point = entry.point if point is None else point
        if entry.frame == 'pelvis':
            return np.asarray(point, dtype=float)
        p = self._transform_pose(pose_at(point), entry.frame, 'pelvis')
        return None if p is None else np.array([p.position.x, p.position.y, p.position.z])

    def hand_look(self, obj, arms, run, gh, keep_closed=False):
        """
        Look for `obj` with a sweep of `arms`' hand cameras: (Sighting, None) or (None, why).

        The steps are the profile's sweep design for the support's height
        (look_aim.sweep_targets; the height from support_heights()), nearest first. Per
        step each looking arm takes the nearest look rank_looks finds among the rolls of
        LOOK_ROLLS_DEG (roll 0, the design's, first while near); while a hand holds something,
        an arm sits a step out that is beside the body (_clear_of_body) or has only far looks.
        Arms that do not look keep their pose (others_posture). The sweep stops at the first
        step that finds `obj` (every frame on the way refreshes the memory) and takes no step after
        LOOK_SWEEP_MAX_SEC. With several support heights, each one's
        steps in turn. Opens the looking hands first, so a caller that holds
        something passes only its free arm. With two cameras finding `obj`, the
        sighting of the hand nearest it is returned.
        """
        arms = [a for a in arms if a in self.robot.look_postures]
        if not arms or not self.robot.look_sweep_designs:
            return None, 'no hand camera to look with'
        cams = {a: self._camera_model(a) for a in arms}
        why = [f'{a}: {cams[a][1]}' for a in arms if cams[a][0] is None]
        cams = {a: c[0] for a, c in cams.items() if c[0] is not None}
        if not cams:
            return None, '; '.join(why)
        deadline = self.robot_now() + LOOK_SWEEP_MAX_SEC
        far_ok = self.far_looks_allowed()
        for support_z, source in self.support_heights():
            targets = sweep_targets(self.robot.look_sweep_designs, support_z,
                                    LOOK_HALF_SIZE_M, list(cams), self.robot.look_near_steps)
            for i, step in enumerate(targets, 1):
                if gh.is_cancel_requested or run.remaining() <= 0.0:
                    return None, 'canceled or timed out during the hand-camera sweep'
                if self.robot_now() > deadline:
                    why.append(f'the sweep stopped after {LOOK_SWEEP_MAX_SEC:.0f} s')
                    return None, '; '.join(why)
                chosen = {}
                for arm, (point, (pitch, yaw), depth, roll) in step.items():
                    T = cams[arm][0]
                    rolls = [roll] + [roll + math.radians(r) for r in LOOK_ROLLS_DEG if r]
                    cands = [(arm, aim_pose(point, look_rotation(pitch, yaw, r), depth, T),
                              ('sweep', i, round(math.degrees(r), 1)))
                             for r in rolls]
                    # the design's own pose decides: a roll that brings the hand ahead has
                    # not been tried with a loaded hand
                    if not self._clear_of_body(cands[:1]):
                        why.append(f'{arm}: sweep step {i} left out: beside the body while a '
                                   'hand holds something')
                        continue
                    # the step's design is for its own roll: it is assessed first and goes
                    # first while near
                    cands = self._clear_of_body(cands)
                    near, far = self.rank_looks(cands, support_z, in_order=True)
                    if not near and self.recenter(arm, gh):
                        near, far = self.rank_looks(cands, support_z, in_order=True)
                    near.sort(key=lambda c: (c[2][2] != cands[0][2][2], c[3].travel))
                    pick = near[0] if near else (far[0] if far and far_ok else None)
                    if pick is None:
                        why.append(f'{arm}: no near look for sweep step {i} '
                                   + (f'({len(far)} far, refused: a hand holds something)'
                                      if far else '(none is in reach)'))
                        continue
                    chosen[arm] = pick[1]
                    self._log_choice(f'sweep {i}/{len(targets)} {arm}', pick, bool(near))
                if not chosen:
                    continue
                where = ', '.join(f'{a} hand at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})'
                                  for a, p in chosen.items())
                sight, reason = self._look_from(
                    obj, list(chosen), f'look sweep {i}/{len(targets)}',
                    self.others_posture(chosen),
                    f'sweep step {i}/{len(targets)} for a support at pelvis z '
                    f'{support_z:.3f} ({source}; pelvis frame: {where})', run, gh,
                    keep_closed=keep_closed)
                if sight is not None:
                    return sight, None
                why.append(reason)
                if self.arm_halt_reason() is not None:
                    return None, '; '.join(why)
        return None, '; '.join(why)

    def holding_look(self, obj, point_p, arms, run, gh):
        """
        Look for `obj` with a hand that holds something: (Sighting|None, why|None).

        The last look of the detection order, for a target on the holding hand's side
        that the free hand cannot frame: each hand with a camera, not in `arms`, that
        the memory says holds an object looks with its gripper closed (near looks only,
        far_looks_allowed), aimed at `point_p` (pelvis frame, m) when the memory hints
        where `obj` is, else by the sweep. Returns (Sighting, None), (None, why), or
        (None, None) when no hand holds anything.
        """
        holders = [a for a in ARMS if a in self.robot.look_postures and a not in arms
                   and self.object_memory.held_by(a) is not None]
        if not holders or gh.is_cancel_requested or run.remaining() <= 0.0:
            return None, None
        self.get_logger().info(f'look: the {" and ".join(holders)} hand looks for {obj!r} '
                               'with what it holds')
        if point_p is not None:
            sight, why = self.aimed_look(obj, point_p, holders, run, gh, keep_closed=True)
        else:
            sight, why = self.hand_look(obj, holders, run, gh, keep_closed=True)
        return sight, None if sight is not None else f'holding hand: {why}'

    def recenter(self, arm, gh):
        """
        Move `arm` back to 'prep' when that move is near; return whether it moved.

        For when no look is near from where the hand is (a look before left it turned
        across the body): the looks are designed from 'prep'. The reach model must pass
        the move with no arm joint over LOOK_NEAR_TRAVEL_RAD; the other arm keeps its
        pose. Not when the hand is already within 3 cm and 0.1 rad of 'prep'.
        """
        hand = self.hand_poses().get(arm)
        prep = self.robot.prep_posture[arm]
        if hand is None or (math.dist(hand[:3], prep[:3]) < 0.03
                            and quat_geodesic(hand[3:], prep[3:]) < 0.1):
            return False
        r = self.reach_assess(self.robot.pinch_frames[arm],
                              [(posture_pose(prep), 'prep', AIM_REACH_TOL, False)], None, (0,))
        if r is None or r.why is not None or r.travel is None or r.travel > LOOK_NEAR_TRAVEL_RAD:
            return False
        self.get_logger().info(f'look: no near look from where the {arm} hand is; back to '
                               f"'prep' first (joint travel {r.travel:.2f} rad)")
        return self.goto_posture(f'{arm} back to prep', self.others_posture({arm: prep}),
                                 outer_gh=gh,
                                 travel_max=self.look_travel_max([arm]))

    def look_travel_max(self, arms):
        """
        Return the most (rad) a way to a look may move each arm, or None while no hand holds.

        SAFETY: the planner knows nothing of what a hand holds. The pose of a look can be near
        and the way to it still a detour that swings the arm: `arms`, which look, then keep to
        LOOK_NEAR_TRAVEL_RAD, and an arm that does not look stays where it is.
        """
        if self.far_looks_allowed():
            return None
        return {arm: LOOK_NEAR_TRAVEL_RAD if arm in arms else LOOK_STAY_TRAVEL_RAD
                for arm in ARMS}

    def far_looks_allowed(self):
        """Return whether a far (reconfiguring) look may go: no hand holds anything."""
        return all(self.object_memory.held_by(a) is None for a in ARMS)

    def _clear_of_body(self, cands):
        """
        Return the look candidates (arm, pose, rung) the balance allows.

        All while both hands are empty; while one holds something, those that keep the
        looking hand LOOK_LOADED_MIN_X_M or more ahead of the pelvis.
        """
        if self.far_looks_allowed():
            return cands
        return [c for c in cands if c[1][0] >= LOOK_LOADED_MIN_X_M]

    def hand_poses(self):
        """Return arm -> its pinch pose now (x, y, z, qx, qy, qz, qw), pelvis frame, or None."""
        out = {}
        for arm in ARMS:
            p = self.measured_frame_pose(self.robot.pinch_frames[arm])
            out[arm] = None if p is None else (
                p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y,
                p.orientation.z, p.orientation.w)
        return out

    def others_posture(self, looks):
        """
        Return a look's posture: `looks` (arm -> pose) for the looking arms, the others held.

        An arm that does not look keeps its pinch pose now, so a held object is not
        swung through the workspace and the arm does not reconfigure; 'prep' when its
        pose is not measured.
        """
        hands = self.hand_poses()
        return {a: looks[a] if a in looks else (hands[a] or self.robot.prep_posture[a])
                for a in ARMS}

    def rank_looks(self, cands, support_z, in_order=False):
        """
        Return (near, far) look candidates: [(arm, pose, rung, ReachResult)], nearest first.

        `cands`: (arm, pose, rung) tries; `support_z`: the support's height (pelvis frame,
        m). A try whose pinch point would end under LOOK_SUPPORT_CLEARANCE_M above the
        support is dropped. The reach model (golem_upper_ik's IK stepped from the
        measured joints) assesses the rest in order of
        the hand's turn from its pose now (with `in_order`, in the order given), at
        most LOOK_ASSESS_MAX, stopping at the first near one that moves no joint more
        than LOOK_TRAVEL_ENOUGH_RAD. Near: it passes, keeps LOOK_MIN_MARGIN_RAD inside
        the joint limits, moves no arm joint more than LOOK_NEAR_TRAVEL_RAD (its
        `travel`: the joint that moves most, which is what reconfigures the arm; a sum
        over joints would let many small motions hide one swing), and the hand starts
        above the clearance too. Far: the other
        tries it passes, by travel. A try it refuses is neither: the IK does not reach
        it. Without the reach model every try left is far, in the order given.
        """
        hands = self.hand_poses()
        floor = support_z + LOOK_SUPPORT_CLEARANCE_M
        cands = [c for c in cands if c[1][2] >= floor]

        def turn(c):
            """Return rad the hand turns from its pose now to candidate c's."""
            h = hands.get(c[0])
            return 0.0 if h is None else quat_geodesic(h[3:], c[1][3:])

        order = list(cands) if in_order else sorted(cands, key=turn)
        near, far = [], []
        for arm, pose, rung in order[:LOOK_ASSESS_MAX]:
            r = self.reach_assess(self.robot.pinch_frames[arm],
                                  [(posture_pose(pose), 'look', AIM_REACH_TOL, False)],
                                  None, (0,))
            if r is None:
                return [], [(a, p, g, None) for a, p, g in cands]
            if r.why is not None:
                continue
            h = hands.get(arm)
            if (r.margin is not None and r.margin >= LOOK_MIN_MARGIN_RAD
                    and r.travel is not None and r.travel <= LOOK_NEAR_TRAVEL_RAD
                    and (h is None or h[2] >= floor)):
                near.append((arm, pose, rung, r))
                if r.travel <= LOOK_TRAVEL_ENOUGH_RAD:
                    break
            else:
                far.append((arm, pose, rung, r))
        near.sort(key=lambda c: c[3].travel)
        far.sort(key=lambda c: c[3].travel if c[3].travel is not None else float('inf'))
        return near, far

    def _log_choice(self, what, pick, near):
        """Log the look chosen for `what`: its travel, margin and how it moves."""
        r = pick[3]
        if r is None:
            self.get_logger().info(f'look: {what} {pick[2]}: no reach model')
            return
        how = 'near' if near else 'far'
        self.get_logger().info(
            f'look: {what} {pick[2]}: joint travel '
            f'{"?" if r.travel is None else f"{r.travel:.2f}"} rad ({r.travel_joint}), '
            f'{"?" if r.margin is None else f"{r.margin:.3f}"} rad inside the limits; {how}')

    def support_heights(self):
        """
        Return the support heights the sweep tries: [(pelvis z m, where it comes from)].

        The lowest bottom the memory knows (the support seen under an object,
        target_memory.Entry.bottom: the lowest is the table, not a tower's top), else
        the head camera's scene (its most populated layer ahead of the robot,
        look_aim.support_height), else every one of the profile's look_support_z.
        """
        bottoms = []
        for entry in self.object_memory.with_bottom():
            b = self.memory_point_in_pelvis(entry, entry.bottom)
            if b is not None:
                bottoms.append((float(b[2]), entry.name))
        if bottoms:
            z, name = min(bottoms)
            return [(z, f'the support under {name!r}, remembered')]
        scene = self.scene_to_cloud(target_frame='pelvis')
        z = support_height(scene, SUPPORT_X_M, SUPPORT_Y_M, SUPPORT_Z_M)
        if z is not None:
            return [(z, 'the head camera\'s scene')]
        return [(z, 'assumed') for z in self.robot.look_support_z]

    def aimed_look(self, obj, point_p, arms, run, gh, keep_closed=False):
        """
        Look for `obj` with a hand camera aimed at `point_p`: (Sighting, None) or (None, why).

        `point_p`: where the memory places `obj`, (x, y, z) pelvis frame, m. The tries
        (look_aim.aimed_poses): each rung of the profile's aim ladder at every roll of
        LOOK_ROLLS_DEG, and the hand's pose now shifted without turning
        (look_from_pose), those that frame the point's cube whole, for the arm on the
        point's side, then the other. rank_looks orders them by the joint travel of
        their IK solution; the near ones go first, far ones
        only when no near one sees it and no hand holds anything. At most AIM_MAX_MOVES
        moves; the first that sees `obj` is returned. While a hand holds something the
        tries beside the body are left out (_clear_of_body).
        """
        arms = [a for a in arms if a in self.robot.look_postures]
        if not arms or not self.robot.look_aim_ladder:
            return None, 'no hand camera to look with'
        cams = {a: self._camera_model(a) for a in arms}
        why = [f'{a}: {cams[a][1]}' for a in arms if cams[a][0] is None]
        cams = {a: c[0] for a, c in cams.items() if c[0] is not None}
        tries = aimed_poses(point_p, LOOK_HALF_SIZE_M, self.robot.look_aim_ladder, cams,
                            LOOK_MIN_DEPTH_M, LOOK_ROLLS_DEG, self.hand_poses())
        if not tries:
            if cams:
                why.append('no aimed pose frames the remembered point whole in a hand image')
            return None, '; '.join(why)
        tries = self._clear_of_body(tries)
        if not tries:
            why.append('every aimed pose is beside the body, left out while a hand holds '
                       'something')
            return None, '; '.join(why)
        support_z = float(point_p[2]) - LOOK_HALF_SIZE_M
        near, far = self.rank_looks(tries, support_z)
        if not near and any([self.recenter(a, gh) for a in dict.fromkeys(t[0] for t in tries)]):
            near, far = self.rank_looks(tries, support_z)
        far_ok = self.far_looks_allowed()
        order = [(c, True) for c in near] + ([(c, False) for c in far] if far_ok else [])
        if not order:
            why.append(f'no near aimed look, and {len(far)} far one(s) refused: a hand holds '
                       'something' if far else 'no aimed look is in the arms\' reach')
            return None, '; '.join(why)
        for (arm, pose, rung, r), is_near in order[:AIM_MAX_MOVES]:
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during the aimed look'
            label = (f'aimed look {arm} {rung} '
                     f'({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})')
            self._log_choice(label, (arm, pose, rung, r), is_near)
            sight, reason = self._look_from(
                obj, [arm], label, self.others_posture({arm: pose}),
                f'the {arm} hand aimed at pelvis ({point_p[0]:.2f}, {point_p[1]:.2f}, '
                f'{point_p[2]:.2f})', run, gh, keep_closed=keep_closed)
            if sight is not None:
                return sight, None
            why.append(reason)
            if self.arm_halt_reason() is not None:
                break
        return None, '; '.join(why)

    def _camera_model(self, arm):
        """Return ((T_pinch_cam, k, (w, h)), None) of `arm`'s hand camera, or (None, why)."""
        frame = self.hand_frame(arm)
        if frame is None:
            return None, 'no hand-camera frame for its intrinsics'
        T = self._frame_transform(frame.frame_id, self.robot.pinch_frames[arm])
        if T is None:
            return None, f'TF {frame.frame_id} -> {self.robot.pinch_frames[arm]} unavailable'
        return (T, list(frame.info.k), (frame.info.width, frame.info.height)), None

    def _frame_transform(self, child, parent):
        """Return the 4x4 pose of TF frame `child` in `parent` (latest), or None."""
        o = self._transform_pose(Pose(orientation=Quaternion(w=1.0)), child, parent)
        return None if o is None else pose_to_matrix(o)

    def _look_from(self, obj, arms, name, posture, where, run, gh,
                   keep_closed=False):
        """
        Move to `posture` (`name` in the log) and look for `obj` with `arms`' cameras.

        SAFETY: the move is planned: only the planner knows what stands beside the object, such
        as the edge of the sink it lies in. Without a way there is no look from there, and the
        hands stay where they are. Only while the balance guard warns do hands go straight,
        inward (base.goto_posture).
        `keep_closed`: the looking hands hold something and
        do not open. Returns (Sighting, None) or (None, why naming `where` the hands
        looked from).
        """
        # Closed fingers swing into the hand camera's image and hide the near
        # half of what it sees, so a looking hand opens first; the caller looks
        # only with hands that hold nothing.
        # SAFETY: a hand that holds something never opens for a look (keep_closed):
        # opening it drops the object.
        for arm in ([] if keep_closed else arms):
            if not self.open_gripper(arm):
                return None, f'the {arm} gripper did not open for the look'
        if not self.goto_posture(name, posture, outer_gh=gh,
                                 travel_max=self.look_travel_max(arms)):
            # The look needs the camera above the workspace, not the exact
            # posture: the wrist yaw can pin at its limit a few cm short, and
            # the frame's own TF places what it sees. Only a halt stops it.
            halt = self.arm_halt_reason()
            if halt is not None or gh.is_cancel_requested:
                return None, f'the move to {name!r} failed: {halt or "canceled"}'
            if self._last_planning_failed:
                return None, f'no way to {name!r}: {self._last_plan_message}'
            self.get_logger().warn(
                f'look: {name!r} was not reached; looking from where the hand stopped')
        self.get_clock().sleep_for(RclpyDuration(seconds=LOOK_SETTLE_SEC))
        after = stamp_tuple(self.get_clock().now().to_msg())
        sightings, why = {}, []
        for arm in arms:
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out during the hand-camera look'
            frame = self._wait_frame(arm, after)
            if frame is None:
                why.append(f'{arm}: no hand-camera frame within {LOOK_FRAME_WAIT_SEC:.0f} s')
                continue
            sight, reason = self._sight(obj, arm, frame, after, gh)
            if sight is None:
                why.append(f'{arm}: {reason}')
            else:
                sightings[arm] = sight
            self._refresh_others(obj, arm, frame, after, gh)
        if not sightings:
            return None, (f'the {" and ".join(arms)} hand camera(s) did not find {obj!r} '
                          f'from {where}: {"; ".join(why)}')
        hands = {}
        for arm in sightings:
            pose = self.measured_frame_pose(self.robot.grasp_frames[arm])
            if pose is not None:
                hands[arm] = (pose.position.x, pose.position.y, pose.position.z)
        arm = pick_sighting(sightings, hands)
        if len(sightings) > 1:
            self.get_logger().info(
                f'look: both hand cameras see {obj!r}; the {arm} hand is nearer')
        return sightings[arm], None

    def _wait_frame(self, arm, after):
        """Return `arm`'s first hand frame stamped after `after`, waiting LOOK_FRAME_WAIT_SEC."""
        deadline = self.robot_now() + LOOK_FRAME_WAIT_SEC
        frame = self.hand_frame(arm, after=after)
        while frame is None and self.robot_now() < deadline:
            self.get_clock().sleep_for(RclpyDuration(seconds=0.1))
            frame = self.hand_frame(arm, after=after)
        return frame

    def _sight(self, obj, arm, frame, after, gh, ref=None, or_by_name=False):
        """
        Find `obj` in `arm`'s hand `frame`: (Sighting, None) or (None, why).

        Of several instances, the one nearest `ref` (pelvis frame; the hand when
        None). A box within EDGE_MARGIN_PX of the image's edge, or of either finger
        link's edge (look_aim.visible_u), is left out: the object may
        be cut there, and its top face with it (in the Blocks sim a cube cut by the
        fingers to a strip 0.06 of the depth wide put its top-face centre 4 cm off; one
        cut by the far link to 0.04 gave a 0-3 mm wide cloud that the grasp closed
        beside).
        """
        readings = self.servo_box_source.boxes(arm, obj, frame, after, gh, or_by_name)
        if not readings:
            return None, 'no box'
        if readings[0].stamp != frame.stamp:
            frame = self.hand_frame(arm, stamp=readings[0].stamp, after=after)
            if frame is None:
                return None, ('the box is for a frame no longer cached, or one captured '
                              'before the hand came to rest')
        left, right = visible_u(frame.info.k)
        finger_edges = (left + EDGE_MARGIN_PX, right - EDGE_MARGIN_PX)
        whole = [r for r in readings
                 if not cut_sides(r.box, frame.info.width, frame.info.height)
                 and min(r.box[0], r.box[2]) > finger_edges[0]
                 and max(r.box[0], r.box[2]) < finger_edges[1]]
        if not whole:
            return None, (f'{len(readings)} box(es), each cut by the image edge '
                          f'or the fingers ({[[round(v) for v in r.box] for r in readings]})')
        if ref is None:
            hand = self._transform_pose(pose_at((0.0, 0.0, 0.0)),
                                        self.robot.grasp_frames[arm], 'pelvis')
            ref = (np.zeros(3) if hand is None
                   else np.array([hand.position.x, hand.position.y, hand.position.z]))
        centres = [self._box_centre_pelvis(frame, r.box) for r in whole]
        idx = nearest_index(centres, ref)
        if idx is None:
            return None, f'{len(whole)} box(es), none with depth beyond {LOOK_MIN_DEPTH_M} m'
        box = whole[idx].box
        mask, why = self.segment_one(obj, box, frame.color, gh)
        if mask is None:
            return None, why
        mask_px = mask_array(mask)
        least = min_area_px(frame.info.k)
        if int(mask_px.sum()) < least:
            return None, (f'a mask of {int(mask_px.sum())} px, fewer than {least:.0f}: '
                          'the object is mostly hidden')
        own, why = own_pixels(frame, mask_px, LOOK_MIN_DEPTH_M, DEPTH_MAX_M, MIN_GRASP_POINTS)
        if own is None:
            return None, why
        now = self._pelvis_in_world()
        obj_cloud = self.frame_to_cloud(frame, own, 'pelvis', LOOK_MIN_DEPTH_M,
                                        latest_ok=False, now=now)
        if obj_cloud is None or len(obj_cloud) < MIN_GRASP_POINTS:
            return None, (f'the mask gave {0 if obj_cloud is None else len(obj_cloud)} points, '
                          f'fewer than {MIN_GRASP_POINTS}')
        why = None if whole[idx].by_name else self.misplaced(obj, obj_cloud, now)
        if why is not None:
            return None, why
        scene = self.frame_to_cloud(frame, None, 'pelvis', LOOK_MIN_DEPTH_M, latest_ok=False,
                                    now=now)
        c = obj_cloud.mean(axis=0)
        self.get_logger().info(
            f'look: the {arm} hand camera found {obj!r} ({len(readings)} instance(s), box '
            f'{[round(v) for v in box]}, mask {int(mask_px.sum())} px): {len(obj_cloud)} '
            f'object points around pelvis ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}), z '
            f'{obj_cloud[:, 2].min():.3f} to {obj_cloud[:, 2].max():.3f}, '
            f'{0 if scene is None else len(scene)} scene points; the frame stamped '
            f'{_stamp_text(frame.stamp)}, frames counted from {_stamp_text(after)}')
        return Sighting(arm, obj_cloud, scene, list(box), len(readings), now), None

    def _refresh_others(self, obj, arm, frame, after, gh):
        """
        Write to the memory every other known object `arm`'s hand `frame` shows whole.

        With the `memory_refresh` parameter, for the object names the memory knows
        (at most MEMORY_REFRESH_MAX, held ones left out), the same box source,
        mask and lift as the target's; each costs one box query and one mask.
        """
        if not bool(self.get_parameter('memory_refresh').value):
            return
        names = [n for n in self.object_memory.names()
                 if memory_key(n) != memory_key(obj)
                 and (self.object_memory.recall(n) is None
                      or self.object_memory.recall(n).held_by is None)]
        seen = []
        for name in names[:MEMORY_REFRESH_MAX]:
            if gh.is_cancel_requested:
                return
            e = self.object_memory.recall(name)
            ref = None if e is None else self.memory_point_in_pelvis(e)
            sight, _ = self._sight(name, arm, frame, after, gh, ref)
            if sight is not None:
                self.remember_seen(name, sight.obj_cloud, f'{arm}_hand', sight.scene,
                                   sight.seen_from)
                seen.append(name)
        if seen:
            self.get_logger().info(f'look: the {arm} hand camera also saw {seen}; remembered')

    def _box_centre_pelvis(self, frame, box):
        """Return the median pelvis-frame point of a box's central quarter on a frame, or None."""
        mask = box_quarter_mask(frame.depth.shape, box)
        if mask is None:
            return None
        pts = self.frame_to_cloud(frame, mask, 'pelvis', LOOK_MIN_DEPTH_M, latest_ok=False)
        return None if pts is None or len(pts) == 0 else np.median(pts, axis=0)


def picked_by(entry):
    """Return the result's note on a memory Entry that nobody pointed at, else ''."""
    return ' by its name only' if entry.by_name else ''


def _stamp_text(stamp):
    """Return a (sec, nanosec) stamp as 'sec.nanosec' text, or 'any' for None."""
    return 'any' if stamp is None else f'{stamp[0]}.{stamp[1]:09d}'


def _xyz(pose):
    """Return a Pose's position as (x, y, z)."""
    return (pose.position.x, pose.position.y, pose.position.z)
