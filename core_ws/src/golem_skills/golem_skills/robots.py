"""
Hold what the manipulation skills need to know about each robot they drive.

The skills node's `robot` parameter (default 'h12') picks one RobotProfile from
ROBOTS, once at start-up. Everything robot-specific the grasp and place
skills read comes from it; the rest of the package is the same for every robot.

This module imports no ROS package.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# the arms a goal may name, and the keys of every per-arm table below
ARMS = ('left', 'right')


@dataclass(frozen=True)
class ToolFrame:
    """A frame the skills define, fixed on a frame the robot's model has: a pose in it."""

    # frame it is fixed to
    parent: str
    # m, its origin in `parent`
    xyz: tuple
    # its rotation in `parent`, a 3x3 matrix by rows (columns: its x, y, z axes)
    rot: tuple

    def matrix(self):
        """Return its 4x4 pose in `parent`."""
        T = np.eye(4)
        T[:3, :3] = np.asarray(self.rot, dtype=float)
        T[:3, 3] = np.asarray(self.xyz, dtype=float)
        return T


@dataclass(frozen=True)
class RobotProfile:
    """Name what the grasp and place skills drive on one robot."""

    # golem_upper_ik's robot name, also the node's `robot` parameter value
    name: str
    # arm -> frame the grasp poses are for: the GraspGenX gripper-base
    # convention (+Z the approach, +X the finger-closing axis, the finger
    # contact point grasp_synthesis.common.GRIPPER_BASE_TO_CONTACT_M along +Z)
    grasp_frames: dict
    # arm -> pinch-point frame, at the finger contact point: the arm's grasp
    # frame in golem_upper_ik's config/<robot>/robot.yaml (grasp_frames), the
    # frame /grasp_frame_target drives. The grasp's lift drives it.
    pinch_frames: dict
    # arm -> pinch-frame pose (x, y, z m, qx, qy, qz, qw; pelvis frame) the
    # arms go to before the head camera looks: out of its view
    prep_posture: dict
    # arm a staged synthesis method grasps with -> the posture it starts from
    # (arm -> pinch-frame pose, as prep_posture)
    staging_postures: dict
    # gripper_name the graspgen service plans for; None: no GraspGenX model
    graspgen_gripper: Optional[str]
    # the hand the grasp closes, one of hands.HANDS
    hand: str
    # whether each hand carries a camera, which goal.visual_servo needs
    hand_cameras: bool
    # (the left shoulder's x, y, z, and how far from it the centre of a graspable object can be),
    # m, pelvis frame: the stretched arm from shoulder to pinch point, plus the lean. A grasp
    # of something farther off is refused before the arm moves. None: not checked
    grasp_reach: Optional[tuple] = None
    # frame name -> ToolFrame, for grasp frames neither the robot's URDF nor
    # golem_upper_ik has: SkillsBase broadcasts them as static TF
    tool_frames: dict = field(default_factory=dict)
    # arm -> its hand camera's RealSense namespace, under which the driver (and
    # the sim) publish color/image_rect_raw/compressed,
    # aligned_depth_to_color/image_raw/compressedDepth and color/camera_info;
    # empty without hand cameras
    hand_camera_ns: dict = field(default_factory=dict)
    # arm -> pinch-frame pose (as prep_posture) pointing the hand straight down, whose
    # orientation place's verification look keeps; its keys are the arms whose hand
    # camera looks (skills/hand_look.py); empty without hand cameras
    look_postures: dict = field(default_factory=dict)
    # the aimed look's rungs, tried in order (look_aim.aimed_poses): (pitch deg below
    # horizontal, yaw deg toward the midline, depth m from the camera to the point)
    look_aim_ladder: tuple = ()
    # the sweep's designs (look_aim.sweep_design): (support z m pelvis frame, aim xs m,
    # aim y m out to the arm's side, pitch deg, yaw deg toward the midline, depth m)
    look_sweep_designs: tuple = ()
    # the sweep's steps at the table's near edge, before the design's
    # (look_aim.sweep_targets): (aim x m, aim y m out to the arm's side, negative
    # across the midline, pitch deg, inward yaw deg, depth m, roll deg of the left arm)
    look_near_steps: tuple = ()
    # m, pelvis frame: the support heights the sweep tries in turn when no memory
    # entry and no scene tells the support's height
    look_support_z: tuple = ()
    # (m back, m out to the reaching arm's side, deg turned toward that side): how far the
    # standing pelvis moves when one arm reaches out over a table, which the grasp's reach
    # check allows for (skills/grasp.py, leaned); () for none
    reach_lean: tuple = ()
    # m the arm reaches past the line shoulder - elbow - wrist - pinch point, and m the empty
    # hand reaches from its pinch point, fingers open: what must stay clear when the base walks
    # (step_way.arm_balls)
    arm_size: float = 0.07
    hand_size: float = 0.11
    # arm -> pinch-frame pose (as prep_posture) with both arms drawn in to the body for a narrow
    # way (skills/tuck_arms.py); None: the robot has none
    tuck_posture: Optional[dict] = None
    # the same form: the hands level a little farther apart, from where they come back to
    # tuck_posture with the elbows in
    tuck_unwind: Optional[dict] = None
    # m, pelvis frame: how far out to its side an elbow is in tuck_posture, and how far ahead the
    # chest reaches behind the hands there
    tuck_elbow_y: float = 0.0
    tuck_chest_x: float = 0.0


# The postures are the pinch frames' poses at golem_upper_ik's named
# configurations of the same name (its config/<robot>/robot.yaml), by forward
# kinematics on golem_upper_ik's model of the robot with the torso or waist at
# its hold (0 rad), rounded to 0.1 mm and 1e-4.
# H1-2 'prep': init_3 with the elbows bent, the grasp frames level and raised.
H12_PREP = {
    'left': (0.2498, 0.2810, 0.1802, 0.1638, 0.0037, -0.0282, 0.9861),
    'right': (0.2498, -0.2810, 0.1802, -0.1638, 0.0037, 0.0282, 0.9861),
}

# H1-2 'tucked': the hands level before the chest, 0.28 m between the pinch points. Of the postures
# that keep every joint 0.2 rad inside its limits one with which Nav2's outline is no wider and no
# longer than the body's own, by the model; to the torso the arms keep what they keep at 'home'.
H12_TUCK = {
    'left': (0.3379, 0.1392, 0.1761, 0.0274, -0.0712, -0.1857, 0.9796),
    'right': (0.3379, -0.1392, 0.1761, -0.0274, -0.0712, 0.1857, 0.9796),
}
# The arm controllers take hand poses only, and the turn of the elbow about the line from the
# shoulder to the hand drifts with every move. Searched on golem_control's own goal search so that
# the way here and back undoes it: elbows up to 20 cm out end within 3 cm, after a second time
# within 1.5 cm. No joint comes within 0.25 rad of its limit.
H12_TUCK_UNWIND = {
    'left': (0.2308, 0.2645, 0.2038, 0.0292, -0.1055, -0.2773, 0.9545),
    'right': (0.2308, -0.2645, 0.2038, -0.0292, -0.1055, 0.2773, 0.9545),
}

# The H1-2's hand-camera looks (look_aim.py), designed offline on golem_upper_ik's IK
# model from 'prep' (reach_model.ReachModel) and the RoboCasa hand camera's model
# (the 5 cm Blocks cubes in two rows 0.10 m apart, columns at 0 and +/-0.20 m, the
# robot 0.17-0.27 m from a 0.75 m table's edge and 0.28-0.40 m from a 0.85 m one's,
# up to 0.06 m sideways and 10 deg of yaw off). Unmeasured on the real H1-2.
# Aimed: every block at every one of those stances (702) is framed whole by a rung
# whose pose the IK reaches from 'prep' with the arm's joints 0.05 rad or more inside
# their limits; the rungs go by how many they serve at 0.85 m. The last, turned 60 deg,
# reaches across the body: the free hand's view of the near row's far column while the
# other hand holds.
H12_LOOK_AIM_LADDER = ((45, 45, 0.32), (30, 30, 0.36), (75, 20, 0.26), (60, 45, 0.26),
                       (60, 45, 0.32), (45, 20, 0.26), (30, 60, 0.40))
# Sweep: three steps, both hands at once, pitched and turned toward the midline to see
# both rows past the fingers; at 0.85 m (support 0.13 m below the pelvis) it frames
# 373 of the 378 block-stances above whole (look_aim.cube_box), at 0.75 m (0.23 m
# below) 319 of 324, the misses at the band's edges; every pose reached from 'prep'
# 0.10 rad or more inside the joint limits.
# Near steps, before the sweep's design: each hand out to its side and pitched 35-40 deg
# below horizontal, 0.42-0.48 m from the aim point, so the table's near edge falls in the
# band the fingers leave. Designed offline (0.85 m table, the pelvis 0.21-0.27 m from
# the edge, yaw +/-8 deg, 0.04 m sideways) with lmg_deploy's arm guard model: the first two
# frame every near-row block whole with both hands looking; with the third and fourth
# (across the midline, one hand only) the free hand frames every near-row block while the
# other holds at its staging pose. From 'prep' and from step to step no pair the guard
# watches comes within 50 mm; the joints stay 0.10 rad inside the policy's limits and
# move at most 1.3 rad. A shorter look puts the wrist against the pelvis, where the guard
# stops the arms. Unmeasured on the real H1-2.
H12_LOOK_NEAR_STEPS = ((0.34, 0.06, 35.0, 40.0, 0.45, 0.0),
                       (0.32, 0.18, 40.0, 20.0, 0.45, 0.0),
                       (0.32, -0.14, 35.0, 75.0, 0.42, 0.0),
                       (0.34, -0.18, 35.0, 75.0, 0.48, 0.0))
H12_LOOK_SWEEP = ((-0.232, (0.26, 0.38, 0.50), 0.15, 45.0, 30.0, 0.48),
                  (-0.132, (0.38, 0.50, 0.62), 0.20, 35.0, 30.0, 0.48))

H12 = RobotProfile(
    name='h12',
    # URDF frames of the Magpie grippers
    grasp_frames={'left': 'left_graspgenx_frame', 'right': 'right_graspgenx_frame'},
    pinch_frames={'left': 'left_grasp_frame', 'right': 'right_grasp_frame'},
    prep_posture=H12_PREP,
    tuck_posture=H12_TUCK,
    tuck_unwind=H12_TUCK_UNWIND,
    tuck_elbow_y=0.238,
    tuck_chest_x=0.10,
    # 'staging_left' and 'staging_right': the grasping arm above the workspace
    # for a steep top-down approach, the other arm at 'prep'. Their wrist yaw
    # sits 6.8 mrad inside golem_upper_ik's clip, and each side's own measured
    # stop places it, so the two are not mirror images.
    staging_postures={
        'left': {'left': (0.3028, 0.1830, 0.0567, -0.0294, 0.6422, -0.0361, 0.7651),
                 'right': H12_PREP['right']},
        'right': {'left': H12_PREP['left'],
                  'right': (0.3028, -0.1807, 0.0569, 0.0327, 0.6421, 0.0400, 0.7649)},
    },
    graspgen_gripper='magpie',
    # the arm is .87 m long; the farthest object grasped in 80 simulated tries was .95 m off
    grasp_reach=((0.0, 0.148, 0.423), 1.0),
    hand='magpie',
    hand_cameras=True,
    hand_camera_ns={'left': '/realsense/left_hand', 'right': '/realsense/right_hand'},
    # The hand straight down, 0.22 m ahead of the pelvis and 0.10 m above it, over its
    # own column: the orientation place's verification look keeps (place.verify_pose);
    # its keys are the arms that look. Reached in the RoboCasa Blocks sim.
    look_postures={
        'left': (0.2200, 0.2000, 0.1000, -0.0020, 0.7072, -0.0030, 0.7070),
        'right': (0.2200, -0.2000, 0.1000, 0.0020, 0.7072, 0.0030, 0.7070)},
    look_aim_ladder=H12_LOOK_AIM_LADDER,
    look_sweep_designs=H12_LOOK_SWEEP,
    look_near_steps=H12_LOOK_NEAR_STEPS,
    # the Blocks tables' tops, 0.85 m and 0.75 m, under the standing pelvis (0.98 m)
    look_support_z=(-0.132, -0.232),
    # Measured in the RoboCasa Blocks sim with ALMI standing (ground truth, from the
    # staging posture to the contact): the right arm reaching the far middle block moved
    # the pelvis 3.6 cm back, 6.2 cm to the right and turned it 7.6 deg clockwise; the
    # near middle 4.7 / 6.5 cm and 5.6 deg. Unmeasured on the real H1-2.
    reach_lean=(0.04, 0.065, 6.5),
)

# m from a grasp frame's origin to its finger contact point along its +Z: the
# GraspGenX convention's (grasp_synthesis.common.GRIPPER_BASE_TO_CONTACT_M, the
# Magpie's), which every synthesis method plans with. This module imports no ROS
# package, so the value is repeated here; test_robots checks the two agree.
CONVENTION_CONTACT_M = 0.1146


def _convention_frame(arm):
    """
    Return `arm`'s GraspGenX-convention frame on a pinch frame with the convention's axes.

    The G1's pinch frames (golem_upper_ik's grasp frames on the Dex3-1 palms)
    already have the convention's axes: +Z the palm face's normal (the
    approach), +X the closing direction. The convention frame sits
    CONVENTION_CONTACT_M behind the pinch point along +Z.
    """
    return ToolFrame(f'{arm}_grasp_frame', (0.0, 0.0, -CONVENTION_CONTACT_M),
                     ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))


# G1 'home': forearms forward, the pinch points about 0.32 m in front of the
# pelvis at waist height; its start-up posture.
G1_HOME = {
    'left': (0.3213, 0.1116, 0.0952, 0.7071, 0.0, -0.0001, 0.7071),
    'right': (0.3213, -0.1116, 0.0952, 0.7071, 0.0, -0.0001, -0.7071),
}

G1 = RobotProfile(
    name='g1',
    # the GraspGenX-convention frames on the pinch frames: neither the G1's
    # URDF nor golem_upper_ik has them
    grasp_frames={arm: f'{arm}_dex3_grasp_frame' for arm in ARMS},
    # golem_upper_ik's grasp frames on the Dex3-1 palms, which the G1's URDF
    # lacks: SkillsBase broadcasts them from golem_upper_ik's profile
    pinch_frames={arm: f'{arm}_grasp_frame' for arm in ARMS},
    # the G1 has no 'prep' or staging posture; 'home' holds the hands in
    # front of the pelvis
    prep_posture=G1_HOME,
    staging_postures={arm: G1_HOME for arm in ARMS},
    # GraspGenX has no Dex3-1 model, and the G1 no hand cameras
    graspgen_gripper=None,
    hand='dex3',
    hand_cameras=False,
    tool_frames={f'{arm}_dex3_grasp_frame': _convention_frame(arm) for arm in ARMS},
    arm_size=0.09,
    hand_size=0.13,
)

ROBOTS = {p.name: p for p in (H12, G1)}

DEFAULT_ROBOT = 'h12'


def robot_profile(name):
    """Return the RobotProfile named `name`; raise ValueError for an unknown robot."""
    key = str(name).strip().lower()
    if key not in ROBOTS:
        raise ValueError(f'unknown robot {name!r}; golem_skills drives {sorted(ROBOTS)}')
    return ROBOTS[key]


# FAST-LIO's odometry origin (camera_init -> body -> pelvis): the skills'
# anchor frame, which cancels the pelvis's drift over the floor. 'map'
# (slam_toolbox) would be globally consistent but jumps on loop closure.
SLAM_FRAME = 'camera_init'


def arm_of(profile, frame):
    """Return the arm whose grasp or pinch frame `frame` is, or None."""
    for arm in ARMS:
        if frame in (profile.grasp_frames[arm], profile.pinch_frames[arm]):
            return arm
    return None
