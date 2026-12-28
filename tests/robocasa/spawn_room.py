"""Measure the free space round a robot at its start, for the tests that spawn one.

Its motors are off until the first command, then the arms move to their start-up postures while
the band still holds the robot: start_poses returns the postures it passes through, and
start_gap the least distance to the scene in all of them.
"""
import mujoco
import numpy as np

from robosuite_common import ROBOT_PREFIXES

# Slots in sim_names.ROS_MOTOR_ORDER (H1-2): 12 torso, 13-19 left arm, 20-26 right arm, each arm
# shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw.
H12_TORSO, H12_ARMS = 12, (13, 20)
# Slots in g1/sim_names.BODY_JOINTS: 12-14 the waist (yaw, roll, pitch), 15-21 the left arm,
# 22-28 the right, each arm in the same order.
G1_WAIST_PITCH, G1_ARMS = 14, (15, 22)
# The poses (rad) the unpowered arms pass through under the band, as (shoulder pitch,
# shoulder yaw outward, elbow, wrist pitch): where they come to rest, and the far end of
# their first swing. Measured over 30 s limp in the Blank task and in a kitchen (the same
# to the milliradian): the forearms drop from pointing forward, the elbows swinging to
# 1.95 rad and resting at 1.31, the shoulders pitching to -0.37, the wrists to -0.59; the
# waist stays within 0.08 rad.
G1_LIMP_ARM_POSES = ((-0.06, 0.07, 1.31, -0.10), (-0.37, 0.07, 1.95, -0.59))
G1_LIMP_WAIST_PITCH = (0.08, -0.07)   # rad, with each arm pose above
# The arm postures (rad, left arm then right) golem_control's upper_control_node moves through at
# start: golem_control/config/<robot>/robot.yaml's startup_sequence and named_configs
# (tests/docker/test_sim_startup_poses.py keeps them equal).
H12_STARTUP_ARM_STAGES = (
    ("init_1", (0.0, 0.35, 0.0, 1.3, 0.0, 0.0, 0.0, 0.0, -0.35, 0.0, 1.3, 0.0, 0.0, 0.0)),
    ("init_2", (0.7, 0.35, 0.0, 1.3, 0.0, 0.0, 0.0, 0.7, -0.35, 0.0, 1.3, 0.0, 0.0, 0.0)),
    ("init_3", (0.7, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7, -0.35, 0.0, 0.0, 0.0, 0.0, 0.0)),
    ("home", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
)
G1_STARTUP_ARM_STAGES = (
    ("home", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
)
# Points checked along each start-up arm move, its end included: the arms sweep between stages.
STARTUP_STEPS = 4


def h12_limp_poses(model, motor_qpos, spawn):
    """Return the poses the unpowered upper body sags into, as (qpos indices, values) pairs.

    The spawn clearance must hold in them too, since every motor is off until
    the first command. Measured in RoboCasa: the torso twists up to ~0.7 rad
    either way, the shoulders pitch back ~0.25 rad, the elbows bend ~0.45 rad
    and the wrists drop onto their pitch stops, swinging the grippers forward.
    """
    poses = []
    for twist in (0.75, -0.75):
        q = np.array(spawn, dtype=float)
        q[H12_TORSO] = twist
        for base in H12_ARMS:
            q[base + 0] = 0.25    # shoulder pitch (rad, + is backward)
            q[base + 2] = -0.2    # shoulder yaw
            q[base + 3] = 0.45    # elbow
            wrist_pitch = int(np.flatnonzero(model.jnt_qposadr == motor_qpos[base + 5])[0])
            q[base + 5] = model.jnt_range[wrist_pitch, 0]
        poses.append((motor_qpos, q))
    return poses


def g1_limp_poses(motor_qpos, spawn):
    """Return the poses the unpowered upper body sags into, as (qpos indices, values) pairs.

    The spawn clearance must hold in them too, since every motor is off until the first
    command (G1_LIMP_ARM_POSES).
    """
    poses = []
    for (pitch, yaw, elbow, wrist), waist in zip(G1_LIMP_ARM_POSES, G1_LIMP_WAIST_PITCH):
        q = np.array(spawn, dtype=float)
        q[G1_WAIST_PITCH] = waist
        for base, side in zip(G1_ARMS, (1.0, -1.0)):   # the right arm's yaw mirrors the left's
            q[base + 0] = pitch
            q[base + 2] = side * yaw
            q[base + 3] = elbow
            q[base + 5] = wrist
        poses.append((motor_qpos, q))
    return poses


def startup_arm_poses(motor_qpos, spawn, stages, first_arm_slot, steps=STARTUP_STEPS):
    """Return the poses of the controller's start-up arm moves from the spawn pose.

    spawn is the body motors' spawn pose (rad) and motor_qpos their qpos indices. stages is
    ((name, 14 arm angles rad), ...), golem_control's startup_sequence in order; the 14 arm
    motors start at slot first_arm_slot. Each move is sampled at steps points, its end
    included. Returns (qpos indices, values) pairs.
    """
    poses = []
    prev = np.asarray(spawn, dtype=float)
    for _, arms in stages:
        target = prev.copy()
        target[first_arm_slot:first_arm_slot + 14] = arms
        for a in np.linspace(0.0, 1.0, steps + 1)[1:]:
            poses.append((motor_qpos, (1.0 - a) * prev + a * target))
        prev = target
    return poses


def start_poses(robot, model, motor_qpos, spawn):
    """Return every pose the robot ('h12' or 'g1') passes through at its start, the spawn pose first, as (qpos indices, values)."""
    if robot == 'h12':
        moves = h12_limp_poses(model, motor_qpos, spawn) + startup_arm_poses(
            motor_qpos, spawn, H12_STARTUP_ARM_STAGES, H12_ARMS[0])
    else:
        moves = g1_limp_poses(motor_qpos, spawn) + startup_arm_poses(
            motor_qpos, spawn, G1_STARTUP_ARM_STAGES, G1_ARMS[0])
    return [(motor_qpos, np.array(spawn, dtype=float)), *moves]


def start_gap(robot, model, data, motor_qpos, margin):
    """Return the least robot_env_gap (m, capped at margin) over start_poses; data ends as it was."""
    spawn = data.qpos[motor_qpos].copy()
    gap = margin
    for index, values in start_poses(robot, model, motor_qpos, spawn):
        data.qpos[index] = values
        mujoco.mj_forward(model, data)
        gap = min(gap, robot_env_gap(model, data, margin))
    data.qpos[motor_qpos] = spawn
    mujoco.mj_forward(model, data)
    return gap


def robot_env_contacts(model, data, prefixes=ROBOT_PREFIXES):
    """Return the current contacts in which a robot geom penetrates (dist < 0) an environment geom.

    Self-contacts are skipped. The floor never shows at a spawn, as place_robot_clear keeps the
    robot above it.
    """
    out = []
    for i in range(data.ncon):
        c = data.contact[i]
        if c.dist >= 0:
            continue
        b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1]) or ""
        b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2]) or ""
        if b1.startswith(prefixes) == b2.startswith(prefixes):
            continue
        out.append(c)
    return out


def robot_env_gap(model, data, margin, prefixes=ROBOT_PREFIXES, floor_prefix="floor"):
    """Return the smallest distance (m) from a robot geom to a non-floor environment geom.

    Capped at margin, negative when they overlap. One collision pass with the
    robot geoms' contact margin raised to margin finds every pair closer than
    that; mj_geomDistance then measures each pair, since contact distances
    under an inflated margin are unreliable (box-box can report tens of cm of
    false penetration). Floors (bodies or geoms named floor*) are skipped: the
    feet always stand within a few cm of them. Only geoms that collide
    (contype/conaffinity) are seen. The kinematics must be current; the
    contacts are recomputed with the model's own margins before returning.
    """
    bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in model.geom_bodyid]
    geoms = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
    robot = np.array([b.startswith(prefixes) for b in bodies])
    floor = np.array([b.startswith(floor_prefix) or g.startswith(floor_prefix)
                      for b, g in zip(bodies, geoms)])
    saved = model.geom_margin.copy()
    saved_flags = model.opt.disableflags
    try:
        model.geom_margin[robot] = np.maximum(saved[robot], margin)
        # The midphase culls pairs in multi-geom bodies by bounding volumes that
        # ignore the inflated margin, which would drop near pairs.
        model.opt.disableflags = saved_flags | mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        mujoco.mj_collision(model, data)
        pairs = set()
        for i in range(data.ncon):
            g1, g2 = int(data.contact[i].geom1), int(data.contact[i].geom2)
            if robot[g1] != robot[g2] and not (floor[g1] or floor[g2]):
                pairs.add((g1, g2))
        fromto = np.zeros(6)
        gap = min([margin] + [mujoco.mj_geomDistance(model, data, g1, g2, margin, fromto)
                              for g1, g2 in pairs])
    finally:
        model.geom_margin[:] = saved
        model.opt.disableflags = saved_flags
        mujoco.mj_collision(model, data)
    return gap
