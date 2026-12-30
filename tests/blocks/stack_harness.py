"""Run block-stacking sequences through /skill/grasp and /skill/place and score them from ground truth (ros container).

    python3 stack_harness.py run --out DIR [--sequences a,b | --group G] [--runs N] [--step-timeout S] [--visual-servo] [--no-stance]
    python3 stack_harness.py list
    python3 stack_harness.py names [--sequences a,b | --group G]
    python3 stack_harness.py gather --out DIR
    python3 stack_harness.py engage --out DIR

  engage  wait for the sim to log the elastic band's release (DIR/sim.log), calling
          /control/confirm_engage once a second until the leg node accepts it
          (tests/g1/test_sim_nav.SimDriver.wait_band_released); exit 1 on a timeout or
          a refused launch (DIR/launch.log).
  list    print the sequences in sequences.json.
  names   print the selected sequences' names, one a line.
  gather  summarise the runs of one-run bringups (DIR/*/blocks/runs/*.json) into
          DIR/blocks/summary.json and report.md; exit as run does.
  run     for each sequence and run: open both grippers, /sim/reset_objects, wait for
          the blocks at rest at their start poses and the robot standing, send each
          step's skill goal, wait SETTLE_S of sim time, score the tower and classify a
          failure. Writes DIR/runs/<sequence>-<n>.json, DIR/summary.json and
          DIR/report.md; exits 0 when at least PASS_RATE of the runs pass. A grasp step's
          "visual_servo": true, or --visual-servo for every grasp of the run, asks
          SkillGrasp for the hand-camera servo; each record and the report say which.
          Once the run's first stance is reached (the arms at the skills' 'prep') the
          record notes which blocks lie fully inside the head camera's image and each
          block's centre pixel in all three cameras ("head_view", "camera_views", from
          their camera_info, TF and ground truth).
          Without --sequences the run set is --group's sequences (default "default").
          The stance phase (off with --no-stance): before a sequence's first step, and
          before any step carrying its own "stance", the harness steps the robot with
          /skill/step until its ground-truth pelvis is inside the sequence's stance band
          (edge distance to the table's near edge between edge_min and edge_max, y within
          y_tol of y, yaw within yaw_tol of yaw), at most MAX_STANCE_STEPS goals
          (reach_stance has the order); the test side plays a caller with perfect
          knowledge of the pose here. A stance not reached (a REFUSED step included) fails the run as
          "stance" and runs none of its skill steps, unless it is marginal (within
          STANCE_MARGIN beyond the band's far limit or of its y, STANCE_NEAR_MARGIN inside
          its near limit, yaw inside): then the sequence runs and the record says "stance_marginal". A "step" step counts as done when it
          ends within STEP_DONE_TOL of its target by ground truth, whatever its outcome.

Ground truth comes from /sim/ground_truth, the sim's opt-in experiment surface
(GOLEM_SIM_EXPERIMENT=1, test side only); the robot stack never reads it. Durations
and settling waits are on sim time ("t" of /sim/ground_truth); the wall-clock guards
(WALL_GUARD) only fire when the sim stalls.

A run passes when every block of the expected tower rests on the one below it at the
end: its centre within half a side horizontally of the lower block's centre, its
height within STACK_TOL_Z of the stacked height, tilted under MAX_BLOCK_TILT_DEG from
resting on a face, and still (moved under STILL_TOL over the last STILL_S).
A failed run gets the first failure class (FAILURE_CLASSES) found in step order; see
classify_run.

Measurements per skill call (each record's "steps"): result success/message, wall and
sim duration; for a grasp, the target's pose in the arm's pinch frame right after the
goal returns (TF pelvis -> <arm>_grasp_frame, golem_skills.robots H12.pinch_frames,
with the ground-truth pelvis) and whether it left the table; for a place, the release
instant (the gripper opening on /<arm>/gripper/state by RELEASE_OPEN_MM, else the held
block starting to fall), the horizontal offset of the held block's centre from the
target's and the vertical gap from its bottom to the target's top at that instant, and
how far the target moved before it; for both, the ground-truth pelvis displacement and
yaw change, and the localisation error at the step's end: FAST-LIO's pelvis (TF
camera_init -> pelvis) minus ground truth, each relative to its pose at the run's start.
"""
import argparse
import json
import random
import math
import os
import re
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import projection as P  # noqa: E402

# The Blocks tasks, copied from golem_robocasa/blocks_env.py (TABLE_NEAR_X, BLOCK_SIDE,
# BLOCK_DROP, BLOCKS' x from the near edge and y), which the ros container does not mount;
# keep them in step. The table's height differs per task (blocks_env.TABLE_HEIGHTS): the
# harness measures it from the blocks after each reset (table_top), never assumes it.
TABLE_NEAR_X = 0.20  # m, world
EXPECTED_TABLE_HEIGHT = {"Blocks": 0.85, "Blocks75": 0.75, "Blocks80": 0.80, "Blocks90": 0.90}
BLOCK_SIDE = 0.05  # m
BLOCK_DROP = 0.001  # m, the start gap under each block
BLOCK_START_XY = {
    "block_red": (0.07, 0.20), "block_green": (0.07, 0.00), "block_blue": (0.07, -0.20),
    "block_yellow": (0.17, 0.20), "block_orange": (0.17, 0.00), "block_purple": (0.17, -0.20),
}
TABLE_Z_SPREAD = 0.005  # m: the reset blocks' heights may differ this much (they all rest on the top)

PINCH_FRAMES = {"left": "left_grasp_frame", "right": "right_grasp_frame"}  # golem_skills.robots.H12
SLAM_FRAME = "camera_init"  # FAST-LIO's odometry frame
# camera -> its colour optical frame (golem_robocasa/realsense_profile.yaml)
CAMERA_FRAMES = {"head": "head_color_optical_frame", "left_hand": "left_hand_color_optical_frame",
                 "right_hand": "right_hand_color_optical_frame"}
INFO_TOPIC = "/realsense/{}/color/camera_info"
SEQUENCES = os.path.join(HERE, "sequences.json")

GRASP_TIMEOUT = 300.0  # s of robot time per grasp goal (a far grasp after a reach step timed out at 120)
PASS_RATE = 0.8  # fraction of runs that must pass for exit 0
SETTLE_S = 3.0  # s of sim time after the last step before scoring
STILL_S = 1.0  # s of sim time a tower block must be still before the score
STILL_TOL = 0.005  # m a still block may move in STILL_S
STACK_TOL_Z = 0.01  # m from the stacked height
MAX_BLOCK_TILT_DEG = 10.0
START_TOL = 0.01  # m from a block's start pose after a reset
REST_SPEED = 0.01  # m/s: a block slower than this is at rest
MIN_PELVIS_Z = 0.77  # m, the H1-2 standing (tests/sim/test_sim_stack.py ROBOTS)
MAX_PELVIS_TILT_DEG = 15.0
LIFT_Z = 0.02  # m above the rest height: the block left the table
KEPT_GAP = 0.04  # m: a held block this low over its target was being set down (the descent starts at 0.08 m)
DROP_Z = 0.03  # m below its carried height: a held block fell
KNOCK_TOL = 0.01  # m a placed block may move before it counts as knocked
GRIPPER_OPEN_MM = 80.0  # mm: a gripper this wide counts as open before a reset (full open is 106 mm)
RELEASE_OPEN_MM = 3.0  # mm the gripper opens past its closed width at the release
FALL_SPEED = 0.2  # m/s down: a held block falling (the release fallback)
GT_SAMPLE_S = 0.02  # s of sim time between kept ground-truth samples
WALL_GUARD = 3.0  # wall s per sim s of a wait, plus WALL_SLACK, before it gives up
WALL_SLACK = 60.0
POINT_WAIT_S = 60.0  # s of wall time for the stand-in to point at a block
STANDIN_WAIT_S = 60.0  # s of sim time for the stand-in's self-check to pass

STANCE_MARGIN = 0.02  # m: how far outside the band (far side, or y) a stance still runs, flagged marginal
MARGINAL_YAW = 0.17  # rad: a stance yawed up to this (edge and y in their margins) still runs, flagged
STANCE_NEAR_MARGIN = 0.01  # m: the same on the near side, where the hand-camera looks degrade
# rad: the yaw a restance tolerates (the band's own yaw_tol if smaller): left_only holds the
# pelvis within +-3 deg per skill call, while right_only's drift (-8 to +21 deg) ends in falls
RESTANCE_YAW_TOL = 0.10  # above the step skill's own yaw error (median 0.056 rad); looks miss past ~8 deg
MAX_STANCE_STEPS = 6  # /skill/step goals one stance phase may send before it gives up
MAX_SIDE_STEPS = 2  # side-steps per stance phase or restance (none after one that STALLED or was UNSTEADY)
RESET_EDGE = 0.45  # m from the table's edge: where each run's reset puts the robot before its stance
RESET_MAX_Y = 0.25  # m: a robot farther than this from the table's centre line after the reset fails as stance
# m: /skill/step's step_lin_tol without a measured gait (golem_skills skills/step.py
# STEP_PARAMS). A run replaces it with the running policy's own (set_step_tolerance).
STEP_LIN_TOL = 0.04
# m: the shortest move /skill/step makes, the tolerance plus a margin; a shorter goal is answered
# "nothing to move: the move is inside the tolerance" and costs a step from the budget for nothing
STEP_MIN_MOVE = STEP_LIN_TOL + 0.01
REACH_STEP_MIN = STEP_MIN_MOVE + 0.01  # m: a reach step shorter than this is scaled up
POLICY_WAIT_S = 30.0  # s of sim time for the whole-body controller to name its policy
TURN_MIN_EDGE = 0.30  # m: no yaw goal from nearer the table's edge; a turn there swings a corner into the pelvis
TURN_EDGE = 0.40  # m: where the robot backs off to before turning
BACKOFF_DX = -0.4  # m: the step back that lets the navigation map see the table's edge
APPROACH_MAX = 0.5  # m, the longest forward approach goal: golem_skills' step_max_lin, over which a step is refused
# A stance retry starts only on steady legs: the least leg margin (golem_safety's limits, read
# on /joint_states) at least RETRY_MIN_MARGIN for RETRY_STEADY_S of sim time, waited for up to
# RETRY_WAIT_S; else the step skill's marginal-stance recovery walk (a straight step back of
# RETRY_RECOVER_DX) once, and the wait again; legs still marginal skip the retry. Two falls
# came from a retry sent right after a BLOCKED approach on marginal legs.
RETRY_MIN_MARGIN = 0.16  # rad: balance_guard's trend margin, the step skill's steady test
RETRY_STEADY_S = 1.0
RETRY_WAIT_S = 6.0
RETRY_RECOVER_DX = -0.12  # m: the step skill's recovery walk for a marginal stance
STANCE_MARGINAL_MSG = "the stance is marginal"  # a skill's failure when the legs' margin is too small
EDGE_SEEN_BACK = 0.60  # m from the edge: where the "step back first" back-off goes, so the map sees the edge
STEP_BACK_FIRST = "step back"  # /skill/step's message when the map has not seen the edge ahead
STEP_DONE_TOL = (0.04, 0.08)  # m, rad: a step this close to its target by ground truth is done
# SkillStep's outcome constants (custom_ros_messages/action/SkillStep.action)
STEP_OUTCOMES = {0: "REACHED", 1: "BLOCKED", 2: "STALLED", 3: "TIMEOUT", 4: "CANCELED", 5: "HALTED", 6: "REFUSED", 7: "UNSTEADY", 8: "OVERSHOT"}
STEP_REFUSED = 6

FAILURE_CLASSES = ("stance", "stance_marginal", "detect", "out_of_reach", "empty_grip", "lost_in_carry", "kept_in_hand",
                   "off_target_release",
                   "tower_knocked", "toppled_after_release", "robot_fell", "halt", "timeout", "skill_error")
# Lower-case fragments of a skill's result message that name its failure class.
# The messages are golem_skills' (skills/grasp.py, grasp_reach.py, place.py, base.py).
# Detection failures name the hand cameras' miss ("did not find") or the place target
# ("place target: ..."); they may carry a reach hint for a remembered point, so detect is
# matched before out_of_reach. reach_direction keeps the hint's direction.
MESSAGE_CLASSES = (
    ("halt", ("halted", "estop", "heartbeat")),
    ("timeout", ("timed out", "skill timeout", "canceled")),
    ("detect", ("did not find", "no box", "place target:", "no mask", "detection", "no hand camera",
                "no hand-camera frame", "not visible", "found no ", "objects in the picture are called",
                "objects fit ", "not in the picture")),
    ("out_of_reach", ("no reachable", "is reachable", "unreachable", "likely too", "across the body")),
    ("empty_grip", ("closed on nothing", "did not close")),
    ("lost_in_carry", ("lost in the lift",)),
)
# place.reach_hint's directions, as they appear in a message
REACH_DIRECTIONS = ("too far ahead", "too close", "across the body")
FOUND_BY = re.compile(r"found by the ([a-z_ ]+?)[;)]")


def message_class(message):
    """Return the failure class a skill's result message names, or None."""
    m = (message or "").lower()
    for cls, words in MESSAGE_CLASSES:
        if any(w in m for w in words):
            return cls
    return None


def reach_direction(message):
    """Return the reach hint's direction in a skill message ("too far ahead" ...), "unknown", or None without a hint."""
    m = message or ""
    for d in REACH_DIRECTIONS:
        if d in m:
            return d
    return "unknown" if "out of reach is not known" in m else None


def released_arm(message):
    """Return the hand a place's success message names ("released the left hand ..."), or None."""
    m = re.search(r"released the (left|right) hand", message or "")
    return m.group(1) if m else None


def stance_marginal(stance, band):
    """Return whether a stance outside the band is close enough to run the sequence anyway.

    Marginal: at most STANCE_MARGIN beyond the band's far limit or STANCE_NEAR_MARGIN inside
    its near limit (the hand-camera looks miss blocks nearer), y within y_tol + STANCE_MARGIN,
    yaw within MARGINAL_YAW (the skills coped up to there; the phase still squares a yaw
    beyond the band's yaw_tol once). A band's own marginal_min/marginal_max (m) replace the
    edge limits.
    """
    e = stance["edge_distance"]
    lo = band.get("marginal_min", band["edge_min"] - STANCE_NEAR_MARGIN)
    hi = band.get("marginal_max", band["edge_max"] + STANCE_MARGIN)
    dy = abs(band["y"] - stance["y"])
    dyaw = abs(math.remainder(band.get("yaw", 0.0) - stance["yaw"], 2 * math.pi))
    return (lo <= e <= hi
            and dy <= band["y_tol"] + STANCE_MARGIN and dyaw <= MARGINAL_YAW)


REACH_STEP = re.compile(r"step dx=([-+0-9.]+) dy=([-+0-9.]+)(?: dyaw=([-+0-9.]+))?")


def reach_step(message):
    """Return the (dx, dy, dyaw) step (m, rad, robot frame) a grasp's or place's reach refusal asks for, or None."""
    m = REACH_STEP.search(message or "")
    if not m:
        return None
    try:
        return float(m.group(1)), float(m.group(2)), float(m.group(3) or 0.0)
    except ValueError:
        return None


def did_not_move(vec, moved, turned):
    """Return whether the robot did under half of a reach step (dx, dy, dyaw): `moved` m, `turned` rad.

    A turn in place is judged by the turn alone. A step of nothing never moves the robot.
    """
    if not any(vec):
        return True
    asked = math.hypot(vec[0], vec[1])
    return moved < 0.5 * asked if asked else turned * math.copysign(1.0, vec[2]) < 0.5 * abs(vec[2])


MAX_REACH_RETRIES = 4  # step-and-retries per sequence step: the skill's hint may need two or three steps
REACH_STEP_SENDS = 2  # sends of one reach step when the first lands under half of it (ALMI stalls on a short step)


def retry_for_reach(rec, vec, holding):
    """Return whether to step by `vec` and retry the skill: it failed, asked for a step, has had
    fewer than MAX_REACH_RETRIES retries, the last step moved the robot, and (a place) its hand
    still holds the block."""
    return (vec is not None and not rec.get("success") and not rec.get("reach_stopped")
            and len(rec.get("reach_retries", [])) < MAX_REACH_RETRIES
            and rec.get("skill") in ("grasp", "place") and bool(holding))


OPEN_START_MM = 0.5  # mm: an aperture this close to its narrowest has not started to open


def open_start(samples):
    """Return the sim time the gripper started to open in [(t, aperture mm)], or None.

    The opening is the first sample RELEASE_OPEN_MM past the narrowest so far; its start is
    the last sample before it still within OPEN_START_MM of that narrowest (the aperture
    was at rest there), so a release is measured before the block leaves the fingers.
    """
    lo = None
    for i, (t, mm) in enumerate(samples):
        lo = mm if lo is None else min(lo, mm)
        if mm > lo + RELEASE_OPEN_MM:
            for tb, mmb in reversed(samples[:i]):
                if mmb <= lo + OPEN_START_MM:
                    return tb
            return t
    return None


def sample_at_or_before(samples, t):
    """Return the last (t, ...) sample at or before sim time t (the first when all are later)."""
    before = [x for x in samples if x[0] <= t]
    return before[-1] if before else samples[0]


SUPPORT_TOL = 0.01  # m: a block centre this close to a resting height is supported


def supported(z, rest_z, levels=3):
    """Return whether a block centre at height z (m) rests on the table or on up to levels - 1 blocks (a tower is 3)."""
    return rest_z is not None and any(abs(z - (rest_z + k * BLOCK_SIDE)) <= SUPPORT_TOL for k in range(levels))


COLUMN_HALF = 0.10  # m: a block within this of the table's centre line (world y = 0) is in the middle column


def column(y):
    """Return the column a block at world y (m) stands in: "left" (+y), "right" or "middle"."""
    return "middle" if abs(y) < COLUMN_HALF else ("left" if y > 0 else "right")


def grasp_arm(block_y, target_y):
    """Return the arm for a grasp whose step names none: a middle-column block bound for a block in a
    side column now takes that side's arm (the other cannot reach across the body to place it);
    otherwise "" (the skill chooses)."""
    side = column(target_y)
    return side if column(block_y) == "middle" and side != "middle" else ""


ARM_SIDE_MIN = 0.10  # m: a target nearer than this to the working arm's side of the pelvis centre line is moved
ARM_SIDE_AIM = 0.14  # m to the working arm's side where the side-step puts it
# m, the longest arm-side step by default (--side-step-max): 0.10 m steps stalled after 1-4 cm
# in 13 of 31 tries, 0.15 m steps did better overall
ARM_SIDE_MAX_STEP = 0.15
ARM_SIDE_STEPS = 2  # arm-side steps at most per skill call, each re-measured
ARM_SIDE_EDGE_MIN = 0.26  # m: a side-step that leaves the edge distance under this is followed by a step back
ARM_SIDE_BACK_TO = 0.33  # m from the edge, where that step back aims
FAR_ROW_X = 0.12  # m past the table's near edge: a block beyond this stands in the far row
FAR_ROW_EDGE = 0.30  # m: a far-row target is approached to at most this edge distance
FAR_ROW_AIM = 0.28  # m, where that forward move aims


def arm_side_shift(target_y, arm, max_step=ARM_SIDE_MAX_STEP):
    """Return the robot's sideways step (m, + left) that puts a target at pelvis-frame y on the arm's side, or None.

    None when the target is already ARM_SIDE_MIN or more to that side, or the step would be
    shorter than the step skill makes. The target ends ARM_SIDE_AIM to that side; the step is
    at most max_step (moving the robot by dy moves the target by -dy in its frame).
    """
    side = 1.0 if arm == "left" else -1.0
    if side * target_y >= ARM_SIDE_MIN:
        return None
    dy = target_y - side * ARM_SIDE_AIM
    dy = max(-max_step, min(max_step, dy))
    return executable(dy)


ARM_SIDE_TURN_MIN = 0.18  # rad: minimum resolvable in-place turn on ALMI
ARM_SIDE_TURN_MAX = 0.30  # rad: cap per in-place turn (~17 deg; 0.45 rad tripped UNSTEADY on right_only)


def arm_side_turn(target_x, target_y, arm, max_turn=ARM_SIDE_TURN_MAX):
    """Return in-place turn dyaw (rad, + CCW) putting pelvis (x, y) at y' = +/-ARM_SIDE_AIM, or None."""
    side = 1.0 if arm == "left" else -1.0
    if side * target_y >= ARM_SIDE_MIN:
        return None
    r = math.hypot(target_x, target_y)
    if r < 0.15:
        return None
    s_aim = max(-0.9, min(0.9, side * ARM_SIDE_AIM / r))
    dyaw = math.atan2(target_y, target_x) - math.asin(s_aim)
    if abs(dyaw) < ARM_SIDE_TURN_MIN:
        dyaw = math.copysign(ARM_SIDE_TURN_MIN, dyaw)
    return max(-max_turn, min(max_turn, dyaw))


def arm_side_back(edge):
    """Return the backward move (m, negative) after a side-step that left the edge distance under ARM_SIDE_EDGE_MIN, or None."""
    if edge >= ARM_SIDE_EDGE_MIN:
        return None
    return executable(edge - ARM_SIDE_BACK_TO)


def split_goal(dx, dy, dyaw):
    """Return a step goal as goals that each turn or translate, never both: [(0, 0, dyaw), (dx', dy', 0)].

    The translation, given in the start base frame, is turned into the frame after the turn
    (by -dyaw). A combined goal walked the base 14 cm toward the table.
    """
    if dyaw == 0.0 or (dx == 0.0 and dy == 0.0):
        return [(dx, dy, dyaw)]
    c, s = math.cos(-dyaw), math.sin(-dyaw)
    return [(0.0, 0.0, dyaw), (c * dx - s * dy, s * dx + c * dy, 0.0)]


def far_row_move(edge, aim=FAR_ROW_AIM, edge_max=FAR_ROW_EDGE):
    """Return the forward move (m) that brings a far-row target's stance to at most `edge_max`, aiming at `aim`, or None."""
    if edge <= edge_max:
        return None
    return executable(edge - aim) or executable(edge - (aim - STEP_MIN_MOVE))


def capped_turn(dyaw, yaw, band_yaw, cap):
    """Return dyaw (rad) cut so the yaw ends within `cap` of the band's, or None when what is left is under ARM_SIDE_TURN_MIN.

    `cap` <= 0 leaves dyaw as it is.
    """
    if cap <= 0:
        return dyaw
    off = math.remainder(yaw - band_yaw, 2 * math.pi)
    cut = max(-cap - off, min(cap - off, dyaw))
    return cut if abs(cut) >= ARM_SIDE_TURN_MIN and cut * dyaw > 0 else None


def near_row_base(order):
    """Return the tower order with its base swapped for the first near-row block in it (no change when the base is in the near row)."""
    near = [b for b in order if start_xy(b)[0] <= TABLE_NEAR_X + FAR_ROW_X]
    if not near or order[0] in near:
        return list(order)
    out = list(order)
    i = out.index(near[0])
    out[0], out[i] = out[i], out[0]
    return out


def found_by(message):
    """Return what found a grasp's or place's target per its message ("left hand camera", "fresh memory", ...), or None."""
    m = FOUND_BY.search(message or "")
    return m.group(1) if m else None


def start_xy(body):
    """Return a block's start centre in the horizontal plane (m, world)."""
    dx, y = BLOCK_START_XY[body]
    return np.array([TABLE_NEAR_X + dx, y])


def table_top(cubes):
    """Return the table top's height (m, world) from blocks resting on it after a reset, or None.

    cubes: {body: 4x4 world}. The median of the start blocks' centres less half a side; None
    when they disagree by more than TABLE_Z_SPREAD (not all resting on the table).
    """
    zs = [cubes[b][2, 3] for b in BLOCK_START_XY if b in cubes]
    if not zs or max(zs) - min(zs) > TABLE_Z_SPREAD:
        return None
    return float(np.median(zs) - BLOCK_SIDE / 2)


def check_table_height(task, top):
    """Reject a measured scene that would exercise the wrong task's stance and reach."""
    expected = EXPECTED_TABLE_HEIGHT.get(task)
    if expected is not None and not math.isclose(top, expected, abs_tol=TABLE_Z_SPREAD):
        raise ValueError(f"{task} expects a {expected:.3f} m table, measured {top:.3f} m")


def left_table(z, rest_z):
    """Return whether a block centre at height z (m) is LIFT_Z above its resting height rest_z."""
    return z > rest_z + LIFT_Z


def came_down_on(samples, held, target):
    """Return whether the held block was ever within KEPT_GAP over the target and a block's width beside it.

    samples: [(t, pelvis, {body: 4x4 world})]; ground truth, so a hand that is off target still counts.
    """
    for _, _, cubes in samples:
        if held in cubes and target in cubes:
            d = cubes[held][:3, 3] - cubes[target][:3, 3]
            if np.linalg.norm(d[:2]) <= BLOCK_SIDE and d[2] - BLOCK_SIDE <= KEPT_GAP:
                return True
    return False


def stance_of(T_world_pelvis):
    """Return the pelvis' stance at the table: {"edge_distance": m to the near edge along x, "y": m, "yaw": rad}.

    The table's near edge is the line x = TABLE_NEAR_X (world); the robot should face +x.
    """
    return {"edge_distance": float(TABLE_NEAR_X - T_world_pelvis[0, 3]), "y": float(T_world_pelvis[1, 3]),
            "yaw": P.yaw(T_world_pelvis)}


def stance_error(stance, band):
    """Return how far stance is outside band per key (0 inside; signed: + means move toward larger values).

    band: {"edge_min", "edge_max": m, "y": m, "y_tol": m, "yaw": rad, "yaw_tol": rad}.
    """
    e = stance["edge_distance"]
    dy = band["y"] - stance["y"]
    dyaw = math.remainder(band.get("yaw", 0.0) - stance["yaw"], 2 * math.pi)
    return {"edge_distance": band["edge_min"] - e if e < band["edge_min"] else (
                band["edge_max"] - e if e > band["edge_max"] else 0.0),
            "y": dy if abs(dy) > band["y_tol"] else 0.0,
            "yaw": dyaw if abs(dyaw) > band["yaw_tol"] else 0.0}


def stance_ok(stance, band):
    """Return whether stance lies inside band."""
    return not any(stance_error(stance, band).values())


RESTANCE_MOVES = 2  # edge moves a restance may send (the second only when the first ended outside the band)
DRIFT_YAW = 0.17  # rad: a yaw beyond this before a grasp or place is recorded as stance_drift
DRIFT_Y = 0.12  # m: likewise the lateral offset from the band's y


def needs_restance(stance, band, skill):
    """Return whether to correct the stance before a skill call: a grasp or place with the edge distance out of band."""
    return skill in ("grasp", "place") and bool(stance_error(stance, band)["edge_distance"])


def stance_drift(stance, band):
    """Return whether a stance has drifted beyond DRIFT_YAW or DRIFT_Y (recorded; the restance does not correct it)."""
    return (abs(math.remainder(band.get("yaw", 0.0) - stance["yaw"], 2 * math.pi)) > DRIFT_YAW
            or abs(band["y"] - stance["y"]) > DRIFT_Y)


def set_step_tolerance(tol):
    """Set the step skill's translation tolerance (m) and the shortest moves that follow from it, module-wide."""
    global STEP_LIN_TOL, STEP_MIN_MOVE, REACH_STEP_MIN
    STEP_LIN_TOL = float(tol)
    STEP_MIN_MOVE = STEP_LIN_TOL + 0.01
    REACH_STEP_MIN = STEP_MIN_MOVE + 0.01


def step_tolerance(explicit, gait, policy, defaults, load):
    """Return the step_lin_tol (m) /skill/step works with, chosen as golem_skills chooses it.

    `explicit`: the value set on the node (m) or None, which wins; `gait`: its step_gait ("" for the
    defaults); `policy`: the whole-body policy's name; `defaults`: {step_* parameter: default};
    `load(policy, defaults)`: the policy's measured values, raising ValueError or OSError without
    any. Raises ValueError with a gait but no policy name.
    """
    if explicit is not None:
        return float(explicit)
    if not gait:
        return float(defaults["step_lin_tol"])
    if not policy or policy == "idle":
        raise ValueError(f"step_gait is {gait!r}, but no whole-body policy says its name")
    return float({**defaults, **load(policy, defaults)}["step_lin_tol"])


def executable(d):
    """Return d (m) as a move /skill/step will make: at least STEP_MIN_MOVE in its direction is
    left as is, a shorter one is None (the skill answers "inside the tolerance" and stays)."""
    return d if abs(d) >= STEP_MIN_MOVE else None


def scale_reach(vec, minimum=None):
    """Return a reach step vector (dx, dy) at least `minimum` (m, default REACH_STEP_MIN) long along its own
    direction, never shorter."""
    minimum = REACH_STEP_MIN if minimum is None else minimum
    n = math.hypot(*vec)
    if n == 0.0 or n >= minimum:
        return tuple(vec)
    return (vec[0] * minimum / n, vec[1] * minimum / n)


MAX_EDGE_MOVES = 2  # forward or back moves per phase: a second only when the first ended outside the band
COARSE_Y_TOL = 0.08  # m: --coarse-stance's least lateral tolerance
COARSE_YAW_TOL = 0.15  # rad: --coarse-stance's least yaw tolerance


def coarse_band(band):
    """Return band with --coarse-stance's tolerances: y_tol and yaw_tol at least COARSE_Y_TOL and COARSE_YAW_TOL."""
    return {**band, "y_tol": max(band["y_tol"], COARSE_Y_TOL), "yaw_tol": max(band["yaw_tol"], COARSE_YAW_TOL)}


def stance_action(stance, band, done=None, edge_only=False, coarse=False, longest=APPROACH_MAX):
    """Return the next stance correction: (kind, (dx, dy, dyaw) base frame).

    kind: "ok" (inside every tolerance: no step), "back_to_turn", "yaw", "edge", "y", or
    "stop" (nothing more this phase may try). Fewest corrections in the cheapest order
    (side-steps and back moves cost the legs' margin most, turns less, forward least):
      1. one yaw squaring, when the yaw is beyond MARGINAL_YAW; from nearer the edge than
         TURN_MIN_EDGE it first backs straight off to TURN_EDGE ("back_to_turn"): a turn
         there swings the table's corner into the pelvis;
      2. one move forward or back to the band's aim point (its "aim", else its middle), and
         one more when the first ended outside the band (MAX_EDGE_MOVES);
      3. a side-step to the band's y, only while the lateral error is beyond its tolerance:
         at most MAX_SIDE_STEPS, and none after one that STALLED or was UNSTEADY.
    `done`: what the phase has sent so far ({"yaw", "back"}: bool, "edge", "y": counts,
    "y_blocked": bool). With `edge_only` (the restance before a grasp or place) only the
    edge distance is corrected. A move shorter than STEP_MIN_MOVE, which the step skill would not
    make, is made that long when it still ends inside the band, else aims at the band's far side. With `coarse` (--coarse-stance) the
    yaw is squared beyond the band's yaw_tol, there is one forward or back move and no side-step.
    No forward move is longer than `longest` (m).
    """
    done = done or {}
    err = stance_error(stance, band)
    if not any(err.values()):
        return "ok", (0.0, 0.0, 0.0)
    c, s = math.cos(stance["yaw"]), math.sin(stance["yaw"])
    e = stance["edge_distance"]
    if edge_only:
        err = {**err, "yaw": 0.0, "y": 0.0}
        if not err["edge_distance"]:
            return "ok", (0.0, 0.0, 0.0)
    # Yaw is squared only beyond MARGINAL_YAW: the step skill's small turns near the table make
    # it worse (−7° became −16°); between yaw_tol and MARGINAL_YAW the stance runs flagged.
    exact_yaw = math.remainder(band.get("yaw", 0.0) - stance["yaw"], 2 * math.pi)
    if not edge_only and abs(exact_yaw) > (band["yaw_tol"] if coarse else MARGINAL_YAW) and not done.get("yaw"):
        if e < TURN_MIN_EDGE and not done.get("back"):
            back = e - TURN_EDGE  # world +x: negative, away from the table
            return "back_to_turn", (c * back, -s * back, 0.0)
        return "yaw", (0.0, 0.0, math.remainder(band.get("yaw", 0.0) - stance["yaw"], 2 * math.pi))
    if err["edge_distance"] and done.get("edge", 0) < (1 if coarse else MAX_EDGE_MOVES):
        aim = band.get("aim", (band["edge_min"] + band["edge_max"]) / 2)
        far = band["edge_min"] if e > band["edge_max"] else band["edge_max"]
        least = math.copysign(STEP_MIN_MOVE, e - aim)
        if not band["edge_min"] <= e - least <= band["edge_max"]:
            least = executable(e - far)
        dX = executable(e - aim) or least  # world +x: forward toward the table
        if dX is not None:
            dX = min(dX, longest)
            return "edge", (c * dX, -s * dX, 0.0)
    if err["y"] and not coarse and done.get("y", 0) < MAX_SIDE_STEPS and not done.get("y_blocked"):
        dY = band["y"] - stance["y"]
        dY = executable(dY) or math.copysign(STEP_MIN_MOVE, dY)
        return "y", (s * dY, c * dY, 0.0)
    return "stop", (0.0, 0.0, 0.0)


RETRY_OUTCOMES = ("BLOCKED", "STALLED")  # a forward approach ending so out of the band is retried


def retry_due(kind, dx, outcome, wandered, runaway, in_band):
    """Return whether a stance step's result starts a stance retry.

    Only a forward edge move (`kind` "edge", `dx` > 0 m) that ended out of the band, either
    BLOCKED or STALLED or with the base marked wandered, and did not walk over twice its
    request (`runaway`) qualifies; the caller still gates it on steady legs.
    """
    if kind != "edge" or dx <= 0 or runaway or in_band:
        return False
    return outcome in RETRY_OUTCOMES or wandered


def legs_steady(samples, now, min_margin=RETRY_MIN_MARGIN, steady_s=RETRY_STEADY_S):
    """Return whether the least leg margin held at least `min_margin` over the last `steady_s` s.

    `samples`: (sim t, least leg margin rad), oldest first; `now`: sim t. False when the
    samples do not reach back `steady_s` (too few to say).
    """
    window = [m for t, m in samples if t >= now - steady_s]
    covered = any(t <= now - steady_s + 0.1 for t, _ in samples)
    return bool(window) and covered and min(window) >= min_margin


def step_residual(T0, T1, dx, dy, dyaw):
    """Return (m, rad) from ground-truth pelvis T1 to the target of a step (dx, dy, dyaw) taken from T0."""
    c, s = math.cos(P.yaw(T0)), math.sin(P.yaw(T0))
    tx, ty = T0[0, 3] + c * dx - s * dy, T0[1, 3] + s * dx + c * dy
    return (float(math.hypot(T1[0, 3] - tx, T1[1, 3] - ty)),
            abs(math.remainder(P.yaw(T1) - P.yaw(T0) - dyaw, 2 * math.pi)))


def target_body(name):
    """Return the one block body a skill's object name means, or None."""
    bodies = P.bodies_for(name)
    return bodies[0] if bodies and len(bodies) == 1 else None


def block_names(seq):
    """Return the names a sequence's steps give blocks, each once, in the order they are used."""
    names = [s.get("target_object") or s.get("place_target") for s in seq["steps"]]
    return list(dict.fromkeys(n for n in names if n and target_body(n)))


# ---------------------------------------------------------------- scoring (pure)

def needs_edge_backoff(outcome, message, dx):
    """Return whether a forward step was refused because the map has not seen the table's edge yet."""
    return outcome == "REFUSED" and dx > 0 and STEP_BACK_FIRST in (message or "")


def offset_vectors(T_block, T_target):
    """Return a block's centre minus a target's (m) in the world frame and in the target block's frame.

    {"offset_world": [x, y, z], "offset_target": [x, y, z]}: the target frame is the block's own
    axes, so the direction relative to its faces is kept (which edge an upper block overhangs).
    """
    d = T_block[:3, 3] - T_target[:3, 3]
    return {"offset_world": [float(v) for v in d], "offset_target": [float(v) for v in T_target[:3, :3].T @ d]}


def tower_check(final, history_tail, tower):
    """Return (ok, per-level notes) for the expected tower at the end of a run.

    final: {body: 4x4 world}; history_tail: [(t, {body: 4x4})] over the last STILL_S.
    """
    notes, ok = [], True
    for below, above in zip(tower, tower[1:]):
        Tb, Ta = final[below], final[above]
        dxy = float(np.linalg.norm(Ta[:2, 3] - Tb[:2, 3]))
        dz = float(Ta[2, 3] - Tb[2, 3] - BLOCK_SIDE)
        tilt = P.tilt_from_up_deg(Ta)
        moved = max((float(np.linalg.norm(s[above][:3, 3] - Ta[:3, 3])) for _, s in history_tail), default=0.0)
        good = dxy <= BLOCK_SIDE / 2 and abs(dz) <= STACK_TOL_Z and tilt <= MAX_BLOCK_TILT_DEG and moved <= STILL_TOL
        ok &= good
        notes.append({"block": above, "on": below, "dxy": dxy, "dz": dz, "tilt_deg": tilt, "moved": moved,
                      "ok": bool(good), "from_below": offset_vectors(Ta, Tb),
                      "from_base": offset_vectors(Ta, final[tower[0]])})
    return ok, notes


def classify_run(rec):
    """Return the failure class of a failed run record, from its steps' ground-truth measurements.

    Order: the robot falling anywhere wins; then a stance that was not reached; then a block
    lost during a restance step (lost_in_carry); then the steps in order, the first that
    went wrong; then the final tower (an off-centre release, a knocked tower or a
    topple after a clean release).
    """
    if rec.get("robot_fell"):
        return "robot_fell"
    if rec.get("stance_failed"):
        return "stance"
    if rec.get("stance_marginal_fail"):
        return "stance_marginal"
    if rec.get("lost_in_step"):
        return "lost_in_carry"  # the held block fell during a restance step (rec["error"] says so)
    for s in rec["steps"]:
        if s.get("not_run"):
            break
        if s["skill"] == "locate":
            continue  # a failed locate only leaves the memory emptier; the grasp or place says what failed
        if s.get("wall_timeout"):
            return "timeout"
        cls = message_class(s.get("message")) if not s.get("success") else None
        if s["skill"] == "grasp":
            if not s.get("success"):
                # The skill's own message names the failure (a staging move that failed is skill_error).
                return cls or "skill_error"
            if not s.get("lifted"):
                return "empty_grip"  # reported grasped, but the block never left the table
        elif s["skill"] == "place":
            # A place that aborted on its own message (detection, reach, a halt) failed there,
            # whatever happened to the block it held.
            if cls in ("halt", "timeout", "detect"):
                return cls
            # Ahead of out_of_reach: a place that backed up ends with the message of a reach failure.
            if s.get("kept_in_hand"):
                return "tower_knocked" if s.get("knocked") else "kept_in_hand"
            if cls == "out_of_reach":
                return cls
            if s.get("dropped_before"):
                return "lost_in_carry"
            if s.get("knocked"):
                return "tower_knocked"
            if not s.get("success") and s.get("release") is None:
                return "skill_error"
            r = s.get("release") or {}
            if r.get("dxy") is not None and r["dxy"] > BLOCK_SIDE / 2:
                return "off_target_release"
        elif s["skill"] == "step":
            if not s.get("done"):
                return "stance"
        elif not s.get("success"):
            return cls or "skill_error"
    if rec.get("knocked_at_end"):
        return "tower_knocked"
    if rec.get("steps") and all(s.get("success") for s in rec["steps"]):
        return "toppled_after_release"
    return "skill_error"


# ---------------------------------------------------------------- ROS side

def engage(out, confirm_service="/control/confirm_engage"):
    """Wait for the band's release, confirming the leg policy on `confirm_service`; return 0 once released."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "g1"))
    import test_sim_bringup as bringup_test
    import test_sim_nav as nav_test

    class Engager(nav_test.SimDriver):
        """A SimDriver that records nothing beside its marks."""

        def samples(self, now):
            """Record nothing."""

    d = Engager(out, "blocks_engage")
    try:
        ok = d.wait_band_released(timeout=600.0, refusals=bringup_test.LAUNCH_REFUSALS, confirm=True,
                                    confirm_service=confirm_service)
        return 0 if ok else 1
    finally:
        d.close()


# --shuffle-seed: the tower order of a "shuffle" sequence; None draws one per run
SHUFFLE_SEED = None
# --base-row near: a shuffled tower's base swapped for a near-row block (a diagnostic: it
# changes the task, making the tower's places nearer)
NEAR_ROW_BASE = False


class Harness:
    """Run sequences against the stack: ground truth, gripper states, TF and the skill actions."""

    not_pointed = ()  # names of the run's blocks that point_ahead still has to point at

    def __init__(self, out, step_timeout, visual_servo=False, task="Blocks", grasp_timeout=GRASP_TIMEOUT):
        """Start the node (sim time), its subscriptions, TF and the action clients."""
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo
        from std_msgs.msg import Bool, String
        from std_srvs.srv import Trigger
        from tf2_ros import Buffer, TransformListener
        from custom_ros_messages.action import SkillGrasp, SkillPlace
        from magpie_msgs.msg import GripperState
        rclpy.init()
        self.rclpy = rclpy
        self.node = Node("blocks_stack_harness", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.out = out
        self.step_timeout = step_timeout
        self.grasp_timeout = grasp_timeout  # s of robot time: a grasp retried after a reach step takes long
        self.rest_z = None  # m, a block's centre resting on the table, measured at each reset
        self.side_step_max = ARM_SIDE_MAX_STEP  # m, --side-step-max
        self.arm_side = True  # --arm-side-stance: side-step so the target is on the working arm's side
        self.runs_started = 0  # runs this bringup has started (the first starts from the spawn)
        self.base_wandered = False  # set by a base move that went astray, per run
        self.turned = 0.0  # rad (+ CCW): the arm-side turns asked for this run
        self.edge_backoff_done = False  # the once-per-run "step back first" back-off
        self.opening_backoff = True  # back off once at the first stance, hands empty
        self.coarse_stance = False  # --coarse-stance: coarse_band, one move and one turn, no restance or reach steps
        self.approach_max = APPROACH_MAX  # --approach-max: m, a longer approach goes in several walks
        self.stance_retries = 0  # --stance-retries: re-approaches after an edge move that ends BLOCKED, STALLED or wandered
        self.yaw_cap = 0.0  # rad: arm-side turns keep the yaw within this of the band's; 0 no cap
        self.far_row_place_aim = None  # m: a far-row place target's edge aim; None FAR_ROW_AIM
        self.holding = False  # whether a hand holds a block before the current sequence step
        self.run_rec = {}  # the running run's record
        self.backed_off = False  # whether this bringup's stance phase has stepped back once
        self.task = task  # the sim's --task, for the records
        self.visual_servo = visual_servo  # True: every grasp goal asks for the hand-camera servo
        self.infos = {}  # camera -> CameraInfo
        for cam in CAMERA_FRAMES:
            self.node.create_subscription(CameraInfo, INFO_TOPIC.format(cam),
                                          lambda m, c=cam: self.infos.__setitem__(c, m), qos_profile_sensor_data)
        self.t = None  # s of sim time, the newest ground truth
        self.gt = []  # (t, pelvis 4x4, {body: 4x4}), every GT_SAMPLE_S, since the run's start
        self.grip = {"left": [], "right": []}  # (sim t, aperture mm)
        self.node.create_subscription(String, "/sim/ground_truth", self._on_gt, 50)
        # the legs' least margin, for the stance retry's steadiness gate
        from sensor_msgs.msg import JointState
        try:
            from golem_skills.balance_guard import load_leg_limits
            self.leg_limits = load_leg_limits("h12")
        except ImportError:
            self.leg_limits = {}
        self.leg_margins = []  # (sim t, least leg margin rad), the last few seconds
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        for arm in ("left", "right"):
            self.node.create_subscription(GripperState, f"/{arm}/gripper/state",
                                          lambda m, a=arm: self._on_grip(a, m), qos_profile_sensor_data)
        # The stand-in's latched readiness (standin_perception.READY_TOPIC).
        self.standin_ready = False
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(Bool, "/blocks_standin/ready",
                                      lambda m: setattr(self, "standin_ready", bool(m.data)), latched)
        # the whole-body controller's latched policy name, which picks the step skill's tolerance
        self.policy = None
        self.node.create_subscription(String, "/control/active_policy",
                                      lambda m: setattr(self, "policy", m.data), latched)
        self.tf = Buffer()
        self.tf_node = Node("blocks_stack_harness_tf", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.tf_listener = TransformListener(self.tf, self.tf_node, spin_thread=True)
        self.reset_cli = self.node.create_client(Trigger, "/sim/reset_objects")
        self.memory_cli = self.node.create_client(Trigger, "/golem_skills/reset_memory")
        # the stand-in points golem_skills at a goal's block (standin_perception.POINT_SERVICE)
        from custom_ros_messages.srv import PointObject
        self.point_cli = self.node.create_client(PointObject, "/blocks_standin/point")
        self.open_clis = {a: self.node.create_client(Trigger, f"/{a}/gripper/open") for a in ("left", "right")}
        from custom_ros_messages.action import GraspFrameTarget
        self.arm_cli = ActionClient(self.node, GraspFrameTarget, "/grasp_frame_target")
        # The step dispatch: skill -> (action client, goal builder). A new skill is one entry.
        self.skills = {
            "grasp": (ActionClient(self.node, SkillGrasp, "/skill/grasp"), self._grasp_goal),
            "place": (ActionClient(self.node, SkillPlace, "/skill/place"), self._place_goal),
        }
        # Newer skills: a custom_ros_messages without one leaves it out, and a step that
        # calls it fails ("no <skill> skill").
        try:
            from custom_ros_messages.action import SkillStep
            self.skills["step"] = (ActionClient(self.node, SkillStep, "/skill/step"), self._step_goal)
        except ImportError:
            pass
        try:
            from custom_ros_messages.action import SkillLocate
            self.skills["locate"] = (ActionClient(self.node, SkillLocate, "/skill/locate"), self._locate_goal)
        except ImportError:
            pass

    # -- callbacks and waits

    def _on_gt(self, msg):
        """Keep a ground-truth sample every GT_SAMPLE_S of sim time."""
        d = json.loads(msg.data)
        t = float(d["t"])
        if self.t is not None and t < self.t:
            self.gt.clear()  # the sim restarted
        self.t = t
        if "pelvis" not in d or (self.gt and t - self.gt[-1][0] < GT_SAMPLE_S):
            return
        cubes = {n: P.pose_to_matrix(p) for n, p in d["objects"].items() if n in BLOCK_START_XY}
        self.gt.append((t, P.pose_to_matrix(d["pelvis"]), cubes))

    def _on_joints(self, msg):
        """Keep the least leg margin (rad) with its sim time, for RETRY_WAIT_S and a bit."""
        if self.t is None or not self.leg_limits:
            return
        left = [min(q - lo, hi - q) for n, q in zip(msg.name, msg.position)
                if n in self.leg_limits for lo, hi in [self.leg_limits[n]]]
        if not left:
            return
        self.leg_margins.append((self.t, min(left)))
        while self.leg_margins and self.leg_margins[0][0] < self.t - 2 * RETRY_WAIT_S:
            self.leg_margins.pop(0)

    def wait_steady_legs(self):
        """Wait up to RETRY_WAIT_S of sim time for legs_steady; return whether they are."""
        end = (self.t or 0.0) + RETRY_WAIT_S
        while self.t is not None and self.t < end:
            if legs_steady(self.leg_margins, self.t):
                return True
            if not self.wait_sim(0.1):
                return False
        return self.t is not None and legs_steady(self.leg_margins, self.t)

    def retry_legs_ok(self, send):
        """Return (True, None) when a stance retry may start, else (False, why).

        Steady legs first (wait_steady_legs); else one recovery walk, `send`("recover",
        RETRY_RECOVER_DX, 0, 0), and the wait again. Without leg limits (golem_safety not
        installed) the retry is not gated.
        """
        if not self.leg_limits:
            return True, None
        if self.wait_steady_legs():
            return True, None
        least = min((m for _, m in self.leg_margins), default=float("nan"))
        print(f"[stack_harness] stance retry: legs not steady within {RETRY_WAIT_S:.0f} s (least "
              f"margin {least:.3f} rad); one recovery walk back first", flush=True)
        s = send("recover", RETRY_RECOVER_DX, 0.0, 0.0)
        if s.get("outcome") in (None, "HALTED") and "estop" in (s.get("message") or ""):
            return False, f"the recovery walk ended {s.get('outcome')}: {s.get('message')}"
        if self.wait_steady_legs():
            return True, None
        least = min((m for _, m in self.leg_margins), default=float("nan"))
        return False, (f"legs still not steady after the recovery walk (least margin "
                       f"{least:.3f} rad)")

    def _on_grip(self, arm, msg):
        """Keep a gripper aperture (mm) with its sim time."""
        if self.t is not None:
            self.grip[arm].append((self.t, float(msg.position)))

    def spin(self, timeout=0.05):
        """Run one callback."""
        self.rclpy.spin_once(self.node, timeout_sec=timeout)

    def wait_sim(self, seconds):
        """Spin for `seconds` of sim time; return False when the sim stalls (WALL_GUARD)."""
        give_up = time.time() + WALL_GUARD * seconds + WALL_SLACK
        while self.t is None and time.time() < give_up:
            self.spin()
        if self.t is None:
            return False
        end = self.t + seconds
        while self.t < end:
            if time.time() > give_up:
                return False
            self.spin()
        return True

    def wait_until(self, ready, sim_seconds):
        """Spin until ready() or `sim_seconds` of sim time pass; return ready()."""
        give_up = time.time() + WALL_GUARD * sim_seconds + WALL_SLACK
        while self.t is None and time.time() < give_up:
            self.spin()
        end = (self.t or 0.0) + sim_seconds
        while not ready():
            if self.t is None or self.t > end or time.time() > give_up:
                return False
            self.spin()
        return True

    def call(self, client, timeout=10.0):
        """Call a Trigger service; return its response or None."""
        from std_srvs.srv import Trigger
        if not client.wait_for_service(timeout_sec=timeout):
            return None
        future = client.call_async(Trigger.Request())
        end = time.time() + timeout
        while not future.done() and time.time() < end:
            self.spin()
        return future.result() if future.done() else None

    def lookup(self, target, source):
        """Return the latest target <- source transform as a 4x4, or None."""
        from rclpy.time import Time
        from tf2_ros import TransformException
        try:
            tf = self.tf.lookup_transform(target, source, Time())
        except TransformException:
            return None
        tr, q = tf.transform.translation, tf.transform.rotation
        return P.pose_to_matrix([tr.x, tr.y, tr.z, q.w, q.x, q.y, q.z])

    # -- state

    def latest(self):
        """Return the newest kept ground-truth sample (t, pelvis, cubes)."""
        return self.gt[-1]

    def standing(self):
        """Return whether the ground-truth pelvis is high and upright enough to stand."""
        _, pelvis, _ = self.latest()
        return pelvis[2, 3] >= MIN_PELVIS_Z and P.tilt_deg(pelvis) <= MAX_PELVIS_TILT_DEG

    def blocks_reset(self):
        """Return whether every block is within START_TOL of its start spot, all at one height, and at rest."""
        if len(self.gt) < 10:
            return False
        (t0, _, c0), (t1, _, c1) = self.gt[-10], self.gt[-1]
        if table_top(c1) is None:
            return False
        for b in BLOCK_START_XY:
            if b not in c1 or np.linalg.norm(c1[b][:2, 3] - start_xy(b)) > START_TOL:
                return False
            if np.linalg.norm(c1[b][:3, 3] - c0[b][:3, 3]) / max(t1 - t0, 1e-6) > REST_SPEED:
                return False
        return True

    def samples_between(self, t0, t1):
        """Return the kept samples with t0 <= t <= t1."""
        return [s for s in self.gt if t0 <= s[0] <= t1]

    def loc_error(self, ref):
        """Return FAST-LIO's pelvis minus ground truth, relative to `ref` (the run start), or None.

        ref: (FAST-LIO camera_init <- pelvis, ground-truth world <- pelvis) at the run's start.
        Returns {"xy": m, "z": m, "yaw_deg": deg}.
        """
        if ref[0] is None:
            return None
        F = self.lookup(SLAM_FRAME, "pelvis")
        if F is None:
            return None
        rf = P.invert(ref[0]) @ F
        rg = P.invert(ref[1]) @ self.latest()[1]
        d = rf[:3, 3] - rg[:3, 3]
        dyaw = math.degrees(math.remainder(P.yaw(rf) - P.yaw(rg), 2 * math.pi))
        return {"xy": float(np.linalg.norm(d[:2])), "z": float(d[2]), "yaw_deg": dyaw}

    def camera_view(self, camera):
        """Return which blocks lie fully inside `camera`'s image and each block's centre pixel, or None.

        From its camera_info, TF optical frame <- pelvis and the newest ground truth:
        {"sees": [...], "misses": [...], "centre_px": {block: [u, v] or None}, "image": [w, h]}.
        """
        T = self.lookup(CAMERA_FRAMES[camera], "pelvis")
        info = self.infos.get(camera)
        if T is None or info is None or not self.gt:
            return None
        k = info.k
        cam = P.Camera(k[0], k[4], k[2], k[5], info.width, info.height)
        _, pelvis, cubes = self.latest()
        T_cam_world = T @ P.invert(pelvis)
        sees = sorted(b for b, Tb in cubes.items() if P.fully_in_image(cam, T_cam_world, Tb, BLOCK_SIDE))
        centres = {b: P.centre_pixel(cam, T_cam_world, Tb) for b, Tb in cubes.items()}
        return {"sees": sees, "misses": sorted(set(cubes) - set(sees)),
                "centre_px": {b: None if c is None else [round(c[0]), round(c[1])] for b, c in centres.items()},
                "image": [cam.width, cam.height]}

    # -- goals

    def timeout_for(self, skill):
        """Return the goal timeout (s of robot time) for a skill: the grasp's own, else step_timeout."""
        return self.grasp_timeout if skill == "grasp" else self.step_timeout

    def _grasp_goal(self, step):
        """Return a SkillGrasp goal for a grasp step."""
        from custom_ros_messages.action import SkillGrasp
        g = SkillGrasp.Goal()
        g.target_object = step["target_object"]
        g.arm = step.get("arm", "")
        g.top_down = bool(step.get("top_down", False))
        g.visual_servo = bool(step.get("visual_servo", False) or self.visual_servo)
        g.timeout.sec = int(self.timeout_for("grasp"))
        return g

    def _place_goal(self, step):
        """Return a SkillPlace goal for a place step."""
        from custom_ros_messages.action import SkillPlace
        g = SkillPlace.Goal()
        g.place_target = step["place_target"]
        g.arm = step.get("arm", "")
        g.height = float(step.get("height", 0.0))
        g.timeout.sec = int(self.step_timeout)
        return g

    def _step_goal(self, step):
        """Return a SkillStep goal for a step step: dx, dy (m), dyaw (rad) in base_footprint."""
        from custom_ros_messages.action import SkillStep
        g = SkillStep.Goal()
        g.dx, g.dy, g.dyaw = (float(step.get(k, 0.0)) for k in ("dx", "dy", "dyaw"))
        g.timeout.sec = int(self.step_timeout)
        return g

    def point(self, step):
        """Have the stand-in point at the block a step names; return (success, message), or None for no block."""
        name = step.get("target_object") or step.get("place_target")
        if not name:
            return None
        if not self.point_cli.wait_for_service(timeout_sec=10.0):
            return False, "no /blocks_standin/point"
        from custom_ros_messages.srv import PointObject
        future = self.point_cli.call_async(PointObject.Request(name=name))
        end = time.time() + POINT_WAIT_S
        while not future.done() and time.time() < end:
            self.spin()
        if not future.done():
            return False, f"no answer within {POINT_WAIT_S:.0f} s"
        return bool(future.result().success), future.result().message

    def point_ahead(self):
        """Point at the run's blocks that were not pointed at yet, from where the robot stands.

        As an agent does before it walks up to the table: from there the head camera sees the
        blocks whole. Notes each try in the run's "pointed_ahead"; a block that fails is tried
        again at the next stop.
        """
        for name in list(self.not_pointed):
            ok, why = self.point({"target_object": name})
            edge = stance_of(self.latest()[1])["edge_distance"]
            self.run_rec["pointed_ahead"].append({"name": name, "ok": ok, "message": why, "edge_distance": edge})
            print(f"[stack_harness] point ahead at {name}, {edge:.2f} m from the edge: "
                  f"{'ok' if ok else 'FAILED'} {why!r}", flush=True)
            if ok:
                self.not_pointed.remove(name)

    def send(self, step):
        """Send a step's goal and wait for its result; return (success, message, wall_timeout, result or None)."""
        if step["skill"] not in self.skills:
            return False, f"no {step['skill']} skill in this custom_ros_messages", False, None
        client, build = self.skills[step["skill"]]
        if not client.wait_for_server(timeout_sec=30.0):
            return False, f"no /skill/{step['skill']} server", False, None
        future = client.send_goal_async(build(step))
        guard = time.time() + WALL_GUARD * self.timeout_for(step["skill"]) + WALL_SLACK
        while not future.done() and time.time() < guard:
            self.spin()
        handle = future.result() if future.done() else None
        if handle is None or not handle.accepted:
            return False, "goal rejected", False, None
        result = handle.get_result_async()
        while not result.done() and time.time() < guard:
            self.spin()
        if not result.done():
            cancel = handle.cancel_goal_async()
            end = time.time() + 5.0
            while not cancel.done() and time.time() < end:
                self.spin()
            return False, "no result within the wall guard", True, None
        r = result.result().result
        return bool(r.success), r.message, False, r

    # -- one run

    def arm_for(self, step, body):
        """Return the arm a step uses: its own, else the one whose pinch frame is nearest the block."""
        if step.get("arm") in ("left", "right"):
            return step["arm"]
        _, pelvis, cubes = self.latest()
        best, arm = None, "right"
        for a, frame in PINCH_FRAMES.items():
            T = self.lookup("pelvis", frame)
            if T is None or body not in cubes:
                continue
            d = np.linalg.norm((pelvis @ T)[:3, 3] - cubes[body][:3, 3])
            if best is None or d < best:
                best, arm = d, a
        return arm

    @staticmethod
    def _gap_at(span, t, held, target):
        """Return the held block's bottom minus the target's top (m) at the sample nearest sim time t."""
        at = min(span, key=lambda x: abs(x[0] - t))[2]
        return float(at[held][2, 3] - at[target][2, 3] - BLOCK_SIDE)

    def gripper_open_time(self, arm, t0, t1):
        """Return the sim time in [t0, t1] the gripper started to open (open_start), or None."""
        return open_start([(t, mm) for t, mm in self.grip[arm] if t0 <= t <= t1])

    def fall_time(self, body, t0, t1):
        """Return the first sim time in [t0, t1] the block falls faster than FALL_SPEED, or None."""
        s = [x for x in self.samples_between(t0, t1) if body in x[2]]
        for (ta, _, ca), (tb, _, cb) in zip(s, s[1:]):
            if (cb[body][2, 3] - ca[body][2, 3]) / max(tb - ta, 1e-6) < -FALL_SPEED:
                return ta
        return None

    def run_step(self, step, state, ref):
        """Run one step; return its record. state: the held block, its arm and the tower placed so far.

        A step goal that both turns and translates is sent as two goals (split_goal), turn first,
        the translation re-expressed in the measured frame after the turn; the record is the
        translation's, with the turn's under "split_turn".
        """
        if step["skill"] == "step":
            parts = split_goal(*(float(step.get(k, 0.0)) for k in ("dx", "dy", "dyaw")))
            if len(parts) == 2:
                y0 = P.yaw(self.latest()[1])
                turn = self.run_step({**step, "dx": 0.0, "dy": 0.0, "dyaw": parts[0][2]}, state, ref)
                turned = math.remainder(P.yaw(self.latest()[1]) - y0, 2 * math.pi)  # rad, measured
                dx, dy = float(step.get("dx", 0.0)), float(step.get("dy", 0.0))
                c, s = math.cos(-turned), math.sin(-turned)
                rec = self.run_step({**step, "dx": c * dx - s * dy, "dy": s * dx + c * dy, "dyaw": 0.0}, state, ref)
                rec["split_turn"] = {k: turn.get(k) for k in ("outcome", "message", "moved", "residual_gt")}
                return rec
        # as an agent does before each goal; a block it cannot see is left to the skill's own search
        pointed = self.point(step)
        t0, pelvis0, cubes0 = self.latest()
        w0 = time.time()
        success, message, wall_timeout, result = self.send(step)
        t1, pelvis1, cubes1 = self.latest()
        rec = {"skill": step["skill"], "step": step, "success": success, "message": message,
               "wall_timeout": wall_timeout, "wall0": w0, "wall_s": time.time() - w0, "sim_s": t1 - t0,
               "pelvis_disp": float(np.linalg.norm(pelvis1[:2, 3] - pelvis0[:2, 3])),
               "pelvis_yaw_deg": math.degrees(math.remainder(P.yaw(pelvis1) - P.yaw(pelvis0), 2 * math.pi)),
               "loc_error": self.loc_error(ref), "pointed": pointed}
        span = self.samples_between(t0, t1)
        if step["skill"] in ("grasp", "place"):
            rec["found_by"] = found_by(message)
            rec["reach_direction"] = reach_direction(message)
        if step["skill"] == "locate":
            rec.update(self._locate_record(step, result, pelvis1, cubes1))
        elif step["skill"] == "step":
            rec.update(self._step_record(step, result, pelvis0, pelvis1))
        elif step["skill"] == "grasp":
            body = target_body(step["target_object"])
            rec["block"] = body
            state["held"] = None
            if body:
                # The hand the goal named, else the one whose pinch frame ends nearest the block
                # (after a grasp, the hand that holds it).
                arm = self.arm_for(step, body)
                rec["arm"] = rec["arm_used"] = arm
                zs = [c[body][2, 3] for _, _, c in span if body in c]
                rec["max_z"] = max(zs) if zs else None
                rec["lifted"] = bool(zs) and left_table(max(zs), self.rest_z)
                T = self.lookup("pelvis", PINCH_FRAMES[arm])
                # Only a held block has a meaningful pose in the pinch frame.
                if success and rec["lifted"] and T is not None and body in cubes1:
                    rel = P.invert(pelvis1 @ T) @ cubes1[body]
                    # tilt_deg: the held block's tilt from resting on a face, world frame (its
                    # axes against the pinch frame's depend on the grasp's yaw)
                    rec["in_pinch"] = {"xyz": [float(v) for v in rel[:3, 3]],
                                       "tilt_deg": P.tilt_from_up_deg(cubes1[body]),
                                       "dist": float(np.linalg.norm(rel[:3, 3]))}
                if rec["lifted"]:
                    state["held"], state["arm"] = body, arm
                    if body in state["placed"]:
                        state["placed"].remove(body)  # picked off a block it was placed on (a hand-over)
        elif step["skill"] == "place":
            target = target_body(step["place_target"])
            held = state.get("held")
            arm = released_arm(message) or step.get("arm") or state.get("arm") or "right"
            rec["arm_used"] = released_arm(message) or state.get("arm")
            rec.update(block=held, target=target, arm=arm, release=None)
            placed = state["placed"]
            # A placed block (the tower so far, its top the target) that moved during the step.
            rec["knocked"] = any(b in cubes1 and np.linalg.norm(cubes1[b][:3, 3] - cubes0[b][:3, 3]) > KNOCK_TOL
                                 for b in placed if b != target)
            if held:
                t_open = self.gripper_open_time(arm, t0, t1)
                t_fall = self.fall_time(held, t0, t1)
                # A fast descent while the hand still holds the block is the arm moving, not a
                # fall: a fall counts only when the block ends supported (on the table or a block).
                if t_fall is not None and not (span and held in span[-1][2]
                                               and supported(span[-1][2][held][2, 3], self.rest_z)):
                    t_fall = None
                # Lost in the carry: the block hung above the table at the step's start and fell
                # before the gripper opened. A place that never opened and dropped nothing is not.
                carried = bool(span) and held in span[0][2] and left_table(span[0][2][held][2, 3], self.rest_z)
                rec["carried_at_start"] = carried
                # The arm lowering the block is not a fall: with the gripper opening, the block
                # was dropped before only if it was already below the target's top then.
                rec["dropped_before"] = bool(carried and (
                    (t_open is None and t_fall is not None)
                    or (t_open is not None and target and span and self._gap_at(span, t_open, held, target) < -DROP_Z)))
                # The hand went down to the target, never opened and still holds the block.
                rec["kept_in_hand"] = bool(
                    carried and not success and t_open is None and t_fall is None and target
                    and left_table(span[-1][2][held][2, 3] if held in span[-1][2] else -np.inf, self.rest_z)
                    and came_down_on(span, held, target))
                tr, source = (t_open, "gripper") if t_open is not None else (t_fall, "fall")
                if tr is not None and target and span:
                    # at the open: the last sample at or before the aperture starts to grow
                    at = sample_at_or_before(span, tr)[2]
                    d = at[held][:3, 3] - at[target][:3, 3]
                    rec["release"] = {
                        "t": tr - t0, "source": source, "dxy": float(np.linalg.norm(d[:2])),
                        "gap": float(d[2] - BLOCK_SIDE),
                        "target_moved": float(np.linalg.norm(at[target][:3, 3] - cubes0[target][:3, 3])),
                        **offset_vectors(at[held], at[target])}
                    # where it came to rest: the step's last sample, the retreat done
                    end = span[-1][2]
                    d = end[held][:3, 3] - end[target][:3, 3]
                    rec["rest"] = {"dxy": float(np.linalg.norm(d[:2])), "dz": float(d[2] - BLOCK_SIDE),
                                   "tilt_deg": P.tilt_from_up_deg(end[held]), **offset_vectors(end[held], end[target])}
                if rec["release"] is not None:
                    if target and target not in placed:
                        placed.append(target)
                    placed.append(held)
            if rec["release"] is not None or not success:
                state["held"] = None
        return rec

    def _locate_record(self, step, result, pelvis, cubes):
        """Return a locate's camera and its position's error against the block's true centre, pelvis frame.

        The error is the returned point (pelvis frame at detection) minus the true centre
        in the pelvis frame at the result: {"xy": m, "z": m}; the robot stands still between.
        """
        body = target_body(step["target_object"])
        out = {"block": body, "camera": None, "position": None, "error": None}
        if result is None:
            return out
        out["camera"] = result.camera or None
        if result.success and body in cubes:
            p = result.position.point
            est = np.array([p.x, p.y, p.z])
            true = (P.invert(pelvis) @ cubes[body])[:3, 3]
            out["position"] = [float(v) for v in est]
            out["error"] = {"xy": float(np.linalg.norm(est[:2] - true[:2])), "z": float(est[2] - true[2]),
                            "frame": result.position.header.frame_id}
        return out

    def _locate_goal(self, step):
        """Return a SkillLocate goal: the object, the arm ('' = head, then both hands)."""
        from custom_ros_messages.action import SkillLocate
        g = SkillLocate.Goal()
        g.target_object = step["target_object"]
        g.arm = step.get("arm", "")
        g.timeout.sec = int(self.step_timeout)
        return g

    def _step_record(self, step, result, pelvis0, pelvis1):
        """Return a step's outcome, moved_* and its ground-truth residual; done when within STEP_DONE_TOL."""
        dx, dy, dyaw = (float(step.get(k, 0.0)) for k in ("dx", "dy", "dyaw"))
        lin, ang = step_residual(pelvis0, pelvis1, dx, dy, dyaw)
        out = {"residual_gt": [lin, ang],
               "done": bool(lin <= STEP_DONE_TOL[0] and ang <= STEP_DONE_TOL[1])}
        if result is not None:
            out.update(outcome=STEP_OUTCOMES.get(int(result.outcome), str(result.outcome)),
                       moved=[float(result.moved_dx), float(result.moved_dy), float(result.moved_dyaw)])
        return out

    def reach_stance(self, band, max_steps=MAX_STANCE_STEPS, backoff=True, edge_only=False):
        """Step the robot into the stance band from ground truth; return the stance record.

        The test side plays a caller with perfect knowledge of the pelvis pose here. Once
        per bringup (and again when a forward step answers that the map has not seen the
        edge) it first steps back BACKOFF_DX, so the navigation map sees the table's edge;
        then stance_action's corrections in its order (each kind once, side-steps at most
        MAX_SIDE_STEPS), at most `max_steps` goals in all. Every finished step is re-measured
        and the next decided from ground truth: REACHED, BLOCKED, STALLED, OVERSHOT and any
        outcome code the harness does not know alike. A step with no result ends it; one
        HALTED or refused on stale odometry is retried after 1 s of sim time; any other
        refusal spends its correction; an UNSTEADY one waits 2 s, counted in "unsteady".
        Reached means inside the band by ground truth at the end.

        With self.stance_retries (--stance-retries N), a forward edge move that ends BLOCKED or
        STALLED out of the band, or out of the band yawed past MARGINAL_YAW (which would mark the
        base wandered), without having walked over twice its request (retry_due), starts the
        corrections over, up to N times, once the legs are steady (retry_legs_ok; legs that stay marginal skip it):
        from near the edge stance_action backs off to TURN_EDGE, squares the yaw and
        re-approaches. Each retry allows 3 more goals.
        """
        t0, w0 = self.latest()[0], time.time()
        before = stance_of(self.latest()[1])
        rec = {"band": band, "before": before, "steps": [], "reached": False, "message": "", "wall0": w0}

        def send(kind, dx, dy, dyaw):
            """Send one step goal and record it; return its record."""
            s = self.run_step({"skill": "step", "dx": dx, "dy": dy, "dyaw": dyaw},
                              {"held": None, "placed": []}, (None, None))
            s["kind"] = kind
            s["stance_after"] = stance_of(self.latest()[1])
            rec["steps"].append(s)
            self.check_wandered(math.hypot(dx, dy), s["pelvis_disp"], s["stance_after"], band, kind)
            print(f"[stack_harness] stance {kind} ({dx:+.3f}, {dy:+.3f}, {dyaw:+.3f}): {s.get('outcome')} "
                  f"{s['message']!r} -> edge {s['stance_after']['edge_distance']:.3f} y "
                  f"{s['stance_after']['y']:+.3f} yaw {s['stance_after']['yaw']:+.3f}", flush=True)
            return s

        self.point_ahead()
        fresh = {"yaw": False, "back": False, "edge": 0, "y": 0, "y_blocked": False}
        done = dict(fresh)
        retries = 0 if edge_only else self.stance_retries
        max_steps += 3 * retries
        why = f"all {max_steps} steps used"
        while len(rec["steps"]) < max_steps and not self.base_wandered:
            kind, (dx, dy, dyaw) = stance_action(stance_of(self.latest()[1]), band, done, edge_only, self.coarse_stance,
                                                 self.approach_max)
            if kind in ("ok", "stop"):
                why = "no correction left to try"
                break
            # The step back that lets the map see the edge: only before a forward edge move (a
            # robot already in band, or one that only needs a turn or a side-step, stays put).
            if backoff and not self.backed_off and kind == "edge" and dx > 0:
                s = send("backoff", BACKOFF_DX, 0.0, 0.0)
                self.backed_off = True
                done["edge"] = 0  # the approach is still to come
                self.point_ahead()
            else:
                s = send(kind, dx, dy, dyaw)
                stale = "odometry" in (s["message"] or "")
                if kind in ("y", "edge"):
                    # a walk cut to the longest one is only a part of the approach
                    part = (kind == "edge" and dx > 0 and s.get("outcome") == "REACHED"
                            and math.hypot(dx, dy) >= self.approach_max - 1e-6)
                    done[kind] += 0 if stale or part else 1
                    done["y_blocked"] |= kind == "y" and s.get("outcome") in ("STALLED", "UNSTEADY")
                elif not stale:
                    done[{"back_to_turn": "back"}.get(kind, kind)] = True
                if STEP_BACK_FIRST in (s["message"] or ""):
                    self.backed_off = False
                runaway = s["pelvis_disp"] is not None and s["pelvis_disp"] > 2 * math.hypot(dx, dy)
                if retries > 0 and retry_due(kind, dx, s.get("outcome"), self.base_wandered, runaway,
                                             stance_ok(s["stance_after"], band)):
                    ok, why = self.retry_legs_ok(send)
                    if not ok:
                        rec["retry_skipped"] = why
                        rec["message"] = f"stance retry skipped: {why}"
                        print(f"[stack_harness] stance retry skipped: {why}", flush=True)
                        break
                    retries -= 1
                    rec["retries"] = rec.get("retries", 0) + 1
                    self.base_wandered = False
                    done = dict(fresh)
                    print(f"[stack_harness] stance retry {rec['retries']}: the approach ended "
                          f"{s.get('outcome')} out of the band; backing off, squaring and re-approaching",
                          flush=True)
            if s.get("outcome") is None:
                rec["message"] = f"step failed: {s['message']}"
                break
            if s["outcome"] in ("HALTED", "REFUSED") and "odometry" in (s["message"] or ""):
                # odometry briefly stale: give it a second, then try the same correction again
                rec["message"] = s["message"]
                self.wait_sim(1.0)
            elif s["outcome"] in ("REFUSED", "HALTED"):
                rec["message"] = s["message"]  # that correction is spent; go on with the others
            elif s["outcome"] == "UNSTEADY":
                # the legs did not settle inside their margins: let them settle
                rec["message"] = s["message"]
                rec["unsteady"] = rec.get("unsteady", 0) + 1
                self.wait_sim(2.0)
        rec["after"] = stance_of(self.latest()[1])
        # an edge-only restance corrects the edge distance alone, so only that decides it
        rec["reached"] = (not stance_error(rec["after"], band)["edge_distance"]) if edge_only \
            else stance_ok(rec["after"], band)
        if rec["reached"]:
            rec["message"] = ""
        else:
            if self.base_wandered:
                why = "the base went astray, so no further move"
            rec["message"] = (f"stance not reached after {len(rec['steps'])} of at most {max_steps} steps: "
                              + (rec["message"] or why))
        rec["sim_s"], rec["wall_s"] = self.latest()[0] - t0, time.time() - w0
        return rec

    def check_wandered(self, request, moved, stance, band, kind=""):
        """Mark the base as wandered (no more base moves this run) after a move that went more than twice
        its request (m), or that left the stance outside the band with the yaw beyond MARGINAL_YAW.

        The yaw is measured from the intended heading: the band's yaw turned by the arm-side turns
        asked for this run (self.turned), so the turns the harness chose do not count as wander.
        """
        intended = band.get("yaw", 0.0) + getattr(self, "turned", 0.0)
        yaw = abs(math.remainder(intended - stance["yaw"], 2 * math.pi))
        out = stance_error(stance, band)["edge_distance"] or abs(band["y"] - stance["y"]) > band["y_tol"]
        if (request > 0 and moved > 2 * request) or (kind not in ("backoff", "back_to_turn", "recover", "arm-side-turn", "far-row", "arm-side back") and out and yaw > MARGINAL_YAW):
            if not self.base_wandered:
                print(f"[stack_harness] base_wandered after a {kind} move: requested {request:.3f} m, moved "
                      f"{moved:.3f} m, yaw {yaw:.3f} rad; no further base move this run", flush=True)
            self.base_wandered = True

    def arm_side_stance(self, step, state, rec, k, band):
        """Before a grasp or place, side-step so the target stands on the working arm's side, and
        bring a far-row target's edge distance to FAR_ROW_EDGE; record each move as an arm_side_step.

        The target is the block to grasp, or the place's target block; the working arm is the
        grasp's (named, else the block's side), or the holding hand. Ground truth, as the caller's
        stand-in for its own measurement.
        """
        cubes, pelvis = self.latest()[2], self.latest()[1]
        name = step.get("target_object") if step["skill"] == "grasp" else step.get("place_target")
        body = target_body(name)
        if body not in cubes:
            return
        local = (P.invert(pelvis) @ cubes[body])[:3, 3]
        arm = step.get("arm") or (state.get("arm") if step["skill"] == "place" else None) \
            or ("left" if local[1] > 0 else "right")
        # Up to ARM_SIDE_STEPS steps of at most side_step_max toward the aim, each re-measured, stopping
        # once the target is ARM_SIDE_MIN to the arm's side; a side-step that leaves the edge distance
        # under ARM_SIDE_EDGE_MIN is followed by one step back to ARM_SIDE_BACK_TO. A step reporting the
        # legs' stance marginal (or UNSTEADY) stops this call's steps only; the next grasp or place
        # may side-step again.
        legs_marginal = False
        tries = ARM_SIDE_STEPS
        for _ in range(tries):
            if legs_marginal or self.base_wandered:
                break
            local = (P.invert(self.latest()[1]) @ self.latest()[2][body])[:3, 3]
            dyaw = arm_side_turn(local[0], local[1], arm)
            if dyaw is not None:
                dyaw = capped_turn(dyaw, stance_of(self.latest()[1])["yaw"], band.get("yaw", 0.0), self.yaw_cap)
            if dyaw is None:
                break
            p0 = self.latest()[1][:2, 3].copy()
            r = self.run_step({"skill": "step", "dx": 0.0, "dy": 0.0, "dyaw": dyaw}, {"held": None, "placed": []},
                              (None, None))
            self.turned += dyaw
            after = (P.invert(self.latest()[1]) @ self.latest()[2][body])[:3, 3]
            moved = float(np.linalg.norm(self.latest()[1][:2, 3] - p0))
            rec.setdefault("arm_side_steps", []).append({
                "at_step": k, "skill": step["skill"], "arm": arm, "kind": "turn", "request": dyaw,
                "target_y_before": float(local[1]), "target_y_after": float(after[1]), "outcome": r.get("outcome"),
                "message": r.get("message"), "moved_gt": moved})
            print(f"[stack_harness] arm-side turn {dyaw:+.3f} rad for the {arm} arm: target y {local[1]:+.3f} -> "
                  f"{after[1]:+.3f} ({r.get('outcome')}, drift {moved:.3f} m)", flush=True)
            self.check_wandered(0.15, moved, stance_of(self.latest()[1]), band, "arm-side-turn")
            legs_marginal = (STANCE_MARGINAL_MSG in (r.get("message") or "")
                             or r.get("outcome") == "UNSTEADY")
            st = stance_of(self.latest()[1])
            back = arm_side_back(st["edge_distance"])
            if back is not None and not legs_marginal and not self.base_wandered:
                c, s_ = math.cos(st["yaw"]), math.sin(st["yaw"])
                p0 = self.latest()[1][:2, 3].copy()
                r = self.run_step({"skill": "step", "dx": c * back, "dy": -s_ * back, "dyaw": 0.0},
                                  {"held": None, "placed": []}, (None, None))
                moved = float(np.linalg.norm(self.latest()[1][:2, 3] - p0))
                rec["arm_side_steps"].append({
                    "at_step": k, "skill": step["skill"], "kind": "back", "request": back,
                    "edge_before": st["edge_distance"], "edge_after": stance_of(self.latest()[1])["edge_distance"],
                    "outcome": r.get("outcome"), "message": r.get("message"), "moved_gt": moved})
                self.check_wandered(abs(back), moved, stance_of(self.latest()[1]), band, "arm-side back")
        st = stance_of(self.latest()[1])
        if cubes[body][0, 3] > TABLE_NEAR_X + FAR_ROW_X and not self.base_wandered:
            aim = self.far_row_place_aim if step["skill"] == "place" and self.far_row_place_aim else FAR_ROW_AIM
            dX = far_row_move(st["edge_distance"], aim,
                             FAR_ROW_EDGE if aim == FAR_ROW_AIM else aim + STEP_MIN_MOVE)
            if dX is not None:
                p0 = self.latest()[1][:2, 3].copy()
                c, s_ = math.cos(st["yaw"]), math.sin(st["yaw"])
                r = self.run_step({"skill": "step", "dx": c * dX, "dy": -s_ * dX, "dyaw": 0.0},
                                  {"held": None, "placed": []}, (None, None))
                backed = needs_edge_backoff(r.get("outcome"), r.get("message"), dX) and \
                    self.edge_seen_backoff(st["edge_distance"] - dX, "far-row move")
                moved = float(np.linalg.norm(self.latest()[1][:2, 3] - p0))
                rec.setdefault("arm_side_steps", []).append({
                    "at_step": k, "skill": step["skill"], "kind": "far_row", "request": dX,
                    "edge_before": st["edge_distance"], "edge_after": stance_of(self.latest()[1])["edge_distance"],
                    "outcome": r.get("outcome"), "message": r.get("message"), "moved_gt": moved,
                    "through_backoff": bool(backed)})
                if not backed:
                    # the back-off walks out to EDGE_SEEN_BACK and in again by design
                    self.check_wandered(abs(dX), moved, stance_of(self.latest()[1]), band, "far-row")

    def still_holding(self, state):
        """Return whether the block `state` says is held is above the table by ground truth."""
        held = state.get("held")
        cubes = self.latest()[2]
        return bool(held) and held in cubes and self.rest_z is not None and left_table(cubes[held][2, 3], self.rest_z)

    def edge_seen_backoff(self, wanted_edge, why):
        """Do what a "step back that far first" refusal asks, once per run; return whether the forward move ran.

        One backward step to at least EDGE_SEEN_BACK from the edge (so the map sees it), then one
        forward step to `wanted_edge` (m). Counts against no budget; recorded in the run as
        "edge_seen_backoff". A backward step refused, failed, HALTED or UNSTEADY ends it there.
        """
        if self.edge_backoff_done or self.base_wandered or self.holding:
            # SAFETY: not while a hand holds a block: walking back leaves the held block's
            # returns in the OctoMap ahead of the robot, and the walk back in stops on them.
            return False
        self.edge_backoff_done = True
        st0 = stance_of(self.latest()[1])
        entry = {"why": why, "edge_before": st0["edge_distance"], "wanted": wanted_edge}
        self.run_rec.setdefault("edge_seen_backoff", []).append(entry)

        def move(dX):
            """Step dX (m, world +x toward the table) at the current yaw; return the step's record."""
            st = stance_of(self.latest()[1])
            c, s_ = math.cos(st["yaw"]), math.sin(st["yaw"])
            return self.run_step({"skill": "step", "dx": c * dX, "dy": -s_ * dX, "dyaw": 0.0},
                                 {"held": None, "placed": []}, (None, None))

        back = move(min(0.0, st0["edge_distance"] - EDGE_SEEN_BACK))
        entry.update(back_outcome=back.get("outcome"), edge_far=stance_of(self.latest()[1])["edge_distance"])
        print(f"[stack_harness] edge_seen_backoff ({why}): back to {entry['edge_far']:.3f} m: {back.get('outcome')}",
              flush=True)
        if back.get("outcome") in (None, "REFUSED", "UNSTEADY", "HALTED"):
            entry["edge_after"] = entry["edge_far"]
            return False
        fwd = move(stance_of(self.latest()[1])["edge_distance"] - wanted_edge)
        entry.update(forward_outcome=fwd.get("outcome"), edge_after=stance_of(self.latest()[1])["edge_distance"])
        print(f"[stack_harness] edge_seen_backoff: forward to {entry['edge_after']:.3f} m (wanted {wanted_edge:.3f}): "
              f"{fwd.get('outcome')}", flush=True)
        return True

    def step_and_retry(self, step, first, vec, before, state, ref):
        """Step by `vec` (the skill's reach request), then retry `step` from the state before it.

        Returns the retry's record with "reach_retries": the earlier attempts' list plus this
        one (the attempt it follows, the step's record, the stance before and after it).
        """
        hinted = vec
        # a step inside the skill's tolerance is answered at once, unmoved
        vec = (*scale_reach(vec[:2]), vec[2])
        stance0, p0 = stance_of(self.latest()[1]), self.latest()[1][:2, 3].copy()
        st = self.run_step({"skill": "step", "dx": vec[0], "dy": vec[1], "dyaw": vec[2]}, {"held": None, "placed": []},
                           (None, None))
        sends = 1
        while (any(vec[:2]) and sends < REACH_STEP_SENDS and st.get("outcome") not in (None, "REFUSED", "HALTED", "UNSTEADY")
               and not needs_edge_backoff(st.get("outcome"), st.get("message"), vec[0])):
            # what is left of the step, in the frame the robot stands in now (ground truth, the
            # caller's stand-in for its own odometry)
            pelvis = self.latest()[1]
            yaw0 = stance0["yaw"]
            gx = p0[0] + math.cos(yaw0) * vec[0] - math.sin(yaw0) * vec[1]
            gy = p0[1] + math.sin(yaw0) * vec[0] + math.cos(yaw0) * vec[1]
            rem = P.invert(pelvis) @ np.array([gx, gy, pelvis[2, 3], 1.0])
            if math.hypot(rem[0], rem[1]) < max(STEP_MIN_MOVE, 0.5 * math.hypot(*vec[:2])):
                break
            left = scale_reach((float(rem[0]), float(rem[1])))
            print(f"[stack_harness] reach step landed short; sending the rest ({left[0]:+.3f}, {left[1]:+.3f})",
                  flush=True)
            st = self.run_step({"skill": "step", "dx": left[0], "dy": left[1], "dyaw": 0.0},
                               {"held": None, "placed": []}, (None, None))
            sends += 1
        if needs_edge_backoff(st.get("outcome"), st.get("message"), vec[0]) and \
                self.edge_seen_backoff(stance0["edge_distance"] - vec[0], f"reach step for {step['skill']}"):
            st = {**st, "outcome": "EDGE_SEEN_BACKOFF"}  # the move was made through the back-off
        stance1 = stance_of(self.latest()[1])
        moved = float(np.linalg.norm(self.latest()[1][:2, 3] - p0))  # m, ground truth
        turned = math.remainder(stance1["yaw"] - stance0["yaw"], 2 * math.pi)  # rad, ground truth
        print(f"[stack_harness] stepped ({vec[0]:+.3f}, {vec[1]:+.3f}, {vec[2]:+.2f} rad) for reach: {st.get('outcome')}; "
              f"retrying {step['skill']}", flush=True)
        entry = {
            "vector": list(vec), "hinted": list(hinted), "moved_gt": moved, "turned_gt": turned,
            "did_not_move": did_not_move(vec, moved, turned), "sends": sends,
            "after": {"success": first["success"], "message": first["message"]},
            "step": {k: st.get(k) for k in ("outcome", "message", "moved", "residual_gt", "done")},
            "stance_before": stance0, "stance_after": stance1}
        entry["refused_after_moving"] = st.get("outcome") == "REFUSED" and not entry["did_not_move"]
        if entry["did_not_move"]:
            # nothing changed: retrying the skill would repeat the refusal
            first["reach_retries"] = first.get("reach_retries", []) + [entry]
            first["reach_stopped"] = True
            return first
        state.clear()
        state.update({**before, "placed": list(before["placed"])})
        s = self.run_step(step, state, ref)
        s["reach_retries"] = first.get("reach_retries", []) + [entry]
        return s

    def reset(self, log, place_robot=False):
        """Reset between runs; return None when ready, else the reason. Each step goes into `log`.

        In order: open both grippers (/<arm>/gripper/open, the skills' open) and wait until
        both report at least GRIPPER_OPEN_MM; /sim/reset_objects and the blocks at rest at
        their start poses; the skills node's /golem_skills/reset_memory (object memory and
        hold state), or a warning when the node has none; the arms at 'prep' (raise_arms); the
        robot standing. Nothing is cancelled: the previous run's skill has returned.
        """
        log["grippers_open"] = {a: bool(self.call(c)) for a, c in self.open_clis.items()}
        log["grippers_open_mm"] = None
        opened = self.wait_until(lambda: all(self.grip[a] and self.grip[a][-1][1] >= GRIPPER_OPEN_MM
                                             for a in self.grip), 5.0)
        log["grippers_open_mm"] = {a: (self.grip[a][-1][1] if self.grip[a] else None) for a in self.grip}
        if not opened:
            log["warning"] = "a gripper did not report open"
        if self.call(self.reset_cli) is None:
            return "no /sim/reset_objects (is GOLEM_SIM_EXPERIMENT=1?)"
        log["objects_reset"] = True
        if not self.wait_until(self.blocks_reset, 10.0):
            return "the blocks did not come to rest at their start poses"
        top = table_top(self.latest()[2])
        if top is None:
            return "the blocks moved before the table height could be measured"
        check_table_height(self.task, top)
        print(f"[stack_harness] {self.task}: measured table height {top:.3f} m", flush=True)
        self.rest_z = top + BLOCK_SIDE / 2
        log["table_top"] = top
        r = self.call(self.memory_cli, timeout=2.0)
        log["memory_reset"] = None if r is None else {"success": bool(r.success), "message": r.message}
        if r is None:
            print("[stack_harness] WARNING: no /golem_skills/reset_memory: the skills' memory and hold state "
                  "carry over from the last run (restart the bringup between runs)", flush=True)
        reason = self.raise_arms(log)
        if reason is not None:
            return reason
        if not self.standing():
            return "robot_fell"
        if place_robot and self.runs_started > 1:
            return self.reset_stance(log)  # a later run in the same bringup: undo the last run's drift
        return None

    def raise_arms(self, log):
        """Send both hands to the skills' 'prep' posture; return None once there, else the reason.

        A step leaves the arms where they are, and with the hands where the controller starts
        them, ahead and low, it rightly refuses the way over the blocks to the stance.
        """
        from custom_ros_messages.action import GraspFrameTarget
        from golem_skills.robots import H12_PREP
        goal = GraspFrameTarget.Goal()
        for arm, pose in H12_PREP.items():
            target = getattr(goal, arm)
            target.header.frame_id = "pelvis"
            for axis, value in zip("xyz", pose):
                setattr(target.pose.position, axis, value)
            for axis, value in zip("xyzw", pose[3:]):
                setattr(target.pose.orientation, axis, value)
        goal.timeout.sec = 10
        log["prep"] = None
        if not self.arm_cli.wait_for_server(timeout_sec=10.0):
            return "no /grasp_frame_target"
        sent = self.arm_cli.send_goal_async(goal)
        if not self.wait_until(sent.done, 5.0) or not sent.result().accepted:
            return "the arm controller did not take the goal to 'prep'"
        result = sent.result().get_result_async()
        if not self.wait_until(result.done, 15.0):
            return "the arms' goal to 'prep' did not end"
        log["prep"] = result.result().result.message
        return None if result.result().result.success else f"the arms are not at 'prep': {log['prep']}"

    def reset_stance(self, log):
        """Bring the robot back to a known start: RESET_EDGE from the edge, squared; return None or the reason.

        The sim keeps the robot where the last run left it (only the objects reset), so its
        drift would carry over. These steps belong to the reset, not to the stance budget.
        A robot more than RESET_MAX_Y from the table's centre line afterwards fails the run
        as stance at once ("stance: ..." reason).
        """
        log["reset_steps"] = []

        def send(kind, dx, dy, dyaw):
            """Send one reset step and log it."""
            r = self.run_step({"skill": "step", "dx": dx, "dy": dy, "dyaw": dyaw}, {"held": None, "placed": []},
                              (None, None))
            log["reset_steps"].append({"kind": kind, "outcome": r.get("outcome"), "message": r["message"],
                                       "after": stance_of(self.latest()[1])})

        if "step" not in self.skills:
            return None
        st = stance_of(self.latest()[1])
        back = executable(st["edge_distance"] - RESET_EDGE)
        if back is not None and back < 0:
            c, s = math.cos(st["yaw"]), math.sin(st["yaw"])
            send("back", c * back, -s * back, 0.0)
        st = stance_of(self.latest()[1])
        if abs(st["yaw"]) > RESTANCE_YAW_TOL:
            send("yaw", 0.0, 0.0, math.remainder(-st["yaw"], 2 * math.pi))
        st = stance_of(self.latest()[1])
        log["start"] = st
        if abs(st["y"]) > RESET_MAX_Y:
            return f"stance: {abs(st['y']):.2f} m from the table's centre line after the reset (limit {RESET_MAX_Y})"
        return None

    def run_sequence(self, seq, index, use_stance=True):
        """Run one sequence once; return its record.

        With use_stance, the stance phase (reach_stance) runs first, to the sequence's
        stance, and again before each step that carries its own "stance".
        """
        seed = None
        if seq.get("shuffle"):
            seed = SHUFFLE_SEED if SHUFFLE_SEED is not None else int.from_bytes(os.urandom(4), "little")
            seq = shuffled_tower(seq, seed)
            print(f"[stack_harness] {seq['name']}#{index} random order (seed {seed}): {' <- '.join(seq['tower'])}",
                  flush=True)
        rec = {"sequence": seq["name"], "run": index, "shuffle_seed": seed, "tower": seq["tower"], "steps": [], "passed": False,
               "stances": [], "step_lin_tol": STEP_LIN_TOL}
        self.runs_started += 1
        self.base_wandered = False  # set by a base move that went astray: no further base move this run
        self.turned = 0.0
        self.edge_backoff_done = False
        self.holding = False
        self.run_rec = rec
        self.not_pointed = block_names(seq) if use_stance else []
        rec["pointed_ahead"] = []
        rec["reset"] = {}
        why = self.reset(rec["reset"], place_robot=use_stance)
        if why is not None:
            failure = "robot_fell" if why == "robot_fell" else ("stance" if why.startswith("stance:") else "skill_error")
            rec.update(error=why, failure=failure, robot_fell=why == "robot_fell", stance_failed=failure == "stance")
            return rec
        rec["visual_servo"] = self.visual_servo
        rec["arm_side_stance"] = self.arm_side
        rec["task"], rec["table_top"] = self.task, rec["reset"].get("table_top")
        t_start = self.latest()[0]
        ref = (self.lookup(SLAM_FRAME, "pelvis"), self.latest()[1])
        state = {"held": None, "placed": []}
        rec["restances"] = []
        band = seq["stance"]  # the stance the robot holds to now (a step may move it)
        for k, step in enumerate(seq["steps"]):
            want = seq["stance"] if k == 0 else step.get("stance")
            if want is not None and self.coarse_stance:
                want = coarse_band(want)
            if want is not None:
                band = want
            if step["skill"] == "grasp" and not step.get("arm"):
                # The caller picks the hand for the later place: from where the blocks stand now.
                place = next((x for x in seq["steps"][k + 1:] if x["skill"] == "place"), None)
                cubes = self.latest()[2]
                block, target = target_body(step["target_object"]), place and target_body(place["place_target"])
                if block in cubes and target in cubes:
                    arm = grasp_arm(cubes[block][1, 3], cubes[target][1, 3])
                    if arm:
                        step = {**step, "arm": arm, "arm_rule": f"{target} stands in the {arm} column"}
            self.holding = bool(state.get("held"))
            if use_stance and self.arm_side and step["skill"] in ("grasp", "place"):
                self.arm_side_stance(step, state, rec, k, band)
            if step["skill"] in ("grasp", "place"):
                # What the skill will cope with: the stance before it, and whether it drifted.
                now = stance_of(self.latest()[1])
                rec.setdefault("skill_stances", []).append({"at_step": k, "skill": step["skill"], "stance": now,
                                                            "drift": stance_drift(now, band)})
                if rec["skill_stances"][-1]["drift"]:
                    rec["stance_drift"] = rec.get("stance_drift", 0) + 1
            if (use_stance and want is None and not self.base_wandered and not self.coarse_stance
                    and needs_restance(stance_of(self.latest()[1]), band, step["skill"])):
                # Only the edge distance is restored before a grasp or place, by one move (two when
                # the first ends outside the band); no turn or side-step (a turn's back-off strands
                # the robot where the step skill will not approach); the skill may still refuse
                # for reach, which the reach retry handles.
                st = self.reach_stance(band, RESTANCE_MOVES, backoff=False, edge_only=True)
                st.update(at_step=k, skill=step["skill"], held=state.get("held"))
                rec["restances"].append(st)
                print(f"[stack_harness] restance before {step['skill']}: {stance_line(st)}", flush=True)
                if state.get("held") and not self.still_holding(state):
                    rec["lost_in_step"] = state["held"]
                    rec["error"] = f"{state['held']} was lost during a restance step"
                    rec["steps"] += [{"skill": x["skill"], "step": x, "not_run": True, "success": False}
                                     for x in seq["steps"][k:]]
                    break
            if use_stance and want is not None:
                st = self.reach_stance(want)
                rec["stances"].append(st)
                st["marginal"] = not st["reached"] and stance_marginal(st["after"], want)
                if st["marginal"]:
                    # Run anyway, flagged, to learn what a marginal stance costs.
                    rec["stance_marginal"] = True
                    yaw = math.remainder(want.get("yaw", 0.0) - st["after"]["yaw"], 2 * math.pi)
                    if abs(yaw) > want["yaw_tol"]:
                        rec["stance_marginal_yaw"] = yaw  # rad, how far the yaw stayed off
                if (k == 0 and self.opening_backoff and (st["reached"] or st["marginal"])
                        and not self.edge_backoff_done and not self.backed_off):
                    # The opening sighting: once, with both hands empty, step back until the map
                    # sees the table's edge and walk in again, so /skill/step allows the forward
                    # steps before a later grasp or place (it caps them until the map has the edge).
                    self.edge_seen_backoff(stance_of(self.latest()[1])["edge_distance"], "opening sighting")
                    if not stance_ok(stance_of(self.latest()[1]), want):
                        st = self.reach_stance(want, backoff=False)
                        st["opening_restance"] = True
                        rec["stances"].append(st)
                    st["after"] = stance_of(self.latest()[1])
                    st["reached"] = stance_ok(st["after"], want)
                    st["marginal"] = not st["reached"] and stance_marginal(st["after"], want)
                if not st["reached"] and not st["marginal"]:
                    rec["stance_failed"] = True
                    rec["error"] = st["message"]
                    rec["steps"] += [{"skill": x["skill"], "step": x, "not_run": True, "success": False}
                                     for x in seq["steps"][k:]]
                    break
            if k == 0:
                views = {cam: self.camera_view(cam) for cam in CAMERA_FRAMES}
                rec["head_view"], rec["camera_views"] = views["head"], views
                print(f"[stack_harness] camera views: " + "; ".join(
                    f"{cam} sees {v['sees']} centres {v['centre_px']}" if v else f"{cam} unknown"
                    for cam, v in views.items()), flush=True)
            before = {**state, "placed": list(state["placed"])}
            s = self.run_step(step, state, ref)
            if STANCE_MARGINAL_MSG in (s.get("message") or ""):
                # The skill found the legs' margin too small to go on; its 'step to re-place the
                # feet' is not chained (the step skill refuses it): end the run.
                rec["stance_marginal_fail"] = True
                rec["steps"].append(s)
                rec["steps"] += [{"skill": x["skill"], "step": x, "not_run": True, "success": False}
                                 for x in seq["steps"][k + 1:]]
                break
            vec = reach_step(s.get("message")) if step["skill"] in ("grasp", "place") else None
            while not self.coarse_stance and retry_for_reach(s, vec, self.still_holding(before) if step["skill"] == "place" else True):
                s = self.step_and_retry(step, s, vec, before, state, ref)
                rec["reach_steps"] = rec.get("reach_steps", 0) + 1
                vec = reach_step(s.get("message"))
            rec["steps"].append(s)
            print(f"[stack_harness] {seq['name']}#{index} {step['skill']} "
                  f"{step.get('target_object') or step.get('place_target') or ''}: "
                  f"{'ok' if s['success'] else 'FAILED'} {s['message']!r}", flush=True)
            if not self.standing():
                rec["robot_fell"] = True
            ok = s.get("done") if step["skill"] == "step" else (True if step["skill"] == "locate" else s["success"])
            if not ok or rec.get("robot_fell"):
                # The rest of the sequence depends on this step: record it as not run.
                done = len(rec["steps"])
                rec["steps"] += [{"skill": st["skill"], "step": st, "not_run": True, "success": False}
                                 for st in seq["steps"][done:]]
                break
        kinds = [x.get("kind") for st in rec["stances"] + rec["restances"] for x in st["steps"]]
        kinds += [x["kind"] for x in rec["reset"].get("reset_steps", [])]
        rec["arm_side_moves"] = len(rec.get("arm_side_steps", []))
        rec["base_wandered"] = self.base_wandered
        rec["corrections"] = {"side_steps": kinds.count("y"), "turns": kinds.count("yaw"),
                              "back": kinds.count("back") + kinds.count("back_to_turn") + kinds.count("backoff"),
                              "edge": kinds.count("edge"), "steps": len(kinds)}
        locates = [x for x in rec["steps"] if x["skill"] == "locate" and not x.get("not_run")]
        rec["locates"] = {"sent": len(locates), "found": sum(bool(x["success"]) for x in locates)}
        if not self.wait_sim(SETTLE_S):
            rec["error"] = "the sim stalled while settling"
        t_end, pelvis, final = self.latest()
        rec["robot_fell"] = rec.get("robot_fell") or any(
            p[2, 3] < MIN_PELVIS_Z or P.tilt_deg(p) > MAX_PELVIS_TILT_DEG for _, p, _ in self.samples_between(t_start, t_end))
        tail = [(t, c) for t, _, c in self.samples_between(t_end - STILL_S, t_end)]
        ok, notes = tower_check(final, tail, seq["tower"])
        rec["final_tower"] = notes
        rec["final_poses"] = {b: P.matrix_to_pose(T) for b, T in final.items()}
        rec["block_z"] = {b: [[round(t - t_start, 2), round(float(c[b][2, 3]), 4)]
                              for t, _, c in self.gt[::5] if t >= t_start and b in c] for b in seq["tower"]}
        rec["passed"] = bool(ok and not rec["robot_fell"])
        if not rec["passed"]:
            rec["failure"] = classify_run(rec)
        return rec

    def close(self):
        """Destroy the nodes and shut ROS down."""
        self.tf_node.destroy_node()
        self.node.destroy_node()
        self.rclpy.shutdown()


# ---------------------------------------------------------------- report

def to_json(value):
    """Return a numpy scalar or array as plain Python, for json.dump's default."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def median(values):
    """Return the median of the non-None values, or None."""
    v = [x for x in values if x is not None]
    return statistics.median(v) if v else None


def stance_line(st):
    """Return one stance record as text: edge distance, y, yaw before -> after, steps, seconds."""
    b, a = st["before"], st.get("after") or st["before"]
    return (f"edge {b['edge_distance']:.3f}->{a['edge_distance']:.3f} m, y {b['y']:+.3f}->{a['y']:+.3f} m, "
            f"yaw {math.degrees(b['yaw']):+.1f}->{math.degrees(a['yaw']):+.1f} deg, {len(st['steps'])} steps, "
            f"{st.get('sim_s', 0.0):.1f} s" + ("" if st["reached"] else (
                f", marginal ({st['message']})" if st.get("marginal") else f", NOT reached ({st['message']})")))


def step_line(x):
    """Return one skill call of a run as a line: skill, target, result, the measurements that matter."""
    st = x.get("step", {})
    what = st.get("target_object") or st.get("place_target") or ""
    ok = x.get("done") if x["skill"] == "step" else x.get("success")
    out = f"{x['skill']} {what}: {'ok' if ok else 'FAILED'}"
    if x.get("pointed") and not x["pointed"][0]:
        out += f" (not pointed at: {x['pointed'][1]})"
    if x["skill"] == "locate":
        e = x.get("error")
        out += f" ({x.get('camera')}" + (f", error xy {e['xy'] * 100:.1f} cm z {e['z'] * 100:+.1f} cm)" if e else ")")
    if x.get("found_by"):
        out += f", found by the {x['found_by']}"
    for rr in x.get("reach_retries", []):
        out += (f", after a reach step ({rr['vector'][0]:+.2f}, {rr['vector'][1]:+.2f}) m {rr['vector'][2]:+.2f} rad: "
                f"{rr['step'].get('outcome')}"
                + (" (did not move)" if rr.get("did_not_move") else
                   f" (moved {rr.get('moved_gt', 0) * 100:.0f} cm, {rr.get('turned_gt', 0):+.2f} rad)"))
    if x.get("reach_direction"):
        out += f", reach: {x['reach_direction']}"
    r = x.get("release")
    if r:
        out += f", release dxy {r['dxy'] * 100:.1f} cm gap {r['gap'] * 100:+.1f} cm ({r['source']})"
    if x.get("rest"):
        out += f", at rest dxy {x['rest']['dxy'] * 100:.1f} cm dz {x['rest']['dz'] * 100:+.1f} cm"
    if x["skill"] != "locate" and not ok:
        out += f": {x.get('message')!r}"
    return out


def stance_stats(records):
    """Return the stance phases' statistics: count, reached fraction, medians of steps, seconds and |error|."""
    sts = [st for r in records for st in r.get("stances", [])]
    if not sts:
        return {"phases": 0}

    def err(when, key):
        """Return the median distance of `key` outside the band, before or after."""
        return median([abs(stance_error(st[when], st["band"])[key]) for st in sts if st.get(when)])

    outcomes = {}
    for st in sts:
        for x in st["steps"]:
            outcomes[x.get("outcome")] = outcomes.get(x.get("outcome"), 0) + 1
    return {"phases": len(sts), "reached": sum(st["reached"] for st in sts) / len(sts),
            "steps": median([len(st["steps"]) for st in sts]), "sim_s": median([st.get("sim_s") for st in sts]),
            "before": {k: err("before", k) for k in ("edge_distance", "y", "yaw")},
            "after": {k: err("after", k) for k in ("edge_distance", "y", "yaw")},
            "step_outcomes": outcomes}


def summarise(records):
    """Return the summary dict: pass rates per sequence, failure counts and measurement medians."""
    seqs = {}
    for r in records:
        s = seqs.setdefault(r["sequence"], {"runs": 0, "passed": 0})
        s["runs"] += 1
        s["passed"] += int(r["passed"])
    failures = {}
    for r in records:
        if not r["passed"]:
            failures[r.get("failure", "skill_error")] = failures.get(r.get("failure", "skill_error"), 0) + 1
    steps = [s for r in records for s in r["steps"] if not s.get("not_run")]
    grasps = [s for s in steps if s["skill"] == "grasp"]
    places = [s for s in steps if s["skill"] == "place"]

    def pinch(i):
        """Return the median of the pinch-frame offset's axis i (m)."""
        return median([s["in_pinch"]["xyz"][i] for s in grasps if s.get("in_pinch")])

    rel = [s["release"] for s in places if s.get("release")]
    m = {
        "grasp_success": sum(s["success"] for s in grasps) / len(grasps) if grasps else None,
        "grasp_lifted": sum(bool(s.get("lifted")) for s in grasps) / len(grasps) if grasps else None,
        "grasp_sim_s": median([s["sim_s"] for s in grasps]),
        "place_sim_s": median([s["sim_s"] for s in places]),
        "in_pinch_x": pinch(0), "in_pinch_y": pinch(1), "in_pinch_z": pinch(2),
        "in_pinch_tilt_deg": median([s["in_pinch"]["tilt_deg"] for s in grasps if s.get("in_pinch")]),
        "release_dxy": median([r["dxy"] for r in rel]),
        "release_gap": median([r["gap"] for r in rel]),
        "rest_dxy": median([x["rest"]["dxy"] for x in places if x.get("rest")]),
        "rest_dz": median([x["rest"]["dz"] for x in places if x.get("rest")]),
        "release_target_moved": median([r["target_moved"] for r in rel]),
        "pelvis_disp": median([s["pelvis_disp"] for s in steps]),
        "pelvis_yaw_deg": median([abs(s["pelvis_yaw_deg"]) for s in steps]),
        "loc_error_xy": median([s["loc_error"]["xy"] for s in steps if s.get("loc_error")]),
        "loc_error_yaw_deg": median([abs(s["loc_error"]["yaw_deg"]) for s in steps if s.get("loc_error")]),
    }
    kinds = {}
    for x in steps:
        k = kinds.setdefault(x["skill"], {"sent": 0, "success": 0})
        k["sent"] += 1
        k["success"] += int(bool(x.get("done") if x["skill"] == "step" else x.get("success")))
    found = {}
    for x in grasps + places:
        key = f"{x['skill']}: {x.get('found_by') or 'not found'}"
        found[key] = found.get(key, 0) + 1
    pointed = [bool(x["pointed"][0]) for x in steps if x.get("pointed")]
    ahead = [{x["name"]: x["ok"] for x in r.get("pointed_ahead", [])} for r in records]
    locs = [x for x in steps if x["skill"] == "locate"]
    errs = [x["error"] for x in locs if x.get("error")]
    cams = {}
    for x in locs:
        cams[x.get("camera") or "none"] = cams.get(x.get("camera") or "none", 0) + 1

    def stats(vals):
        """Return {"mean", "worst" (largest |v|), "n"} of the values, or None."""
        v = [x for x in vals if x is not None]
        return {"mean": sum(v) / len(v), "worst": max(v, key=abs), "n": len(v)} if v else None

    n = len(records)
    by_steps = {}
    for r in records:
        k = by_steps.setdefault(str(r.get("reach_steps", 0)), {"runs": 0, "passed": 0})
        k["runs"] += 1
        k["passed"] += int(bool(r["passed"]))
    extra = {"reach_steps": by_steps,
             "skills": kinds, "found_by": found,
             "pointed": {"asked": len(pointed), "done": sum(pointed),
                         "blocks": sum(map(len, ahead)), "ahead": sum(sum(a.values()) for a in ahead)},
             "locate": {"cameras": cams, "xy": stats([e["xy"] for e in errs]), "z": stats([e["z"] for e in errs]),
                        "by_camera": {c: {"found": sum(1 for x in locs if x.get("camera") == c and x.get("error")),
                                          "xy": stats([x["error"]["xy"] for x in locs
                                                       if x.get("camera") == c and x.get("error")]),
                                          "z": stats([x["error"]["z"] for x in locs
                                                      if x.get("camera") == c and x.get("error")])}
                                      for c in sorted({x.get("camera") for x in locs if x.get("camera")})}},
             "release": {"dxy": stats([r["dxy"] for r in rel]), "gap": stats([r["gap"] for r in rel])}}
    return {**extra, "runs": n, "passed": sum(r["passed"] for r in records),
            "pass_rate": sum(r["passed"] for r in records) / n if n else 0.0,
            "sequences": seqs, "failures": failures, "medians": m, "stance": stance_stats(records),
            "run_list": [{"run": f"{r['sequence']}#{r['run']}", "passed": r["passed"], "failure": r.get("failure"),
                          "late_ticks": r.get("late_ticks"),
                          "head_sees": (r.get("head_view") or {}).get("sees"),
                          "head_misses": (r.get("head_view") or {}).get("misses"),
                          "stances": [stance_line(st) for st in r.get("stances", [])],
                          "locates": r.get("locates"),
                          "corrections": r.get("corrections"),
                          "arm_side_moves": r.get("arm_side_moves", 0),
                          "restances": [{"line": stance_line(x), "steps": len(x["steps"])} for x in r.get("restances", [])],
                          "steps": [step_line(x) for x in r["steps"] if not x.get("not_run")]} for r in records]}


def report_text(summary):
    """Return the summary as report.md text."""
    top = summary.get("table_top")
    lines = ["# Blocks stacking report", "",
             f"Task {summary.get('task', '?')}, table top measured at "
             f"{'unknown' if top is None else f'{top:.3f} m'}.", "",
             f"{summary['passed']}/{summary['runs']} runs passed ({summary['pass_rate']:.0%}; gate {PASS_RATE:.0%}); "
             f"visual servo {'on' if summary.get('visual_servo') else 'off'}; "
             f"stance phase {'on' if summary.get('stance_phase', True) else 'off'}.", ""]
    views = {(tuple(r["head_sees"]), tuple(r["head_misses"])) for r in summary["run_list"] if r["head_sees"] is not None}
    for sees, misses in sorted(views):
        lines.append(f"Head camera sees: {', '.join(sees) or 'none'}; not fully: {', '.join(misses) or 'none'}.")
    if not views:
        lines.append("Head camera sees: unknown (no head camera_info or TF at the runs' start).")
    lines += ["", "| run | result | head camera sees |", "|---|---|---|"]
    lines += [f"| {r['run']} | {'PASS' if r['passed'] else 'FAIL ' + str(r['failure'])} | "
              f"{(', '.join(r['head_sees']) or 'none') if r['head_sees'] is not None else 'unknown'} |" for r in summary["run_list"]]
    if any(r.get("late_ticks") for r in summary["run_list"]):
        lines += ["", "| run | control ticks | over one control step | longest |", "|---|---|---|---|"]
        lines += [f"| {r['run']} | {r['late_ticks']['ticks']} | {r['late_ticks']['late_pct']:.1f} % | "
                  f"{r['late_ticks']['longest_ms']:.1f} ms |"
                  if r.get("late_ticks") else f"| {r['run']} | not recorded | | |" for r in summary["run_list"]]
    lines += ["", "Runs by the reach steps they needed (a skill's 'step dx= dy=' request, then a retry): "
              + "; ".join(f"{k}: {v['runs']} runs, {v['passed']} passed"
                          for k, v in sorted(summary.get("reach_steps", {}).items())) + "."]
    lines += ["", "## Skill calls", "", "| skill | sent | succeeded |", "|---|---|---|"]
    lines += [f"| {k} | {v['sent']} | {v['success']} |" for k, v in summary.get("skills", {}).items()]
    lines += ["", f"Targets found by: {summary.get('found_by')}."]
    if summary.get("pointed"):
        lines.append(f"Pointed at before walking up: {summary['pointed']['ahead']} of "
                     f"{summary['pointed']['blocks']} blocks.")
        lines.append(f"Pointed at again before the goal: {summary['pointed']['done']} of {summary['pointed']['asked']}; "
                     "the others kept their earlier place or were left to the skill's own search.")
    loc = summary.get("locate") or {}
    if loc.get("xy"):
        lines.append(f"Locate: cameras {loc['cameras']}; error xy mean {loc['xy']['mean'] * 100:.1f} cm, worst "
                     f"{loc['xy']['worst'] * 100:.1f} cm; z mean {loc['z']['mean'] * 100:+.1f} cm, worst "
                     f"{loc['z']['worst'] * 100:+.1f} cm (n {loc['xy']['n']}).")
        for cam, v in loc.get("by_camera", {}).items():
            if v["xy"]:
                lines.append(f"  - {cam}: {v['found']} found; error xy mean {v['xy']['mean'] * 100:.1f} cm, worst "
                             f"{v['xy']['worst'] * 100:.1f} cm; z mean {v['z']['mean'] * 100:+.1f} cm, worst "
                             f"{v['z']['worst'] * 100:+.1f} cm.")
    rel = summary.get("release") or {}
    if rel.get("dxy"):
        lines.append(f"Release: dxy mean {rel['dxy']['mean'] * 100:.1f} cm, worst {rel['dxy']['worst'] * 100:.1f} cm; "
                     f"gap mean {rel['gap']['mean'] * 100:+.1f} cm, worst {rel['gap']['worst'] * 100:+.1f} cm "
                     f"(n {rel['dxy']['n']}).")
    lines += ["", "## Runs", ""]
    for r in summary["run_list"]:
        rs = r.get("restances") or []
        lines.append(f"- {r['run']}: {'PASS' if r['passed'] else 'FAIL ' + str(r['failure'])}; locates {r.get('locates')}; "
                     f"restances {len(rs)} ({sum(x['steps'] for x in rs)} steps); corrections {r.get('corrections')}; "
                     f"arm-side moves {r.get('arm_side_moves', 0)}")
        lines += [f"  - restance: {x['line']}" for x in rs]
        lines += [f"  - {x}" for x in r.get("steps", [])]
    lines += ["", "## Stances", ""]
    for r in summary["run_list"]:
        lines += [f"- {r['run']}: {line}" for line in r["stances"]] or [f"- {r['run']}: no stance phase"]
    st = summary["stance"]
    if st.get("phases"):
        def fmt(e):
            """Return a before/after |error| dict as text."""
            return (f"edge {e['edge_distance']:.3f} m, y {e['y']:.3f} m, yaw {math.degrees(e['yaw']):.1f} deg"
                    if None not in e.values() else "-")
        lines += ["", f"{st['phases']} stance phases, {st['reached']:.0%} reached; median {st['steps']} steps, "
                      f"{st['sim_s']:.1f} s; median |error| before: {fmt(st['before'])}; after: {fmt(st['after'])}; "
                      f"step outcomes {st['step_outcomes']}."]
    lines += ["", "| sequence | passed | runs |", "|---|---|---|"]
    lines += [f"| {k} | {v['passed']} | {v['runs']} |" for k, v in summary["sequences"].items()]
    lines += ["", "## Failure classes", "", "| class | runs |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(summary["failures"].items(), key=lambda kv: -kv[1])] or ["| none | 0 |"]
    units = {"_s": "s", "_deg": "deg", "grasp_success": "fraction", "grasp_lifted": "fraction"}
    lines += ["", "## Medians", "", "| measurement | median | unit |", "|---|---|---|"]
    for k, v in summary["medians"].items():
        unit = next((u for suffix, u in units.items() if k.endswith(suffix) or k == suffix), "m")
        lines.append(f"| {k} | {'-' if v is None else f'{v:.4f}'} | {unit} |")
    return "\n".join(lines) + "\n"


def load_sequences(path=SEQUENCES, task="Blocks", band=None, tol=None):
    """Return the sequences in `path` for `task`, with the file's defaults ("group", "stance") filled in.

    The stance bands' edge limits come from "stance_by_task" for the task (its table height),
    over every stance in the file (the sequence's and its steps'); y and yaw stay each stance's.
    `tol` (y_tol m, yaw_tol rad), when given, replaces every stance's tolerances.
    """
    with open(path) as f:
        data = json.load(f)
    defaults = data.get("defaults", {})
    edge = data.get("stance_by_task", {}).get(task)
    if band is not None:
        # an override for a test of one stance: the band is its own marginal range
        edge = {"edge_min": band[0], "edge_max": band[1], "marginal_min": band[0], "marginal_max": band[1]}
    if edge is None:
        raise KeyError(f"no stance band for task {task!r} in {path} (stance_by_task)")
    out = []
    for seq in data["sequences"]:
        seq = json.loads(json.dumps({**defaults, **seq}))
        for st in [seq.get("stance")] + [x.get("stance") for x in seq["steps"]]:
            if st is not None:
                st.update(edge)
                if tol is not None:
                    st.update({"y_tol": tol[0], "yaw_tol": tol[1]})
        # "locate": the blocks to find, hands free, before the first grasp (/skill/locate each)
        seq["steps"] = ([{"skill": "locate", "target_object": o, "arm": ""} for o in seq.get("locate", [])]
                        + seq["steps"])
        out.append(seq)
    return out


def shuffled_tower(seq, seed):
    """Return a copy of a "shuffle" sequence with its tower in a random order drawn from `seed`.

    The tower's blocks are permuted, then the locates (every block) and the grasp/place
    pairs are rebuilt for that order: each block above the base grasped top-down and
    placed on the one below it, no arm named.
    """
    order = list(seq["tower"])
    random.Random(seed).shuffle(order)
    if NEAR_ROW_BASE:
        order = near_row_base(order)
    names = [b.replace("block_", "") + " block" for b in order]
    steps = [{"skill": "locate", "target_object": n, "arm": ""} for n in names]
    for below, above in zip(names, names[1:]):
        steps += [{"skill": "grasp", "target_object": above, "arm": "", "top_down": True},
                  {"skill": "place", "place_target": below, "arm": "", "height": 0.0}]
    return {**seq, "tower": order, "steps": steps}


def select(seqs, names, group):
    """Return the sequences named (comma-separated, or "all") within `group` ("all": every group); raise KeyError."""
    if names and names != "all":
        wanted = names.split(",")
        unknown = set(wanted) - {s["name"] for s in seqs}
        if unknown:
            raise KeyError(sorted(unknown))
        return [s for s in seqs if s["name"] in wanted]
    return [s for s in seqs if group == "all" or s.get("group") == group]


def running_step_tolerance(explicit, gait, policy):
    """Return step_tolerance with golem_skills' own defaults and measured H1-2 gaits (needs the ROS workspace)."""
    from golem_skills import step_gaits
    from golem_skills.skills.step import STEP_PARAMS
    return step_tolerance(explicit, gait, policy, {k: v[0] for k, v in STEP_PARAMS.items()},
                          lambda key, defaults: step_gaits.load(key, "h12", defaults))


def run(args):
    """Run the chosen sequences args.runs times each; return the exit code."""
    try:
        band = tuple(float(v) for v in args.stance_band.split(",")) if args.stance_band else None
        tol = tuple(float(v) for v in args.stance_tol.split(",")) if args.stance_tol else None
        seqs = select(load_sequences(task=args.task, band=band, tol=tol), args.sequences, args.group)
    except KeyError as e:
        print(f"[stack_harness] unknown sequences: {e.args[0]}", file=sys.stderr)
        return 2
    os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
    global SHUFFLE_SEED, NEAR_ROW_BASE
    SHUFFLE_SEED = args.shuffle_seed
    NEAR_ROW_BASE = args.base_row == "near"
    h = Harness(args.out, args.step_timeout, args.visual_servo, args.task, args.grasp_timeout)
    h.arm_side = args.arm_side_stance == "on"
    h.opening_backoff = args.opening_backoff == "on"
    h.coarse_stance = args.coarse_stance == "on"
    h.approach_max = args.approach_max
    h.stance_retries = args.stance_retries
    h.yaw_cap = args.yaw_cap
    h.far_row_place_aim = args.far_row_place_aim
    h.side_step_max = args.side_step_max
    records = []
    try:
        if not h.wait_until(lambda: bool(h.gt), 30.0):
            print("[stack_harness] no /sim/ground_truth: run the sim with GOLEM_SIM_EXPERIMENT=1", file=sys.stderr)
            return 1
        if not h.wait_until(lambda: h.standin_ready, STANDIN_WAIT_S):
            print(f"[stack_harness] the stand-in perception did not pass its self-check within {STANDIN_WAIT_S:.0f} s "
                  "of sim time (see standin.log)", file=sys.stderr)
            return 1
        if args.step_gait and args.step_lin_tol is None:
            h.wait_until(lambda: bool(h.policy) and h.policy != "idle", POLICY_WAIT_S)
        try:
            set_step_tolerance(running_step_tolerance(args.step_lin_tol, args.step_gait, h.policy))
        except (OSError, ValueError) as e:
            print(f"[stack_harness] the step skill's tolerance is not known: {e}", file=sys.stderr)
            return 1
        print(f"[stack_harness] step tolerance {STEP_LIN_TOL:.2f} m, shortest move {STEP_MIN_MOVE:.2f} m", flush=True)
        for i in range(args.runs):
            for seq in seqs:
                rec = h.run_sequence(seq, i, use_stance=not args.no_stance)
                records.append(rec)
                with open(os.path.join(args.out, "runs", f"{seq['name']}-{i}.json"), "w") as f:
                    json.dump(rec, f, indent=1, default=to_json)
                print(f"[stack_harness] {seq['name']}#{i}: "
                      f"{'PASS' if rec['passed'] else 'FAIL ' + rec.get('failure', '')}", flush=True)
                if rec.get("robot_fell"):
                    print("[stack_harness] the robot fell; stopping (restart the stack to go on)", flush=True)
                    raise StopIteration
    except StopIteration:
        pass
    finally:
        summary = write_summary(records, args, args.out)
        h.close()
    return 0 if records and summary["pass_rate"] >= PASS_RATE else 1


def write_summary(records, args, out):
    """Write summary.json and report.md for `records` into `out`, print the report; return the summary."""
    summary = summarise(records)
    summary["visual_servo"] = args.visual_servo
    summary["task"] = args.task
    summary["table_top"] = median([r.get("table_top") for r in records])
    summary["stance_phase"] = not args.no_stance
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=to_json)
    text = report_text(summary)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(text)
    print(text, flush=True)
    return summary


# golem_control's tick reports (lifecycle/timing.py, tick_summary), of the plain ticks and of
# those that also search an arm goal: every tick of the policy is in one of the two
TICKS = re.compile(r"(?:control ticks|ticks searching an arm goal): .*?([0-9.]+) ms longest, "
                   r"([0-9.]+) % over [0-9.]+ ms \(([0-9]+) ticks\)")


def late_ticks(log):
    """Return {"ticks", "late_pct", "longest_ms"}: the policy's ticks in `log` and the share longer than a control step.

    None when the log has no report, as with a leg policy that writes none: not measured is not 0.
    """
    reports = [(float(ms), float(pct), int(n)) for ms, pct, n in TICKS.findall(log)]
    ticks = sum(n for _, _, n in reports)
    if not ticks:
        return None
    return {"ticks": ticks, "late_pct": sum(pct * n for _, pct, n in reports) / ticks,
            "longest_ms": max(ms for ms, _, _ in reports)}


def gather(args):
    """Summarise the run records under args.out/*/blocks/runs (one bringup each) into args.out/blocks; return the exit code."""
    import glob
    records = []
    for path in sorted(glob.glob(os.path.join(args.out, "*", "blocks", "runs", "*.json"))):
        with open(path) as f:
            rec = json.load(f)
        if rec.get("table_top") is not None:
            try:
                check_table_height(args.task, rec["table_top"])
            except ValueError as error:
                print(f"[stack_harness] {path}: {error}", file=sys.stderr)
                return 2
        bringup = os.path.dirname(os.path.dirname(os.path.dirname(path)))
        rec["run"] = os.path.basename(bringup)
        if os.path.exists(log := os.path.join(bringup, "launch.log")):
            with open(log, errors="replace") as f:
                rec["late_ticks"] = late_ticks(f.read())
        records.append(rec)
    summary = write_summary(records, args, os.path.join(args.out, "blocks"))
    return 0 if records and summary["pass_rate"] >= PASS_RATE else 1


def main():
    """Parse the role and run it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("role", nargs="?", default="run", choices=["run", "list", "engage", "names", "gather"])
    parser.add_argument("--out", default="/out/blocks")
    parser.add_argument("--sequences", default="all", help="comma-separated names (any group), or all")
    parser.add_argument("--task", default="Blocks", help="the sim's Blocks task (its table height picks the stance band)")
    parser.add_argument("--group", default="default", help="the sequences' group to run without --sequences, or all")
    parser.add_argument("--stance-band", default="", metavar="MIN,MAX",
                        help="override the task's stance band (m from the table's edge), e.g. 0.37,0.40")
    parser.add_argument("--stance-tol", default="", metavar="Y,YAW",
                        help="override every stance's y_tol (m) and yaw_tol (rad), e.g. 0.20,0.35")
    parser.add_argument("--arm-side-stance", choices=["on", "off"], default="on",
                        help="before a grasp or place, side-step so the target stands on the working arm's side "
                             "and bring a far-row target within 0.30 m of the edge (default on)")
    parser.add_argument("--side-step-max", type=float, default=ARM_SIDE_MAX_STEP,
                        help="m, the longest arm-side step (default 0.15)")
    parser.add_argument("--opening-backoff", choices=["on", "off"], default="on",
                        help="at the first stance, with both hands empty, step back until the map sees the table edge, then walk in")
    parser.add_argument("--yaw-cap", type=float, default=0.0,
                        help="rad: arm-side turns keep the yaw within this of the band's (0, the default: no cap)")
    parser.add_argument("--far-row-place-aim", type=float, default=None,
                        help="m from the edge a far-row place target's stance aims at (default: FAR_ROW_AIM)")
    parser.add_argument("--base-row", choices=["any", "near"], default="any",
                        help="near: a shuffled tower's base is a near-row block (a diagnostic; changes the task)")
    parser.add_argument("--no-stance", action="store_true", help="skip the stance phase (no /skill/step)")
    parser.add_argument("--coarse-stance", choices=["on", "off"], default="off",
                        help="stance bands at least 8 cm / 0.15 rad wide, one turn and one forward or back move, "
                             "no side-step, restance or reach step (default off)")
    parser.add_argument("--approach-max", type=float, default=APPROACH_MAX,
                        help="m: the longest forward approach goal, golem_skills' cap on a step (0.7 under its lmg "
                             "profile); a longer approach goes in several walks")
    parser.add_argument("--step-gait", default="",
                        help="the golem_skills node's step_gait: whole_body takes the step tolerance measured for the "
                             "running policy (default: none, golem_skills' default tolerance)")
    parser.add_argument("--step-lin-tol", type=float, default=None,
                        help="m: step_lin_tol where it is set on the golem_skills node, which wins over the gait's")
    parser.add_argument("--stance-retries", type=int, default=0,
                        help="re-approaches per stance phase after a forward move that ends BLOCKED, STALLED "
                             "or yawed out of the band (default 0)")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--step-timeout", type=float, default=120.0,
                        help="s of robot time per skill goal but a grasp's (locate, place, step)")
    parser.add_argument("--grasp-timeout", type=float, default=GRASP_TIMEOUT, help="s of robot time per grasp goal")
    parser.add_argument("--list", action="store_true", help="print the sequences and exit")
    parser.add_argument("--shuffle-seed", type=int, default=None,
                        help="seed of a shuffle sequence's tower order (default: a new one each run)")
    parser.add_argument("--confirm-service", default="/control/confirm_engage",
                        help="engage: the leg node's confirm service")
    parser.add_argument("--visual-servo", action="store_true",
                        help="ask every grasp for the hand-camera visual servo (SkillGrasp.visual_servo)")
    a = parser.parse_args()
    if a.list or a.role == "list":
        for s in load_sequences():
            print(f"{s['name']} [{s.get('group')}]: {' <- '.join(s['tower'])} ({len(s['steps'])} steps)")
        return 0
    if a.role == "engage":
        return engage(a.out, a.confirm_service)
    if a.role == "names":
        # the selected sequences' names, one a line, for test_blocks_stack.sh's one-run bringups
        try:
            band = tuple(float(v) for v in a.stance_band.split(",")) if a.stance_band else None
            print("\n".join(s["name"] for s in select(load_sequences(task=a.task, band=band), a.sequences, a.group)))
        except KeyError as e:
            print(f"[stack_harness] unknown sequences: {e.args[0]}", file=sys.stderr)
            return 2
        return 0
    if a.role == "gather":
        return gather(a)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
