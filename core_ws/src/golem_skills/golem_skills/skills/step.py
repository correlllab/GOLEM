"""
Execute /skill/step: move the base a short distance by walking (a side-step, a step back, a turn).

The move (dx, dy, dyaw) is in base_footprint as it is when the goal is accepted
(x forward, y left), and its target is anchored in `odom` then: golem_slam's level_odom
publishes odom -> base_footprint, smooth where `map` can jump. The skill:

  map -> golem_slam's OctoMap must have arrived within `step_map_max_age` and the base must have a
      place in it as fresh as that, or the goal is refused: a missing or an old map would read as
      nothing being near (_step_await_map);
  arms -> they stay where they are, with whatever they hold; a goal is refused while the place of
      one is not known (_step_arms);
  room -> the move is shortened, or refused when nothing is left, so the pelvis keeps
      `step_forward_clearance` from the nearest obstacle ahead in golem_slam's OctoMap
      (corridor_room) or the head camera (reach_model.support_edges, only beyond its blind
      range), `step_back_clearance` behind and `step_side_clearance` beside (bound_move);
      with no evidence ahead, a forward move is capped at `step_forward_blind_max`;
  way -> a move whose straight way would bring the body (step_way.py: the legs, the arms as they
      are held, the hands and what they hold, each at its height) into anything mapped is
      refused, sideways, diagonal and turning included; so is a large turn without
      `step_turn_room` round it, and a side step without `step_side_drift` ahead;
  workspace -> with an operator's polygon confirmed, a move that leaves it is refused
      (_step_in_workspace); without one nothing is checked;
  length -> what is left over the caps (`step_max_lin`, `step_max_ang`) is refused;
  wait_cmd_vel_quiet -> no /cmd_vel from another publisher (Nav2's velocity smoother, a
      teleop) for `step_quiet_sec`: the leg node follows the last message from any
      publisher, so two publishers would alternate; with `step_nav_cmd_vel_topic` set
      (Nav2 on its own topic, as under lmg_deploy), a non-zero message there counts too.
      The whole-body policy then takes the step's velocities from that topic, below the
      operator's /cmd_vel: a joystick takes over at once, and the step ends BLOCKED.
      There Nav2's zeros count too, for they would alternate with the step's velocities;
  step -> velocities at STEP_RATE_HZ from the live error (velocity_command) until the base is
      within tolerance;
  settle -> zeros for `step_zero_sec`, then until odometry shows the base still for
      `step_still_sec`; the residual is measured there;
  correct -> more steps and settles while the residual is outside tolerance.

While the skill drives, an obstacle in the map nearer ahead than `step_stop_distance` makes
it step back, unless something is behind, and end BLOCKED; so does anything that comes into the
rest of the way. A map that no longer comes ends it HALTED (_step_guard).

Odometry that moved farther than the robot can walk ends a step HALTED and refuses the next
ones until it is back where it was (odom_watch), whether it jumped during a step or between two.

The command law, the error, the stop and settle decisions and the forward bound are pure
functions below, tested without ROS. Durations are robot time (SkillsBase.robot_now: the
sim's /clock under use_sim_time); the odometry's age is the node's clock minus the TF stamp.

The smallest commands the leg policy walks on, per direction, are a parameter
(`step_min_cmd`, measured on the H1-2's ALMI in the RoboCasa Blocks task), so a policy
with other numbers needs only a parameter change.

`step_profile` lmg (default almi) drives for lmg_deploy's Skills policy, which was trained on
commands held for seconds: each pass is lmg_holds' translation hold, then its turn hold, one
fixed command each, stopped on the predicted position (lmg_hold_done) with the stop lag of
its axis (lmg_stop_lag); an approach's last stage is one such hold instead of pulses
(_step_creep_lmg). Under lmg the direct cap on a translation is `step_lmg_max_lin`, so a
table approach is one hold.

`step_profile` pose sends a policy that walks to poses the way left to the target instead of
velocities, renewed with each measured pose (_step_drive_pose, pose_walk). Every check above
stays; any velocity, the exit's zeros too, ends that walk.

With step_lmg_coast_* set (measured per policy, `step_gait`), each pass is instead one walk aimed
so that the measured coast after its stop ends on the target (_step_drive_aimed, lmg_aim), after
a turn in place when the yaw is far off. Only a walk whose stop and landing keep the clearances
beside and behind and stay in the workspace is taken; a move no such walk reaches is refused. An
approach is one such walk, and one that lands out of tolerance walks back the way it came, with no
turn in place at the obstacle, and approaches again (_step_approach_aimed).
"""

from collections import deque
from dataclasses import make_dataclass, replace
import math
import threading
import time

from custom_ros_messages.action import SkillStep
from geometry_msgs.msg import PoseStamped, Twist
from golem_slam.floor_map import ASSUMED, FLOOR, FloorMap
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from tf2_ros import TransformException
from visualization_msgs.msg import Marker

from .. import step_gaits
from ..onboard import choose, Onboard, refusal, WHOLE_BODY_NODE
from ..balance_guard import (LEG_STATE_MAX_AGE_SEC, LEG_TREND_MARGIN_RAD, LEG_TREND_RATE_RAD_S,
                             LeanTrend, lean_warning, worst_margin)
from ..actions.execution import MotionRun
from ..odom_watch import OdomWatch
from ..perception_utils import transform_to_matrix
from ..pose_walk import POSE_PAUSE_SEC, PoseWalk
from ..reach_model import support_edges
from ..robots import ARMS
from ..step_way import arm_balls, arms_outline, cell_in_the_way, hand_radius, Outline


# m: cells within this of the nearest in the forward corridor form the near edge
# (edge_cells); under the OctoMap's 0.10 m cells, so one row
EDGE_BAND_M = 0.08
# m: the slices across the view and the half width of the view edge_line_cells keeps
EDGE_SLICE_M = 0.10
EDGE_VIEW_HALF_M = 0.6
# m: the grid the near-edge cells seen from far are remembered on (edge_known)
EDGE_GRID_M = 0.05
# the share of the edge's cells that must have been seen from far for the map to be trusted
EDGE_KNOWN_SHARE = 0.5
# m: the lever arm a yaw error counts as when it is weighed with a translation
YAW_LEVER_M = 0.3
# frames: level_odom's smooth odometry frame, its floor-projected pelvis, the SLAM map
ODOM_FRAME = 'odom'
BASE_FRAME = 'base_footprint'
MAP_FRAME = 'map'
CMD_VEL_TOPIC = '/cmd_vel'
# where golem_control takes the way left for a policy that walks to poses
NAV_CMD_POSE_TOPIC = '/nav_cmd_pose'
# golem_slam's measured pose of the base in odom
BASE_POSE_TOPIC = '/base_pose'
# s of wall time a step waits for the controllers' latched messages, and between looks
ONBOARD_WAIT_SEC = 2.0
ONBOARD_POLL_SEC = 0.05
# Hz of the command loop; the leg node zeroes a /cmd_vel older than 0.5 s
STEP_RATE_HZ = 20.0
# s between two looks at the odometry while no step is driven
ODOM_LOOK_SEC = 0.1
# own /cmd_vel messages remembered, to tell them from another publisher's
OWN_CMD_MEMORY = 40
# s of robot time in which the skill's own message on Nav2's topic comes back to it
OWN_ECHO_SEC = 1.0
# zero Twists published on every exit, so one lost message cannot leave motion
EXIT_ZEROS = 3
# s of robot time the legs are watched before a straight step back is judged a recovery
MARGINAL_LOOK_SEC = 1.0
# s of robot time the safety back-off may last, and m past the stop distance it ends at
BACKOFF_MAX_SEC = 2.0
BACKOFF_MARGIN_M = 0.05
# m a step straight back may come nearer to what is ahead than it began before it is stopped: a
# turn of the base as it sets off reads as that much on the map's 0.10 m cells
LEAVE_DRIFT_M = 0.05
# m that must be free behind for the guard's step back to go on: what the legs walk on after it
# (0.06-0.15 m)
BACKOFF_ROOM_M = 0.15
# s of robot time the quiet wait may last before the goal fails
QUIET_MAX_WAIT_SEC = 6.0
# s of robot time a goal waits for a fresh map before it is refused: a node that has just started
# gets the latched one within moments
MAP_WAIT_SEC = 3.0
# translation holds one lmg drive may walk under step_lmg_hold_max before the settle judges it
LMG_MAX_SEGMENTS = 6
# m above the floor (_step_over_floor) a scene point must be to count as an obstacle
# ahead: golem_slam's floor_map.obstacle_min, below the head
OBSTACLE_MIN_Z = 0.09
OBSTACLE_MAX_Z = 1.60
# golem_slam's floor heights, sent once a second, and the s of robot time one of them holds
FLOOR_TOPIC = '/floor_map'
FLOOR_MAX_AGE_SEC = 3.0
# m over the floor below which a point is measured over the floor at its own place: under any hand
LOW_Z = 0.30
# s between two spheres round a hand and what it holds, for Nav2's outline
HAND_EXTENT_SEC = 0.2
# rad: a turn over this needs step_turn_room round it; the way of a smaller one is held to its
# coast alone, though it drifts nearly as far, or no stance at a table could be corrected
LARGE_TURN_RAD = 0.4
# directions in which a turn's drift is looked for
DRIFT_WAYS = 8
# m past an arm's own reach a scene point still belongs to it (the head camera sees the hands
# ahead of the pelvis)
ARM_CLEAR_M = 0.04
# m or rad a move may be over its cap: SkillStep's fields are 32-bit floats, so a caller's move of
# exactly the cap arrives up to 1e-7 longer once it is turned into the base frame
CAP_ROUNDING = 1e-4
# m: scene points nearer than this ahead of the pelvis are the robot's own body
SELF_X_M = 0.05
# default goal timeout (step_timeout): s of robot time, plus s per m and per rad
TIMEOUT_BASE_SEC = 45.0
TIMEOUT_SEC_PER_M = 20.0
TIMEOUT_SEC_PER_RAD = 10.0
# extra s of robot time per correction of an aimed move: a walk back, a walk and two rests
TIMEOUT_AIMED_SEC = 20.0

# name -> (default, description) of the skill's parameters, declared by _step_init.
# Values measured on the H1-2 (ALMI) in the RoboCasa Blocks task say so; all are unmeasured
# on the real H1-2.
STEP_PARAMS = {
    'step_gain_lin': (1.0, '1/s: m/s commanded per m of remaining translation'),
    'step_gain_ang': (1.0, '1/s: rad/s commanded per rad of remaining yaw'),
    'step_max_vx': (0.15, 'm/s forward command limit: at 0.25 the legs walked on 0.15 m '
                          'and more after the stop, toward the table'),
    'step_max_vx_back': (0.25, 'm/s backward command limit'),
    'step_max_vy': (0.30, 'm/s lateral command limit'),
    'step_max_wz': (0.40, 'rad/s yaw command limit'),
    'step_lin_tol': (0.04, 'm: the base is at the target within this translation (in the sim '
                           'ALMI settles within 3 cm two times in three, 4 cm four in five)'),
    'step_ang_tol': (0.08, 'rad: the base is at the target within this yaw (ALMI settles a turn '
                           'within 0.05 rad about two times in three)'),
    'step_min_cmd': (
        [0.15, 0.15, 0.20, 0.20, 0.40, 0.40],
        'smallest command (m/s, m/s, rad/s) the leg policy walks on usefully, per direction: '
        '[+vx, -vx, +vy, -vy, +wz, -wz]. Measured on ground truth in the sim: vx 0.1 gives '
        '0.01-0.03 m/s, 0.2 gives 0.13-0.16; vy 0.2 gives 0.08-0.11 m/s (left slower than '
        'right) and more than 0.35 gives less; a steady wz up to 0.4 settles to under 0.03 '
        'rad/s, the turn coming from each new gait\'s first steps. Outside tolerance a '
        'command is scaled up, keeping its direction, until one axis reaches its minimum, '
        'or the robot stands short of the target'),
    'step_max_lin': (0.5, 'm: longest translation driven on /cmd_vel directly; longer moves '
                          'are refused'),
    'step_max_ang': (1.0, 'rad: largest turn driven on /cmd_vel directly; larger ones '
                          'are refused'),
    'step_odom_timeout': (0.5, 's of robot time: odom -> base_footprint older than this '
                               'stops the move'),
    'step_stall_sec': (4.0, 's of robot time of commanded motion without progress that '
                            'stops the move as stalled'),
    'step_rearm_sec': (1.0, 's of robot time without progress after which the command drops '
                            'to zero for step_rearm_pause, so the leg policy starts a new gait'),
    'step_rearm_pause': (0.4, 's of robot time of zero command that re-arms the gait'),
    'step_stall_lin': (0.01, 'm: the least gain on the translation error that counts as '
                             'progress'),
    'step_stall_ang': (0.02, 'rad: the least gain on the yaw error that counts as progress'),
    'step_filter_sec': (0.6, 's of robot time of odometry averaged for the stop decision: '
                             'the pelvis sways several cm and rad with each step'),
    'step_stop_lead': (
        0.3, 's after the middle of the averaging window at which the base, moving on at '
             'its least-squares velocity, is predicted for the stop decision: half of '
             'step_filter_sec is where the base is now, since a correction does not walk an '
             'overshoot back. A lead of 0.6 s stopped the motion early in the sim, the '
             'velocity over the window being partly the pelvis sway'),
    'step_yaw_springback': (
        0.0, 'rad a pass that turns aims past the target, for a turn that springs back once '
             'the legs stop (0.03-0.07 rad after a 0.2 rad turn of ALMI in the sim); 0.06 did '
             'not raise the share of turns ending in tolerance there'),
    'step_forward_coast': (
        0.12, 'm a forward pass stops short of its target: ALMI walks on 0.12-0.15 m after a '
              'forward pass at 0.15 m/s stops (measured in the sim on ground truth)'),
    'step_camera_edge_offset': (
        0.015, 'm added to the head camera\'s support edge (beyond its blind range it read '
               'a table edge 0.01-0.02 m nearer than the truth in the sim)'),
    'step_approach_far': (
        0.35, 'm: a forward move ending nearer than this to a mapped obstacle first walks to '
              'this distance from it, then creeps on in pulses: the clearance (0.17 m) plus '
              'the most the legs walked on after a stop (0.15 m), so the first stage cannot '
              'carry the base inside the clearance'),
    'step_creep_band': (0.04, 'm past the asked distance from the obstacle at which the creep '
                              'stops'),
    'step_creep_pulse': (0.3, 's of robot time of each creep pulse at the slowest forward '
                              'command (in the sim a pulse moved the base 0.03-0.11 m, the '
                              'walk-on after it included)'),
    'step_creep_max': (6, 'creep pulses before the approach ends STALLED'),
    'step_steady_sec': (1.0, 's of robot time the legs must stand steady (legs_steady) before '
                             'a step ends REACHED'),
    'step_steady_wait': (4.0, 's of robot time a step waits for steady legs, at its end or after '
                              'the balance guard tripped, before it ends UNSTEADY'),
    'step_ramp_down_sec': (0.0, 's of robot time over which a pass\'s last command is scaled '
                                'down to zero instead of dropping to zero at once'),
    'step_pulse_below': (0.12, 'm: a translation smaller than this walks in pulses '
                               '(pulse_move); 0 turns pulses off. In the sim, 5-10 cm moves '
                               'landed within 0.047 m (x) and 0.035 m (y) at p80 in pulses, '
                               'against 0.051 and 0.055 m in one timed drive, taking twice as '
                               'long'),
    'step_pulse_below_yaw': (0.0, 'rad: a pure turn smaller than this walks in pulses; 0 '
                                  'turns them off (in the sim pulsed turns of 0.12-0.19 rad '
                                  'ran out of time with 0.03 rad turned, or turned back)'),
    'step_walkon_margin': (0.15, 'm short of its target a translation longer than '
                                 'step_pulse_below stops its continuous drive, then walks the '
                                 'rest in pulses: the legs walked on 0.06-0.15 m after a stop '
                                 'in the sim'),
    'step_pulse_max': (0.08, 'm: the most a pulse was seen to move the base, walk-on included '
                             '(0.03-0.08 m forward in the sim); no pulse toward an obstacle '
                             'starts that could end inside step_forward_clearance'),
    'step_pulse_sec': (0.3, 's of robot time of each pulse at the slowest command'),
    'step_recover_min': (0.12, 'm: a straight step back at least this long is the marginal '
                               'stance\'s recovery walk (_step_recover)'),
    'step_recover_floor': (0.14, 'rad from a leg\'s end stop under which the recovery walk is '
                                 'refused (deepest start measured 0.149 rad; unmeasured below)'),
    'step_recover_abort': (0.10, 'rad from a leg\'s end stop under which the walk stops '
                                 '(least during a measured walk 0.137 rad; unmeasured)'),
    'step_recover_below': (
        0.19, 'rad: a straight step back runs as the recovery walk while a leg reads nearer '
              'its end stop than this, steady or not. In the sim a 0.12 m step back from 0.16 rad '
              'that read steady ran as pulses, the margin fell to 0.128 rad, and on the zero '
              'command that followed the robot ran 2 m sideways with an ankle roll 0.007 rad '
              'from its limit; the walk restores about 0.21 rad'),
    'step_recover_speed': (0.15, 'm/s backward of the recovery walk, as measured'),
    'step_trend_rest_sec': (
        1.5, 's of robot time on zero commands before the closing-rate rule judges the legs '
             '(the settle after a side-step took 2-3 s to come to rest in the sim; unmeasured '
             'for the ankle sway itself)'),
    'step_drift_ratio': (2.0, 'a settle ends in a correction as soon as the averaged error '
                              'leaves this multiple of the tolerance'),
    'step_max_corrections': (4, 'correction passes after the first settle when the residual is '
                                'outside tolerance'),
    'step_zero_sec': (0.5, 's of robot time of zero commands after the motion'),
    'step_still_sec': (1.0, 's of robot time the base must stay still before the residual '
                            'is measured'),
    'step_still_lin': (0.005, 'm the base may move in the still window (ALMI standing sways '
                              'less in the sim)'),
    'step_still_ang': (0.01, 'rad the base may turn in the still window'),
    'step_still_max_wait': (6.0, 's of robot time a still wait may last before the step goes '
                                 'on (after its motion) or fails (before it)'),
    'step_quiet_sec': (1.2, 's of robot time with no /cmd_vel from another publisher before '
                            'the move (the smoother stops about 1 s after a Nav2 goal)'),
    'step_nav_cmd_vel_topic': ('', "Nav2's velocity topic when it is not /cmd_vel (lmg_sim's "
                                   "/nav_cmd_vel, which lmg_deploy walks on while /cmd_vel is "
                                   "quiet): under the whole-body policy the step sends its "
                                   "velocities there too, so that /cmd_vel wins; a "
                                   "non-zero message there is another publisher for "
                                   "the quiet wait and the move; read at start; "
                                   "'' watches /cmd_vel alone"),
    'step_map_topic': ('/octomap_point_cloud_centers',
                       'occupied cell centres (sensor_msgs/PointCloud2) the move is bounded by; '
                       'golem_slam\'s OctoMap keeps the table in front of the robot where the '
                       'head camera and the lidar scan no longer see it'),
    'step_map_max_age': (
        2.0, 's of robot time: SAFETY: with no map, or the last one longer ago than this, or the '
             'base\'s place in it older, nothing is known of what is near: a step is refused, and '
             'one under way ends on zero velocity, but not a recovery walk (golem_slam sends the '
             'map with each scan, 10 Hz or more). 0 steps without asking'),
    'step_map_offset': (
        0.0, 'm subtracted from a mapped cell centre\'s distance (measured in the sim: the '
             'OctoMap\'s nearest centre reads 0.005-0.026 m nearer than a table\'s true near '
             'edge, once the edge was seen from 0.6 m)'),
    'step_map_seen_distance': (
        0.55, 'm: the map\'s obstacle ahead bounds a forward step beyond the blind cap only '
              'where its near-edge cells were seen as the edge from at least this far, '
              'whatever the base did since (in the sim '
              'the OctoMap missed a table\'s near 0.16 m at the spawn, and held it to 0.03 m '
              'after the robot backed off to 0.64 m)'),
    'step_side_clearance': (0.40, 'm the pelvis keeps sideways from a mapped obstacle beside '
                                  'the body (the hips reach about 0.3 m; '
                                  'unmeasured)'),
    'step_back_clearance': (0.30, 'm the pelvis keeps from a mapped obstacle behind the body '
                                  '(unmeasured)'),
    'step_hip_half_width': (
        0.18, 'm: half the width of the corridor ahead and behind below step_arm_low_z, where '
              'only the hips and legs are (unmeasured). With the full 0.30 m a robot turned '
              '0.44 rad from a table read its edge 0.19 m ahead when the pelvis was 0.36 m '
              'from it, at the corridor\'s corner'),
    'step_arm_low_z': (1.0, 'm above the floor: obstacles below it, a table top among them, '
                            'count only in the hips\' corridor'),
    'step_body_front': (0.08, 'm ahead of the pelvis the body\'s corridor for a sideways move '
                              'reaches: a table edge 0.15 m or more ahead, whose cells centre '
                              '0.10 m or more ahead, is not beside the body'),
    'step_body_back': (0.15, 'm behind the pelvis the body\'s corridor for a sideways move '
                             'reaches (unmeasured)'),
    'step_stop_distance': (
        0.08, 'm: SAFETY: when a mapped obstacle comes this near ahead of the pelvis while the '
              'skill drives, it steps back and the goal ends BLOCKED (in the sim the pelvis '
              '0.08 m from a 0.75 m table edge is clear of it, at the edge the thighs touch)'),
    'step_way_check': (
        True, 'SAFETY: refuse a step, and end one, whose straight way to the target would bring '
              'the body into anything mapped, diagonal and turning moves included. Not covered: '
              'a recovery walk once it has begun: from a marginal stance a stop is the '
              'greater danger'),
    'step_turn_room': (0.32, 'm the base may drift, to any side, while it turns more than '
                             'LARGE_TURN_RAD, which must be free before the turn (the sim\'s own '
                             'base went up to 0.28 m ahead and 0.29 m aside in 15 such turns of '
                             'the whole-body policy; another policy or simulator may drift '
                             'another way; unmeasured on the robot)'),
    'step_side_drift': (0.15, 'm the base may drift ahead during a step to the side, which must '
                              'be free before it (95 % of 19 such steps in the sim; the largest '
                              '0.175 m; unmeasured on the robot)'),
    'step_way_legs': (
        [0.15, 0.25], 'm the legs and hips reach behind and beside the pelvis below '
                      'step_arm_low_z (the H1-2\'s collision model over 217 poses of walking in '
                      'the sim: 0.15 behind at the feet, 0.24-0.28 beside; unmeasured on the G1). '
                      'Ahead they count as step_stop_distance'),
    'step_way_arms': (
        [0.11, 0.28, 0.55], 'm the torso and the elbows reach ahead, behind and beside '
                            'above step_arm_low_z while an elbow\'s own place is unknown: '
                            'the farthest in the same poses'),
    'step_way_elbow': (0.07, 'm the arm reaches past the elbow\'s frame, behind and beside (0.05 '
                             'in the same poses)'),
    'step_way_clearance': (0.05, 'm more a step needs behind and beside the body to start'),
    'step_forward_clearance': (
        0.17, 'm the pelvis keeps from the nearest obstacle ahead: a forward step asked past '
              'it ends there, so asking for more than the room is how a caller walks up to a '
              'table (in the sim the H1-2 reaches the Blocks with its pelvis 0.20-0.25 m '
              'from the edge, stands clear 0.08 m from it, and its thighs touch at the edge)'),
    'step_forward_view_near': (
        0.50, 'm: a support seen nearer than this ahead of the pelvis may reach closer than '
              'the head camera sees (on the H1-2 at a 0.75 m table it sees no nearer than '
              '0.45 m): its edge counts only farther, and a support it sees nearer that the '
              'map does not have refuses every forward step'),
    'step_forward_blind_max': (0.10, 'm: longest +x move when the head camera sees no '
                                     'support ahead'),
    'step_body_half_width': (0.30, 'm: half the width of the corridor ahead checked for a '
                                   'support (unmeasured)'),
    'step_profile': (
        'almi', 'how the skill drives /cmd_vel: almi (the default: a command re-aimed at every '
                'tick, scaled to step_min_cmd, pulses for small moves), pose (a policy that walks '
                'to poses gets the way left on /nav_cmd_pose) or lmg (lmg_deploy\'s '
                'Skills policy, trained on held commands: each pass is a translation hold, '
                'then a turn hold, each one fixed command never re-aimed, stopped on the '
                'predicted position; no pulses and no forward coast; the stall window is '
                'step_lmg_stall_sec and the direct cap on a translation step_lmg_max_lin)'),
    'step_lmg_speed': (0.22, 'm/s of a translation hold under step_profile lmg (in the Blocks '
                             'sim commands of 0.11-0.18 m/s gave 16-51 % of the command)'),
    'step_lmg_max_vy': (0.25, 'm/s: a translation hold under step_profile lmg is scaled down, '
                              'its direction kept, until |vy| is at most this (in MuJoCo with '
                              'hardware noise Skills-v0 at vy 0.4 took an ankle roll past its '
                              'e-stop; unmeasured on the real H1-2)'),
    'step_lmg_turn': (0.30, 'rad/s of a turn hold under step_profile lmg (unmeasured)'),
    'step_lmg_stop_lag': (
        0.65, 's under step_profile lmg from the last command of a forward or back hold to '
              'the base slowing under half its speed (median in the Blocks sim; back 0.45-0.9 '
              's over 8 holds of the 76.8k-legs Skills export): a hold stops once the base, '
              'moving on at its measured velocity for this long, reaches the target'),
    'step_lmg_stop_lag_lateral': (
        0.05, 's: step_lmg_stop_lag for a sideways hold (|vy| over |vx|; median of 11 holds, '
              '0-0.15 s, of the 76.8k-legs Skills export in the Blocks sim)'),
    'step_lmg_stop_lag_turn': (
        0.15, 's: step_lmg_stop_lag for a turn hold (median of 14 holds, 0-1.35 s, of the '
              '76.8k-legs Skills export in the Blocks sim)'),
    'step_lmg_stop_lag_back': (
        -1.0, 's: step_lmg_stop_lag for a back hold; negative: the same as forward'),
    'step_lmg_stop_lag_right': (
        -1.0, 's: step_lmg_stop_lag_lateral for a hold to the right; negative: the same as left'),
    'step_lmg_stop_lag_turn_right': (
        -1.0, 's: step_lmg_stop_lag_turn for a clockwise turn; negative: the same as '
              'counterclockwise'),
    'step_lmg_max_lin': (0.7, 'm: step_max_lin under step_profile lmg: a table approach of '
                              'about 0.5 m is one hold; the forward clearance still bounds it'),
    'step_lmg_stall_sec': (6.0, 's of robot time without progress that stops a move as '
                                'stalled under step_profile lmg (the walk took 0.8-1.8 s to '
                                'reach half its command in the sim)'),
    'step_lmg_hold_max': (0.0, 'm: under step_profile lmg, the longest translation hold; a '
                               'longer translation is walked in holds this long, each followed '
                               'by a turn back to the target yaw (0: one hold, however long)'),
    'step_lmg_hold_gap': (1.0, 's of robot time of zero command between a translation hold '
                               'and the turn hold under step_profile lmg'),
    'step_lmg_coast_sec': (
        0.0, 's of robot time after a hold\'s last command before step_profile lmg judges where '
             'the base stands, and before the turn hold after a translation: its legs walk on '
             'and swing the yaw back for that long, which a correction would chase (0: '
             'step_zero_sec and step_lmg_hold_gap alone)'),
    'step_lmg_coast_forward': (
        [0.0, 0.0, 0.0], 'm, m, rad (x forward, y left, yaw), base frame at the stop: how far the '
                         'base still goes after a forward hold. With any step_lmg_coast_* set, '
                         'step_profile lmg walks one hold to the point these carry onto the '
                         'target (lmg_aim) in place of the step_lmg_stop_lag* prediction'),
    'step_lmg_coast_back': ([0.0, 0.0, 0.0], 'm, m, rad: the same after a back hold'),
    'step_lmg_coast_left': ([0.0, 0.0, 0.0], 'm, m, rad: the same after a hold to the left'),
    'step_lmg_coast_right': ([0.0, 0.0, 0.0], 'm, m, rad: the same after a hold to the right'),
    'step_lmg_coast_turn_left': ([0.0, 0.0, 0.0], 'm, m, rad: the same after a turn to the left'),
    'step_lmg_coast_turn_right': (
        [0.0, 0.0, 0.0], 'm, m, rad: the same after a turn to the right'),
    'step_lmg_turn_first': (
        0.15, 'rad: with step_lmg_coast_* set, a yaw error over this is turned in place before '
              'the walk, except before an approach\'s walk back; the walk steers out a smaller '
              'one (step_lmg_heading_gain)'),
    'step_lmg_heading_gain': (
        0.0, '1/s: under step_profile lmg, rad/s of yaw command per rad the averaged odometry '
             'yaw is off the target\'s during a translation hold, whose linear command is also '
             'turned to keep its direction in odom (lmg_heading_command); 0 holds the '
             'translation with no turn (in the Blocks sim the game\'s legs turned 0.2-0.3 rad '
             'over a 0.5 m straight hold)'),
    'step_lmg_heading_ki': (
        0.5, '1/s^2: rad/s the heading hold\'s yaw command gains per rad s of yaw error, '
             'within step_lmg_heading_max_wz (the legs turn one way on a straight walk, which '
             'the gain alone leaves as an offset of that rate over the gain)'),
    'step_lmg_heading_max_wz': (0.30, 'rad/s: the most yaw command the heading hold adds'),
    'step_lmg_pose_gain': (
        0.0, '1/s: with step_lmg_heading_gain set, m/s of linear command per m the averaged '
             'odometry position is off the hold\'s target, at each heading re-aim: the '
             'translation steers toward the target in odom instead of keeping its starting '
             'direction (lmg_pose_command; 0: off; in the Blocks sim the stance approaches '
             'ended 0.1-0.17 m sideways of their goal with only the yaw held)'),
    'step_lmg_creep_tol': (
        0.0, 'm: under step_profile lmg, the translation tolerance of an approach\'s creep hold '
             '(at most step_creep_band, so every creep the band starts is walked; 0: '
             'step_lin_tol, under which a creep shorter than step_lin_tol gets no hold: in the '
             'Blocks sim with step_lin_tol 0.08 the approaches stopped 0.04-0.05 m farther '
             'from the table than asked)'),
    'step_lmg_pose_min_speed': (
        0.08, 'm/s: the least linear command of a pose-held translation (lmg_deploy treats a '
              'command under its 0.05 deadband as standing)'),
    'step_lmg_heading_period': (
        0.5, 's of robot time between re-aims of a heading-held translation: the command is '
             'held between them, as the game\'s legs were trained on held commands'),
}

# directions lmg_aim tries, evenly spaced
LMG_AIM_DIRECTIONS = 144
# m: the shortest walk lmg_aim plans; the coasts were measured after holds of 0.1 m and more
LMG_AIM_MIN_M = 0.10
# s of robot time an aimed turn lasts at least, for the same reason
LMG_AIM_MIN_TURN_SEC = 0.5
# m an aimed approach that landed out of tolerance walks back before the next one: long enough
# for the heading hold to square the base on the way in
LMG_RETREAT_M = 0.35

# step_profile values
PROFILES = ('almi', 'lmg', 'pose')


# The skill's parameters as attributes: STEP_PARAMS' names without the `step_` prefix
StepConfig = make_dataclass('StepConfig', [k[len('step_'):] for k in STEP_PARAMS])


def default_config():
    """Return a StepConfig of STEP_PARAMS' defaults."""
    return StepConfig(**{k[len('step_'):]: (tuple(v[0]) if isinstance(v[0], list) else v[0])
                         for k, v in STEP_PARAMS.items()})


def profile_config(cfg):
    """
    Return `cfg` with its step_profile's overrides; raise ValueError for an unknown profile.

    almi: unchanged. lmg: the stall window is lmg_stall_sec, the direct cap on a translation
    lmg_max_lin, and no pulses, forward coast or yaw springback (a hold stops on the predicted
    position instead); the settle and the gap between holds last at least lmg_coast_sec. pose: no
    pulses, yaw springback or coasts of any kind, for the policy ends its walk itself.
    """
    if cfg.profile not in PROFILES:
        raise ValueError(f'step_profile must be one of {PROFILES}, not {cfg.profile!r}')
    if cfg.profile == 'almi':
        return cfg
    if cfg.profile == 'pose':
        still = (0.0, 0.0, 0.0)
        return replace(cfg, pulse_below=0.0, pulse_below_yaw=0.0, forward_coast=0.0,
                       yaw_springback=0.0, lmg_coast_forward=still, lmg_coast_back=still,
                       lmg_coast_left=still, lmg_coast_right=still, lmg_coast_turn_left=still,
                       lmg_coast_turn_right=still)
    return replace(cfg, stall_sec=cfg.lmg_stall_sec, max_lin=cfg.lmg_max_lin, pulse_below=0.0,
                   pulse_below_yaw=0.0, forward_coast=0.0, yaw_springback=0.0,
                   zero_sec=max(cfg.zero_sec, cfg.lmg_coast_sec),
                   lmg_hold_gap=max(cfg.lmg_hold_gap, cfg.lmg_coast_sec))


def lmg_holds(err, cfg):
    """
    Return the holds [(kind, (vx, vy, wz))] that drive error (ex, ey, eyaw) under profile lmg.

    A translation hold first, when the translation is outside tolerance: lmg_speed toward
    the target (less, its direction kept, so |vy| is at most lmg_max_vy), no turn; then a
    turn hold, when the yaw is outside tolerance: lmg_turn toward it, no translation. Each is
    one command, never re-aimed while it runs, except a translation under lmg_heading_gain
    (lmg_heading_command).
    """
    ex, ey, eyaw = err
    holds = []
    lin = math.hypot(ex, ey)
    if lin > cfg.lin_tol:
        # SAFETY: sideways is where the policy's ankle rolls run out of margin
        speed = min(cfg.lmg_speed, cfg.lmg_max_vy * lin / abs(ey)) if ey else cfg.lmg_speed
        holds.append(('translate', (speed * ex / lin, speed * ey / lin, 0.0)))
    if abs(eyaw) > cfg.ang_tol:
        holds.append(('turn', (0.0, 0.0, math.copysign(cfg.lmg_turn, eyaw))))
    return holds


def lmg_heading_command(cmd, start_yaw, yaw, target_yaw, cfg, integral=0.0):
    """
    Return translation hold `cmd` (vx, vy, 0) re-aimed for the base's yaw now.

    The linear part is turned by the yaw the base has turned since the hold began
    (`start_yaw`), so it keeps its direction in odom, and scaled down so |vy| stays within
    lmg_max_vy; the yaw command is lmg_heading_gain times the yaw left to `target_yaw`, plus
    `integral` (rad/s, lmg_heading_ki's sum so far), within lmg_heading_max_wz. All yaws rad
    in odom. With lmg_heading_gain 0, `cmd` as is.
    """
    if cfg.lmg_heading_gain <= 0.0:
        return cmd
    turned = wrap_angle(yaw - start_yaw)
    c, s = math.cos(turned), math.sin(turned)
    vx, vy = c * cmd[0] + s * cmd[1], -s * cmd[0] + c * cmd[1]
    vx, vy = _lmg_cap_vy(vx, vy, cfg)
    return (vx, vy, _lmg_heading_wz(yaw, target_yaw, cfg, integral))


def lmg_pose_command(pose, target, cfg, integral=0.0):
    """
    Return a translation hold's command steered from `pose` toward `target`.

    `pose` and `target` are (x, y, yaw) in odom. The linear part is lmg_pose_gain times the
    target's offset in the base's frame, each axis capped on its own (|vx| at lmg_speed, |vy|
    at lmg_max_vy, so a sideways error is corrected however far ahead the target is), and
    raised to lmg_pose_min_speed when slower; the yaw part is lmg_heading_command's.
    """
    x, y, yaw = pose
    ex, ey = target[0] - x, target[1] - y
    wz = _lmg_heading_wz(yaw, target[2], cfg, integral)
    c, s = math.cos(yaw), math.sin(yaw)
    vx = cfg.lmg_pose_gain * (c * ex + s * ey)
    vy = cfg.lmg_pose_gain * (-s * ex + c * ey)
    vx = max(-cfg.lmg_speed, min(cfg.lmg_speed, vx))
    # SAFETY: sideways is where the policy's ankle rolls run out of margin
    vy = max(-cfg.lmg_max_vy, min(cfg.lmg_max_vy, vy))
    speed = math.hypot(vx, vy)
    if 1e-9 < speed < cfg.lmg_pose_min_speed:
        vx, vy = vx * cfg.lmg_pose_min_speed / speed, vy * cfg.lmg_pose_min_speed / speed
    return (vx, vy, wz)


def _lmg_cap_vy(vx, vy, cfg):
    """Return (vx, vy) scaled down, its direction kept, so |vy| is at most lmg_max_vy."""
    if abs(vy) > cfg.lmg_max_vy:
        # SAFETY: sideways is where the policy's ankle rolls run out of margin
        k = cfg.lmg_max_vy / abs(vy)
        vx, vy = vx * k, vy * k
    return vx, vy


def _lmg_heading_wz(yaw, target_yaw, cfg, integral):
    """Return the heading hold's yaw command (rad/s) from `yaw` toward `target_yaw` (rad)."""
    wz = cfg.lmg_heading_gain * wrap_angle(target_yaw - yaw) + integral
    return max(-cfg.lmg_heading_max_wz, min(cfg.lmg_heading_max_wz, wz))


def lmg_hold_left(kind, cmd, start, target, samples, lead):
    """
    Return what a hold has left to go (m, or rad for a turn), predicted `lead` s ahead.

    Measured on the hold's own axis, fixed in odom at its start: `start` and `target` are
    (x, y, yaw) in odom, `cmd` the hold's (vx, vy, wz) in the start's base frame, `samples`
    the (t, x, y, yaw) window since the hold began. Only the window's velocity along that
    axis, and only toward the target, is carried `lead` s ahead: the pelvis sways across
    the walk and in yaw with every step, and a turn of the frame must not read as arrival.
    """
    x, y, yaw = mean_pose(samples)
    moved = predicted_pose(samples, 1.0)
    if kind == 'turn':
        sign = math.copysign(1.0, cmd[2])
        rate = max(0.0, wrap_angle(moved[2] - yaw) * sign)
        return (wrap_angle(target[2] - start[2]) * sign - wrap_angle(yaw - start[2]) * sign
                - rate * lead)
    speed = math.hypot(cmd[0], cmd[1])
    c, s = math.cos(start[2]), math.sin(start[2])
    ux, uy = (c * cmd[0] - s * cmd[1]) / speed, (s * cmd[0] + c * cmd[1]) / speed
    rate = max(0.0, (moved[0] - x) * ux + (moved[1] - y) * uy)
    return ((target[0] - start[0]) * ux + (target[1] - start[1]) * uy
            - ((x - start[0]) * ux + (y - start[1]) * uy) - rate * lead)


def lmg_stop_lag(kind, cmd, cfg):
    """Return the stop lag (s) of a hold: its axis's, for the direction it goes in."""
    if kind == 'turn':
        along, lag, other = cmd[2], cfg.lmg_stop_lag_turn, cfg.lmg_stop_lag_turn_right
    elif abs(cmd[1]) > abs(cmd[0]):
        along, lag, other = cmd[1], cfg.lmg_stop_lag_lateral, cfg.lmg_stop_lag_right
    else:
        along, lag, other = cmd[0], cfg.lmg_stop_lag, cfg.lmg_stop_lag_back
    return other if along < 0.0 and other >= 0.0 else lag


def lmg_coasts_set(cfg):
    """Return whether any step_lmg_coast_* is set: holds are then aimed by lmg_aim."""
    return any(any(v) for v in (
        cfg.lmg_coast_forward, cfg.lmg_coast_back, cfg.lmg_coast_left, cfg.lmg_coast_right,
        cfg.lmg_coast_turn_left, cfg.lmg_coast_turn_right))


def lmg_stop_point(target, coast):
    """Return the pose (x, y, yaw) from which `coast` (dx, dy, dyaw) ends on `target`."""
    return compose(target, *relative(coast, (0.0, 0.0, 0.0)))


def lmg_aim(pose, target, cfg, clear=None):
    """
    Return (cmd, stop, miss) of the walk from `pose` whose coast ends nearest `target`, or None.

    Poses are (x, y, yaw) in odom; `cmd` is (vx, vy, 0) in the base frame, `stop` the pose to
    stop at, `miss` how far (m) from the target the coast is predicted to end. The coast
    depends on the direction walked (the four measured ones, blended by direction), and there
    is none without a walk, so a hold goes at least LMG_AIM_MIN_M: of the directions tried, the
    one that lands nearest is taken, none of them more than half of lin_tol forward of the
    target, and only one for which `clear(stop, landing)`, both relative to `pose`, holds. None
    when no direction is left.
    """
    walks = []
    for i in range(LMG_AIM_DIRECTIONS):
        a = 2.0 * math.pi * i / LMG_AIM_DIRECTIONS
        c, s = math.cos(a), math.sin(a)
        ahead = cfg.lmg_coast_forward if c >= 0.0 else cfg.lmg_coast_back
        side = cfg.lmg_coast_left if s >= 0.0 else cfg.lmg_coast_right
        w = abs(c) / (abs(c) + abs(s))
        coast = [w * p + (1.0 - w) * q for p, q in zip(ahead, side)]
        dx, dy, dyaw = relative(pose, lmg_stop_point(target, coast))
        length = max(LMG_AIM_MIN_M, c * dx + s * dy)
        # SAFETY: forward is toward the table; a short goal is walked from behind instead
        if length * c - dx > cfg.lin_tol / 2.0:
            continue
        miss = math.hypot(length * c - dx, length * s - dy)
        walks.append((miss, (c, s), (length * c, length * s, dyaw), coast))
    for miss, (c, s), stop, coast in sorted(walks, key=lambda walk: walk[0]):
        if clear is None or clear(stop, compose(stop, *coast)):
            # SAFETY: sideways is where the policy's ankle rolls run out of margin
            vx, vy = _lmg_cap_vy(cfg.lmg_speed * c, cfg.lmg_speed * s, cfg)
            return (vx, vy, 0.0), compose(pose, *stop), miss
    return None


def approach_config(cfg):
    """
    Return (cfg, tol m) of an aimed approach's walk: its finer lin_tol and the miss it may have.

    A hold stops half its tolerance early, which a coarse one would leave as room.
    """
    return (replace(cfg, lin_tol=min(cfg.lmg_creep_tol or cfg.lin_tol, cfg.lin_tol)),
            min(cfg.creep_band, cfg.lin_tol))


def walkable(dx, dy, dyaw, cfg):
    """
    Return whether /skill/step moves the base by (dx, dy, dyaw) when nothing is in the way.

    Always without step_lmg_coast_*. With them a move inside the tolerance is reached standing,
    and a short one may be a walk whose coast ends nowhere near it (lmg_aim); a forward one is
    held to an approach's limits, since it may end at a table.
    """
    if not lmg_coasts_set(cfg):
        return True
    if math.hypot(dx, dy) <= cfg.lin_tol:
        return abs(dyaw) > cfg.ang_tol
    aim, tol = approach_config(cfg) if dx > 0.0 else (cfg, cfg.lin_tol)
    walk = lmg_aim((0.0, 0.0, 0.0), (dx, dy, dyaw), aim)
    return walk is not None and walk[2] <= tol


def keeps_clearance(point, room, slack, cfg):
    """
    Return whether the base at `point` (x, y, ... in its frame now) keeps its side and rear room.

    `room`: corridor_room now. Behind and beside, the clearances bound_move cuts a goal to, plus
    `slack` (m): the miss a step is accepted with. A side with no obstacle mapped is open, as in
    bound_move. Ahead is lmg_aim's forward limit and _step_guard's.
    """
    x, y = point[0], point[1]
    return all(room[key] is None or d <= max(0.0, room[key] - clearance) + slack
               for d, key, clearance in ((-x, '-x', cfg.back_clearance),
                                         (y, '+y', cfg.side_clearance),
                                         (-y, '-y', cfg.side_clearance)))


def lmg_hold_done(kind, left, cfg):
    """
    Return whether a hold stops, from lmg_hold_left's `left`.

    A hold stops once under half its tolerance is left (or it is past the target): a hold
    stopped at the tolerance's edge settles just outside it as often as inside.
    """
    return left <= (cfg.ang_tol if kind == 'turn' else cfg.lin_tol) / 2.0


def wrap_angle(a):
    """Return angle `a` (rad) wrapped to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def compose(pose, dx, dy, dyaw):
    """Return the planar pose (x, y, yaw) reached by moving (dx, dy, dyaw) in `pose`'s frame."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * dx - s * dy, y + s * dx + c * dy, wrap_angle(yaw + dyaw))


def relative(pose, other):
    """Return `other` (x, y, yaw) expressed in `pose`'s frame, both in one parent frame."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    ddx, ddy = other[0] - x, other[1] - y
    return (c * ddx + s * ddy, -s * ddx + c * ddy, wrap_angle(other[2] - yaw))


def base_error(live, target):
    """
    Return (ex, ey, eyaw): the target's offset from the live base, in the live base frame.

    `live`, `target`: (x, y, yaw) in odom (m, rad).
    """
    return relative(live, target)


def within_tolerance(err, cfg, scale=1.0):
    """Return whether error (ex, ey, eyaw) is inside cfg's tolerance times `scale`."""
    return (math.hypot(err[0], err[1]) <= cfg.lin_tol * scale
            and abs(err[2]) <= cfg.ang_tol * scale)


def _clamp(cmd, cfg):
    """Return `cmd` (vx, vy, wz) clamped to cfg's per-axis limits."""
    vx, vy, wz = cmd
    return (min(max(vx, -cfg.max_vx_back), cfg.max_vx),
            min(max(vy, -cfg.max_vy), cfg.max_vy),
            min(max(wz, -cfg.max_wz), cfg.max_wz))


def velocity_command(err, cfg):
    """
    Return the /cmd_vel (vx m/s, vy m/s, wz rad/s) for error (ex, ey, eyaw), live base frame.

    Zero inside tolerance. Otherwise proportional on each axis still outside its tolerance
    (an axis inside it gets 0, so the rescale below cannot amplify its residual), clamped to
    the limits, then scaled up, keeping its direction, until one axis reaches its direction's
    minimum (cfg.min_cmd): below it the leg policy stands, or barely moves, and the base
    never arrives.
    """
    if within_tolerance(err, cfg):
        return (0.0, 0.0, 0.0)
    ex, ey, eyaw = err
    cmd = (cfg.gain_lin * ex if abs(ex) > cfg.lin_tol / 2.0 else 0.0,
           cfg.gain_lin * ey if abs(ey) > cfg.lin_tol / 2.0 else 0.0,
           cfg.gain_ang * eyaw if abs(eyaw) > cfg.ang_tol else 0.0)
    if cmd == (0.0, 0.0, 0.0):
        # each axis is near its tolerance and the sum is not: drive the full error
        cmd = (cfg.gain_lin * ex, cfg.gain_lin * ey, cfg.gain_ang * eyaw)
    cmd = _clamp(cmd, cfg)
    # the largest fraction of its direction's minimum any axis reaches
    reach = max(abs(v) / cfg.min_cmd[2 * i + (v < 0.0)]
                for i, v in enumerate(cmd) if v != 0.0)
    if reach < 1.0:
        cmd = _clamp(tuple(v / reach for v in cmd), cfg)
    return cmd


def mean_pose(samples):
    """Return the mean (x, y, yaw) of `samples` ((t, x, y, yaw) each), yaw on the circle."""
    xs = [p[1] for p in samples]
    ys = [p[2] for p in samples]
    yaw = math.atan2(sum(math.sin(p[3]) for p in samples), sum(math.cos(p[3]) for p in samples))
    return (sum(xs) / len(xs), sum(ys) / len(ys), yaw)


def predicted_pose(samples, lead):
    """
    Return where the base will be `lead` s after the middle of `samples` ((t, x, y, yaw)).

    The mean pose moved on by the samples' least-squares velocity; the mean alone, with
    fewer than two samples or no time between them.
    """
    x, y, yaw = mean_pose(samples)
    ts = [p[0] for p in samples]
    t_mean = sum(ts) / len(ts)
    var = sum((t - t_mean) ** 2 for t in ts)
    if len(samples) < 2 or var <= 0.0:
        return (x, y, yaw)

    def slope(values):
        """Return the least-squares rate of `values` over the sample times."""
        v_mean = sum(values) / len(values)
        return sum((t - t_mean) * (v - v_mean) for t, v in zip(ts, values)) / var
    yaws = np.unwrap([p[3] for p in samples])
    return (x + slope([p[1] for p in samples]) * lead,
            y + slope([p[2] for p in samples]) * lead,
            wrap_angle(yaw + slope(list(yaws)) * lead))


def passes_target(err, ahead):
    """
    Return whether the predicted error `ahead` lies past the target from the error `err`.

    Both (ex, ey, eyaw), live base frame; yaw weighs as the arc of a 0.3 m lever. The
    motion stops then: driving on only adds to the overshoot.
    """
    w = (1.0, 1.0, YAW_LEVER_M)
    return sum(a * e * k * k for a, e, k in zip(ahead, err, w)) < 0.0


def approach_anchor(mapped, trusted, edge_x, cfg):
    """
    Return (m to the obstacle ahead an approach is measured from, its source), or (None, '').

    The head camera's support edge (nearest_edge_ahead) when it is beyond its blind range:
    it reads a table's edge within 0.02 m there; else the map's obstacle ahead when it was
    seen from far, which reads 0.03-0.10 m nearer than the true edge and nearer still after
    many moves.
    """
    if edge_x is not None and edge_x >= cfg.forward_view_near:
        return edge_x, 'head camera'
    if mapped is not None and trusted:
        return mapped, 'map'
    return None, ''


def legs_steady(worst, rate):
    """
    Return whether the legs stand steady: the least margin and its trend inside the guard's rule.

    `worst`: balance_guard.worst_margin's tuple; `rate`: LeanTrend.shrink_rate() [rad/s] or
    None. Steady at LEG_TREND_MARGIN_RAD or more from every estop, not shrinking faster than
    LEG_TREND_RATE_RAD_S.
    """
    if worst is None:
        return False
    return worst[1] >= LEG_TREND_MARGIN_RAD and (rate is None or rate <= LEG_TREND_RATE_RAD_S)


def residual_size(err):
    """Return the size of error (ex, ey, eyaw) as m: translation plus yaw on YAW_LEVER_M."""
    return math.hypot(err[0], err[1]) + abs(err[2]) * YAW_LEVER_M


def error_growing(sizes):
    """Return whether the last three residual sizes each grew: two corrections made it worse."""
    return len(sizes) >= 3 and sizes[-3] < sizes[-2] < sizes[-1]


def travel_direction(start, dx, dy, dyaw):
    """
    Return the unit (x, y) in odom of a goal's direction of travel, or None for a turn.

    `start`: the base's (x, y, yaw) in odom at acceptance; None when the goal is mainly a
    turn (its yaw on YAW_LEVER_M at least its translation) or no translation at all.
    """
    lin = math.hypot(dx, dy)
    if lin <= 0.0 or lin <= abs(dyaw) * YAW_LEVER_M:
        return None
    c, s = math.cos(start[2]), math.sin(start[2])
    return ((c * dx - s * dy) / lin, (s * dx + c * dy) / lin)


def overshoot_retarget(target, live, direction):
    """
    Return (target, m past it) with the part of the overshoot along `direction` accepted.

    `target`, `live`: (x, y, yaw) in odom; `direction`: travel_direction's unit or None.
    When the base stands past the target along the direction of travel, the target moves
    along it to the base, so a correction keeps only the lateral and yaw parts; otherwise
    it is unchanged and the overshoot is 0.
    """
    if direction is None:
        return target, 0.0
    along = (target[0] - live[0]) * direction[0] + (target[1] - live[1]) * direction[1]
    if along >= 0.0:
        return target, 0.0
    return (target[0] - along * direction[0], target[1] - along * direction[1], target[2]), -along


def pulse_move(dx, dy, dyaw, cfg):
    """
    Return whether a move is small enough to walk in pulses rather than one timed drive.

    A started gait walks on 0.06-0.12 m (0.1 rad) whatever the drive asked, so a request
    below step_pulse_below (m, translation) or step_pulse_below_yaw (rad, a pure turn) is
    walked as single pulses measured at rest; 0 turns this off.
    """
    lin = math.hypot(dx, dy)
    if lin > abs(dyaw) * YAW_LEVER_M:
        return 0.0 < lin < cfg.pulse_below
    return 0.0 < abs(dyaw) < cfg.pulse_below_yaw


def recovery_goal(dx, dy, dyaw, cfg):
    """
    Return whether a goal can be the marginal stance's recovery: straight back, far enough.

    It runs as one (_step_recover) only while the legs do not stand steady (legs_steady).
    """
    return dx <= -cfg.recover_min and abs(dy) <= cfg.lin_tol and abs(dyaw) <= cfg.ang_tol


def settle_action(residual_ok, corrections_used, max_corrections):
    """Return 'done', 'correct' or 'give_up' from a settle's residual check."""
    if residual_ok:
        return 'done'
    return 'correct' if corrections_used < max_corrections else 'give_up'


def is_still(samples, window, lin_eps, ang_eps):
    """
    Return whether the base stayed still over the last `window` s of `samples`.

    `samples`: (t s, x m, y m, yaw rad) in time order. Still when they span at least
    `window` and every sample in the window is within lin_eps / ang_eps of the newest.
    """
    if not samples or samples[-1][0] - samples[0][0] < window:
        return False
    t_end, x, y, yaw = samples[-1]
    for t, sx, sy, syaw in reversed(samples):
        if t < t_end - window:
            break
        if math.hypot(sx - x, sy - y) > lin_eps or abs(wrap_angle(syaw - yaw)) > ang_eps:
            return False
    return True


class StallWatch:
    """Tell when commanded motion makes no progress on the error for `seconds`."""

    def __init__(self, seconds, lin_progress, ang_progress):
        """Watch for `seconds` (s) without a gain of lin_progress (m) or ang_progress (rad)."""
        self.seconds = seconds
        self.lin_progress = lin_progress
        self.ang_progress = ang_progress
        self._best = None
        self._since = None

    def update(self, t, err):
        """Record error (ex, ey, eyaw) at time `t` (s); return whether the motion has stalled."""
        lin, ang = math.hypot(err[0], err[1]), abs(err[2])
        if self._best is None:
            self._best, self._since = (lin, ang), t
            return False
        if lin < self._best[0] - self.lin_progress or ang < self._best[1] - self.ang_progress:
            self._best, self._since = (min(lin, self._best[0]), min(ang, self._best[1])), t
            return False
        return t - self._since >= self.seconds


def nearest_edge_ahead(points, arms, dy, cfg):
    """
    Return the x (m, base frame) of the nearest support edge in the corridor ahead, or None.

    `points`: (N, 3) head-camera scene in base_footprint (z up from the floor); `arms`:
    step_way.arm_balls in the same frame, whose points are left out, or None; `dy`: the move's
    lateral part, which widens the corridor (|y| within cfg.body_half_width of the path).
    Edges are reach_model.support_edges' near x per y slice.
    """
    if points is None or len(points) == 0:
        return None
    pts = np.asarray(points, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    keep = ((pts[:, 2] > OBSTACLE_MIN_Z) & (pts[:, 2] < OBSTACLE_MAX_Z)
            & (pts[:, 0] > SELF_X_M)
            & (pts[:, 1] > min(0.0, dy) - cfg.body_half_width)
            & (pts[:, 1] < max(0.0, dy) + cfg.body_half_width))
    for *at, radius, _low in () if arms is None else arms:
        keep &= np.linalg.norm(pts - np.asarray(at), axis=1) > radius + ARM_CLEAR_M
    edges = support_edges(pts[keep])
    if not edges:
        return None
    return min(near for near, _height in edges.values())


def corridor_room(points, cfg):
    """
    Return {'+x', '-x', '+y', '-y': m from the pelvis to the nearest obstacle that way, or None}.

    `points`: (N, 3) occupied cell centres in base_footprint (z up from the floor), or None.
    An obstacle counts between OBSTACLE_MIN_Z and OBSTACLE_MAX_Z, ahead or behind within
    cfg.hip_half_width of the body's centre line below cfg.arm_low_z and cfg.body_half_width
    above it, beside from cfg.body_back behind the pelvis
    to cfg.body_front ahead of it; it starts cfg.map_offset nearer than its centre.
    """
    room = {'+x': None, '-x': None, '+y': None, '-y': None}
    if points is None or len(points) == 0:
        return room
    pts = np.asarray(points, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)
              & (pts[:, 2] > OBSTACLE_MIN_Z) & (pts[:, 2] < OBSTACLE_MAX_Z)]
    beside = (pts[:, 0] < cfg.body_front) & (pts[:, 0] > -cfg.body_back)
    # the elbows reach the full width, but only above step_arm_low_z: below, at a
    # table top, only the hips and legs do
    width = np.where(pts[:, 2] >= cfg.arm_low_z, cfg.body_half_width, cfg.hip_half_width)
    in_line = np.abs(pts[:, 1]) < width
    along = {'+x': (pts[:, 0], in_line),
             '-x': (-pts[:, 0], in_line),
             '+y': (pts[:, 1], beside),
             '-y': (-pts[:, 1], beside)}
    for key, (dist, beside) in along.items():
        d = dist[beside & (dist > 0.0)]
        if len(d):
            room[key] = max(0.0, float(d.min()) - cfg.map_offset)
    return room


def edge_cells(base_pts, map_pts, cfg):
    """
    Return the map-frame (x, y) of the cells forming the near edge in the corridor ahead.

    `base_pts`, `map_pts`: the same (N, 3) cell centres in base_footprint and in the map
    frame. The edge is the forward corridor's cells (corridor_room's rule) within
    EDGE_BAND_M of the nearest; an empty list without any.
    """
    if base_pts is None or len(base_pts) == 0:
        return []
    b = np.asarray(base_pts, dtype=float)
    keep = (np.all(np.isfinite(b), axis=1) & (b[:, 2] > OBSTACLE_MIN_Z)
            & (b[:, 2] < OBSTACLE_MAX_Z) & (b[:, 0] > 0.0))
    width = np.where(b[:, 2] >= cfg.arm_low_z, cfg.body_half_width, cfg.hip_half_width)
    keep &= np.abs(b[:, 1]) < width
    if not keep.any():
        return []
    near = b[keep, 0].min()
    edge = keep & (b[:, 0] <= near + EDGE_BAND_M)
    return [(float(x), float(y)) for x, y in np.asarray(map_pts, dtype=float)[edge, :2]]


def edge_line_cells(base_pts, map_pts):
    """
    Return the map-frame (x, y) of the nearest cells ahead in every slice across the view.

    The cells, in EDGE_SLICE_M slices of base y within EDGE_VIEW_HALF_M, within EDGE_BAND_M
    of each slice's nearest ahead: the whole near edge in view, so a side-step later finds
    its corridor's edge among them.
    """
    if base_pts is None or len(base_pts) == 0:
        return []
    b = np.asarray(base_pts, dtype=float)
    m = np.asarray(map_pts, dtype=float)
    keep = (np.all(np.isfinite(b), axis=1) & (b[:, 2] > OBSTACLE_MIN_Z)
            & (b[:, 2] < OBSTACLE_MAX_Z) & (b[:, 0] > 0.0)
            & (np.abs(b[:, 1]) < EDGE_VIEW_HALF_M))
    slices = np.floor(b[:, 1] / EDGE_SLICE_M).astype(int)
    out = []
    for k in np.unique(slices[keep]):
        sel = keep & (slices == k)
        near = b[sel, 0].min()
        pick = sel & (b[:, 0] <= near + EDGE_BAND_M)
        out.extend((float(x), float(y)) for x, y in m[pick, :2])
    return out


def cell_key(x, y):
    """Return the EDGE_GRID_M grid key of map-frame point (x, y)."""
    return (int(math.floor(x / EDGE_GRID_M)), int(math.floor(y / EDGE_GRID_M)))


def edge_known(cells, seen):
    """
    Return whether most edge `cells` ((x, y), map frame) were seen as the edge from far.

    `seen`: cell_key()s of near-edge cells mapped while the base stood at least
    step_map_seen_distance from them. A cell counts when its key or a neighbour's is in
    `seen`; most means at least EDGE_KNOWN_SHARE of them.
    """
    if not cells:
        return False
    known = 0
    for x, y in cells:
        i, j = cell_key(x, y)
        if any((i + a, j + b) in seen for a in (-1, 0, 1) for b in (-1, 0, 1)):
            known += 1
    return known >= EDGE_KNOWN_SHARE * len(cells)


def bound_move(dx, dy, room, edge_x, trusted, cfg):
    """
    Return (dx, dy) bounded to the room around the body, and why each was cut ([] when not).

    `room`: corridor_room's answer from the map; `edge_x`: the head camera's nearest support
    edge ahead (nearest_edge_ahead), which counts only beyond cfg.forward_view_near, where it
    can see an edge; `trusted`: whether the map's obstacle ahead was seen from far
    (edge_known): the OctoMap holds a near edge only after that. Forward, the nearest
    evidence less cfg.forward_clearance; nothing when the camera sees a support in its blind
    range and the map is not trusted; at most cfg.forward_blind_max when neither the map nor
    the camera is trusted ahead. Back and sideways, the map's room less cfg.back_clearance
    or cfg.side_clearance; with no obstacle mapped that way, unbounded.
    """
    why = []
    if dx > 0.0:
        mapped = room['+x']
        seen = edge_x if edge_x is not None and edge_x >= cfg.forward_view_near else None
        ahead = [d for d in (mapped, seen) if d is not None]
        limit = max(0.0, min(ahead) - cfg.forward_clearance) if ahead else None
        if edge_x is not None and seen is None and not trusted:
            limit = 0.0
            what = (f'the head camera sees a support {edge_x:.2f} m ahead, inside its blind '
                    f'range, and the map has not seen its edge from {cfg.map_seen_distance:.2f} '
                    'm or more: step back that far first')
        elif limit is None or (not trusted and seen is None):
            limit = cfg.forward_blind_max if limit is None else min(limit,
                                                                    cfg.forward_blind_max)
            what = 'no obstacle ahead mapped from far or seen: the blind cap'
        else:
            what = (f'an obstacle {min(ahead):.2f} m ahead of the pelvis, clearance '
                    f'{cfg.forward_clearance:.2f} m')
        if dx > limit:
            why.append(f'forward {dx:.2f} m cut to {limit:.2f} m ({what})')
            dx = limit
    sides = ((-1.0, '-x', cfg.back_clearance, 'back', 0),
             (1.0, '+y', cfg.side_clearance, 'left', 1),
             (-1.0, '-y', cfg.side_clearance, 'right', 1))
    for sign, key, clearance, name, axis in sides:
        d = (dx, dy)[axis] * sign
        if d <= 0.0 or room[key] is None:
            continue
        limit = max(0.0, room[key] - clearance)
        if d > limit:
            why.append(f'{name} {d:.2f} m cut to {limit:.2f} m (an obstacle {room[key]:.2f} m '
                       f'{name} of the pelvis, clearance {clearance:.2f} m)')
            if axis == 0:
                dx = -limit
            else:
                dy = sign * limit
    return dx, dy, why


def drift_ways(dx, dy, dyaw, cfg):
    """
    Return the ways [(poses...)] a move to (dx, dy, dyaw) may take when it drifts.

    A turn over LARGE_TURN_RAD may end step_turn_room to any side of where it began, a step to the
    side go step_side_drift ahead on its way.
    """
    ways = []
    if abs(dyaw) > LARGE_TURN_RAD:
        for k in range(DRIFT_WAYS):
            a = 2.0 * math.pi * k / DRIFT_WAYS
            ways.append(((cfg.turn_room * math.cos(a), cfg.turn_room * math.sin(a), dyaw),))
    elif abs(dy) > max(cfg.lin_tol, abs(dx)):
        ways.append(((dx / 2.0 + cfg.side_drift, dy / 2.0, dyaw / 2.0), (dx, dy, dyaw)))
    return ways


def way_poses(dx, dy, dyaw, cfg):
    """
    Return the poses the base goes through to (dx, dy, dyaw), from where it stands.

    With the coasts known a yaw over step_lmg_turn_first is turned in place first, and the stop of
    that turn carries the base on before it walks (_step_drive_aimed).
    """
    goal = (dx, dy, dyaw)
    if not lmg_coasts_set(cfg) or abs(dyaw) <= max(cfg.ang_tol, cfg.lmg_turn_first):
        return (goal,)
    coast = cfg.lmg_coast_turn_left if dyaw > 0.0 else cfg.lmg_coast_turn_right
    turned = (0.0, 0.0, dyaw - coast[2])
    return turned, compose(turned, *coast), goal


def over_cap(value, cap):
    """Return whether a move (m or rad) is over its cap by more than the rounding of a goal."""
    return value > cap + CAP_ROUNDING


def too_long(lin, ang, cfg):
    """Return the refusal of a step of `lin` m and `ang` rad that is over a cap."""
    return (f'too long for one step: {lin:.2f} m and {ang:.2f} rad asked, at most '
            f'{cfg.max_lin:.2f} m and {cfg.max_ang:.2f} rad at a time; send several short steps')


def default_timeout(dx, dy, dyaw, corrections=0):
    """
    Return the goal deadline (s of robot time) used when goal.timeout is zero.

    `corrections`: how many aimed corrections (step_lmg_coast_*) it leaves time for.
    """
    t = (TIMEOUT_BASE_SEC + TIMEOUT_SEC_PER_M * math.hypot(dx, dy)
         + TIMEOUT_SEC_PER_RAD * abs(dyaw))
    return t + TIMEOUT_AIMED_SEC * corrections


def _yaw(q):
    """Return the yaw (rad) of quaternion `q` (a geometry_msgs Quaternion)."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class _StepEnd(Exception):
    """End the step goal with an outcome (SkillStep.Result constant) and a message."""

    def __init__(self, outcome, message):
        """Hold the outcome and the message."""
        super().__init__(message)
        self.outcome = outcome
        self.message = message


R = SkillStep.Result


class StepSkill:
    """Provide /skill/step's execute callback to SkillsNode."""

    def _step_init(self):
        """Declare the parameters, and the /cmd_vel publisher and watcher."""
        self.declare_parameter('step_gait', '', ParameterDescriptor(description=(
            "whose measured step_* values (config/<robot>/step_gaits.yaml) replace the defaults "
            "while the whole-body policy walks: 'whole_body' for the policy the robot runs, "
            "'<run>/<agent>' for that one alone (another or an unmeasured one refuses "
            "/skill/step), or '' for none; the leg controller always gets the defaults and a "
            'step_* parameter set explicitly, at launch or later, wins until the node restarts; '
            'read per step')))
        for name, (default, description) in STEP_PARAMS.items():
            self.declare_parameter(name, default, ParameterDescriptor(description=description))
        # the step_* parameters somebody set, which a measured value never replaces: at launch,
        # or later, even to the default
        self._step_explicit = set(self._parameter_overrides) & set(STEP_PARAMS)
        self.add_on_set_parameters_callback(self._step_on_parameters)
        # what the log said last of the settings in use (_step_choice)
        self._step_said = None
        self._step_onboard = Onboard(self, self._step_choice)
        self._step_cmd_pub = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)
        self._step_way_pub = self.create_publisher(PoseStamped, NAV_CMD_POSE_TOPIC, 10)
        self._step_pose_walk, self._step_pose_lock = PoseWalk(), threading.Lock()
        # robot time of the last way left that was sent
        self._step_way_t = -math.inf
        # one at a time: a pose overtaken by a later one is not sent
        self.create_subscription(PoseStamped, BASE_POSE_TOPIC, self._step_on_base_pose,
                                 qos_profile_sensor_data,
                                 callback_group=MutuallyExclusiveCallbackGroup())
        # the publisher on Nav2's own topic, or None; and whether the step sends there
        self._step_nav_pub = None
        self._step_to_nav = False
        # (robot time, key) of the skill's own messages there that have not come back yet
        self._step_nav_own = deque(maxlen=OWN_CMD_MEMORY)
        # robot time of the operator's last /cmd_vel while the step sends on Nav2's topic
        self._step_operator_t = None
        self._step_own = deque(maxlen=OWN_CMD_MEMORY)
        self._step_own_lock = threading.Lock()
        # robot time of the last /cmd_vel another publisher sent, or None
        self._step_foreign_t = None
        self.create_subscription(Twist, CMD_VEL_TOPIC, self._step_on_cmd_vel, 10,
                                 callback_group=self._cb_group)
        nav_topic = self.get_parameter('step_nav_cmd_vel_topic').value
        if nav_topic and nav_topic != CMD_VEL_TOPIC:
            self._step_nav_pub = self.create_publisher(Twist, nav_topic, 10)
            self.create_subscription(Twist, nav_topic, self._step_on_nav_cmd_vel, 10,
                                     callback_group=self._cb_group)
        # SAFETY: watched between steps too: a jump during a grasp moves the next step's map
        self._step_jump = OdomWatch()
        self.create_timer(ODOM_LOOK_SEC, self._step_look_at_odom, callback_group=self._cb_group)
        self._hand_extent_pubs = {arm: self.create_publisher(Marker, f'/hand_extent/{arm}', 1)
                                  for arm in ARMS}
        self.create_timer(HAND_EXTENT_SEC, self._publish_hand_extents,
                          callback_group=self._cb_group)
        # the least leg margin over the last seconds, for the step's own leg checks
        self._step_lean = LeanTrend()
        # (frame, (N, 3) occupied cell centres) of the latest map, or None
        self._step_map = None
        # robot time (s) the latest map arrived
        self._step_map_at = -math.inf
        # cell_key()s of near-edge cells the map held while the base stood far from them
        self._step_seen = set()
        # the near edge's cells ahead at the last _step_map_room, map frame
        self._step_edge = []
        # both arms' balls (step_way.arm_balls) where they were last known, or None
        self._step_balls = None
        # whether the goal is a step straight back
        self._step_leaves = False
        # m to the obstacle ahead where the goal began, inf without one
        self._step_near = math.inf
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(PointCloud2, self.get_parameter('step_map_topic').value,
                                 self._step_on_map, latched, callback_group=self._cb_group)
        # (frame, FloorMap, its heights(), robot time it arrived) of the latest floor, or None
        self._step_floor = None
        self.create_subscription(PointCloud2, FLOOR_TOPIC, self._step_on_floor, latched,
                                 callback_group=self._cb_group)

    def _step_on_map(self, msg):
        """Keep the map's occupied cell centres in its own frame."""
        pts = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        self._step_map = (msg.header.frame_id, np.asarray(pts, dtype=float).reshape(-1, 3))
        self._step_map_at = self.robot_now()

    def _step_on_floor(self, msg):
        """
        Keep the floor's heights in the map's frame.

        SAFETY: only floor seen in this run, or taken for floor round the robot at the start,
        counts. A saved place's floor may lie higher than today's and would hide a low obstacle.
        """
        cells = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z', 'kind'),
                                               skip_nans=True)
        cells = np.asarray(cells, dtype=float).reshape(-1, 4)
        cells = cells[np.isin(cells[:, 3], (FLOOR, ASSUMED)), :3]
        here, _ = self._step_base_pose(msg.header.frame_id)
        if here is None or not len(cells):
            self._step_floor = None
            return
        floor = FloorMap()
        floor.start_from(cells, here[0][:2])
        self._step_floor = msg.header.frame_id, floor, floor.heights(), self.robot_now()

    def _step_map_fault(self, cfg):
        """
        Return why the map cannot tell what is near the base now, or None when it can.

        SAFETY: corridor_room reads the same without a map as with one that has nothing near, so
        whoever takes a free side for free asks here first. The map's age counts from its arrival:
        it is sent again with every scan, changed or not.
        """
        if cfg.map_max_age <= 0.0:
            return None
        got = self._step_map
        if got is None:
            return 'no map has arrived'
        age = self.robot_now() - self._step_map_at
        if age > cfg.map_max_age:
            return f'the last map arrived {age:.1f} s ago (limit {cfg.map_max_age:.1f} s)'
        base, why = self._step_base_pose(got[0])
        if base is None:
            return f'the base has no place in the map: {why}'
        if base[1] > cfg.map_max_age:
            return (f'the base\'s place in the map is {base[1]:.1f} s old '
                    f'(limit {cfg.map_max_age:.1f} s)')
        return None

    def _step_await_map(self, run, cfg):
        """Return once the map tells what is near; raise REFUSED after MAP_WAIT_SEC without."""
        end = self.robot_now() + MAP_WAIT_SEC
        while True:
            why = self._step_map_fault(cfg)
            if why is None:
                return
            if self.robot_now() >= end:
                raise _StepEnd(R.REFUSED, f'cannot see what is near: {why}')
            self._step_check(run, cfg, nav=True)
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_map_cells(self):
        """Return the map's cell centres in base_footprint now and in its own frame, or None."""
        got = self._step_map
        if got is None:
            return None
        frame, pts = got
        try:
            tf = self.tf_buffer.lookup_transform(BASE_FRAME, frame, Time())
        except TransformException:
            return None
        T = transform_to_matrix(tf.transform)
        return self._step_over_floor(pts @ T[:3, :3].T + T[:3, 3]), pts

    def _step_over_floor(self, points):
        """
        Return (N, 3) `points` (base_footprint) with their z as the m over the measured floor.

        FAST-LIO's height drifts by 0.1 m and more, and the floor it maps with it: over
        base_footprint, which takes the floor for level and at 0, the floor is an obstacle then.
        Below LOW_Z a point's height is that over the floor at its own place. All others, the hands
        among them, go up or down by one amount, the floor's height at the robot: the cells of one
        table top stay level, by which step_way.ball_gaps tells it from what stands on it.
        SAFETY: a low point keeps its z where the floor is not known, and every point does without
        a floor at the robot or with one older than FLOOR_MAX_AGE_SEC. It is for what is as old as
        the floor beside it: the map's cells and what is held against them, not a live camera.
        """
        got = self._step_floor
        if got is None or self.robot_now() - got[3] > FLOOR_MAX_AGE_SEC:
            return points
        frame, floor, heights, _ = got
        try:
            tf = self.tf_buffer.lookup_transform(frame, BASE_FRAME, Time())
        except TransformException:
            return points
        T = transform_to_matrix(tf.transform)
        out = np.array(points, dtype=float).reshape(-1, 3)
        rows = np.flatnonzero(np.isfinite(out).all(axis=1))
        there = out[rows] @ T[:3, :3].T + T[:3, 3]
        ij, on = floor.index(there[:, :2])
        rows, there, (i, j) = rows[on], there[on], ij[on].T
        (here,), (at_robot,) = floor.index(T[None, :2, 3])
        if not at_robot or not np.isfinite(heights[tuple(here)]):
            return points
        over = there[:, 2] - heights[tuple(here)]
        low = over < LOW_Z
        local = there[low, 2] - heights[i[low], j[low]]
        over[low] = np.where(np.isfinite(local), local, out[rows[low], 2])
        out[rows, 2] = over
        return out

    def _step_elbows(self):
        """Return the left and the right elbow's (x, y) in base_footprint, None for one unknown."""
        out = []
        for arm in ('left', 'right'):
            try:
                at = self.tf_buffer.lookup_transform(
                    BASE_FRAME, f'{arm}_elbow_link', Time()).transform.translation
                out.append((at.x, at.y))
            except TransformException:
                out.append(None)
        return out

    def _hand_full(self, arm):
        """
        Return whether `arm`'s hand holds something, or may.

        SAFETY: a silent gripper and one neither open nor shut count as full.
        """
        return self.object_memory.held_by(arm) is not None or not self._hand_empty(arm)

    def _hand_extent(self, arm):
        """
        Return the m `arm`'s hand and what it holds reach from the pinch point.

        SAFETY: a hand that holds something, or may (_hand_full), reaches as far as what it holds
        was measured to, or HELD_UNKNOWN_M more than an empty one.
        """
        return hand_radius(self.robot.hand_size, not self._hand_full(arm),
                           self.object_memory.held_reach(arm))

    def _publish_hand_extents(self):
        """Publish a sphere round each hand and what it holds, which Nav2's outline takes in."""
        for arm, publisher in self._hand_extent_pubs.items():
            ball = Marker(ns=arm, type=Marker.SPHERE, frame_locked=True)
            ball.header.frame_id = self.robot.pinch_frames[arm]
            ball.pose.orientation.w = 1.0
            ball.scale.x = ball.scale.y = ball.scale.z = 2.0 * self._hand_extent(arm)
            ball.color.b, ball.color.a = 1.0, 0.3
            publisher.publish(ball)

    def _step_arms(self):
        """
        Return both arms' balls (step_way.arm_balls) as they are held now; None when unknown.

        `self._step_balls` keeps the last known ones.
        """
        balls = []
        for arm in ARMS:
            line = []
            for frame in (f'{arm}_shoulder_pitch_link', f'{arm}_elbow_link',
                          f'{arm}_wrist_pitch_link', self.robot.pinch_frames[arm]):
                # SAFETY: no wait for a transform: the guard asks while the base walks
                try:
                    at = self.tf_buffer.lookup_transform(
                        BASE_FRAME, frame, Time()).transform.translation
                except TransformException:
                    return None
                line.append((at.x, at.y, at.z))
            balls.append(arm_balls(line, self.robot.arm_size, self._hand_extent(arm),
                                   self._hand_full(arm)))
        balls = np.concatenate(balls)
        self._step_balls = balls
        return self._step_balls

    def _step_way(self, cfg, clearance, leaves=None):
        """
        Return what tells of a way (poses from the base as it stands now) whether it is free.

        The answer is None on a free way, else (why not, the last free pose); None always without
        step_way_check or a map.
        SAFETY: the arms count where they are now (_step_arms, _step_elbows), or were when last
        known. `leaves`: whether the way is a step straight back (step_way.ball_gaps), None: as
        the goal is.
        """
        got = self._step_map_cells() if cfg.way_check else None
        if got is None:
            return lambda *_way: None
        cells = got[0]
        cells = cells[np.all(np.isfinite(cells), axis=1) & (cells[:, 2] > OBSTACLE_MIN_Z)]
        behind, beside = cfg.way_legs
        legs = Outline(cfg.stop_distance, behind, beside, beside).grown(clearance)
        arms = arms_outline(*cfg.way_arms, self._step_elbows(), cfg.way_elbow).grown(clearance)
        self._step_arms()
        balls = self._step_balls
        if balls is not None:
            # over the same floor as the cells
            balls = np.column_stack((self._step_over_floor(balls[:, :3]), balls[:, 3:]))
        leaves = self._step_leaves if leaves is None else leaves

        def in_the_way(*way):
            """Return the text about the first cell on `way` and the last free pose, or None."""
            hit = cell_in_the_way(cells, way, legs, arms, cfg.arm_low_z, cfg.map_offset, balls,
                                  clearance, OBSTACLE_MAX_Z, leaves)
            if hit is None:
                return None
            x, y, z = hit.cell
            return (f'something mapped {abs(x):.2f} m {"ahead" if x >= 0.0 else "behind"} and '
                    f'{abs(y):.2f} m to the {"left" if y >= 0.0 else "right"}, {z:.2f} m up, is '
                    'in the way'), hit.free
        return in_the_way

    def _step_map_room(self, cfg):
        """Return corridor_room of the map as the base stands now (every side None without one)."""
        got = self._step_map_cells()
        if got is None:
            return corridor_room(None, cfg)
        base_pts, pts = got
        room = corridor_room(base_pts, cfg)
        # a table's near edge stays where it is when the base moves: remember its cells
        # once seen from far, and trust the map wherever the edge ahead is made of them
        self._step_edge = edge_cells(base_pts, pts, cfg)
        if room['+x'] is not None and room['+x'] >= cfg.map_seen_distance:
            self._step_seen.update(cell_key(x, y) for x, y in edge_line_cells(base_pts, pts))
        return room

    def _step_map_trusted(self):
        """Return whether the edge ahead was seen as the edge from far (edge_known)."""
        return edge_known(self._step_edge, self._step_seen)

    def _step_on_parameters(self, parameters):
        """Remember the step_* parameters somebody sets; accept every one."""
        self._step_explicit |= {p.name for p in parameters} & set(STEP_PARAMS)
        return SetParametersResult(successful=True)

    def _step_choice(self):
        """
        Return ({step_* parameter: measured value}, why /skill/step cannot use them or None).

        Logs the settings in use whenever they change, once the controller has said all it
        says: its state can arrive before its policy.
        """
        stack, gait = self._step_onboard.stack(), self.get_parameter('step_gait').value
        key, measured, why = choose(stack, gait, lambda policy: step_gaits.load(
            policy, self.robot.name, {k: v[0] for k, v in STEP_PARAMS.items()}))
        almi = (stack.whole_body and not gait and self.get_parameter('step_profile').value
                == STEP_PARAMS['step_profile'][0])
        explicit = sorted(self._step_explicit)
        said = (key, why, almi, stack.policy, explicit)
        if said != self._step_said and (stack.heard or not stack.whole_body):
            self._step_said = said
            if why is not None:
                self.get_logger().error(f'step: /skill/step is refused: {why}')
            elif key:
                kept = sorted(self._step_explicit & set(measured))
                self.get_logger().info(f'step: gait of {key}: {measured}'
                                       + (f'; set explicitly instead: {kept}' if kept else ''))
            elif almi:
                self.get_logger().warning(
                    f"step: the ALMI legs' settings drive the whole-body policy {stack.policy!r}; "
                    'step_gait:=whole_body uses those measured for it in the sim')
            else:
                self.get_logger().info('step: default settings' + (
                    f', but set explicitly: {explicit}' if explicit else ''))
        return measured, why

    def _step_refusal(self, wait=0.0):
        """
        Return why no step can be walked now, or None.

        `wait`: s of wall time to wait for a controller's latched messages, which come a
        moment after start-up.
        """
        end = time.monotonic() + wait
        jumped = self._step_look_at_odom()
        if jumped is not None:
            return jumped
        while True:
            stack = self._step_onboard.stack()
            why = refusal(stack) or self._step_choice()[1]
            if why is None or stack.heard or time.monotonic() >= end:
                return why
            time.sleep(ONBOARD_POLL_SEC)

    def _step_config(self):
        """Return the StepConfig of the parameters set, the policy's measured values, the rest."""
        measured, _ = self._step_choice()
        values = {}
        for name in STEP_PARAMS:
            v = self.get_parameter(name).value
            if name in measured and name not in self._step_explicit:
                v = measured[name]
            values[name[len('step_'):]] = tuple(v) if isinstance(v, (list, tuple)) else v
        return profile_config(StepConfig(**values))

    def walkable_steps(self, steps):
        """
        Return those of `steps` ((dx, dy[, dyaw]) m, rad) /skill/step can walk (walkable).

        An empty tuple while it would refuse every step.
        """
        if self._step_refusal() is not None:
            return ()
        cfg = self._step_config()
        return tuple(s for s in steps if walkable(s[0], s[1], s[2] if len(s) > 2 else 0.0, cfg))

    # --- /cmd_vel -------------------------------------------------------------

    @staticmethod
    def _step_key(vx, vy, wz):
        """Return the key a Twist's (vx, vy, wz) is remembered and matched by."""
        return (round(vx, 6), round(vy, 6), round(wz, 6))

    def _step_choose_topic(self):
        """
        Choose where this step's velocities go: Nav2's own topic when the running policy takes it.

        Only the whole-body policy does; the leg controller hears /cmd_vel alone.
        """
        stack = self._step_onboard.stack()
        self._step_to_nav = self._step_nav_pub is not None and stack.whole_body

    def _step_publish(self, cmd):
        """
        Publish `cmd` (vx, vy, wz) where the controller takes it; remember it as our own.

        Any velocity ends a walk to a pose, here as in the controller.
        """
        self._step_end_pose_walk()
        cmd = tuple(float(v) for v in cmd)
        if cmd != (0.0, 0.0, 0.0):
            self._step_zero_since = None
        elif getattr(self, '_step_zero_since', None) is None:
            self._step_zero_since = self.robot_now()
        with self._step_own_lock:
            self._step_own.append(self._step_key(*cmd))
            if self._step_to_nav:
                self._step_nav_own.append((self.robot_now(), self._step_key(*cmd)))
        self._step_send(cmd)

    def _step_send(self, cmd):
        """Send `cmd` (vx, vy, wz) as a Twist on the topic _step_choose_topic chose."""
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = cmd
        (self._step_nav_pub if self._step_to_nav else self._step_cmd_pub).publish(msg)

    def _step_on_cmd_vel(self, msg):
        """Record the time of a /cmd_vel that is not one the skill published."""
        key = self._step_key(msg.linear.x, msg.linear.y, msg.angular.z)
        with self._step_own_lock:
            # SAFETY: with the step on Nav2's topic every /cmd_vel is the operator's, zeros too
            if not self._step_to_nav and key in self._step_own:
                return
        now = self.robot_now()
        if self._step_to_nav:
            self._step_operator_t = now
        self._step_foreign_t = now

    def _step_on_base_pose(self, msg):
        """Take the measured pose; send the way left from it while a walk to a pose goes on."""
        if msg.header.frame_id != ODOM_FRAME:
            return
        q, at = msg.pose.orientation, msg.pose.position
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        # SAFETY: sent under the lock, so that no way follows the zeros that end a walk
        with self._step_pose_lock:
            now = self.robot_now()
            left = self._step_pose_walk.receive((at.x, at.y, yaw), stamp, self._step_clock(), now)
            if left is None:
                return
            way = PoseStamped()
            way.header.frame_id, way.header.stamp = BASE_FRAME, msg.header.stamp
            way.pose.position.x, way.pose.position.y = float(left[0]), float(left[1])
            way.pose.orientation.z = math.sin(left[2] / 2.0)
            way.pose.orientation.w = math.cos(left[2] / 2.0)
            self._step_way_pub.publish(way)
            self._step_way_t = now

    def _step_clock(self):
        """Return the time (s) on the clock that stamps are made with."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _step_end_pose_walk(self):
        """Send no more ways left."""
        with self._step_pose_lock:
            self._step_pose_walk.stop()

    def _step_on_nav_cmd_vel(self, msg):
        """
        Record a message on Nav2's own topic, and whether it is another publisher's velocity.

        A non-zero one is; a zero too while the step sends there, where it would stop the base.
        """
        now = self.robot_now()
        key = self._step_key(msg.linear.x, msg.linear.y, msg.angular.z)
        with self._step_own_lock:
            # the skill's own come back once each: one more like them is Nav2's
            while self._step_nav_own and now - self._step_nav_own[0][0] > OWN_ECHO_SEC:
                self._step_nav_own.popleft()
            own = next((sent for sent in self._step_nav_own if sent[1] == key), None)
            if own is not None:
                self._step_nav_own.remove(own)
                return
        if self._step_to_nav or key != (0.0, 0.0, 0.0):
            self._step_foreign_t = now

    def _step_foreign_since(self, t):
        """Return whether another publisher sent /cmd_vel after robot time `t`."""
        f = self._step_foreign_t
        return f is not None and f > t

    def _step_taken_over(self):
        """
        Return why the step must end if the operator has taken over since it began, or None.

        Known only with Nav2 on its own topic: every /cmd_vel is then the operator's.
        """
        t = self._step_operator_t
        if not self._step_to_nav or t is None or t <= self._step_started:
            return None
        return 'the operator took over on /cmd_vel'

    # --- poses ----------------------------------------------------------------

    def _step_base_pose(self, parent=ODOM_FRAME):
        """
        Return ((x, y, yaw) of base_footprint in `parent`, age s), or (None, why).

        The age is the node's clock (the sim's /clock under use_sim_time) minus the
        transform's stamp.
        """
        try:
            tf = self.tf_buffer.lookup_transform(parent, BASE_FRAME, Time())
        except TransformException as e:
            return None, f'no {parent} -> {BASE_FRAME} TF ({e})'
        t = tf.transform.translation
        age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        return ((t.x, t.y, _yaw(tf.transform.rotation)), age), None

    def _step_look_at_odom(self):
        """Show the watch the latest odometry; return why the position is not known, or None."""
        got, _ = self._step_base_pose()
        if got is None:
            return self._step_jump.fault()
        (x, y, _yaw_now), age = got
        stamp = self.robot_now() - age
        # after a stall several poses come at once; only from one to the next is a jump plain
        for t in self._step_jump.unseen(stamp):
            at = self._step_place_at(t)
            if at is not None:
                self._step_jump.update(t, *at)
        return self._step_jump.update(stamp, x, y)

    def _step_place_at(self, stamp):
        """Return base_footprint's (x, y) in odom at `stamp` (s of the node's clock), or None."""
        try:
            t = self.tf_buffer.lookup_transform(
                ODOM_FRAME, BASE_FRAME, Time(nanoseconds=int(stamp * 1e9))).transform.translation
        except TransformException:
            return None
        return t.x, t.y

    def _step_in_workspace(self, dx, dy, dyaw):
        """
        Raise REFUSED when the move from here leaves the operator's workspace polygon.

        Nothing is refused while no polygon is confirmed (WorkspaceBounds.inside_workspace).
        """
        here, why = self._step_base_pose(MAP_FRAME)
        if here is None:
            # SAFETY: without a map pose the move cannot be checked, so it is refused when a
            # workspace is in force: a point outside any polygon is then outside this one.
            # It is finite: distances to an infinite one are NaN and would pass
            ok, _ = self.inside_workspace(1e6, 1e6, 0.0)
            if not ok:
                raise _StepEnd(R.REFUSED, f'cannot check the workspace: {why}')
            return
        ok, why = self.inside_workspace(*compose(here[0], dx, dy, dyaw), start=here[0])
        if not ok:
            raise _StepEnd(R.REFUSED, f'outside the workspace: {why}')

    def _step_odom(self, cfg):
        """Return the live (x, y, yaw) in odom; raise _StepEnd HALTED when it cannot be used."""
        got, why = self._step_base_pose()
        if got is None:
            raise _StepEnd(R.HALTED, f'odometry lost: {why}')
        pose, age = got
        # SAFETY: a move steered on stale odometry walks blind: stop it
        if age > cfg.odom_timeout:
            raise _StepEnd(R.HALTED, f'odometry stale: {ODOM_FRAME} -> {BASE_FRAME} is '
                                     f'{age:.2f} s old (limit {cfg.odom_timeout:.2f} s)')
        # SAFETY: a fresh pose may be metres off: a move steered on it walks there
        jumped = self._step_look_at_odom()
        if jumped is not None:
            raise _StepEnd(R.HALTED, jumped)
        self._step_last_pose = pose
        return pose

    def _step_edge_ahead(self, dy, cfg):
        """Return the nearest support edge ahead (m, base frame) the head camera sees, or None."""
        cloud = self.scene_to_cloud(BASE_FRAME)
        if cloud is None:
            return None
        self._step_arms()
        # SAFETY: over base_footprint and not over the measured floor: the lidar saw the floor near
        # the robot some time ago, and one that has seemed to sink since would hide a low thing
        return nearest_edge_ahead(np.asarray(cloud, dtype=float), self._step_balls, dy, cfg)

    # --- phases ---------------------------------------------------------------

    def _step_check(self, run, cfg, nav=False):
        """
        Raise _StepEnd when the move must stop: cancel, deadline, heartbeat, another publisher.

        `nav`: before the quiet wait has passed, another publisher's /cmd_vel does not count.
        """
        if run._gh.is_cancel_requested:
            raise _StepEnd(R.CANCELED, 'canceled')
        if self.robot_now() > run.deadline:
            raise _StepEnd(R.TIMEOUT, 'skill timeout')
        # SAFETY: no motion without a live golem_safety heartbeat (the node's arm halt)
        halt = self.arm_halt_reason()
        if halt is not None:
            raise _StepEnd(R.HALTED, f'halted: {halt}')
        jumped = self._step_look_at_odom()
        if jumped is not None:
            raise _StepEnd(R.HALTED, jumped)
        # SAFETY: only a controller that walks may be commanded: a fault ends the move, and a
        # command must not wait for the next engage
        why = refusal(self._step_onboard.stack())
        if why is not None:
            raise _StepEnd(R.HALTED, why)
        # SAFETY: another publisher's velocities alternate with these or override them
        if not nav and self._step_foreign_since(self._step_started):
            raise _StepEnd(R.BLOCKED, self._step_taken_over() or (
                f'Nav2 is sending on {cfg.nav_cmd_vel_topic} too: cancel its goal first'
                if self._step_to_nav else
                "another publisher sent /cmd_vel (or non-zero on Nav2's own topic) during the "
                'step (an active Nav2 goal or a teleop?)'))

    def _step_guard_map(self, cfg):
        """
        Raise HALTED when the map no longer tells what is near (_step_map_fault).

        SAFETY: not once a recovery walk has begun: a stop in a marginal stance is the greater
        danger, and that walk is short and straight back.
        """
        why = None if self._step_recovery else self._step_map_fault(cfg)
        if why is not None:
            raise _StepEnd(R.HALTED, f'stopped, cannot see what is near: {why}')

    def _step_guard(self, run, cfg):
        """
        Step back and raise BLOCKED when a mapped obstacle is nearer ahead than cfg.stop_distance.

        SAFETY: the leg policy sometimes walks on 0.1-0.16 m after a zero command; at a table
        that walks the thighs into its edge. While the skill drives, an obstacle in the map
        nearer ahead of the pelvis than step_stop_distance makes it command its slowest walk
        backward until the obstacle is BACKOFF_MARGIN_M farther, for at most BACKOFF_MAX_SEC, and
        end the goal; the exit's zero commands follow. It stops, and walks no step back, where
        the body has not BACKOFF_ROOM_M behind it. Anything that comes into the rest of the way
        to the target ends the goal too, but not a recovery walk: standing still in a marginal
        stance is the greater danger there. A step straight back that begins this near is what
        takes the base away, so it walks on unless the base comes LEAVE_DRIFT_M nearer first.
        Once the map no longer tells what is near it raises HALTED, and walks no step back.
        """
        self._step_guard_map(cfg)
        ahead = self._step_map_room(cfg)['+x']
        nearest = cfg.stop_distance
        if self._step_leaves and self._step_err(cfg)[0] < 0.0:
            nearest = min(nearest, self._step_near - LEAVE_DRIFT_M)
        if ahead is None or ahead >= nearest:
            if not self._step_recovery:
                blocked = self._step_way(cfg, 0.0)(*way_poses(*self._step_err(cfg), cfg))
                if blocked is not None:
                    raise _StepEnd(R.BLOCKED, f'stopped: {blocked[0]}')
            return
        self.get_logger().warn(f'step: an obstacle {ahead:.2f} m ahead of the pelvis, under '
                               f'{cfg.stop_distance:.2f} m: stepping back')
        end = self.robot_now() + BACKOFF_MAX_SEC
        while self.robot_now() < end:
            self._step_check(run, cfg)
            self._step_guard_map(cfg)
            blocked = self._step_way(cfg, 0.0, leaves=True)(
                (-BACKOFF_ROOM_M, 0.0, 0.0))
            if blocked is not None:
                raise _StepEnd(R.BLOCKED, 'stopped: an obstacle came '
                                          f'{cfg.stop_distance:.2f} m or nearer ahead of the '
                                          f'pelvis; no step back: {blocked[0]}')
            self._step_publish((-cfg.min_cmd[1], 0.0, 0.0))
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())
            ahead = self._step_map_room(cfg)['+x']
            if ahead is None or ahead >= cfg.stop_distance + BACKOFF_MARGIN_M:
                break
        raise _StepEnd(R.BLOCKED, f'stopped: an obstacle came {cfg.stop_distance:.2f} m or '
                                  'nearer ahead of the pelvis; stepped back')

    def _step_still_ahead(self, run, cfg, legs=False):
        """
        Publish zeros until the base is still; return the mean distance to the obstacle (m).

        The distance is the approach's anchor (the obstacle's distance from the start pose)
        less how far odometry says the base has walked toward it. `legs`: the balance guard's
        rule ends the wait too (_step_leg_check).
        """
        start = self.robot_now()
        samples, ahead = [], []
        while True:
            self._step_check(run, cfg)
            self._step_guard(run, cfg)
            if legs:
                self._step_leg_check(run, cfg)
            self._step_publish((0.0, 0.0, 0.0))
            now = self.robot_now()
            samples.append((now, *self._step_odom(cfg)))
            ahead.append((now, self._step_anchor
                          - relative(self._step_start, samples[-1][1:])[0]))
            if is_still(samples, cfg.still_sec, cfg.still_lin, cfg.still_ang):
                recent = [a for t, a in ahead if t >= now - cfg.filter_sec]
                return sum(recent) / len(recent)
            if now - start > cfg.still_max_wait:
                raise _StepEnd(R.STALLED, 'the base did not come to rest during the approach')
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_pulses(self, run, cfg, dx, dy, dyaw):
        """
        Walk a small move as pulses of the slowest command, each followed by a wait at rest.

        A pulse goes toward the target while what remains along the move is outside
        tolerance and not past it; at most creep_max pulses. Lateral and yaw residuals are
        left to the corrections that follow.
        """
        turn = math.hypot(dx, dy) <= abs(dyaw) * YAW_LEVER_M
        for pulse in range(cfg.creep_max):
            self._step_rest(run, cfg)
            err = self._step_err(cfg)
            if turn:
                left, tol = err[2] * math.copysign(1.0, dyaw), cfg.ang_tol
                cmd = velocity_command((0.0, 0.0, err[2]), cfg)
            else:
                ux, uy = dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)
                left, tol = err[0] * ux + err[1] * uy, cfg.lin_tol
                cmd = velocity_command((left * ux, left * uy, 0.0), cfg)
            self.get_logger().info(f'step: pulse {pulse}: {left:+.3f} left along the move')
            if left <= tol:
                return
            if not turn and ux > 0.0:
                # SAFETY: as in the approach, no forward pulse that could end inside the
                # clearance before the obstacle ahead in the map
                ahead = self._step_map_room(cfg)['+x']
                if ahead is not None and ahead * ux - cfg.pulse_max < cfg.forward_clearance:
                    self.get_logger().info(f'step: no pulse: the obstacle is {ahead:.3f} m '
                                           'ahead')
                    return
            self._step_leg_check(run, cfg)
            end = self.robot_now() + cfg.pulse_sec
            while self.robot_now() < end:
                self._step_check(run, cfg)
                self._step_guard(run, cfg)
                self._step_publish(cmd)
                self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())
        self._step_rest(run, cfg)

    def _step_rest(self, run, cfg):
        """Publish zeros until odometry shows the base still for step_still_sec, or a while."""
        start = self.robot_now()
        samples = []
        while True:
            self._step_check(run, cfg)
            self._step_guard(run, cfg)
            self._step_leg_check(run, cfg)
            self._step_publish((0.0, 0.0, 0.0))
            now = self.robot_now()
            samples.append((now, *self._step_odom(cfg)))
            if is_still(samples, cfg.still_sec, cfg.still_lin, cfg.still_ang):
                return
            if now - start > cfg.still_max_wait:
                # a marginal or swaying stance never meets the still test: the pulses go on
                # from the averaged pose rather than end the goal
                self.get_logger().warn('step: the base did not come to rest between pulses '
                                       f'within {cfg.still_max_wait:.0f} s; going on')
                return
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_creep(self, run, cfg, approach):
        """
        Walk forward in pulses until the obstacle ahead is within creep_band of `approach`.

        Return the room ahead (m) at the end. Each pulse commands the slowest forward walk
        for creep_pulse s, then waits for the base to be still: the legs walk on after a
        stop, so the distance is measured only at rest.
        """
        for pulse in range(cfg.creep_max + 1):
            self._step_feedback(run, 'approach', self._step_err(cfg), self._step_total)
            ahead = self._step_still_ahead(run, cfg)
            self.get_logger().info(f'step: approach: {ahead:.3f} m from the obstacle ahead '
                                   f'(asked {approach:.2f} m) after {pulse} pulses')
            if ahead <= approach + cfg.creep_band:
                return ahead
            # SAFETY: a pulse moved the base up to step_pulse_max (walk-on included), so
            # none starts that could end inside the clearance
            if ahead - cfg.pulse_max < cfg.forward_clearance:
                self.get_logger().info(f'step: approach stops {ahead:.3f} m from the obstacle: '
                                       'one more pulse could end inside the '
                                       f'{cfg.forward_clearance:.2f} m clearance')
                return ahead
            if pulse == cfg.creep_max:
                break
            end = self.robot_now() + cfg.creep_pulse
            while self.robot_now() < end:
                self._step_check(run, cfg)
                self._step_guard(run, cfg)
                self._step_publish((cfg.min_cmd[0], 0.0, 0.0))
                self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())
        raise _StepEnd(R.STALLED, f'the approach stopped {ahead:.2f} m from the obstacle ahead '
                                  f'after {cfg.creep_max} pulses (asked {approach:.2f} m)')

    def _step_legs(self):
        """
        Return (worst_margin's tuple to the estop or None, its shrink rate or None) of the legs.

        (None, None) without leg limits, where the balance guard is off, or fresh leg readings,
        where _step_check ends the goal (arm_halt_reason).
        """
        worst = self._step_worst(getattr(self, '_estop_limits', None))
        if worst is None:
            return None, None
        self._step_lean.add(self.robot_now(), worst[1])
        return worst, self._step_lean.shrink_rate()

    def _step_stop_margin(self):
        """Return worst_margin's tuple of the leg nearest its end stop, or None without one."""
        return self._step_worst(getattr(self, '_leg_limits', None))

    def _step_worst(self, limits):
        """Return worst_margin's tuple of the fresh leg readings to `limits`, or None."""
        if not limits:
            return None
        now = self.robot_now()
        with self._joints_lock:
            positions = {name: v[0] for name, v in self._joints.items()
                         if name in limits and now - v[1] <= LEG_STATE_MAX_AGE_SEC}
        return worst_margin(positions, limits)

    def _step_leg_check(self, run, cfg):
        """
        End the goal UNSTEADY when the balance guard's rule trips on the legs.

        SAFETY: a step that walks on while a leg joint nears its estop limit can fall the
        robot (in the sim an ankle roll reached its estop 1 s after a gait re-arm). On a
        trip the skill commands zero, waits up to step_steady_wait for the legs to steady,
        and ends the goal without re-arming the gait or correcting.
        """
        worst, rate = self._step_legs()
        if self._step_recovery:
            # SAFETY: a recovery walk starts on a marginal stance, so the guard's rule would
            # stop it at once; it stops only under step_recover_abort instead
            stop = self._step_stop_margin()
            if stop is None or stop[1] >= cfg.recover_abort:
                return
            why = (f'{stop[0]} {stop[1]:.3f} rad from its end stop during the recovery walk, '
                   f'under {cfg.recover_abort:.2f} rad')
        else:
            # SAFETY: while the base walks, and until it has stood on zero commands for
            # step_trend_rest_sec, only the absolute lines guard the legs (under the warn
            # margin, LEG_WARN_MARGIN_RAD): a sideways gait swings an ankle roll about 0.1
            # rad/s by itself, and the closing-rate rule, meant for a robot standing while its
            # arms move, stopped 7-9 side-steps a batch on that swing after arm work. Once at
            # rest the full rule (lean_warning with its trend term) applies again, and the
            # steady-legs test before REACHED is judged at rest as before.
            since = getattr(self, '_step_zero_since', None)
            resting = since is not None and self.robot_now() - since >= cfg.trend_rest_sec
            why = lean_warning(worst, rate if resting else None)
            if why is None:
                return
        self.get_logger().error(f'step: {why}')
        steady = self._step_hold_steady(run, cfg)
        raise _StepEnd(R.UNSTEADY, 'legs unsteady: ' + why.split(';')[0] + '; zero velocity, '
                       + ('legs steady again' if steady else 'legs still unsteady'))

    def _step_marginal(self, run, cfg):
        """
        Return whether the stance is marginal: unsteady, or low, over MARGINAL_LOOK_SEC.

        Low is a leg nearer its end stop than step_recover_below at any reading.

        The margin sways with the stance, so one reading can look steady on a marginal one
        (in the sim 0.155 rad as a 3 s minimum read steady at the goal's start). False with
        the balance guard off.
        """
        if not getattr(self, '_leg_limits', None):
            return False
        end = self.robot_now() + MARGINAL_LOOK_SEC
        steady = True
        while self.robot_now() < end:
            self._step_check(run, cfg, nav=True)
            worst, rate = self._step_legs()
            stop = self._step_stop_margin()
            steady = (steady and legs_steady(worst, rate)
                      and stop is not None and stop[1] >= cfg.recover_below)
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())
        return not steady

    def _step_recover(self, run, cfg, dx):
        """
        Walk straight back `dx` (m, negative) in one drive to re-place the feet; return the result.

        SAFETY: from a marginal stance (a leg 0.149-0.184 rad from its limit, H1-2 on ALMI in the
        RoboCasa Blocks sim) one continuous 0.12 m walk back at 0.15 m/s ended at 0.211-0.217
        rad in 5 of 5 trials, no estop or fall, the least margin during any recovery walk
        0.137 rad. So the walk runs below the guard's warn line, from step_recover_floor
        (0.14 rad; below 0.149 rad unmeasured) down: a start under the floor is refused, a
        walk that goes under step_recover_abort ends UNSTEADY on zero commands, and the goal
        ends REACHED only on steady legs. No corrections and no gait re-arms follow it.
        """
        stop = self._step_stop_margin()
        if stop is not None and stop[1] < cfg.recover_floor:
            raise _StepEnd(R.REFUSED, f'the stance is too marginal to walk out of: {stop[0]} '
                                      f'{stop[1]:.3f} rad from its end stop, under the '
                                      f'recovery floor {cfg.recover_floor:.2f} rad')
        self._step_recovery = True
        self.get_logger().info('step: recovery walk back '
                               + ('' if stop is None else
                                  f'from {stop[0]} {stop[1]:.3f} rad from its end stop'))
        start = self.robot_now()
        cmd = (-cfg.recover_speed, 0.0, 0.0)
        while relative(self._step_start, self._step_odom(cfg))[0] > dx:
            self._step_check(run, cfg)
            self._step_guard(run, cfg)
            self._step_leg_check(run, cfg)
            if self.robot_now() - start > cfg.stall_sec + abs(dx) / cfg.recover_speed:
                raise _StepEnd(R.STALLED, 'the recovery walk did not get back '
                                          f'{abs(dx):.2f} m')
            self._step_publish(cmd)
            self._step_feedback(run, 'step', self._step_err(cfg), self._step_total)
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())
        self._step_recovery = False
        if not self._step_hold_steady(run, cfg):
            worst, rate = self._step_legs()
            raise _StepEnd(R.UNSTEADY, 'recovery walk done, but the legs did not stand steady '
                           'for ' f'{cfg.steady_sec:.1f} s within {cfg.steady_wait:.1f} s ('
                           + ('no leg reading' if worst is None else
                              f'{worst[0]} {worst[1]:.3f} rad from its estop') + ')')
        stop = self._step_stop_margin()
        return self._step_finish(run, R.REACHED, 'recovered: feet re-placed by a walk back'
                                 + ('' if stop is None else
                                    f', {stop[0]} {stop[1]:.3f} rad from its end stop'))

    def _step_hold_steady(self, run, cfg):
        """
        Publish zeros until the legs stand steady for step_steady_sec; return whether they do.

        Gives up after step_steady_wait. True at once with the balance guard off.
        """
        start = self.robot_now()
        since = None
        while True:
            self._step_check(run, cfg)
            self._step_publish((0.0, 0.0, 0.0))
            now = self.robot_now()
            worst, rate = self._step_legs()
            if worst is None and not getattr(self, '_leg_limits', None):
                return True
            if legs_steady(worst, rate):
                since = now if since is None else since
                if now - since >= cfg.steady_sec:
                    return True
            else:
                since = None
            if now - start > cfg.steady_wait:
                return False
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_feedback(self, run, phase, err, total):
        """Publish feedback `phase` with the remaining error `err` and progress against `total`."""
        fb = run.feedback
        fb.phase = phase
        fb.remaining_distance = float(math.hypot(err[0], err[1]))
        fb.remaining_yaw = float(abs(err[2]))
        left = fb.remaining_distance + abs(err[2]) * YAW_LEVER_M
        fb.progress = float(min(1.0, max(0.0, 1.0 - left / total))) if total > 0 else 1.0
        run._gh.publish_feedback(fb)

    def _step_wait_quiet(self, run, cfg):
        """Wait until no other publisher has sent /cmd_vel for cfg.quiet_sec, else raise."""
        self._step_feedback(run, 'wait_cmd_vel_quiet', self._step_err(cfg), self._step_total)
        start = self.robot_now()
        while True:
            self._step_check(run, cfg, nav=True)
            now = self.robot_now()
            last = self._step_foreign_t
            quiet_from = start if last is None or last < start else last
            if now - quiet_from >= cfg.quiet_sec:
                self._step_started = now
                return
            if now - start > QUIET_MAX_WAIT_SEC:
                raise _StepEnd(R.BLOCKED, 'another publisher keeps sending /cmd_vel (an '
                                          'active Nav2 goal or a teleop?): cancel it first')
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_err(self, cfg):
        """Return the live error to the target (ex, ey, eyaw), live base frame."""
        return base_error(self._step_odom(cfg), self._step_target)

    def _step_drive(self, run, cfg, phase):
        """Command /cmd_vel at STEP_RATE_HZ until the base is within tolerance (or raise)."""
        if cfg.profile == 'pose':
            return self._step_drive_pose(run, cfg, phase)
        if cfg.profile == 'lmg':
            return self._step_drive_lmg(run, cfg, phase)
        watch = StallWatch(cfg.stall_sec, cfg.stall_lin, cfg.stall_ang)
        rearm = StallWatch(cfg.rearm_sec, cfg.stall_lin, cfg.stall_ang)
        # the last command of this pass, (vx, vy, wz)
        last = (0.0, 0.0, 0.0)
        self._step_leg_check(run, cfg)
        t0 = self.robot_now()
        # (t, x, y, yaw) of the last cfg.filter_sec: the pelvis sways with every step
        samples = deque()
        # rad: a turn springs back once the legs stop, so a pass that turns aims past the
        # target by step_yaw_springback
        eyaw0 = self._step_err(cfg)[2]
        overturn = (math.copysign(cfg.yaw_springback, eyaw0) if abs(eyaw0) > cfg.ang_tol
                    else 0.0)
        # m: the legs walk on after a forward pass stops, so it stops short by
        # step_forward_coast, and a short pass (within twice the tolerance) not at all
        ex0 = self._step_err(cfg)[0]
        undershoot = min(cfg.forward_coast, max(0.0, ex0 - 2.0 * cfg.lin_tol))
        self.get_logger().info(f'step: {phase} from error {_fmt(self._step_err(cfg))}')
        while True:
            self._step_check(run, cfg)
            self._step_guard(run, cfg)
            now = self.robot_now()
            samples.append((now, *self._step_odom(cfg)))
            while samples[0][0] < now - cfg.filter_sec:
                samples.popleft()
            err = base_error(mean_pose(samples), self._step_target)
            err = (err[0] - undershoot, err[1], err[2] + overturn)
            ahead = base_error(predicted_pose(samples, cfg.stop_lead),
                               self._step_target)
            if within_tolerance(ahead, cfg) or passes_target(err, ahead):
                self.get_logger().info(f'step: {phase} stops after {now - t0:.1f} s at '
                                       f'{_fmt(err)}, predicted {_fmt(ahead)}')
                self._step_ramp_down(run, cfg, last)
                return
            if watch.update(self.robot_now(), err):
                raise _StepEnd(R.STALLED, f'the base made no progress for {cfg.stall_sec:.1f} s '
                                          'while commanded to move (against something?)')
            if rearm.update(now, err):
                self._step_leg_check(run, cfg)
                # ALMI's gait fades on a steady small command (its turn above all) and starts
                # again only when the command rises through its walk threshold
                self.get_logger().info(f'step: no progress for {cfg.rearm_sec:.1f} s, '
                                       're-arming the gait')
                pause_end = now + cfg.rearm_pause
                while self.robot_now() < pause_end:
                    self._step_check(run, cfg)
                    self._step_publish((0.0, 0.0, 0.0))
                    self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())
                rearm = StallWatch(cfg.rearm_sec, cfg.stall_lin, cfg.stall_ang)
                continue
            last = velocity_command(err, cfg)
            self._step_publish(last)
            self._step_feedback(run, phase, err, self._step_total)
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_drive_pose(self, run, cfg, phase):
        """
        Let the policy walk to the target on the way left to it, until it stands (or raise).

        Done is a base that walked and makes no more progress for step_rearm_sec, within tolerance
        or not: the policy stands once it has arrived by its own limits, and the caller corrects.
        """
        # a recorder listens there too
        if not any(info.node_name == WHOLE_BODY_NODE for info in
                   self.get_subscriptions_info_by_topic(NAV_CMD_POSE_TOPIC)):
            raise _StepEnd(R.REFUSED, 'step_profile is pose, but the running controller takes no '
                                      f'poses on {NAV_CMD_POSE_TOPIC}')
        self._step_leg_check(run, cfg)
        self._step_walked = True
        # SAFETY: the last zero must be there before the first way, which it would end
        self._sleep_robot(max(2.0 / STEP_RATE_HZ,
                              self._step_way_t + POSE_PAUSE_SEC - self.robot_now()),
                          threading.Event())
        self._step_zero_since = None   # walking: _step_leg_check's rule for a base at rest is off
        begin = self._step_odom(cfg)
        rest = StallWatch(cfg.rearm_sec, cfg.stall_lin, cfg.stall_ang)
        stall = StallWatch(cfg.stall_sec, cfg.stall_lin, cfg.stall_ang)
        samples = deque()
        self.get_logger().info(f'step: {phase} from error {_fmt(self._step_err(cfg))}, as a pose')
        try:
            with self._step_pose_lock:
                why = self._step_pose_walk.start(self._step_target, self._step_clock(),
                                                 self.robot_now())
            while True:
                # SAFETY: a walk that ended is not begun again by itself
                if why is not None:
                    raise _StepEnd(R.HALTED, f'the walk to the pose ended: {why}; left '
                                   + _fmt(self._step_err(cfg)))
                self._step_check(run, cfg)
                self._step_guard(run, cfg)
                now = self.robot_now()
                samples.append((now, *self._step_odom(cfg)))
                while samples[0][0] < now - cfg.filter_sec:
                    samples.popleft()
                err = base_error(mean_pose(samples), self._step_target)
                resting, stalled = rest.update(now, err), stall.update(now, err)
                walked = not within_tolerance(relative(begin, samples[-1][1:]), cfg, 0.5)
                if resting and (walked or within_tolerance(err, cfg)):
                    self.get_logger().info(f'step: {phase} walked to the pose: left {_fmt(err)}')
                    return
                if stalled:
                    raise _StepEnd(R.STALLED, f'the base made no progress for {cfg.stall_sec:.1f}'
                                              f' s on its way to the pose: left {_fmt(err)}')
                self._step_feedback(run, phase, err, self._step_total)
                self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())
                with self._step_pose_lock:
                    why = self._step_pose_walk.check(self._step_clock(), self.robot_now())
        finally:
            self._step_end_pose_walk()

    def _step_drive_lmg(self, run, cfg, phase):
        """
        Drive the error as lmg_holds' holds, with lmg_hold_gap of zeros between them (or raise).

        Each hold publishes its one command at STEP_RATE_HZ until lmg_hold_done on what is
        left along its axis its stop lag ahead (lmg_stop_lag, lmg_hold_left), or stalls. With
        step_lmg_hold_max set, a translation longer than it is walked in holds of at most that
        length, each followed by a turn hold back to the target's yaw when the yaw is outside
        tolerance, and re-planned from the error then (the legs turn on a straight walk).
        With step_lmg_coast_* set, _step_drive_aimed drives it instead.
        """
        if lmg_coasts_set(cfg):
            return self._step_drive_aimed(run, cfg, phase)
        self._step_leg_check(run, cfg)
        for segment in range(LMG_MAX_SEGMENTS):
            err = self._step_err(cfg)
            holds = lmg_holds(err, cfg)
            lin = math.hypot(err[0], err[1])
            capped = (cfg.lmg_hold_max > 0.0 and holds and holds[0][0] == 'translate'
                      and lin > cfg.lmg_hold_max + cfg.lin_tol)
            if capped:
                holds = holds[:1]
            self.get_logger().info(f'step: {phase} from error {_fmt(err)} as holds '
                                   + ', '.join(f'{k} {tuple(round(v, 3) for v in c)}'
                                               for k, c in holds)
                                   + (f' (the first {cfg.lmg_hold_max:.2f} m)' if capped else ''))
            for i, (kind, cmd) in enumerate(holds):
                if i > 0:
                    self._step_lmg_gap(run, cfg)
                target = self._step_target
                if capped:
                    # the segment's end: lmg_hold_max along the hold's axis from here
                    x, y, yaw = self._step_odom(cfg)
                    sp = math.hypot(cmd[0], cmd[1])
                    c, s_ = math.cos(yaw), math.sin(yaw)
                    ux, uy = (c * cmd[0] - s_ * cmd[1]) / sp, (s_ * cmd[0] + c * cmd[1]) / sp
                    target = (x + cfg.lmg_hold_max * ux, y + cfg.lmg_hold_max * uy,
                              self._step_target[2])
                self._step_lmg_hold(run, cfg, phase, kind, cmd, target)
            if not capped:
                return
            self._step_lmg_gap(run, cfg)
            err = self._step_err(cfg)
            if abs(err[2]) > cfg.ang_tol:
                turn = ('turn', (0.0, 0.0, math.copysign(cfg.lmg_turn, err[2])))
                self.get_logger().info(f'step: {phase} heading correction from error {_fmt(err)}')
                self._step_lmg_hold(run, cfg, phase, *turn, self._step_target)
                self._step_lmg_gap(run, cfg)

    def _step_drive_aimed(self, run, cfg, phase, tol=None):
        """
        Walk one hold to the pose whose measured coast ends on the target (or raise).

        A yaw error over lmg_turn_first is turned in place first, then the walk is aimed from
        where the base came to rest: every stop moves the base on all three axes, so a hold
        after the walk would spoil it. When no clear walk is predicted to land within `tol`
        (m, None: step_lin_tol), a pass that turned ends with the turn, and any other ends the
        goal: REFUSED before the goal's first hold, STALLED after it.
        """
        tol = cfg.lin_tol if tol is None else tol
        self._step_leg_check(run, cfg)
        err = self._step_err(cfg)
        self.get_logger().info(f'step: {phase} from error {_fmt(err)}, aimed')
        turned = abs(err[2]) > max(cfg.ang_tol, cfg.lmg_turn_first)
        if turned:
            coast = cfg.lmg_coast_turn_left if err[2] > 0.0 else cfg.lmg_coast_turn_right
            x, y, yaw = self._step_target
            self._step_lmg_hold(run, cfg, phase, 'turn',
                                (0.0, 0.0, math.copysign(cfg.lmg_turn, err[2])),
                                (x, y, wrap_angle(yaw - coast[2])), lag=0.0,
                                min_sec=LMG_AIM_MIN_TURN_SEC)
            self._step_lmg_gap(run, cfg, legs=True)
            err = self._step_err(cfg)
            if within_tolerance(err, cfg):
                return
        here = self._step_odom(cfg)
        aim = lmg_aim(here, self._step_target, cfg, self._step_clear(cfg, tol))
        if aim is None or aim[2] > tol:
            free = lmg_aim(here, self._step_target, cfg)
            why = ('no walk there keeps the clearances beside and behind and the workspace'
                   if free is not None and free[2] <= tol else
                   f'no walk of {LMG_AIM_MIN_M:.2f} m or more and its coast land within '
                   f'{tol:.2f} m of the target')
            if turned:
                self.get_logger().info(f'step: {phase} ends with the turn: {why}')
                return
            raise _StepEnd(R.STALLED if self._step_walked else R.REFUSED,
                           f'{why}: {phase} from error {_fmt(err)}; step away from what is near, '
                           'or ask for a longer move')
        # the turn is behind it: the way check must not add one more at the table
        walk = replace(cfg, lmg_turn_first=math.inf)
        self._step_lmg_hold(run, walk, phase, 'translate', *aim[:2], lag=0.0)

    def _step_clear(self, cfg, slack):
        """
        Return lmg_aim's `clear` for the base where it stands now.

        SAFETY: an aimed walk goes beside the line to its target, and a short one another way
        altogether, so its stop and its landing are held to the clearances beside and behind
        (keeps_clearance) and to the operator's workspace, and the way there to _step_way, as the
        goal itself was.
        """
        room, way = self._step_map_room(cfg), self._step_way(cfg, cfg.way_clearance)
        here, _ = self._step_base_pose(MAP_FRAME)

        def clear(*points):
            """Return whether the base may stand at each of `points` (dx, dy, dyaw) from here."""
            for point in points:
                if not keeps_clearance(point, room, slack, cfg):
                    return False
                # without a map pose the check is of a point outside any workspace
                ok, _ = (self.inside_workspace(1e6, 1e6, 0.0) if here is None else
                         self.inside_workspace(*compose(here[0], *point), start=here[0]))
                if not ok:
                    return False
            return way(*points) is None
        return clear

    def _step_lmg_gap(self, run, cfg, legs=False):
        """
        Publish zeros for lmg_hold_gap between two holds (or raise).

        `legs`: the balance guard's rule ends the gap too (_step_leg_check).
        """
        gap_end = self.robot_now() + cfg.lmg_hold_gap
        while self.robot_now() < gap_end:
            self._step_check(run, cfg)
            self._step_guard(run, cfg)
            if legs:
                self._step_leg_check(run, cfg)
            self._step_publish((0.0, 0.0, 0.0))
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_lmg_hold(self, run, cfg, phase, kind, cmd, target, lag=None,
                       min_sec=0.0):
        """
        Publish one hold's command until it is done toward `target` (x, y, yaw in odom), or raise.

        Done is lmg_hold_done on what is left along its axis its stop lag ahead; a stall
        raises STALLED. With step_lmg_heading_gain set, a translation hold is re-aimed every
        step_lmg_heading_period on the averaged yaw (lmg_heading_command): it turns toward the
        target's yaw (lmg_heading_gain, plus lmg_heading_ki's sum) and keeps its direction in
        odom, or with step_lmg_pose_gain set steers toward the target's position
        (lmg_pose_command). Done is still measured along the hold's starting axis. `lag` (s)
        replaces the hold's stop lag; None takes lmg_stop_lag's. The hold lasts at least
        `min_sec`.
        """
        lag = lmg_stop_lag(kind, cmd, cfg) if lag is None else lag
        self._step_walked = True
        watch = StallWatch(cfg.stall_sec, cfg.stall_lin, cfg.stall_ang)
        t0 = self.robot_now()
        start = self._step_odom(cfg)
        samples = deque()
        heading = kind == 'translate' and cfg.lmg_heading_gain > 0.0
        # the command published, when a heading-held one is next re-aimed (robot s) and its
        # integral term (rad/s)
        sent, reaim_at, integral = cmd, t0, 0.0
        while True:
            self._step_check(run, cfg)
            self._step_guard(run, cfg)
            now = self.robot_now()
            samples.append((now, *self._step_odom(cfg)))
            while samples[0][0] < now - cfg.filter_sec:
                samples.popleft()
            err = base_error(mean_pose(samples), self._step_target)
            # the window's middle is filter_sec / 2 behind now
            left = lmg_hold_left(kind, cmd, start, target, samples,
                                 cfg.filter_sec / 2.0 + lag)
            if now - t0 >= min_sec and lmg_hold_done(kind, left, cfg):
                self.get_logger().info(f'step: {phase} {kind} hold stops after '
                                       f'{now - t0:.1f} s at {_fmt(err)}, '
                                       f'{left:+.3f} left predicted')
                return
            if watch.update(now, err):
                raise _StepEnd(R.STALLED, f'the base made no progress for '
                                          f'{cfg.stall_sec:.1f} s while commanded to move '
                                          f'({kind} hold)')
            if heading and now >= reaim_at:
                yaw = mean_pose(samples)[2]
                if now > t0:
                    integral += (cfg.lmg_heading_ki * wrap_angle(target[2] - yaw)
                                 * cfg.lmg_heading_period)
                    integral = max(-cfg.lmg_heading_max_wz,
                                   min(cfg.lmg_heading_max_wz, integral))
                if cfg.lmg_pose_gain > 0.0:
                    sent = lmg_pose_command(mean_pose(samples), target, cfg, integral)
                else:
                    sent = lmg_heading_command(cmd, start[2], yaw, target[2], cfg, integral)
                reaim_at = now + cfg.lmg_heading_period
            self._step_publish(sent)
            self._step_feedback(run, phase, err, self._step_total)
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_creep_lmg(self, run, cfg, approach):
        """
        Walk an approach's rest as one forward hold or walk to a pose; return the room ahead.

        From rest, the obstacle `ahead` (m) more than creep_band past `approach` is walked
        to `approach` from it, the yaw kept, then the room is measured at rest again.
        """
        self._step_feedback(run, 'approach', self._step_err(cfg), self._step_total)
        ahead = self._step_still_ahead(run, cfg)
        self.get_logger().info(f'step: approach: {ahead:.3f} m from the obstacle ahead '
                               f'(asked {approach:.2f} m)')
        if ahead <= approach + cfg.creep_band:
            return ahead
        # SAFETY: approach is at least step_forward_clearance, a hold stops on the pose
        # predicted step_lmg_stop_lag ahead (a walk to a pose where the policy arrives), and
        # _step_guard steps back from an obstacle nearer than step_stop_distance meanwhile
        self._step_target = compose(self._step_odom(cfg), ahead - approach, 0.0, 0.0)
        if cfg.lmg_creep_tol > 0.0:
            # a creep is longer than creep_band, which a coarse lin_tol would leave unwalked
            creep = replace(cfg, lin_tol=min(cfg.lmg_creep_tol, cfg.creep_band))
            self._step_drive(run, creep, 'approach')
        else:
            self._step_drive(run, cfg, 'approach')
        ahead = self._step_still_ahead(run, cfg)
        self.get_logger().info(f'step: approach: {ahead:.3f} m from the obstacle ahead after '
                               'the hold')
        return ahead

    def _step_approach_aimed(self, run, cfg, approach):
        """
        Walk an approach as one aimed hold; return the room ahead (m), or raise STALLED.

        The target is `approach` from the obstacle with the goal's own side move and turn. A
        landing out of tolerance is not corrected there, where a short walk or a turn is as
        likely to add to the miss: the base walks back LMG_RETREAT_M along the line it came on, no
        farther than where the goal started, and approaches again, at most step_max_corrections
        times. No turn precedes the walk back: the yaw it ends with, often as far off to the
        other side, is turned out before the next approach. A retreat with no clear walk ends the
        goal.
        """
        _, dy, dyaw = relative(self._step_start, self._step_target)
        goal = self._step_anchor - approach
        near = compose(self._step_start, goal, dy, dyaw)
        # SAFETY: a point on the line from the start, which the base has just walked
        back = max(0.0, 1.0 - LMG_RETREAT_M / max(math.hypot(goal, dy), 1e-6))
        far = compose(self._step_start, back * goal, back * dy, dyaw)
        self._step_total = math.hypot(goal, dy) + abs(dyaw) * YAW_LEVER_M
        fine, tol = approach_config(cfg)
        # SAFETY: a turn in place can carry the base 0.17 m forward, into the obstacle it stands
        # at. The landing is left without one, and _step_guard expects none there
        no_turn = replace(cfg, lmg_turn_first=math.inf)
        for walk in range(cfg.max_corrections + 1):
            if walk > 0:
                self._step_target = far
                self._step_drive_aimed(run, no_turn, 'retreat')
                self._step_lmg_gap(run, cfg, legs=True)
                self._step_still_ahead(run, cfg, legs=True)
            self._step_target = near
            self._step_drive_aimed(run, fine, 'approach', tol)
            self._step_lmg_gap(run, no_turn, legs=True)
            ahead = self._step_still_ahead(run, no_turn, legs=True)
            err = self._step_err(cfg)
            self.get_logger().info(f'step: approach: {ahead:.3f} m from the obstacle ahead '
                                   f'(asked {approach:.2f} m) after {walk + 1} walks: '
                                   f'{_fmt(err)}')
            # nearer than asked is as much a miss as farther: the arms work from this stance
            if abs(ahead - approach) <= cfg.creep_band and within_tolerance(err, cfg):
                return ahead
        raise _StepEnd(R.STALLED, f'the approach ended {ahead:.2f} m from the obstacle ahead '
                                  f'(asked {approach:.2f} m), outside tolerance after '
                                  f'{cfg.max_corrections} more tries: residual {_fmt(err)}')

    def _step_ramp_down(self, run, cfg, last):
        """Scale the command `last` (vx, vy, wz) down to zero over step_ramp_down_sec."""
        start = self.robot_now()
        while True:
            left = 1.0 - (self.robot_now() - start) / cfg.ramp_down_sec \
                if cfg.ramp_down_sec > 0.0 else 0.0
            if left <= 0.0:
                return
            self._step_check(run, cfg)
            self._step_publish(tuple(v * left for v in last))
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    def _step_settle(self, run, cfg):
        """Publish zeros until the base is still; return the residual error (ex, ey, eyaw)."""
        start = self.robot_now()
        samples = []
        while True:
            self._step_check(run, cfg)
            self._step_guard(run, cfg)
            self._step_leg_check(run, cfg)
            self._step_publish((0.0, 0.0, 0.0))
            now = self.robot_now()
            pose = self._step_odom(cfg)
            self._step_feedback(run, 'settle', base_error(pose, self._step_target),
                                self._step_total)
            if now - start >= cfg.zero_sec:
                samples.append((now, *pose))
                recent = [p for p in samples if p[0] >= now - cfg.filter_sec]
                drift = base_error(mean_pose(recent), self._step_target)
                # once the averaging window holds only poses after the zero command
                if (now - start >= cfg.zero_sec + cfg.filter_sec
                        and not within_tolerance(drift, cfg, cfg.drift_ratio)):
                    # ALMI keeps stepping after a zero command, forward by up to 0.16 m
                    # after a side-step: correct now rather than wait for it to stop
                    self.get_logger().info(f'step: drifting during the settle after '
                                           f'{now - start:.1f} s: {_fmt(drift)}')
                    return drift
                if is_still(samples, cfg.still_sec, cfg.still_lin, cfg.still_ang):
                    err = base_error(pose, self._step_target)
                    self.get_logger().info(f'step: settled after {now - start:.1f} s: '
                                           f'{_fmt(err)}')
                    return err
            if now - start > cfg.zero_sec + cfg.still_max_wait:
                raise _StepEnd(R.STALLED, 'the base did not come to rest after the step')
            self._sleep_robot(1.0 / STEP_RATE_HZ, threading.Event())

    # --- the goal -------------------------------------------------------------

    def _exec_step(self, gh):
        """
        Move the base by goal (dx, dy, dyaw); return the SkillStep result.

        SAFETY: zero /cmd_vel is published on every exit (success, failure, cancel, an
        exception), so the leg node never keeps walking on the skill's last command.
        """
        goal = gh.request
        run = MotionRun(self, gh, SkillStep, 'step')
        dx, dy, dyaw = float(goal.dx), float(goal.dy), float(goal.dyaw)
        self._step_last_pose = None
        self._step_start = None
        self._step_cut = None
        self._step_anchor = None
        # whether this goal has begun to move the base with an lmg hold
        self._step_walked = False
        # SAFETY: before anything is published on /cmd_vel
        why = self._step_refusal(ONBOARD_WAIT_SEC)
        if why is not None:
            return self._step_finish(run, R.REFUSED, why)
        self._step_choose_topic()
        cfg = self._step_config()
        self._step_recovery = False
        self._step_near = math.inf
        self._step_leaves = dx < 0.0 and abs(dy) <= cfg.lin_tol and abs(dyaw) <= cfg.ang_tol
        # robot time since the skill commanded zero; standing before the goal counts as rest
        self._step_zero_since = -math.inf
        if not all(math.isfinite(v) for v in (dx, dy, dyaw)):
            return self._step_finish(run, R.REFUSED, f'non-finite move ({dx}, {dy}, {dyaw})')
        lin, ang = math.hypot(dx, dy), abs(dyaw)
        if lin <= cfg.lin_tol and ang <= cfg.ang_tol:
            return self._step_finish(run, R.REACHED, 'nothing to move: the move is inside '
                                                     'the tolerance')
        if over_cap(ang, cfg.max_ang):
            # what is near can shorten a walk under its cap, but no turn
            return self._step_finish(run, R.REFUSED, too_long(lin, ang, cfg))
        timeout = self._timeout_sec(goal, default=default_timeout(
            dx, dy, dyaw, cfg.max_corrections if lmg_coasts_set(cfg) else 0))
        run.deadline = self.robot_now() + timeout
        self._step_total = lin + ang * YAW_LEVER_M
        self._step_started = self.robot_now()
        try:
            got, why = self._step_base_pose()
            if got is None or got[1] > cfg.odom_timeout:
                raise _StepEnd(R.REFUSED, 'no fresh odometry: ' + (
                    why or f'{ODOM_FRAME} -> {BASE_FRAME} is {got[1]:.2f} s old'))
            self._step_start = self._step_last_pose = got[0]
            self._step_target = compose(got[0], dx, dy, dyaw)

            self._step_check(run, cfg, nav=True)
            self._step_await_map(run, cfg)
            if cfg.way_check and self._step_arms() is None:
                raise _StepEnd(R.REFUSED, 'the place of an arm is not known (no TF), so nor is '
                                          'what it would come to')
            room = self._step_map_room(cfg)
            edge = self._step_edge_ahead(dy, cfg) if dx > 0.0 else None
            if edge is not None:
                edge += cfg.camera_edge_offset
            self._step_near = math.inf if room['+x'] is None else room['+x']
            rooms = ', '.join(f'{k} {"-" if v is None else f"{v:.2f}"}'
                              for k, v in room.items())
            self.get_logger().info(
                'step: map room ' + rooms
                + ('' if dx <= 0.0 else '; camera edge ahead '
                   + ('not seen' if edge is None else f'{edge:.2f} m')))
            bdx, bdy, cut = bound_move(dx, dy, room, edge, self._step_map_trusted(), cfg)
            if cut:
                self._step_cut = 'shortened: ' + '; '.join(cut)
                if math.hypot(bdx, bdy) <= cfg.lin_tol and abs(dyaw) <= cfg.ang_tol:
                    raise _StepEnd(R.REFUSED, 'no room: ' + '; '.join(cut))
                dx, dy = bdx, bdy
                self._step_target = compose(self._step_start, dx, dy, dyaw)
                self._step_total = math.hypot(dx, dy) + abs(dyaw) * YAW_LEVER_M
                self.get_logger().info(f'step: {self._step_cut}')
            self._step_in_workspace(dx, dy, dyaw)
            in_the_way = self._step_way(cfg, cfg.way_clearance)
            blocked = in_the_way(*way_poses(dx, dy, dyaw, cfg))
            if blocked is not None:
                why, free = blocked
                several = sum(abs(v) > tol for v, tol in (
                    (dx, cfg.lin_tol), (dy, cfg.lin_tol), (dyaw, cfg.ang_tol))) > 1
                if (several or abs(dyaw) > cfg.ang_tol
                        or math.hypot(free[0], free[1]) <= cfg.lin_tol):
                    raise _StepEnd(R.REFUSED, f'no room on the way: {why}' + (
                        '; one direction after the other may be free' if several else
                        '; a turn needs room all round, step away from it first'
                        if abs(dyaw) > cfg.ang_tol else
                        '; raise a hand that holds something over it first'
                        if self._step_leaves else ''))
                # a straight move ends where its way is still free, as one cut to the room does
                text = (f'the way of {math.hypot(dx, dy):.2f} m cut to '
                        f'{math.hypot(free[0], free[1]):.2f} m ({why})')
                self._step_cut = (f'shortened: {text}' if self._step_cut is None
                                  else f'{self._step_cut}; {text}')
                dx, dy = free[0], free[1]
                self._step_target = compose(self._step_start, dx, dy, dyaw)
                self._step_total = math.hypot(dx, dy) + abs(dyaw) * YAW_LEVER_M
                self.get_logger().info(f'step: {self._step_cut}')
            drifts = drift_ways(dx, dy, dyaw, cfg)
            blocked = next(filter(None, (in_the_way(*way) for way in drifts)), None)
            if blocked is not None:
                raise _StepEnd(R.REFUSED, f'no room to drift on the way: {blocked[0]}; '
                                          'step away from it first')
            if over_cap(math.hypot(dx, dy), cfg.max_lin):
                raise _StepEnd(R.REFUSED, too_long(math.hypot(dx, dy), ang, cfg))

            # A forward move that ends near a mapped obstacle walks in two stages: to
            # step_approach_far from it, then creeps in pulses measured on the map
            approach = None
            near, source = approach_anchor(room['+x'], self._step_map_trusted(), edge, cfg)
            if dx > 0.0 and near is not None and near - dx < cfg.approach_far:
                # a forward move cut to the room asks for the clearance itself: the map's
                # room is nearer than the camera's edge, which the approach is measured on
                cut_ahead = self._step_cut is not None and 'forward' in self._step_cut
                approach = (cfg.forward_clearance if cut_ahead
                            else max(near - dx, cfg.forward_clearance))
                # m from the start pose to the obstacle, measured from there on odometry
                self._step_anchor = near
                dx = max(0.0, near - cfg.approach_far)
                self._step_target = compose(self._step_start, dx, dy, dyaw)
                self._step_total = math.hypot(dx, dy) + abs(dyaw) * YAW_LEVER_M
                self.get_logger().info(f'step: approach to {approach:.2f} m from the obstacle '
                                       f'{near:.2f} m ahead ({source}): first {dx:.2f} m')

            self._step_wait_quiet(run, cfg)
            corrections = 0
            phase = 'step'
            aimed_approach = approach is not None and lmg_coasts_set(cfg)
            if recovery_goal(dx, dy, dyaw, cfg) and self._step_marginal(run, cfg):
                return self._step_recover(run, cfg, dx)
            pulsed = approach is None and pulse_move(dx, dy, dyaw, cfg)
            lin = math.hypot(dx, dy)
            if (approach is None and not pulsed and cfg.pulse_below > 0.0
                    and lin > abs(dyaw) * YAW_LEVER_M):
                # SAFETY: the continuous drive stops step_walkon_margin short of the target
                # along the move, more than the legs were measured to walk on after a stop
                # (0.06-0.15 m), so it cannot carry the base past the target or the
                # clearance in front of it; the rest is walked in pulses measured at rest
                short = min(lin, cfg.walkon_margin)
                target = self._step_target
                self._step_target = compose(self._step_start, dx * (1.0 - short / lin),
                                            dy * (1.0 - short / lin), dyaw)
                self._step_drive(run, cfg, phase)
                self._step_target = target
                pulsed = True
                self._step_pulses(run, cfg, dx, dy, dyaw)
            elif pulsed:
                self._step_pulses(run, cfg, dx, dy, dyaw)
            # the residual's size after each settle (residual_size)
            sizes = []
            # an approach is judged by its distance to the obstacle (_step_creep), not by
            # its first stage's target
            travel = (travel_direction(self._step_start, dx, dy, dyaw) if approach is None
                      else None)
            # the target moves with every overshoot below, so the miss is measured on this one
            asked = self._step_target
            if pulsed:
                # SAFETY: as after a settle below, pulses are never undone against the travel
                self._step_target, _ = overshoot_retarget(
                    self._step_target, self._step_last_pose, travel)
            residual = self._step_err(cfg)
            # with the coasts known an approach is one walk: a first stage would leave a short
            # one beside the table, whose stop is the least predictable
            while not (aimed_approach or within_tolerance(residual, cfg)):
                self._step_drive(run, cfg, phase)
                residual = self._step_settle(run, cfg)
                # SAFETY: a correction never walks back against the goal's direction of
                # travel: after a forward correction from rest ALMI lurched 0.16-0.19 m
                # forward on zero commands, toward the table, in the sim. The overshoot
                # along the travel is accepted and reported (OVERSHOT); lateral and yaw
                # residuals, and an undershoot, are still corrected. (An aimed approach is
                # outside this loop: it walks back to approach again.)
                self._step_target, past = overshoot_retarget(
                    self._step_target, self._step_last_pose, travel)
                if past > 0.0:
                    residual = self._step_err(cfg)
                    self.get_logger().info(f'step: {past:.3f} m past the target along the '
                                           f'goal; not walking back: residual {_fmt(residual)}')
                sizes.append(residual_size(residual))
                # an outcome describes where the base ended: at rest inside tolerance is
                # REACHED, whatever the path there
                if within_tolerance(residual, cfg):
                    break
                # aimed holds end scattered about the target, not drifting: one worse stop
                # after another is chance, and step_max_corrections bounds them
                if error_growing(sizes) and not lmg_coasts_set(cfg):
                    raise _StepEnd(R.STALLED, 'the base keeps drifting: the residual grew over '
                                              'two corrections (' + ', '.join(
                                                  f'{v:.3f}' for v in sizes) + ' m); now '
                                   + _fmt(residual))
                action = settle_action(within_tolerance(residual, cfg), corrections,
                                       cfg.max_corrections)
                if action == 'done':
                    break
                if action == 'give_up':
                    raise _StepEnd(R.STALLED, 'settled outside tolerance after the corrections: '
                                              'residual '
                                   + _fmt(base_error(self._step_last_pose, asked)))
                corrections += 1
                phase = 'correct'
            # SAFETY: judged on the place asked for: the target has moved with every overshoot,
            # and several small ones, or one and a sideways miss, add up unseen on it
            miss = base_error(self._step_last_pose, asked)
            # m the base came to rest past the goal along the travel, over all its corrections
            _, overshoot = overshoot_retarget(asked, self._step_last_pose, travel)
            if approach is None:
                done = 'reached: residual ' + _fmt(miss)
            else:
                walk = (self._step_approach_aimed if aimed_approach
                        else self._step_creep if cfg.profile == 'almi' else self._step_creep_lmg)
                ahead = walk(run, cfg, approach)
                done = f'reached {ahead:.2f} m from the obstacle ahead (asked {approach:.2f} m)'
            # SAFETY: a stance whose legs lean on is no place to start arm work
            if not self._step_hold_steady(run, cfg):
                worst, rate = self._step_legs()
                raise _StepEnd(R.UNSTEADY, f'{done}, but the legs did not stand steady for '
                               f'{cfg.steady_sec:.1f} s within {cfg.steady_wait:.1f} s ('
                               + ('no leg reading' if worst is None else
                                  f'{worst[0]} {worst[1]:.3f} rad from its estop')
                               + (f', closing at {rate:.3f} rad/s' if rate else '') + ')')
            if overshoot > 0.0 and math.hypot(miss[0], miss[1]) > cfg.lin_tol:
                return self._step_finish(run, R.OVERSHOT, f'overshot: {overshoot:.3f} m past '
                                         'the target along the goal, not walked back; '
                                         + done.replace('reached: ', ''))
            return self._step_finish(run, R.REACHED, done)
        except _StepEnd as end:
            return self._step_finish(run, end.outcome, end.message)
        finally:
            # SAFETY: stop the legs whatever ended the goal
            for _ in range(EXIT_ZEROS):
                self._step_publish((0.0, 0.0, 0.0))

    def _step_finish(self, run, outcome, message):
        """End the goal with `outcome` and `message`; fill in what the base moved."""
        moved = (0.0, 0.0, 0.0)
        if self._step_start is not None and self._step_last_pose is not None:
            got, _ = self._step_base_pose()
            live = got[0] if got is not None else self._step_last_pose
            moved = relative(self._step_start, live)
        message = f'{message}; moved {_fmt(moved)}'
        if self._step_cut is not None and outcome != R.REFUSED:
            message = f'{self._step_cut}; {message}'
        if outcome == R.REACHED:
            result = run.succeed(message)
        else:
            result = run.abort(message)
        result.outcome = R.CANCELED if run._gh.is_cancel_requested else outcome
        result.moved_dx, result.moved_dy, result.moved_dyaw = (float(v) for v in moved)
        return result


def _fmt(err):
    """Return (x, y, yaw) as 'dx +0.000 m, dy +0.000 m, dyaw +0.000 rad'."""
    return f'dx {err[0]:+.3f} m, dy {err[1]:+.3f} m, dyaw {err[2]:+.3f} rad'
