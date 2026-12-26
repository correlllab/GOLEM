"""Run marl_deploy_node: the Locomanipulation_game two-agent MARL policy (legs + IK arms) on the H1-2.

Flow
----
1. Idle (state ``waiting_heartbeat``, nothing published) until golem_safety's
   first true /safety/heartbeat, then until the first /lowstate.
2. Pre-pose: ramp all 27 joint targets (cosine blend) from the measured pose
   to the policy's default pose at the training gains, then wait for the joints
   to settle there, each within the range the policy's training started from
   (prepose.PreposeGate; the deploy config's prepose_ranges). The ramp lasts at least ``prepose_ramp_s`` and is stretched
   so that no target moves faster than ``prepose_max_vel``: a target that runs
   ahead of the joint makes the PD torque spike and trips the safety layer's
   torque e-stop.
3. With ``engage_wait_for_confirm`` (default true, as lmg_real and lmg_sim have
   it) hold the pre-pose until an operator calls ~/confirm_engage. SAFETY: a
   confirm counts only while the joints are settled, and is not remembered: any
   other is refused with the reason. While a joint stays out of place the node
   goes on holding (state ``not_settled``), however long, and the policy never
   takes over.
4. Engage: the controller starts an episode at the measured state with a zero
   velocity command (any /cmd_vel received before engaging is dropped) and runs
   at the policy's training rate (export.yaml's control_dt: 50 Hz, or 100 Hz
   for the sport-mode runs; ``control_hz`` only confirms it). With
   ``disable_elastic_band`` (the sim) the elastic band is released
   ``band_release_delay_s`` later and the episode restarts then, so the
   policy's first free step is its episode's first.

While engaged the robot walks on /cmd_vel, the arms at the rest pose until
the first arm goal. With ``nav_cmd_vel_topic`` set (the lmg bringups pass Nav2's
velocity smoother's output there) it also walks on Nav2's commands, but only
while the operator's /cmd_vel is quiet: an operator command, zero included, that
is at most ``cmd_vel_timeout`` old wins (velocity_input.VelocitySources). A
command whose norm is under ``cmd_vel_deadband`` is zero velocity, and so is the
last one once it is ``cmd_vel_timeout`` old: the legs stand, at their standing
height, only on a zero command. /grasp_frame_target (custom_ros_messages/GraspFrameTarget,
grasp_server.py) moves each arm's grasp frame to a target, the policy's wrist
goal set to put it there; the legs keep walking on /cmd_vel through it. It is
refused until the node has engaged (and, in the sim, released the elastic
band); a fault, a /lowstate older than GRASP_STALE_ABORT_S or the episode's
restart aborts the goal in flight. /left_grasp_frame_pose and /right_grasp_frame_pose (pelvis frame, the
measured joints by forward kinematics) and the stance frame on TF (pelvis ->
stance, where the controller keeps arm goals) go out at 25 Hz from the first
/lowstate. ~/state (latched) names the current state and ~/policy (latched) the policy:
<run>/<agent> (policy_key), so that another computer need not trust its own export. It names
the checkpoint only: two exports of one checkpoint with other settings have the same key.

A policy that sees how far its move still has to go (export.yaml's legs_obs_terms name target_odometry; move_target.py)
reads it from ``base_pose_topic``: PoseStamped, frame ``odom``, the pose of base_footprint, each odometry pose once with
the odometry's own stamp. SAFETY: without the parameter such a policy does not start (simulation only). Without messages it
walks on the commands alone, as after a lost reading; for any other policy the parameter does nothing.

With ``walk_target_topic`` (SAFETY: simulation only, with ``base_pose_topic``) the robot walks to targets: PoseStamped, frame
``odom``, where base_footprint shall stand (walk_target.py); an Empty on <topic>/cancel ends the walk. A policy trained on
targets (legs_obs_terms name target) needs both parameters, or it does not start; any other is driven by the same rule.
~/walk_state (String, latched) tells "<state> <the target's header stamp> <reason>": none (without a stamp), walking, there
(it may still correct), done (it takes no more steps: the hands may start), stopping, stopped (the same after a cancel), lost
(the robot's pose; it brakes), strayed (it walked away from the target; it brakes), refused (the target before it stays in
force). The operator's /cmd_vel, zero included, ends a walk, as does a command of Nav2's that is not zero.

The goal's success tolerance, settle time and default timeout are the deploy
config's grasp_frame_target block (config/example.yaml), else GRASP_DEFAULTS,
measured on the shipped policy in the sim.

The arm guard (arm_guard.py) reads the measured joints before every policy step.
When an arm is about to touch the head, the torso, the pelvis, a hip, a thigh or
the other arm it holds the
torso and both arms where they are and aborts the arm goals with the pair of
links; the legs go on. The next goal waits until the hold has settled, then
moves the arms again. Its margin and braking are the deploy config's arm_guard block,
else ARM_GUARD_DEFAULTS.

This node owns all 27 joints: legs on /safety/lowcmd_lower_in, torso and arms
on /safety/lowcmd_upper_in. frame_task_server and lowerbody_controller_node
must not run beside it (the lmg bringups start neither).

Safety
------
SAFETY: the node publishes nothing, and the pre-pose does not start, before
golem_safety's first true /safety/heartbeat (golem_safety beats once it
relays). After that, a false beat (golem_safety's estop latched) or
``heartbeat_timeout`` of silence latches this node silent for good.

SAFETY: a /lowstate older than ``lowstate_timeout`` (wall clock) skips that
tick's policy step and publish, since stepping on a frozen state would
integrate garbage.

SAFETY: a velocity command older than ``cmd_vel_timeout`` (wall clock) is zero
velocity, so the robot stops walking when its publisher stops or dies; a live
operator /cmd_vel overrides Nav2's, so a Nav2 tail cannot walk the robot
against the operator.

SAFETY: a non-finite state, observation or target latches the node silent
instead of sending it (golem_safety would latch its estop, every motor limp, on
it). Silent means golem_safety keeps relaying the last targets until it is
stopped: its stale times (stale.*_seconds) only report a quiet input.

IMU
---
The policy reads the torso IMU as /lowstate reports it (export.yaml imu:
{source: lowstate, frame: imu_link, ...}; an export with another imu.source is
refused at start): LowState.imu_state's quaternion (wxyz) and its gyroscope
through the GyroLowpass the run trained with (``imu.gyro_lowpass_hz``, sampled
at every /lowstate by its tick).

IMU calibration: the run trained with the robot's static torso-IMU offset
removed (export.yaml ``imu.orientation`` calibrated, only a residual of
``imu.residual_deg`` drawn; imu_calibration.py). The robot's calibration is its
entry in ``imu_calibration_file`` (default config/imu_calibration.yaml beside
the installed policies), under ``robot`` (default: the policy folder's name,
policies/<robot>/). The node hands it to MarlController, which applies it
(corrected = reported * R_bias^-1) and refuses to start without one. Once
engaged, after about 5 s standing still on both loaded feet at zero command,
the node compares the policy's IMU tilt with the tilt forward kinematics gives
from the soles (calibrate_imu's) and warns once if they differ by more than 1
deg.
"""

import os

# One OpenBLAS thread, set before numpy loads it: the upper body's 12 x 15 solves otherwise wake its worker threads,
# which stalled about one control step in a hundred past the 10 ms period on a host under load.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
from collections import deque

import numpy as np
import rclpy
import torch
import yaml
from custom_ros_messages.srv import PlanArmTrajectory
from geometry_msgs.msg import PoseStamped, Twist
from golem_safety.arm_guard import ArmGuard, spheres_path
from golem_safety.console import never_wait_for_terminal
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState

from lmg_deploy import path_client
from lmg_deploy.arm_guard import ABORT_PREFIX, GuardedArms
from lmg_deploy.controller import (
    ARM_START,
    NUM_JOINTS,
    NUM_LEGS,
    JointCommand,
    MarlController,
    RobotState,
)
from lmg_deploy.imu_calibration import (
    FEET,
    IMU_FRAME,
    StandingTiltCheck,
    StillThresholds,
    fk_imu_gravity,
    load_calibration,
    still_and_loaded,
)
from lmg_deploy.goal_planner import GoalPlanner
from lmg_deploy.grasp_goal import GRASP_FRAMES
from lmg_deploy.grasp_server import GraspGoalServer
from lmg_deploy.gyro_lowpass import GyroLowpass
from lmg_deploy.kinematics import ArmKinematics
from lmg_deploy.move_target import floor_pose
from lmg_deploy.networks import load_network
from lmg_deploy.policy_key import policy_key
from lmg_deploy.prepose import PreposeGate
from lmg_deploy.rotations import projected_gravity
from lmg_deploy.tick_timing import GaitTime, TickMeter, is_catch_up
from lmg_deploy.velocity_input import VelocitySources
from lmg_deploy.walk_target import check_limits

MOTOR_MODE_PR = 1          # LowCmd motor mode: enabled
SAFETY_HEARTBEAT_TOPIC = "/safety/heartbeat"
PREPOSE_SETTLE_S = 0.2      # s in a row with every joint in place (prepose.PreposeGate) to count as settled
PREPOSE_MAX_S = 8.0         # s after the ramp; from then on a joint out of place is warned about
# After a tick that overran the control period, a tick this soon after its command (a fraction of the period) sends
# nothing: rclpy runs the missed tick at once, which sent the next targets 2-5 ms after the late ones (the 11-23 bags'
# engage). A long tick that did not overrun skips nothing (tick_timing.is_catch_up). Between policy steps only a tick
# of STEP_AT_ONCE periods or more does, and only once: skipping after every one over a period halved the step rate of a
# node just too slow, and the robot fell in sim.
MIN_COMMAND_GAP = 0.5
STEP_AT_ONCE = 2.0
# of the period: a tick this soon after the last one's end may have had no time to take messages (the executor's own work
# between two ticks took over 1 ms in a test, and /lowstate comes every 2 ms)
AT_ONCE_GAP = 0.3
# SAFETY: base_pose_topic's only frame. The policy walks to where its move ends in it, and map jumps when SLAM corrects it.
BASE_POSE_FRAME = "odom"
BASE_POSES = 10             # of its poses kept between two policy steps: a late step must not miss one (move_target.py)
TILT_CHECK_HOLD_S = 5.0     # s standing still on both feet before the IMU tilt is compared with the kinematic one
TILT_CHECK_TOL_DEG = 1.0    # deg; a larger difference warns once
GRASP_POSE_HZ = 25.0        # Hz, the grasp-frame pose topics
GRASP_STALE_ABORT_S = 1.0   # s of wall clock: a /lowstate this old aborts the arm goals (a shorter gap only pauses)
# /grasp_frame_target's tolerances and times without a grasp_frame_target block in the deploy config (example.yaml),
# from Coop300k_s42 at 150k (LocoManip-Marl-Direct-v0) in the RoboCasa sim: on reachable targets 5-15 cm away the
# grasp frame held 3-7 mm (at most 6-12 mm) and 0.01-0.06 rad (at most 0.09) from the target, standing or walking at
# 0.2 m/s, within 0.7-1.8 s; a 0.25 rad turn of the target took 4.4 s to come within 15 mm; unmeasured on the shipped
# policy and on the real H1-2
GRASP_DEFAULTS = {"tolerance_m": 0.015, "tolerance_rad": 0.1, "settle_s": 0.5, "default_timeout_s": 10.0}
# The arm guard's margin, stopping distance and hold time without an arm_guard block in the deploy config (example.yaml).
# SAFETY: a middle value from one stop on the real H1-2 and the full-stack sim's, not a bound (golem_safety/arm_guard.py).
ARM_GUARD_DEFAULTS = {"margin_m": -0.005, "react_s": 0.06, "brake_mps2": 5.0, "settle_s": 0.5}


class MarlDeployNode(Node):
    """Gate, pre-pose and engage the MARL policy, and relay its joint targets to golem_safety's inputs."""

    def __init__(self):
        """Load the policy config and networks, then create the node's topics, services and control timer.

        Raises ValueError on a missing or inconsistent config or a bad parameter.
        """
        super().__init__("marl_deploy_node")
        self._sim_time = bool(self.get_parameter("use_sim_time").value)   # whether time is the sim's /clock
        self.declare_parameter("config", "")   # the policy's yaml, policies/<robot>/<robot>.yaml
        self.declare_parameter("urdf_path", "/home/code/CL_Assets/ros_assets/h1_2_magpie.urdf")
        self.declare_parameter("control_hz", 0.0)         # Hz; 0: the policy's, 1 / control_dt, else it must match
        self.declare_parameter("prepose_ramp_s", 6.0)     # s, minimum ramp duration
        self.declare_parameter("prepose_max_vel", 0.25)   # rad/s, peak target speed of any joint
        self.declare_parameter("engage_wait_for_confirm", True)
        self.declare_parameter("disable_elastic_band", True)   # call /elastic_band/toggle after engaging (sim)
        self.declare_parameter("band_release_delay_s", 1.0)   # s after engaging
        self.declare_parameter("heartbeat_timeout", 0.5)   # s, wall clock
        self.declare_parameter("lowstate_timeout", 0.1)    # s, wall clock
        self.declare_parameter("cmd_vel_timeout", 0.5)     # s, wall clock; a /cmd_vel this old is zero velocity
        # norm of (m/s, m/s, rad/s); a /cmd_vel under it is zero velocity (0: none is). Not above the smallest
        # command Nav2 is tuned to send (golem_slam's nav2.yaml, VelocityDeadbandCritic), or Nav2's slow turns stall.
        self.declare_parameter("cmd_vel_deadband", 0.05)
        # Nav2's velocity commands, below the operator's /cmd_vel in priority; "": none, /cmd_vel alone.
        self.declare_parameter("nav_cmd_vel_topic", "")
        # Where the base stands, for a policy that sees how far its move still has to go; "": such a policy does not start.
        self.declare_parameter("base_pose_topic", "")
        # PoseStamped targets to walk to (module doc); "": none. SAFETY: simulation only, as base_pose_topic
        self.declare_parameter("walk_target_topic", "")
        self.declare_parameter("walk_speed_limit", 0.4)      # m/s, on the way to a target
        self.declare_parameter("walk_turn_limit", 0.6)       # rad/s
        # The robot's torso-IMU calibration (config/imu_calibration.yaml); "": defaults from the policy folder.
        # robot h12_sim is the H1-2's simulators' entry (no offset), which lmg_sim passes.
        self.declare_parameter("robot", "")                  # its entry; "": the policy folder's name (h12)
        self.declare_parameter("imu_calibration_file", "")   # "": config/imu_calibration.yaml beside policies/
        # Each actor's reward-share lambda (controller.py module doc), clipped into the export's trained range.
        self.declare_parameter("reward_share_legs", 0.5)
        self.declare_parameter("reward_share_arms", 0.5)

        cfg_path = self.get_parameter("config").value
        if not cfg_path:
            raise ValueError("config:= the policy's deploy yaml, policies/<robot>/<robot>.yaml (lmg_deploy ships "
                             "policies/h12/h12.yaml; README 'Exporting a checkpoint' replaces it)")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        cfg_dir = os.path.dirname(os.path.abspath(cfg_path))
        # export_marl.py's per-checkpoint values (config/example.export.yaml) override the policy's yaml.
        export_path = os.path.join(cfg_dir, "export.yaml")
        if os.path.isfile(export_path):
            with open(export_path) as f:
                cfg.update(yaml.safe_load(f) or {})
            self.get_logger().info(f"export: {cfg.get('source')}")
        # the arm command's goal pool (arm_goal_pool.npz), named relative to the export's folder
        sampler = cfg.get("arm_goal_sampler") or {}
        if sampler.get("pool"):
            sampler["pool"] = os.path.join(cfg_dir, sampler["pool"])
        control_hz = float(self.get_parameter("control_hz").value) or 1.0 / float(cfg["control_dt"])
        if abs(1.0 / control_hz - float(cfg["control_dt"])) > 1e-6:
            raise ValueError(f"control_hz {control_hz} doesn't match the policy's control_dt {cfg['control_dt']}")

        imu = cfg.get("imu") or {}
        # SAFETY: the torso IMU is the only IMU this node reads; an export trained on another would be misread
        if imu.get("source") != "lowstate" or imu.get("frame") != IMU_FRAME:
            raise ValueError(f"export.yaml imu {imu}: this lmg_deploy runs policies trained on the torso IMU as "
                             f"/lowstate reports it (imu.source lowstate, imu.frame {IMU_FRAME}); the /livox/imu "
                             "attitude path of older exports is no longer supported")
        torch.set_num_threads(1)
        kin = ArmKinematics(
            self.get_parameter("urdf_path").value,
            joint_names=cfg["joint_names"],
            ee_frames=cfg["arms"]["ee_frames"],
            arm_joint_names=[cfg["joint_names"][ARM_START:ARM_START + 7], cfg["joint_names"][ARM_START + 7:]],
            extra_frames=[IMU_FRAME, *FEET, *GRASP_FRAMES],
        )
        kin.update(np.zeros(NUM_JOINTS))
        # The gyro low-pass the run trained with, per /lowstate sample; absent: none.
        gyro_lowpass_hz = float(imu.get("gyro_lowpass_hz", 0.0))
        self._gyro_lowpass_hz = gyro_lowpass_hz
        self._lowstate_lowpass = GyroLowpass(gyro_lowpass_hz) if gyro_lowpass_hz > 0 else None
        self._lowstate_gyro: np.ndarray | None = None
        self._lowstate_tick: int | None = None
        # The exported networks sit next to the config.
        legs = load_network(os.path.join(cfg_dir, cfg["legs"]["policy"]),
                            cfg["legs"]["num_obs"], cfg["legs"]["num_actions"])   # MLP or LSTM
        arms = load_network(os.path.join(cfg_dir, cfg["arms"]["policy"]),
                            cfg["arms"]["num_obs"], cfg["arms"]["num_actions"])
        calibration = self._load_imu_calibration(cfg_dir)
        walk_target_topic = str(self.get_parameter("walk_target_topic").value)
        cfg["walk_targets"] = bool(walk_target_topic)   # the launch alone switches it on, not a policy's files
        self.controller = MarlController(cfg, kin, legs, arms, imu_calibration=calibration)
        self.get_logger().info(self.controller.imu_calibration_note)
        self.controller.set_reward_share(float(self.get_parameter("reward_share_legs").value),
                                         float(self.get_parameter("reward_share_arms").value))
        self.get_logger().info(f"reward share: {self.controller.reward_share} (trained ranges "
                               f"{self.controller.reward_share_range})")
        self._kin = kin
        self._still = StillThresholds()
        self._tilt_check = StandingTiltCheck(float(cfg["control_dt"]), TILT_CHECK_HOLD_S, TILT_CHECK_TOL_DEG)

        self._lowstate: LowState | None = None
        self._lowstate_time: float | None = None   # monotonic receipt time
        self._confirm_wait = bool(self.get_parameter("engage_wait_for_confirm").value)
        self._confirmed = False
        self._control_hz = control_hz
        self._prepose_gate = PreposeGate(cfg["joint_names"], cfg["default_joint_pos"], cfg.get("prepose_ranges"),
                                         max(1, int(round(PREPOSE_SETTLE_S * control_hz))))
        self._prepose_max_ticks = int(round(PREPOSE_MAX_S * control_hz))
        self._ramp_min_s = float(self.get_parameter("prepose_ramp_s").value)
        self._ramp_max_vel = float(self.get_parameter("prepose_max_vel").value)
        if self._ramp_max_vel <= 0.0:
            raise ValueError(f"prepose_max_vel must be positive, not {self._ramp_max_vel}")
        self._ramp_ticks = 1   # set from the measured start pose on the first pre-pose tick
        self._prepose_ticks = 0
        self._prepose_start: np.ndarray | None = None
        self._last_sent: np.ndarray | None = None   # rad, the last 27 targets published (the engage blend starts there)
        self._last_publish: float | None = None     # monotonic time they went out
        self._last_tick_start: float | None = None  # monotonic start of the tick that sent them
        self._tick_meter = TickMeter(1.0 / control_hz)
        self._last_tick_end: float | None = None    # monotonic end of the last policy step's tick
        self._gait_time = GaitTime(1.0 / control_hz)
        self._skipped = False   # a tick was skipped since the last one that stepped
        self._awaiting_state = False   # a tick after a late step waits for the next /lowstate (_awaits_state)
        self._engaged = False
        self._band_released = not bool(self.get_parameter("disable_elastic_band").value)
        self._band_release_at: float | None = None
        self._band_inflight = False
        self._lowstate_timeout = float(self.get_parameter("lowstate_timeout").value)
        self._hb_timeout = float(self.get_parameter("heartbeat_timeout").value)
        self._hb_last: float | None = None
        self._cmd_input = VelocitySources(float(self.get_parameter("cmd_vel_timeout").value),
                                          float(self.get_parameter("cmd_vel_deadband").value))
        self._nav_cmd_vel_topic = str(self.get_parameter("nav_cmd_vel_topic").value)
        self._dead = False                  # latched: never publishes again

        lowstate_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                  history=HistoryPolicy.KEEP_LAST, depth=1)
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(LowState, "/lowstate", self._on_lowstate, lowstate_qos)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        if self._nav_cmd_vel_topic:
            self.create_subscription(Twist, self._nav_cmd_vel_topic, self._on_nav_cmd_vel, 10)
        # (stamp s, x, y m, yaw rad), those that came since the last policy step, oldest first
        self._base_poses: deque[tuple[float, float, float, float]] = deque(maxlen=BASE_POSES)
        base_pose_topic = str(self.get_parameter("base_pose_topic").value)
        self._walk_seen = self._walk_stamp = ""   # the walk's state at the last step; its target's time stamp
        if self.controller.move_target is not None:
            # SAFETY: lmg_real never sets the topic, so such a policy, for the simulator only, does not start there.
            if not base_pose_topic:
                raise ValueError("this policy sees how far its move still has to go: set base_pose_topic (simulation only)")
            self.create_subscription(PoseStamped, base_pose_topic, self._on_base_pose, BASE_POSES)
            self.get_logger().info(f"the policy sees how far its move still has to go, from {base_pose_topic}")
        elif self.controller.walk is not None:
            # SAFETY: as above; and a target means nothing without the poses it is measured from
            if not base_pose_topic or not walk_target_topic:
                raise ValueError("walking to targets needs base_pose_topic and walk_target_topic (simulation only)")
            self._walk_limits = (float(self.get_parameter("walk_speed_limit").value),
                                 float(self.get_parameter("walk_turn_limit").value))
            check_limits(self._walk_limits)
            self.create_subscription(PoseStamped, base_pose_topic, self._on_base_pose, BASE_POSES)
            self.create_subscription(PoseStamped, walk_target_topic, self._on_walk_target, 1)
            self.create_subscription(Empty, f"{walk_target_topic}/cancel", self._on_walk_cancel, 1)
            self._walk_pub = self.create_publisher(String, "~/walk_state", latched)
            self.get_logger().info(f"walks to targets from {walk_target_topic}, by the poses on {base_pose_topic}, at most "
                                   f"{self._walk_limits[0]:g} m/s and {self._walk_limits[1]:g} rad/s")
        elif base_pose_topic:
            self.get_logger().info(f"base_pose_topic {base_pose_topic} is not read: this policy has no input for it")
        self.create_subscription(Bool, SAFETY_HEARTBEAT_TOPIC, self._on_heartbeat, 10)
        self._lower_pub = self.create_publisher(LowCmd, "/safety/lowcmd_lower_in", 10)
        self._upper_pub = self.create_publisher(LowCmd, "/safety/lowcmd_upper_in", 10)
        self._state_pub = self.create_publisher(String, "~/state", latched)
        # SAFETY: said before anything else, so that a subscriber which heard an earlier node walk stops counting on it
        self._state_name = ""
        self._set_state("idle")
        self._policy_pub = self.create_publisher(String, "~/policy", latched)
        policy = policy_key(cfg.get("source"))
        if not policy:
            self.get_logger().warn("the export names no <run>/checkpoints/<agent>.pt: ~/policy is empty (unknown)")
        self._policy_pub.publish(String(data=policy))
        self.create_service(Trigger, "~/confirm_engage", self._on_confirm)
        self._band_cli = self.create_client(Trigger, "/elastic_band/toggle")
        # only asked whether the server is there (_planner_missing): the goals' solver process calls it
        self._planner_cli = self.create_client(PlanArmTrajectory, path_client.PLAN_SERVICE)
        grasp = {**GRASP_DEFAULTS, **(cfg.get("grasp_frame_target") or {})}
        unknown = set(grasp) - set(GRASP_DEFAULTS)
        if unknown:
            raise ValueError(f"grasp_frame_target has unknown keys {sorted(unknown)} (config/example.yaml)")
        self._pose_every = max(1, int(round(control_hz / GRASP_POSE_HZ)))
        self._pose_ticks = 0
        guard = {**ARM_GUARD_DEFAULTS, **(cfg.get("arm_guard") or {})}
        unknown = set(guard) - set(ARM_GUARD_DEFAULTS)
        if unknown:
            raise ValueError(f"arm_guard has unknown keys {sorted(unknown)} (config/example.yaml)")
        spheres_file = spheres_path("h12")
        # SAFETY: every arm goal's motion is checked before it starts, so the guard's body model must be there
        urdf_path = self.get_parameter("urdf_path").value
        self._goal_planner = GoalPlanner((cfg, urdf_path, spheres_file, guard["margin_m"], calibration,
                                          path_client.connect),
                                         (grasp["tolerance_m"], grasp["tolerance_rad"]),
                                         self.get_logger().warn)
        self._grasp = GraspGoalServer(self, kin, ready=self._grasp_refusal, planner=self._goal_planner, **grasp)
        self._arms_guard = GuardedArms(ArmGuard(urdf_path, cfg["joint_names"], guard["margin_m"], guard["react_s"],
                                                guard["brake_mps2"], spheres_file),
                                       guard["settle_s"])
        self.get_logger().info(f"arm guard on: {guard}")
        # SAFETY: on the wall clock the control loop would pause, legs included, while a clock that was set back
        # catches up. In a simulation it stays on /clock.
        clock = self.get_clock() if self._sim_time else Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(1.0 / control_hz, self._tick, clock=clock)
        self.get_logger().info(
            f"marl_deploy_node ready: {cfg_path}, {control_hz:.0f} Hz, "
            f"confirm={'required' if self._confirm_wait else 'auto'}, "
            f"IMU /lowstate imu_state {'calibrated' if self.controller.imu_calibration else 'as reported'}, "
            f"gyro low-pass {f'{self._gyro_lowpass_hz:g} Hz' if self._gyro_lowpass_hz > 0 else 'off'}, "
            f"/grasp_frame_target {grasp}")

    def _load_imu_calibration(self, cfg_dir: str) -> dict | None:
        """Return the robot's torso-IMU calibration from imu_calibration_file (None: unset, or no file)."""
        robot = self.get_parameter("robot").value or os.path.basename(cfg_dir)
        path = self.get_parameter("imu_calibration_file").value or os.path.join(
            cfg_dir, "..", "..", "config", "imu_calibration.yaml")
        if not os.path.isfile(path):
            self.get_logger().warn(f"no IMU calibration file {path}: robot {robot!r} has no IMU calibration")
            return None
        calibration = load_calibration(path, robot)
        self.get_logger().info(f"IMU calibration of {robot!r} ({os.path.normpath(path)}): "
                               + ("unset" if calibration is None else
                                  "roll %+.3f pitch %+.3f yaw %+.3f deg, rotate_gyro %s" % (
                                      calibration["roll_deg"], calibration["pitch_deg"], calibration["yaw_deg"],
                                      calibration["rotate_gyro"])))
        return calibration

    def _on_lowstate(self, msg: LowState) -> None:
        """Keep the latest /lowstate and its receipt time, filter its gyroscope, and run the tick that waits for it."""
        self._lowstate = msg
        self._lowstate_time = time.monotonic()
        gyro = np.array(msg.imu_state.gyroscope, dtype=np.float64)
        if self._lowstate_lowpass is not None:
            # the sample's dt from LowState.tick (ms); a first sample or a gap restarts the filter
            dt = 0.0 if self._lowstate_tick is None else 1e-3 * ((msg.tick - self._lowstate_tick) & 0xFFFFFFFF)
            gyro = self._lowstate_lowpass(gyro, dt)
        self._lowstate_tick = msg.tick
        self._lowstate_gyro = gyro
        if self._awaiting_state:
            self._tick()

    def _on_cmd_vel(self, msg: Twist) -> None:
        """Take the operator's /cmd_vel, which wins over Nav2's while it is live."""
        self._receive_velocity(VelocitySources.OPERATOR, msg)

    def _on_nav_cmd_vel(self, msg: Twist) -> None:
        """Take Nav2's velocity command (nav_cmd_vel_topic), used while the operator's /cmd_vel is quiet."""
        self._receive_velocity(VelocitySources.NAV, msg)

    def _on_base_pose(self, msg: PoseStamped) -> None:
        """Keep a pose of base_footprint in odom (base_pose_topic) for the next step; one in another frame is refused."""
        if msg.header.frame_id != BASE_POSE_FRAME:
            self.get_logger().error(f"a base pose in frame {msg.header.frame_id!r} is not read: it must be in "
                                    f"{BASE_POSE_FRAME!r}", throttle_duration_sec=5.0)
            return
        p, q = msg.pose.position, msg.pose.orientation
        self._base_poses.append((msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec,
                                 *floor_pose((p.x, p.y, p.z), (q.w, q.x, q.y, q.z))))

    def _on_walk_target(self, msg: PoseStamped) -> None:
        """Walk to a pose of base_footprint in odom (walk_target_topic). Refused, with the reason in the log and "refused" on
        ~/walk_state: in another frame, not finite, before the policy steps, while an operator's /cmd_vel is live, or without
        a pose of the robot that can be believed."""
        p, q = msg.pose.position, msg.pose.orientation
        target, walk = floor_pose((p.x, p.y, p.z), (q.w, q.x, q.y, q.z)), self.controller.walk
        why = (f"it is in frame {msg.header.frame_id!r}, not {BASE_POSE_FRAME!r}" if msg.header.frame_id != BASE_POSE_FRAME
               else "it is not finite" if not np.isfinite(target).all()
               else "the policy does not walk yet" if self._dead or not self._engaged or not self._band_released
               else "the operator's /cmd_vel is live" if self._cmd_input.source(time.monotonic()) == VelocitySources.OPERATOR
               else "no pose of the robot to go by" if walk.read is None or walk.quiet > walk.loss["lost_s"] else None)
        stamp = f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}"
        if why is not None:
            self.get_logger().error(f"walk target {stamp} refused: {why}")
            self._walk_pub.publish(String(data=f"refused {stamp} {why}"))
            return
        self.controller.walk_to(target, self._walk_limits)
        self._walk_stamp, self._walk_seen = stamp, "walking"
        self._walk_pub.publish(String(data=f"walking {stamp}"))

    def _on_walk_cancel(self, _msg: Empty) -> None:
        """Give the walk target up: the robot brakes and stands."""
        self.controller.stop_walk()

    def _receive_velocity(self, source: str, msg: Twist) -> None:
        """Hand a velocity command from source to VelocitySources and set the controller's command from it."""
        now = time.monotonic()
        self._cmd_input.receive(source, np.array([msg.linear.x, msg.linear.y, msg.angular.z]), now)
        self._apply_velocity(now)

    def _apply_velocity(self, now: float) -> None:
        """Set the controller's velocity command to what VelocitySources picks at now, logging a change of input."""
        cmd, changed_to = self._cmd_input.update(now)
        self.controller.set_velocity_command(cmd)
        if self._cmd_input.source(now) == VelocitySources.OPERATOR:
            self.controller.stop_walk()         # SAFETY: the operator's command, zero included, ends a walk to a target
        ignored = self._cmd_input.ignoring(now)
        if ignored is not None and self._engaged:
            what = (f"Nav2's {self._nav_cmd_vel_topic}" if ignored == VelocitySources.NAV else "the operator's /cmd_vel")
            self.get_logger().warn(
                f"IGNORING {what}: it was being sent already when the policy engaged. The robot stands until it sends "
                f"zero, or nothing for {self._cmd_input.timeout:.1f} s, once", throttle_duration_sec=2.0)
        if changed_to == VelocitySources.NAV:
            self.get_logger().info(f"walking on Nav2's {self._nav_cmd_vel_topic} (no operator /cmd_vel)")
        elif changed_to == VelocitySources.OPERATOR:
            self.get_logger().info("walking on the operator's /cmd_vel")
        elif changed_to is not None:
            self.get_logger().info(f"no velocity command for {self._cmd_input.timeout:.1f} s: velocity command zeroed")

    def _zero_velocity_command(self) -> None:
        """Zero the velocity command, forget both inputs' commands and ignore an input still being sent
        (VelocitySources.restart): walking starts afresh."""
        self._cmd_input.restart(time.monotonic())
        self.controller.set_velocity_command(np.zeros(3))

    def _on_heartbeat(self, msg: Bool) -> None:
        """Latch silent on a false beat; otherwise note the beat's time."""
        if self._dead:
            return
        if not msg.data:
            self._latch("safety layer reports estop latched (heartbeat False)")
            return
        self._hb_last = time.monotonic()

    def _on_confirm(self, _req, resp):
        """Serve ~/confirm_engage: engage on the next tick, or refuse with the reason (_confirm_refusal)."""
        refusal = self._confirm_refusal()
        if refusal is not None:
            resp.success = False
            resp.message = f"refused: {refusal}"
            self.get_logger().warn(f"operator confirm {resp.message}")
            return resp
        if not self._engaged:
            # A /cmd_vel that arrived before the go-ahead is not a command to walk on.
            self._zero_velocity_command()
        self._confirmed = True
        resp.success = True
        resp.message = "already engaged" if self._engaged else "confirmed: engaging now"
        self.get_logger().info(f"operator confirm: {resp.message}")
        missing = self._planner_missing()
        if missing:
            self.get_logger().warn(missing)
            resp.message += f"; WARNING: {missing}"
        return resp

    def _confirm_refusal(self) -> str | None:
        """Return why a confirm does not count now, or None."""
        if self._dead:
            return f"this node is latched silent ({self._state_name}); support the robot and restart the bringup"
        if self._engaged:
            return None
        if self._prepose_start is None:
            return f"the pre-pose has not started ({self._state_name}); confirm once it is held"
        if self._prepose_ticks < self._ramp_ticks:
            return "the joints are still on their way to the pre-pose; confirm once it is held"
        age = time.monotonic() - self._lowstate_time
        if age > self._lowstate_timeout:
            return f"/lowstate is {age:.2f} s old"
        if not self._prepose_gate.settled:
            return self._prepose_gate.off() or "the joints have only just come in place; confirm again"
        return None

    def _planner_missing(self) -> str | None:
        """Return the warning that golem_ompl's planner server is not there, or None. It holds nothing back: standing,
        walking and direct arm goals go on without it."""
        if self._planner_cli.service_is_ready():
            return None
        return (f"ARM PLANNER NOT RUNNING ({path_client.PLAN_SERVICE}): planned arm goals will be refused; see "
                "arm_planner_server in the launch's output")

    def _grasp_refusal(self) -> str | None:
        """Return why a /grasp_frame_target goal may not start now, or None (read on the action server's thread)."""
        if self._dead:
            return f"marl_deploy_node is latched silent ({self._state_name}); support the robot and restart the bringup"
        if not self._engaged:
            return ("the policy is not engaged yet: it engages once pre-posed and confirmed "
                    "(/marl_deploy_node/confirm_engage)")
        if not self._band_released:
            return "the sim's elastic band is not released yet; the episode restarts at its release"
        return None

    def _robot_time(self) -> float:
        """Return s of the sim's /clock, or of the steady clock on a real robot: the arm goals' time base."""
        return self.get_clock().now().nanoseconds * 1e-9 if self._sim_time else time.monotonic()

    def _gait_now(self, now: float) -> float:
        """Return the gait clock's time in s: sim time in sim, else now (monotonic), which no clock change moves."""
        return self._robot_time() if self._sim_time else now

    def _guard_arms(self, state: RobotState) -> None:
        """Hold the arms and abort their goals when one is about to touch the body or the other arm."""
        breach = self._arms_guard.step(self.controller, state, self._robot_time())
        if breach is not None:
            self.get_logger().error(f"ARM GUARD: {breach}. Holding both arms; the legs go on.")
            self._grasp.abort_all(f"{ABORT_PREFIX}{breach}; the arms hold where they are")

    def destroy_node(self) -> None:
        """Stop the /grasp_frame_target server, then destroy the node."""
        if hasattr(self, "_grasp"):
            self._grasp.shutdown()
            self._goal_planner.shutdown()
        super().destroy_node()

    def _latch(self, reason: str) -> None:
        """Stop publishing for good, abort the arm goals and report reason on ~/state and the log."""
        # SAFETY: one way until the node restarts; golem_safety keeps relaying the last targets.
        self._dead = True
        self._grasp.abort_all(f"marl_deploy_node latched silent: {reason}")
        self._set_state(f"fault: {reason}")
        self.get_logger().error(
            f"LATCHED SILENT: {reason}. No more commands on /safety/lowcmd_*_in; "
            "support the robot, clear the cause and restart the bringup.")

    def _set_state(self, name: str) -> None:
        """Publish name on ~/state when it changes."""
        if name != self._state_name:
            self._state_name = name
            self._state_pub.publish(String(data=name))

    def _robot_state(self, msg: LowState) -> RobotState:
        """Return the controller's state from /lowstate: the torso IMU as reported (the controller calibrates it), its
        gyroscope low-passed."""
        motors = msg.motor_state
        q = np.array([motors[i].q for i in range(NUM_JOINTS)], dtype=np.float64)
        dq = np.array([motors[i].dq for i in range(NUM_JOINTS)], dtype=np.float64)
        imu = msg.imu_state
        gyro = self._lowstate_gyro if self._lowstate_gyro is not None else np.array(imu.gyroscope, dtype=np.float64)
        return RobotState(q=q, dq=dq, quat=np.array(imu.quaternion, dtype=np.float64), gyro=gyro.copy())

    def _publish(self, cmd: JointCommand, mode_machine: int) -> None:
        """Publish the legs' rows and the torso and arms' rows on golem_safety's two inputs.

        SAFETY: a non-finite command latches the node silent instead of being sent.
        """
        if not (np.isfinite(cmd.q).all() and np.isfinite(cmd.kp).all() and np.isfinite(cmd.kd).all()):
            self._latch(f"non-finite joint command {cmd.q.round(3).tolist()}")
            return
        for pub, rows in ((self._lower_pub, range(0, NUM_LEGS)), (self._upper_pub, range(NUM_LEGS, NUM_JOINTS))):
            msg = LowCmd()
            msg.mode_pr = 0
            msg.mode_machine = mode_machine   # echoes /lowstate's robot identity
            for i in rows:
                m = msg.motor_cmd[i]
                m.mode = MOTOR_MODE_PR
                m.q = float(cmd.q[i])
                m.dq = 0.0
                m.tau = 0.0
                m.kp = float(cmd.kp[i])
                m.kd = float(cmd.kd[i])
            pub.publish(msg)
        self._last_sent = cmd.q.copy()
        self._last_publish = time.monotonic()

    def _release_band(self) -> None:
        """Call /elastic_band/toggle once it is available, one call at a time."""
        if self._band_released or self._band_inflight:
            return
        if not self._band_cli.service_is_ready():
            self.get_logger().warn("waiting for /elastic_band/toggle", throttle_duration_sec=5.0)
            return
        self._band_inflight = True
        self._band_cli.call_async(Trigger.Request()).add_done_callback(self._on_band_toggled)

    def _on_band_toggled(self, fut) -> None:
        """Mark the band released and restart the episode; retry on a failed call."""
        self._band_inflight = False
        result = fut.result()
        if result is None:
            self.get_logger().warn("elastic band toggle failed; retrying")
            return
        self._band_released = True
        self.get_logger().info(f"elastic band released ({result.message}); episode restarts")
        if self._lowstate is not None:
            self._grasp.abort_all("the episode restarted at the elastic band's release")
            self.controller.reset(self._robot_state(self._lowstate))
            self._gait_time.reset()
            self._zero_velocity_command()

    def _awaits_state(self) -> bool:
        """Return whether this tick leaves its policy step to the next /lowstate, which then runs the tick (_on_lowstate).

        On the wall clock, when a tick runs past the timer's next slot, rclpy runs the timer again before it takes the
        messages that came meanwhile, so that step would reuse the last one's state. A tick that starts later than that
        found no message to take and steps on time. The wait ends at the timer's next slot, which steps on the state
        there is, up to lowstate_timeout old. In sim /clock comes first and the state is new already.
        """
        if self._awaiting_state:
            self._awaiting_state = False
        elif self._gait_time.running and self._last_tick_end is not None:
            period = 1.0 / self._control_hz
            overran = (self._last_tick_end - self._last_tick_start >= period
                       or time.monotonic() - self._last_tick_end < AT_ONCE_GAP * period)
            self._awaiting_state = overran and self._lowstate_time <= self._last_tick_start
        return self._awaiting_state

    def _tick(self) -> None:
        """Run one control tick: the grasp-frame poses, the heartbeat and freshness gates, then the pre-pose or a policy
        step and the arm goal."""
        if self._awaits_state():
            return
        now = time.monotonic()
        self._publish_grasp_poses(now)
        # SAFETY: before every gate below, so a policy that resumes after a pause does not walk on an old command,
        # and an operator /cmd_vel that went quiet hands over to Nav2's (or zero) here.
        self._apply_velocity(now)
        if self._dead:
            return
        if self._hb_last is not None and now - self._hb_last > self._hb_timeout:
            self._latch(f"no {SAFETY_HEARTBEAT_TOPIC} for {self._hb_timeout:.1f} s (safety node down?)")
            return
        if self._hb_last is None:
            self._set_state("waiting_heartbeat")
            self.get_logger().info(
                f"no {SAFETY_HEARTBEAT_TOPIC} yet (golem_safety beats once it can relay); sending nothing",
                throttle_duration_sec=5.0)
            return
        if self._lowstate is None:
            return
        if now - self._lowstate_time > self._lowstate_timeout:
            self.get_logger().warn(
                f"/lowstate is {now - self._lowstate_time:.2f} s old; not stepping", throttle_duration_sec=1.0)
            if now - self._lowstate_time > GRASP_STALE_ABORT_S:
                self._grasp.abort_all(f"/lowstate is {now - self._lowstate_time:.2f} s old; the policy is not stepping")
            return
        msg = self._lowstate
        state = self._robot_state(msg)
        if not (np.isfinite(state.q).all() and np.isfinite(state.quat).all()):
            self._latch("non-finite /lowstate")
            return
        stepping = self._gait_time.running
        overrun = (STEP_AT_ONCE if stepping else 1.0) / self._control_hz
        catch_up = is_catch_up(now, self._last_tick_start, self._last_publish, overrun,
                               MIN_COMMAND_GAP / self._control_hz)
        if catch_up and not (stepping and self._skipped):
            # rclpy's catch-up for a tick an overrun missed: the next tick on the timer's grid steps instead, and the
            # tick meter reports the one lost
            self._skipped = True
            return
        self._skipped = False
        took = 0.0 if self._last_tick_start is None else self._last_publish - self._last_tick_start
        self._last_tick_start = now

        if not self._engaged:
            self._prepose(state, msg.mode_machine)
            return

        if self._band_release_at is not None and not self._band_released and now >= self._band_release_at:
            self._release_band()

        self._guard_arms(state)
        periods = self._gait_time.advance(self._gait_now(now), took)
        if self._gait_time.left_out > 0.0:
            self.get_logger().warn("no policy step for a while: the gait clock left out "
                                   f"{1e3 * self._gait_time.left_out:.0f} ms of it", throttle_duration_sec=1.0)
        # ROS time, as the poses' stamps: _robot_time() is another clock on a real robot
        self.controller.set_base_poses(self._base_poses, self.get_clock().now().nanoseconds * 1e-9)
        self._base_poses.clear()
        cmd = self.controller.step(state, periods, self._gait_time.left_out * self._control_hz)
        for name, obs in self.controller.last_obs.items():
            if not np.isfinite(obs).all():
                self._latch(f"non-finite {name} observation")
                return
        self._publish(cmd, msg.mode_machine)
        if self._dead:
            return
        now = self._robot_time()
        self._grasp.step(now, self.controller, state.q, may_start=self._arms_guard.settled(now))
        self._set_state(self.controller.mode.value)
        if self.controller.walk is not None and self.controller.walk.state != self._walk_seen:
            self._walk_seen = self.controller.walk.state
            why = self.controller.walk.why if self._walk_seen in ("lost", "strayed") else ""
            words = [self._walk_seen, self._walk_stamp, why]
            self._walk_pub.publish(String(data=" ".join(w for w in words if w)))
        self._check_tilt(msg, state)
        self._last_tick_end = time.monotonic()
        for line in self._tick_meter.step(self._last_tick_start, self._last_tick_end):
            self.get_logger().warn(line)

    def _publish_grasp_poses(self, now: float) -> None:
        """Every _pose_every ticks, publish the grasp frames' poses and the stance frame's TF at the newest /lowstate,
        if fresh (now: monotonic s)."""
        self._pose_ticks += 1
        if self._pose_ticks < self._pose_every or self._lowstate is None:
            return
        if now - self._lowstate_time > self._lowstate_timeout:
            return
        self._pose_ticks = 0
        q = np.array([self._lowstate.motor_state[i].q for i in range(NUM_JOINTS)], dtype=np.float64)
        if not np.isfinite(q).all():
            return
        stamp = self.get_clock().now().to_msg()
        self._grasp.publish_poses(q, stamp)
        state = self._robot_state(self._lowstate)
        if np.isfinite(state.quat).all() and abs(np.linalg.norm(state.quat) - 1.0) < 1e-3:
            self._grasp.publish_stance(*self.controller.stance_frame(state), stamp)

    def _check_tilt(self, msg: LowState, state: RobotState) -> None:
        """Once, after TILT_CHECK_HOLD_S standing still on both loaded feet at zero command, compare the policy's IMU
        tilt with the kinematic one from the soles; warn if a calibrated policy's differ by over TILT_CHECK_TOL_DEG."""
        if self._tilt_check is None or self._tilt_check.done:
            return
        ctrl = self.controller
        motors = msg.motor_state
        tau = np.array([motors[i].tau_est for i in range(NUM_JOINTS)], dtype=np.float64)
        standing = (ctrl.mode.value == "nav" and not np.any(ctrl.velocity_command())
                    and float(np.linalg.norm(ctrl.observed_command())) < ctrl.zero_cmd_eps and not ctrl.walks_on()
                    and bool(still_and_loaded(state.dq, np.array(msg.imu_state.gyroscope, dtype=np.float64), tau,
                                              self._still)))
        # the kinematics is at this state's q: step() updated it
        g_fk = fk_imu_gravity(self._kin).mean(0) if standing else np.zeros(3)
        report = self._tilt_check.update(standing, projected_gravity(ctrl.corrected_state(state).quat), g_fk)
        if report is None:
            return
        line = ("IMU tilt as the policy sees it roll %+.2f pitch %+.2f deg, by kinematics from the soles roll %+.2f "
                "pitch %+.2f (difference %+.2f / %+.2f) after %.0f s standing"
                % (*report["imu_tilt"], *report["fk_tilt"], *report["diff"], TILT_CHECK_HOLD_S))
        if report["mismatch"]:
            self.get_logger().warn(line + f": more than {TILT_CHECK_TOL_DEG:g} deg. Is config/imu_calibration.yaml "
                                   "this robot's, and are both feet flat on level ground? (README 'IMU calibration')")
        else:
            self.get_logger().info(line)

    def _prepose(self, state: RobotState, mode_machine: int) -> None:
        """Ramp to and hold the default pose, then engage once settled there and confirmed."""
        ctrl = self.controller
        if self._prepose_start is None:
            self._prepose_start = state.q.copy()
            # The cosine blend's peak speed is (pi / 2) * distance / duration.
            dist = float(np.max(np.abs(ctrl.default - self._prepose_start)))
            ramp_s = max(self._ramp_min_s, 0.5 * np.pi * dist / self._ramp_max_vel)
            self._ramp_ticks = max(1, int(round(ramp_s * self._control_hz)))
            self.get_logger().info(
                f"pre-posing: max joint distance {dist:.2f} rad over {ramp_s:.1f} s "
                f"(peak {0.5 * np.pi * dist / ramp_s:.2f} rad/s)")
            self._set_state("preposing")
        target = ctrl.default.copy()
        if self._prepose_ticks < self._ramp_ticks:
            frac = self._prepose_ticks / self._ramp_ticks
            alpha = 0.5 * (1.0 - np.cos(np.pi * frac))
            target = (1.0 - alpha) * self._prepose_start + alpha * target
        self._publish(JointCommand(q=target, kp=ctrl.kp.copy(), kd=ctrl.kd.copy()), mode_machine)
        self._prepose_ticks += 1
        if self._prepose_ticks < self._ramp_ticks:
            return
        if not self._prepose_gate.update(state.q):
            off = self._prepose_gate.off()
            if self._confirmed:
                # SAFETY: it held for the pose the operator saw, not for a later one
                self._confirmed = False
                self.get_logger().warn(f"the confirm no longer counts: {off}; confirm again once the pre-pose is held")
            if off and self._prepose_ticks >= self._ramp_ticks + self._prepose_max_ticks:
                self._set_state("not_settled")
                self.get_logger().warn(
                    f"pre-posed, NOT SETTLED: {off}; holding, the policy does not take over. See what holds the joint or "
                    "loads it; if it does not come in place, support the robot and restart the bringup",
                    throttle_duration_sec=5.0)
            return
        if self._confirm_wait and not self._confirmed:
            self._set_state("waiting_confirm")
            self.get_logger().info(
                f"pre-posed (settled, furthest {self._prepose_gate.largest}); holding. "
                "Engage with: ros2 service call /marl_deploy_node/confirm_engage std_srvs/srv/Trigger",
                throttle_duration_sec=5.0)
            missing = self._planner_missing()
            if missing:
                self.get_logger().warn(missing, throttle_duration_sec=5.0)
            return
        self.get_logger().info(f"pre-posed (settled, furthest {self._prepose_gate.largest}): engaging")
        ctrl.reset(state, held_target=self._last_sent)
        # A /cmd_vel that arrived before engaging is not a command to walk now.
        self._zero_velocity_command()
        self._engaged = True
        if not self._band_released:
            self._band_release_at = time.monotonic() + float(self.get_parameter("band_release_delay_s").value)


def main():
    """Spin marl_deploy_node until interrupted."""
    never_wait_for_terminal()
    rclpy.init()
    node = MarlDeployNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
