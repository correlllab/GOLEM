"""Run the upper-body (torso or waist, and arms) IK controller of one robot on a ROS node.

UpperController reads /lowstate through a StateSubscriber, solves the Pink IK on the robot
model's reduced model, plans through golem_ompl's /plan_arm_trajectory where the profile has a
self-collision model (PlanClient), and commands golem_safety's input through a LowCmdHandler.

Every rate, wait and timeout is in s of robot time (golem_upper_ik.core.robot_clock, the
controller's clock): the sim's /clock under use_sim_time, the steady clock otherwise.

Start-up, before any command: under use_sim_time a first /clock within controller.state_timeout
of steady time, then a fresh /lowstate with finite joint positions within
controller.state_timeout, else RuntimeError and nothing published. The first command is the
measured pose with its gravity torque. With init, the controller then waits for golem_safety
to relay its commands (the follow gate opening) within controller.startup_timeout, and moves
the arms through the profile's start-up postures and the held joints to
controller.hold_targets within controller.startup_move_timeout of the gate opening. A
start-up that fails shuts the controller down (the shutdown command, then silence:
LowCmdHandler.shutdown) and raises.

Each goal re-locks the reduced model's frozen joints at the measured pose and starts the IK
from the last command (update_ik_solver). On the real robots' ROS domain (0) every control
step first checks that /lowstate is no staler than controller.max_state_lag_ms
(StaleStateError otherwise; the last command keeps going out). Commands carry the gravity
torque plus the steady-state hold's integral bias, which fades over a move and is bounded
toward each joint's position clip limits (_bound_bias).
"""
from custom_ros_messages.srv import PlanArmTrajectory
import numpy as np
from pink.exceptions import NoSolutionFound
import pinocchio as pin

from golem_upper_ik.config import SAFETY_OUTPUT_TOPIC
from golem_upper_ik.core.ik_solver import IKSolver
from golem_upper_ik.core.low_cmd_handler import LowCmdHandler
from golem_upper_ik.core.plan_client import PlanClient, PlannerUnavailableError
from golem_upper_ik.core.robot_clock import RobotClock
from golem_upper_ik.core.robot_model import RobotModel
from golem_upper_ik.core.ros_io import StaleStateError, StateSubscriber
from golem_upper_ik.profile import RobotProfile, robot_config

__all__ = ['ACCEL_LIMIT', 'UpperController', 'accel_scale', 'back_calculation',
           'ros_domain_id', 'saturated_increment', 'step_bounds', 'stop_step']

# why a robot without a self-collision model cannot plan: {robot} is its display name and
# {module} its name
PLANNER_UNAVAILABLE = (
    'Planning is unavailable: the {robot} has no self-collision model (its profile, '
    'golem_upper_ik/config/{module}/robot.yaml, names no sphere URDF and SRDF); send the '
    'goal with plan=false'
)
# The real robots' command bus; the staleness check runs only there, since the sims stamp
# /lowstate's tick in sim steps, not in ms of the robot's clock
REAL_ROBOT_DOMAIN_ID = 0
# s of robot time: /lowstate older than this is too old to seed the first command from
STATE_MAX_AGE = 0.1
# rad: the largest gap on any IK joint between the last command and the measured position at
# which a new move starts from the command. A larger gap means the arm is blocked or was
# pushed, so the move restarts from the measured position and drops the held torque bias,
# releasing the force instead of continuing it.
COMMAND_SEED_MAX_GAP = 0.1
# rad: how far past its position clip a joint's torque bias alone may push it. Each joint's
# bias toward a clip limit is bounded at kp times the command's distance inside that limit
# plus this (_bound_bias), on every command: holds, moves and stops. SAFETY: in the H1-2
# RoboCasa sim a bias integrated in a hold (3.7 to 5.1 N*m, 25 to 34 mrad over kp, the hand
# pressing on the table) carried into the move that took the shoulder yaw's command onto its
# clip, and the yaw went 8.9 to 16.7 mrad past it (12 grasps), against the clip's 20 mrad
# margin to the estop. 5 mrad covers the bias a hold needed where nothing pressed on the arm:
# at most 4.0 mrad over kp to bring a joint parked at its clip onto it (the left shoulder yaw, an
# unreachable target), and the gravity model's error, at most 4.2 mrad over kp (1.0 N*m on a
# shoulder pitch where the bias is 0). Unmeasured on the real robots
BIAS_PAST_CLIP = 0.005
# The hold's blocked-joint gate (_blocked_in_hold). A hold integrates each joint's torque bias to
# close its error; a joint the world holds back (the hand pressing on a table) does not answer
# it, so its bias would wind on to the torque clip, pressing harder all the while, and carry into
# the next goal. A joint is blocked once its hold has changed its bias by more than kp times
# BLOCK_BIAS (rad), it has moved less than BLOCK_MOVE_RATIO of that from the farthest it got the
# other way (a free joint moves about the change over kp), and it has rested under
# BLOCK_REST_SPEED (rad/s) for BLOCK_REST_TIME (s of robot time): its bias stops integrating for
# the rest of the hold, and the next goal starts it at the bias the hold began with
# (update_ik_solver). Replayed over recorded H1-2 RoboCasa holds, it trips in the holds against
# the Battery's top 0.07 to 0.2 s in, at 10 to 14 mrad (those holds wound on to 30 to 97 mrad,
# 24 N*m on the shoulders), and in none of 165 free-air and fridge holds (their bias moved up to
# 15.6 mrad, the joints with it); no hold blocked in the sim's open-floor moves on either robot.
# SAFETY: it bounds the integral only. A command placed into an obstacle still presses by kp
# times its distance: replaying a grasp's contact corrections, whose targets walked 0.1 m into
# the battery, latched golem_safety's estop on the left shoulder yaw with the gate as without it.
# Unmeasured on the real robots, where joint friction near kp * BLOCK_BIAS (0.6 N*m on the G1's
# arms) could read as blocked
BLOCK_BIAS = 0.01
BLOCK_MOVE_RATIO = 0.5
BLOCK_REST_SPEED = 0.05
BLOCK_REST_TIME = 0.1
# rad: SAFETY: how far a command may lead a joint the gate found blocked past its anchor, in
# the direction its hold pushed it (kp times this is the press the command adds at the
# anchor). The anchor is the furthest the joint has been measured that way since the gate
# flagged it (_advance_anchors): a joint that is truly held does not get further, so it stays
# capped, while one the gate flagged in free air (in the H1-2 RoboCasa sim, a free elbow while
# the robot walked) follows its cut command, moves the anchor on and reaches the goal, about
# kp times this over its damping as fast. A joint that sags under a load against its push
# leaves the anchor where it was, so it rests at an offset instead of following its own sag
# down. The anchor follows the raw measured position: noise or vibration of amplitude A adds
# at most kp * A to the press. From the hold the gate flags it in to the end of the next goal,
# every command that would press it further (a move, a stop, the hold) is cut to the anchor
# plus this, so no caller presses a blocked arm harder by marching its target into what holds
# it; a hold keeps the target it was asked for and cuts it again every tick. A command away
# from it is not touched, and a goal that starts from the measured state ends the limit; a hold
# that flags the joint again the same way keeps its anchor (and the limit through the goal
# after). The holds that blocked in the H1-2 RoboCasa sim led by 20 to 60 mrad (a free-air
# hold's lead, its move's lag, reached 77 mrad). Unmeasured on the real robots
BLOCK_LEAD = 0.01
# rad: SAFETY: a joint within this of a clip limit, or past it, whose hold pushes it away from
# that limit is never blocked or released: that bias holds it off golem_safety's estop range
# against whatever pushes it there (in the same sim the left shoulder yaw, pressed toward its
# clip by the hand's contact, rested 5 to 35 mrad past its command on that bias). The H1-2's
# and the G1 real arm's clip margin
BLOCK_CLIP_BAND = 0.02
# s: the time constant over which the steady-state torque bias fades once a move commands
# positions. Carrying it over keeps the arm from sagging at the start of a move; fading it
# hands the load back to gravity compensation as the arm leaves the pose the bias was
# integrated for.
TAU_BIAS_FADE_SEC = 1.0
# rad/s: the start-up move of the held joints to their targets, at most controller.dq_lim
HOLD_SPEED = 0.3
# rad: a start-up posture is reached when the IK's command is this close on every IK joint
STARTUP_THRESHOLD = 1e-3
# rad/s: a joint faster than this when a goal starts is not at rest, so how far it sits off
# its command then is not its resting offset (stop_reference)
STOP_REFERENCE_MAX_SPEED = 0.05
# rad/s^2 of robot time: the most an IK-stepped command changes an IK joint's velocity
# (_limit_joint_acc), and a planned path's (the plan request's max_acceleration). 5 covers the
# position-limit brake's own deceleration, dq_lim / LIMIT_APPROACH_TIME (4.2 rad/s^2 at the
# sims' 0.83 rad/s, 1.5 at the real G1's 0.3), so the brake keeps it. Stepping each robot's IK
# offline (48 direct goals and the start-up, perfect tracking), every step kept it to within
# 1 % but one on each G1 config (6.8 and 8.8 rad/s^2, the speed limits winning), and the H1-2's
# median goal took 0.3 to 0.5 s longer than before it (the G1's none); before it a command went
# from rest to 0.83 rad/s in one step (25 rad/s^2) and changed by up to 44. Times the arms'
# inertia (the mass matrix's diagonal), over kp, it is at most 9 mrad on the H1-2 and 17 mrad
# on the G1. Two commands still jump at once, on purpose: a stop on a cancel or a timeout
# (stop_joints) and a goal that restarts from the measured pose (_command_seed). Unmeasured on
# the real robots
ACCEL_LIMIT = 5.0


def saturated_increment(increment, tau_motor, tau_limit):
    """Return the hold's bias increment with each joint's dropped while its motor is saturated.

    increment, tau_motor and tau_limit are per joint, N*m: the integral's step, the torque the
    PD and the feed-forward ask of the motor, and the motor's torque limit. A joint whose
    asked torque is at or past its limit keeps no increment that points the same way: the
    motor cannot give more, and the integral would only wind up.
    """
    increment = np.array(increment, dtype=np.float64)
    tau_motor = np.asarray(tau_motor, dtype=np.float64)
    saturated = np.abs(tau_motor) >= np.asarray(tau_limit, dtype=np.float64)
    increment[saturated & (np.sign(increment) == np.sign(tau_motor))] = 0.0
    return increment


def back_calculation(tau_motor, tau_limit, t_track, dt):
    """Return the bias change (N*m per joint) that bleeds a saturated motor back to its limit.

    (tau_sat - tau_motor) / t_track * dt, tau_sat being tau_motor clipped to +-tau_limit; 0 on
    a joint within its limit, or with an infinite t_track (s; no integrator).
    """
    tau_motor = np.asarray(tau_motor, dtype=np.float64)
    tau_limit = np.asarray(tau_limit, dtype=np.float64)
    excess = np.clip(tau_motor, -tau_limit, tau_limit) - tau_motor
    return excess / np.asarray(t_track, dtype=np.float64) * dt


def stop_step(remaining, change):
    """Return the largest step (rad) after which a joint can still stop within remaining (rad).

    The steps after it shrink by change (rad) each control period, so the joint covers at most
    remaining, this step included. Elementwise on arrays; a remaining of 0 or less gives 0.
    """
    remaining = np.maximum(np.asarray(remaining, dtype=np.float64), 0.0)
    # the steps change * k for k = 1..m cover change * m (m + 1) / 2
    m = np.floor(np.sqrt(0.25 + 2.0 * remaining / change) - 0.5)
    m = np.where(change * m * (m + 1.0) / 2.0 > remaining, m - 1.0, m)
    return m * change + (remaining - change * m * (m + 1.0) / 2.0) / (m + 1.0)


def step_bounds(remaining, last, change):
    """Return (low, high): the steps (rad per joint) the acceleration limit allows now.

    Each joint's step stays within change of its last step and, toward its goal, at most
    stop_step of its distance left (remaining, signed), so it can still stop there; a joint
    already too fast to stop there slows by change, and passes its goal by the least the
    limit allows (the IK's distance left shrinks faster than its steps where the arm's
    other joints take over the motion).
    """
    remaining = np.asarray(remaining, dtype=np.float64)
    low, high = last - change, last + change
    stop = stop_step(np.abs(remaining), change)
    high = np.where(remaining > 0.0, np.minimum(high, np.maximum(stop, low)), high)
    low = np.where(remaining < 0.0, np.maximum(low, np.minimum(-stop, high)), low)
    return low, high


def accel_scale(step, remaining, last, change):
    """Return the factor in [0, 1] that scales one arm's IK step to the acceleration limit.

    step: the arm's step this control period, rad per joint (the IK's, within the speed
        limits); remaining: the IK's whole step toward its goal, rad per joint (the distance
        left; same signs as step); last: the arm's commanded step of the last control period,
        rad per joint; change: the most a joint's step may change from one period to the
        next, rad (the acceleration limit times the period squared).
    The factor is at most the braking one, which lets every joint still stop within its
    distance left (stop_step), so the arm slows into its goal. Within that it is the largest
    that changes no moving joint's step by more than change from its last, so the arm speeds
    up and slows at the limit. When no factor does (the IK slows or turns the arm harder than
    the limit: a position limit's brake, the self-collision barrier, a change of direction),
    it is the one that changes the moving joints' steps least. A joint the IK stops (step 0)
    stops whatever the factor. SAFETY: a factor in [0, 1] moves every joint along the IK's
    step, no further, so the position limits and the self-collision barrier the IK keeps on
    its step hold at any factor.
    """
    step = np.asarray(step, dtype=np.float64)
    moving = step != 0.0
    if not moving.any():
        return 1.0
    step, last = step[moving], np.asarray(last, dtype=np.float64)[moving]
    most = min(1.0, float(np.min(
        stop_step(np.abs(np.asarray(remaining, dtype=np.float64)[moving]), change)
        / np.abs(step))))
    # each moving joint keeps |factor * step - last| <= change for factor in [low, high]
    ends = np.stack([(last - change) / step, (last + change) / step])
    low, high = float(np.max(np.min(ends, axis=0))), float(np.min(np.max(ends, axis=0)))
    if max(low, 0.0) <= min(high, most):
        return min(high, most)
    # the largest change max_j |factor * step_j - last_j| is convex and piecewise linear in
    # the factor: its least lies at an end or where two of its pieces cross
    with np.errstate(divide='ignore', invalid='ignore'):
        crossings = np.concatenate([
            (last[:, None] - last[None, :]) / (step[:, None] - step[None, :]),
            (last[:, None] + last[None, :]) / (step[:, None] + step[None, :])], axis=None)
    candidates = np.clip(np.concatenate([[0.0, most], last / step,
                                         crossings[np.isfinite(crossings)]]), 0.0, most)
    worst = np.max(np.abs(candidates[:, None] * step[None, :] - last[None, :]), axis=1)
    best = candidates[worst <= worst.min() + 1e-12]
    return float(best.max())


def ros_domain_id(node) -> int:
    """Return the ROS domain id of node's context."""
    return node.context.get_domain_id()


class UpperController:
    """Command one robot's upper body by IK through golem_safety (module doc)."""

    def __init__(self, node, profile: RobotProfile, config: dict,
                 robot_model: RobotModel = None, init: bool = True, tau_limit=None):
        """Wait for /lowstate, command the measured pose, then run the start-up (with init).

        node: the ROS node the controller's subscriptions, publisher and logger live on; an
            executor must spin it, since the start-up waits on its /lowstate subscription
            (and, under use_sim_time, on its /clock). Its use_sim_time picks the controller's
            clock (RobotClock).
        profile, config: the robot's profile and controller config
            (golem_upper_ik.config.load_controller_config).
        robot_model: the profile's RobotModel at controller.imu_frame, default built here;
            its state source is the controller's /lowstate subscriber until shutdown(), and
            its position limits are narrowed to the config's clip range (set_position_limits).
        init: run the start-up moves.
        tau_limit: N*m per body joint, the torque the motors saturate at, which the hold's
            anti-windup (saturated_increment, back_calculation) counts with: under a
            golem_safety config with a total-torque bound, golem_upper_ik.pairing's
            safety_torque_limits; default the profile's effort (tau_max).
        Raises ValueError for a config or model of another robot or IMU frame, or a tau_limit
        of another length, and
        RuntimeError (after the shutdown command) when the start-up fails.
        """
        if config['robot'] != profile.robot:
            raise ValueError(f"the controller config is for robot {config['robot']}, not "
                             f'{profile.robot}')
        controller = config['controller']
        if robot_model is None:
            robot_model = RobotModel(profile, imu_frame=controller['imu_frame'])
        elif robot_model.profile.robot != profile.robot:
            raise ValueError(f'the robot model is of robot {robot_model.profile.robot}, not '
                             f'{profile.robot}')
        elif robot_model.imu_frame != controller['imu_frame']:
            raise ValueError(f'the robot model takes the IMU in {robot_model.imu_frame}, '
                             f"not in controller.imu_frame {controller['imu_frame']}")
        # SAFETY: the IK, the plans and the waypoint checks keep inside the clip range, so
        # no solution lies where the clip would cut the command, and a joint parked at its
        # limit sits limits.clip.position_offset inside the joint table
        robot_model.set_position_limits(config['limits']['q_clip_limits'])
        self.node = node
        self.profile = profile
        self.config = config
        self.robot_model = robot_model
        self._logger = node.get_logger()
        # robot time: every rate, wait and timeout of the controller counts it
        self.clock = RobotClock(node)

        self.dt = 1.0 / float(config['frequency']['ctrl_hz'])
        self.v_lim = controller['v_lim']
        self.w_lim = controller['w_lim']
        self.dq_lim = controller['dq_lim']
        self.d_min = controller['d_min']
        # N*m per body joint: the steady-state hold's integral torque bias, integrated while
        # holding and faded by _apply_joint_position while moving
        self._tau_bias = np.zeros(robot_model.num_motor)
        # rad per body joint: the last command's IK step, which the next step's acceleration
        # limit counts from; 0 after any other command, which holds or jumps the arms
        self._last_step = np.zeros(robot_model.num_motor)
        self._tau_bias_decay = float(np.exp(-self.dt / TAU_BIAS_FADE_SEC))
        # N*m/rad and rad per body joint, for _bound_bias
        self._kp = np.asarray(config['gains']['kp'], dtype=np.float64)
        # N*m per body joint: where the motors saturate, for the hold's anti-windup
        self._tau_limit = np.array(profile.tau_max if tau_limit is None else tau_limit,
                                   dtype=np.float64)
        if self._tau_limit.shape != (len(profile.body_joints),):
            raise ValueError(f'tau_limit must hold one torque per body joint of the '
                             f'{profile.robot}, not shape {self._tau_limit.shape}')
        self._q_clip_limits = np.asarray(config['limits']['q_clip_limits'], dtype=np.float64)
        # body joint id -> the torque bias (N*m) it had when a hold that blocked it began; the
        # next goal puts it back (update_ik_solver)
        self._blocked_release = {}
        # body joint id -> (the sign (+1, -1) its blocked hold pushed it, its anchor in rad): a
        # command may lead it that way by BLOCK_LEAD past the anchor at most (_lead_limited).
        # _lead_next holds the joints flagged in the current goal, which the next goal keeps
        self._lead = {}
        self._lead_next = {}
        # rad per body joint: the last position command as asked, before _lead_limited cut it;
        # a hold that follows holds toward it (init_steady_state). None before any command
        self._asked = None
        # body joint ids whose torque bias the current goal changes, or None for every joint:
        # the hold integrates the bias and a move fades it on these alone, so every other
        # joint keeps its command, bias included, and stays where it is
        self.bias_joints = None
        # ms. Controlling on stale state winds up the hold's integral term and seeds moves
        # from where the arm was, so motion stops when the state is staler than this; 0 (off
        # the real robots' domain) turns the check off
        self.max_state_lag_ms = (controller['max_state_lag_ms']
                                 if ros_domain_id(node) == REAL_ROBOT_DOMAIN_ID else 0.0)
        self.state_timeout = controller['state_timeout']
        self.startup_timeout = controller['startup_timeout']
        self.startup_move_timeout = controller['startup_move_timeout']
        self.hold_targets = np.array(
            [controller['hold_targets'][joint] for joint in profile.held_joints])
        body = profile.body_joints
        self.enabled_ids = [body.index(joint) for joint in profile.enabled_joints]
        self._held_ids = [body.index(joint) for joint in profile.held_joints]
        self.upper_ids = list(profile.upper_slots)
        self.left_ee_name, self.right_ee_name = profile.ee_frames
        # (joint name, q, limit) for the joints the steady-state hold is pinned against
        self.steady_state_limited_joints = []
        self._steady = None

        self.low_cmd_handler = None
        self.planner = None
        # the last planned goal's {arm: (m, rad)} when it was planned approximately, else None
        self.planned_errors = None
        self.state_topic = config['topics']['low_state']
        self.state_subscriber = StateSubscriber(node, profile, topic=self.state_topic,
                                                clock=self.clock)
        robot_model.state_subscriber = self.state_subscriber
        try:
            # SAFETY: nothing is commanded before a fresh /lowstate, so no command starts from
            # the model's all-zero rest pose
            self._wait_for_state()
        except BaseException:
            robot_model.shutdown()
            self.clock.close()
            raise
        try:
            robot_model.update_kinematics()
            # the first command is where the robot is, gravity compensated
            self.low_cmd_handler = LowCmdHandler(node, profile, config, robot_model,
                                                 clock=self.clock)
            q_measured = np.asarray(robot_model.state['q'], dtype=np.float64)
            self.low_cmd_handler.start(
                q_init=q_measured,
                tau=robot_model.dynamics.get_gravity_compensation(q_measured))
            self.ik_solver = IKSolver(robot_model, profile.named_configs, dt=self.dt,
                                      d_min=self.d_min)
            self.planner = PlanClient(node)
            if init:
                self._startup_routine()
        except BaseException:
            # SAFETY: a failed start-up after the first command sends the shutdown command,
            # then falls silent
            self.shutdown()
            raise

    def _wait_for_state(self):
        """Block until a fresh /lowstate with finite joint positions; RuntimeError at timeout.

        Under use_sim_time the first /clock comes first, within state_timeout of steady time,
        since robot time starts with it.
        """
        clock = self.clock
        clock.wait_for_clock(self.state_timeout)
        subscriber = self.state_subscriber
        deadline = clock.now() + self.state_timeout
        while clock.now() < deadline:
            age = subscriber.age_s()
            if age is not None and age < STATE_MAX_AGE and \
                    np.all(np.isfinite(subscriber.state['q'])):
                return
            clock.sleep(0.01)
        raise RuntimeError(
            f'No fresh {self.state_topic} with finite joint positions within '
            f'{self.state_timeout:.1f} s on ROS domain {ros_domain_id(self.node)}; not '
            f'enabling any motor. Is the robot (or the sim) up and publishing '
            f'{self.state_topic} on this domain (ROS_DOMAIN_ID), and does the CycloneDDS '
            'configuration (CYCLONEDDS_URI) use the interface wired to it?')

    def _startup_routine(self):
        """Hold until golem_safety relays the commands, then run the start-up moves.

        The relay must start within startup_timeout; the moves (the arms through the start-up
        postures, then the held joints to their targets) must end within
        startup_move_timeout of the gate opening. RuntimeError otherwise.
        """
        self._wait_until_following(self.clock.now() + self.startup_timeout)
        # the moves get their own budget from the gate opening on: a late engagement must not
        # cut them short once golem_safety has taken over
        deadline = self.clock.now() + self.startup_move_timeout
        for name in self.profile.startup_sequence:
            self._move_to_reduced_configuration(
                self.profile.named_configs[name], deadline, desc=f'Moving {name}')
        self._move_held_joints_to_targets(deadline)

    def _wait_until_following(self, deadline):
        """Re-send the gated command, near the measured pose, until the follow gate opens."""
        handler = self.low_cmd_handler
        if handler.following:
            return
        topic = SAFETY_OUTPUT_TOPIC
        self._logger.info(f'Waiting for golem_safety to relay the commands on {topic}...')
        clock = self.clock
        while not handler.following:
            if clock.now() > deadline:
                raise RuntimeError(self._not_relayed_error(topic))
            start = clock.now()
            # the IK and the hold sit on the gated command; each step refreshes the gravity
            # torque
            self._apply_joint_position(self.ik_solver.q)
            self.update_robot_model()
            clock.sleep(max(0.0, self.dt - (clock.now() - start)))

    def _not_relayed_error(self, topic):
        """Return the start-up error for commands golem_safety never relayed, with its causes."""
        return (
            'golem_safety did not relay the commands within controller.startup_timeout '
            f'({self.startup_timeout:.0f} s): no {topic} sample carried them. golem_safety '
            f'relays only once it sees {self.state_topic} report mode_machine '
            f'{self.profile.mode_machine} (the {self.profile.robot} profile\'s) and, when started '
            'with use_estop:=true, a first sample on its estop topics; it must run the safety '
            'config this controller config pairs with, and must not have latched its estop, '
            'at this start-up (it checks its '
            f'estop limits from its first {self.state_topic} sample, so a joint already past '
            'limits.estop latches it) or in an earlier run; a latch holds until golem_safety '
            'restarts. Stopping the controller')

    def _startup_timeout_error(self, desc):
        """Return the error for a start-up move not done in time, naming the furthest joint."""
        q_cmd = self.low_cmd_handler.q_cmd[self.upper_ids]
        q = self.robot_model.state['q'][self.upper_ids]
        worst = int(np.argmax(np.abs(q_cmd - q)))
        return RuntimeError(
            f'{desc}: not done within controller.startup_move_timeout '
            f'({self.startup_move_timeout:.0f} s) of the follow gate opening '
            f'({self.profile.body_joints[self.upper_ids[worst]]} commanded '
            f'{q_cmd[worst]:.3f} rad, measured {q[worst]:.3f} rad). Stopping the controller')

    def _move_to_reduced_configuration(self, q_reduced, deadline, desc):
        """Step the IK until the command reaches q_reduced; RuntimeError at the deadline.

        Each step sleeps a whole control period after its work, as do the held joints' steps.
        """
        q_reduced = np.asarray(q_reduced, dtype=np.float64)
        self._logger.info(f'{desc}...')
        while True:
            try:
                self.goto_reduced_configuration(q_reduced)
            except NoSolutionFound as error:
                raise self._no_ik_solution_error(desc, error) from error
            if np.max(np.abs(self.ik_solver.q_reduced - q_reduced)) < STARTUP_THRESHOLD:
                return
            if self.clock.now() > deadline:
                raise self._startup_timeout_error(desc)
            self.clock.sleep(self.dt)

    def _no_ik_solution_error(self, desc, error):
        """Return the error for a start-up IK step with no solution, and log the closest pairs.

        The usual cause is a self-collision pair the IK starts well inside controller.d_min,
        which the barrier cannot push out in one step.
        """
        pairs = self.robot_model.closest_collision_pairs(self.ik_solver.q_reduced)
        if pairs:
            closest = '; '.join(f'{first} - {second} {distance * 1000:.1f} mm'
                                for first, second, distance in pairs)
            inside = sum(distance < self.d_min for _, _, distance in pairs)
            self._logger.error(
                f'{desc}: the IK has no solution; closest self-collision pairs (controller.d_min '
                f'{self.d_min * 1000:.0f} mm): {closest}')
            if inside:
                cause = (f'{inside} of the closest self-collision pairs are inside '
                         f'controller.d_min ({self.d_min * 1000:.0f} mm), closest '
                         f'{pairs[0][0]} - {pairs[0][1]} at {pairs[0][2] * 1000:.1f} mm: the '
                         'arms start too close to the body or each other; move them clear')
            else:
                cause = (f'every self-collision pair keeps controller.d_min '
                         f'({self.d_min * 1000:.0f} mm), closest {pairs[0][2] * 1000:.1f} mm')
        else:
            cause = 'the robot has no self-collision model'
        return RuntimeError(f'{desc}: the IK has no solution ({error}); {cause}. Stopping the '
                            'controller')

    def _move_held_joints_to_targets(self, deadline):
        """Ease the held joints (the torso, the waist) to exactly their hold targets."""
        held = ', '.join(self.profile.held_joints)
        desc = f'Moving {held} to the hold targets'
        handler = self.low_cmd_handler
        step = max(min(HOLD_SPEED, self.dq_lim) * self.dt, 1e-6)
        targets = self.hold_targets
        self._logger.info(f'{desc}...')
        while np.any(handler.hold != targets):
            if self.clock.now() > deadline:
                raise self._startup_timeout_error(desc)
            remaining = targets - handler.hold
            # the last step lands on the targets themselves
            handler.set_hold(np.where(np.abs(remaining) <= step, targets,
                                      handler.hold + np.clip(remaining, -step, step)))
            self._apply_joint_position(self.ik_solver.q)
            self.update_robot_model()
            self.clock.sleep(self.dt)

    def stop_reference(self, joint_ids):
        """Return what stop_joints needs to stop joint_ids where they are, taken at rest.

        Returns (offset, bias): each joint's resting offset, its command less its measured
        position (rad: the gravity error its torque bias leaves, over kp), and its torque bias
        (N*m), both now. A joint faster than STOP_REFERENCE_MAX_SPEED, or further than
        COMMAND_SEED_MAX_GAP off its command (blocked or pushed), gets offset 0.
        """
        joint_ids = list(joint_ids)
        state = self.robot_model.state
        offset = (self.low_cmd_handler.q_cmd.astype(np.float64)[joint_ids]
                  - np.asarray(state['q'], dtype=np.float64)[joint_ids])
        unknown = ((np.abs(np.asarray(state['dq'], dtype=np.float64)[joint_ids])
                    > STOP_REFERENCE_MAX_SPEED)
                   | ~(np.abs(offset) <= COMMAND_SEED_MAX_GAP))
        offset[unknown] = 0.0
        return offset, self._tau_bias[joint_ids].copy()

    def stop_joints(self, joint_ids, reference=None):
        """Command joint_ids where they will rest at their measured positions: stop a moving arm.

        A move's command leads the arm by its tracking lag (about 20 mm at the grasp frame at
        0.3 m/s on the H1-2 sim), so an arm left on the move's last command keeps going that
        far. Each joint is commanded at its measured position plus its resting offset:
        reference (stop_reference, taken when the goal started) gives it, adjusted by the
        torque bias that has faded since (its change over kp); without one the offset is 0.
        The arm then stops within its braking distance. The other joints keep their last
        command; the torque is the gravity torque at the measured pose plus the bias, bounded
        for the stop's command (_bound_bias), as on every command; a lead-limited joint's
        command is cut to its anchor's limit as every command is (_lead_limited), and a stop
        never ends that limit. StaleStateError, the last
        command standing, when /lowstate is stale.
        """
        self.check_state_fresh()
        joint_ids = list(joint_ids)
        measured = np.asarray(self.robot_model.state['q'], dtype=np.float64)
        offset = np.zeros(len(joint_ids))
        if reference is not None:
            offset_then, bias_then = reference
            kp = np.asarray(self.config['gains']['kp'], dtype=np.float64)[joint_ids]
            faded = (bias_then - self._tau_bias[joint_ids]) / np.where(kp > 0.0, kp, np.inf)
            offset = offset_then + faded
        q = self.low_cmd_handler.q_cmd.astype(np.float64)
        q[joint_ids] = measured[joint_ids] + offset
        asked = q.copy() if self._asked is None else self._asked.copy()
        asked[joint_ids] = q[joint_ids]
        self._asked = asked
        q = self._lead_limited(q)
        self._bound_bias(q)
        tau = self.robot_model.dynamics.get_gravity_compensation(measured) + self._tau_bias
        self._command(q, np.zeros(self.robot_model.num_motor), tau)

    def arm_joint_ids(self, arms):
        """Return the body joint ids of the IK joints of arms ('left', 'right'), sorted."""
        index = {'left': self.robot_model.left_arm_index,
                 'right': self.robot_model.right_arm_index}
        return sorted(joint for arm in arms for joint in index[arm])

    def check_state_fresh(self):
        """Raise StaleStateError if /lowstate is staler than max_state_lag_ms (when on)."""
        if self.max_state_lag_ms <= 0.0:
            return
        staleness_ms = self.robot_model.state_staleness_ms
        if staleness_ms > self.max_state_lag_ms:
            raise StaleStateError(
                f'{self.state_topic} is {staleness_ms:.0f} ms stale '
                f'(> {self.max_state_lag_ms:.0f} ms); holding the last command')

    def update_ik_solver(self):
        """Ready the IK for a new goal: re-lock the frozen joints and seed from the command."""
        self.check_state_fresh()
        # re-lock the frozen joints (the torso or waist, the legs) at their measured angles so
        # reduced-model FK agrees with the robot (and the TF tree): frozen at zero, a torso
        # holding -0.04 rad offsets every arm frame by a constant ~15 mm the IK cannot remove
        self.robot_model.rebuild_reduced_model()
        self.ik_solver.rebuild_reduced()
        # start the IK from the last command, not the measured state: the arm sits below its
        # command (gravity, PD lag), and restarting from the measured position would step the
        # command down and drop the arm
        q_seed, from_command = self._command_seed()
        if not from_command:
            self._tau_bias[:] = 0.0
            self._lead_next = {}
        else:
            self._release_blocked_bias()
        self._blocked_release = {}
        # the joints the last goal found blocked stay lead-limited through this one
        self._lead, self._lead_next = self._lead_next, {}
        self.ik_solver.update_configurations(q_seed)
        # the goal's first step starts from rest: the last command has held since it was sent
        self._last_step[:] = 0.0

    def _release_blocked_bias(self):
        """Put each joint a hold found blocked back at the torque bias it had when that hold began.

        A joint whose added bias now holds it off a clip limit it is near keeps it.

        SAFETY: the bias the blocked hold added pressed on whatever held the joint; carried into
        the next goal it would push on, then let go all at once as the move freed the arm.
        """
        if not self._blocked_release:
            return
        q = np.asarray(self.robot_model.state['q'], dtype=np.float64)
        start = np.array(self._tau_bias)
        for joint, bias in self._blocked_release.items():
            start[joint] = bias
        # SAFETY: a bias holding a joint off a clip it is near now stays
        keep = self._holds_off_a_clip(q, self._tau_bias - start)
        ids = sorted(joint for joint in self._blocked_release if not keep[joint])
        if not ids:
            return
        self._tau_bias[ids] = [self._blocked_release[joint] for joint in ids]
        self._logger.info('Releasing the torque bias a blocked hold added on '
                          + ', '.join(self.profile.body_joints[joint] for joint in ids))

    def _command_seed(self):
        """Return (q, from_command): the body configuration a new move starts from.

        The IK joints take the last commanded position when it is within COMMAND_SEED_MAX_GAP
        of the measured position on every one of them; otherwise the whole seed is the
        measured state.
        """
        q_seed = np.array(self.robot_model.state['q'], dtype=np.float64)
        q_cmd = self.low_cmd_handler.q_cmd
        ids = self.enabled_ids
        gap = np.max(np.abs(q_cmd[ids] - q_seed[ids]))
        if not np.isfinite(gap) or gap > COMMAND_SEED_MAX_GAP:
            self._logger.info(f'Command-to-measured gap {gap:.3f} rad > '
                              f'{COMMAND_SEED_MAX_GAP} rad; starting from the measured state')
            return q_seed, False
        q_seed[ids] = q_cmd[ids]
        return q_seed, True

    @property
    def planning_refusal(self):
        """Return why this controller cannot plan, or None."""
        if self.profile.collision is None:
            return PLANNER_UNAVAILABLE.format(
                robot=robot_config(self.profile.robot)['display_name'], module=self.profile.robot)
        return None

    def _check_planning(self):
        """Raise PlannerUnavailableError when this controller cannot plan."""
        refusal = self.planning_refusal
        if refusal is not None:
            raise PlannerUnavailableError(refusal)

    def _as_reduced_path(self, path):
        """Return path as an (N, IK joints) array of finite waypoints; ValueError otherwise."""
        path = np.asarray(path, dtype=float)
        if path.ndim == 1:
            path = path.reshape(1, -1)
        nq = self.robot_model.model_body_reduced.nq
        if path.ndim != 2 or path.shape[1] != nq:
            raise ValueError(f'Path must have shape (N, {nq})')
        if not np.all(np.isfinite(path)):
            raise ValueError('Path must contain only finite values')
        return path

    def plan_to_targets(self, targets, ik_timeout, stop=None):
        """Return a planned reduced path to an IK solution of targets, from golem_ompl.

        targets: {arm: 4x4 grasp-frame target in the pelvis frame}; ik_timeout: each IK seed's
        budget, s of steady time. update_ik_solver readies the controller for the goal first,
        as for every goal; the request carries the measured state, the start (the command
        seed's IK joints), the clip range, the planner section's speed, waypoint period
        (default the control period) and OMPL budget, and ACCEL_LIMIT. golem_ompl's
        arm_planner_server solves the IK from its seeds and plans to the first converged solution
        it finds a path to; only the targeted arms move. A target out of reach is planned to
        the closest pose the IK reached (PLANNED_APPROXIMATE): planned_errors then holds {arm:
        (m, rad)}, each targeted grasp frame's error from its target where the path ends, and
        is None after any other request. PlannerUnavailableError, before any
        request, when the controller cannot plan; RuntimeError when no seed converges and no
        closest attempt could be planned to ('IK failed to resolve current targets'), when no
        path was found ('Planning failed: ' and the planner's reason), for a refused request or
        a malformed reply, and from PlanClient. stop(), when given, is polled while the request
        waits: a true return abandons it and returns None (PlanClient.call).
        """
        self._check_planning()
        self.update_ik_solver()
        self.planned_errors = None
        response = self.planner.call(self._plan_request(targets, ik_timeout), stop=stop)
        if response is None:
            return None
        Response = PlanArmTrajectory.Response
        if response.outcome == Response.NO_PATH:
            raise RuntimeError(f'Planning failed: {response.message}')
        if response.outcome == Response.PLANNED_APPROXIMATE:
            self.planned_errors = {
                arm: (float(getattr(response, f'{arm}_error_m')),
                      float(getattr(response, f'{arm}_error_rad'))) for arm in targets}
        elif response.outcome != Response.PLANNED:
            raise RuntimeError(response.message)
        names = tuple(response.trajectory.joint_names)
        if names != self._reduced_joints:
            raise RuntimeError(f'the planner returned a path in joints {list(names)}, not in the '
                               f'IK joints {list(self._reduced_joints)}')
        return self._as_reduced_path([point.positions for point in response.trajectory.points])

    @property
    def _reduced_joints(self):
        """Return the IK joints' names in the reduced model's (slot) order."""
        return tuple(name for name, kept in zip(self.profile.body_joints,
                                                self.robot_model.reduced_mask) if kept)

    def _plan_request(self, targets, ik_timeout):
        """Return the PlanArmTrajectory request of a planned goal to targets (plan_to_targets)."""
        request = PlanArmTrajectory.Request()
        body = list(self.profile.body_joints)
        request.measured.header.stamp = self.node.get_clock().now().to_msg()
        request.measured.name = body
        request.measured.position = [float(value) for value in self.robot_model.state['q']]
        start = self._command_seed()[0][self.robot_model.reduced_mask]
        request.start.name = list(self._reduced_joints)
        request.start.position = [float(value) for value in start]
        request.position_lower = [float(value) for value in self._q_clip_limits[:, 0]]
        request.position_upper = [float(value) for value in self._q_clip_limits[:, 1]]
        for arm, target in targets.items():
            stamped = getattr(request, f'{arm}_pose')
            stamped.header.frame_id = 'pelvis'
            position, rotation = target[:3, 3], pin.Quaternion(np.asarray(target[:3, :3]))
            stamped.pose.position.x, stamped.pose.position.y, stamped.pose.position.z = (
                float(value) for value in position)
            stamped.pose.orientation.x, stamped.pose.orientation.y = rotation.x, rotation.y
            stamped.pose.orientation.z, stamped.pose.orientation.w = rotation.z, rotation.w
        planner = self.config['planner']
        request.dt = float(planner.get('dt', self.dt))
        # 0: the planner's own setting, the same controller config's
        request.frame_speed = float(planner.get('moving_speed', 0.0))
        request.max_acceleration = ACCEL_LIMIT
        request.ik_timeout = float(ik_timeout)
        request.plan_timeout = float(planner.get('timeout', 0.0))
        return request

    def execute_path(self, path, stop=None):
        """Command reduced waypoints as positions, one per control period.

        Each waypoint's limits and self-collision are checked first (ValueError). Refused
        (RuntimeError) while the follow gate is shut. stop, when given, is called before each
        waypoint: a true return ends the path there, the last waypoint commanded holding.
        Returns whether every waypoint was commanded.
        """
        if not self.low_cmd_handler.following:
            # SAFETY: absolute waypoints would run ahead of a robot that is not following
            raise RuntimeError("Not executing a path before golem_safety relays the "
                               "controller's commands (follow gate shut)")
        path = self._as_reduced_path(path)
        # The path is time-parameterized at dt by the planner, so it plays back at the control
        # period: each step sleeps the period less the work already done, or the checks and
        # FK would stretch a path past its planned duration
        clock = self.clock
        for q_reduced in path:
            start = clock.now()
            if stop is not None and stop():
                return False
            self.check_state_fresh()
            if not self.robot_model.check_within_limits_reduced(q_reduced):
                raise ValueError('Path waypoint is outside joint limits')
            if not self.robot_model.check_collision_free_reduced(q_reduced):
                raise ValueError('Path waypoint is in self-collision')
            q = np.array(self.robot_model.state['q'], dtype=np.float64)
            q[self.robot_model.reduced_mask] = q_reduced
            self._apply_joint_position(q)
            self.update_robot_model()
            clock.sleep(max(0.0, self.dt - (clock.now() - start)))
        return True

    def add_frame_task(self, task_name: str, frame_name: str, target: np.ndarray):
        """Add a task pulling frame_name to target, a 4x4 placement in the pelvis frame."""
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (4, 4):
            raise ValueError(f'the target of {frame_name} must be a 4x4 transformation, not '
                             f'shape {target.shape}')
        self.ik_solver.add_frame_task(task_name, frame_name, target=pin.SE3(target))

    def frame_pose_error(self, frame_name: str, target: np.ndarray):
        """Return a frame's distance from target (m) and the angle between their rotations (rad).

        target is a 4x4 pose in the pelvis frame. The frame's pose is the IK's own view: the
        reduced model at the measured IK joints, the frozen joints at the angles the last goal
        locked them at.
        """
        pose = self.robot_model.get_frame_transformation_reduced(
            frame_name, self.robot_model.state_reduced['q'])
        target = np.asarray(target, dtype=np.float64)
        distance = float(np.linalg.norm(pose[:3, 3] - target[:3, 3]))
        cosine = (np.trace(target[:3, :3].T @ pose[:3, :3]) - 1.0) / 2.0
        return distance, float(np.arccos(np.clip(cosine, -1.0, 1.0)))

    def clear_frame_tasks(self):
        """Remove every frame task."""
        self.ik_solver.clear_frame_tasks()

    def get_frame_transformation(self, frame_name: str):
        """Return a frame's 4x4 placement in the pelvis frame at the measured state.

        Every body joint is measured and the IMU orientation plays no part: this is the frame
        of the IK's targets. Computed on data of its own, so a call from another thread
        leaves the IK's data alone.
        """
        return self.robot_model.get_frame_transformation_body(frame_name,
                                                              self.robot_model.state['q'])

    def update_robot_model(self):
        """Update the robot model's kinematics from the measured state."""
        self.robot_model.update_kinematics()

    def goto_reduced_configuration(self, q_reduced):
        """Command one IK step toward q_reduced; return its speeds (_step_ik).

        The IK's velocity, rad/s, is commanded within the speed and acceleration limits.
        """
        self.check_state_fresh()
        return self._step_ik(self.ik_solver.goto_reduced_configuration(q_reduced),
                             self.ik_solver.goto_reduced_configuration(q_reduced, capped=False),
                             capped=True)

    def control_step_reduced(self):
        """Command one IK step on every frame task; return its speeds (_step_ik).

        The IK's velocity, rad/s, is commanded within the speed and acceleration limits.
        """
        self.check_state_fresh()
        vel = self.ik_solver.ik_step_reduced()
        return self._step_ik(vel, vel)

    def _step_ik(self, vel_ik, vel_free, capped=False):
        """Command the IK's body joint velocity vel_ik (rad/s) within the limits; return speeds.

        vel_free is the same step without the start-up moves' JOINT_SPEED_CAP (ik_solver): the
        distance left. capped: vel_ik is a start-up move's step, under the cap, and the cap
        holds through the acceleration limit. The step is limited to the speed limits
        (_limit_joint_vel), then to the acceleration limit (_limit_joint_acc), then to the speed
        limits again, which win over the acceleration limit. Returns per body joint the larger
        of the IK's and the commanded speed, rad/s: the IK has converged when every one is under
        threshold_ik, so a step the limits hold back, or a joint still moving, does not read as
        converged.
        """
        vel = self._limit_joint_vel(self._limit_joint_acc(self._limit_joint_vel(vel_ik),
                                                          vel_free, capped))
        self._apply_velocity_command(vel)
        return np.maximum(np.abs(vel_ik), np.abs(vel))

    def init_steady_state(self):
        """Hold the last command with integral control from the next steady_state_step.

        The integration resumes from the current torque bias, so the hand-off from a move to
        a hold is continuous. A lead-limited joint is held toward the position its last command
        asked for, cut again every tick (steady_state_step), so it reaches it once its anchor
        lets it; while the follow gate is shut, every joint holds the gated command.
        """
        limits = self.config['limits']
        count = self.robot_model.num_motor
        target = self.low_cmd_handler.q_cmd.astype(np.float64)
        if self.low_cmd_handler.following and self._asked is not None and self._lead:
            ids = sorted(self._lead)
            target[ids] = self._asked[ids]
        self._steady = {
            # rad per body joint: the position the hold holds toward, and its command this
            # tick, the target cut by _lead_limited
            'target': target,
            'q': self._lead_limited(target),
            'dq': np.zeros(count),
            'ki': np.asarray(self.config['gains']['ki'], dtype=np.float64),
            # SAFETY: the integral range (limits.integral, within the torque clip): the bias a
            # hold may build, however long it presses on what holds the arm
            'tau_bias_limit': np.asarray(limits['integral_limits'], dtype=np.float64),
            # s per joint: the back-calculation's tracking time (_tracking_time), set below
            'q_clip_limits': np.asarray(limits['q_clip_limits'], dtype=np.float64),
            # the blocked-joint gate's references: the bias at the hold's start, the lowest and
            # highest measured q since, each joint's robot time at rest since (nan: moving),
            # and the joints blocked
            'bias_start': self._tau_bias.copy(),
            'q_low': np.asarray(self.robot_model.state['q'], dtype=np.float64).copy(),
            'q_high': np.asarray(self.robot_model.state['q'], dtype=np.float64).copy(),
            'rest_since': np.full(count, np.nan),
            'blocked': np.zeros(count, dtype=bool),
        }
        self._steady['t_track'] = self._tracking_time()
        self.steady_state_limited_joints = []

    def _steady_state_limited_joints(self, q_state, tau_bias_increment, threshold):
        """Return (joint, q, limit) for each upper joint the integral term pushes into a limit.

        A joint counts within threshold (rad) of its position clip limit.
        """
        limits = self._steady['q_clip_limits']
        limited = []
        for i in self.upper_ids:
            low, high = limits[i]
            if q_state[i] >= high - threshold and tau_bias_increment[i] > 0.0:
                limited.append((self.profile.body_joints[i], float(q_state[i]), float(high)))
            elif q_state[i] <= low + threshold and tau_bias_increment[i] < 0.0:
                limited.append((self.profile.body_joints[i], float(q_state[i]), float(low)))
        return limited

    def _blocked_in_hold(self, q_state, dq_state):
        """Return the joints the hold finds blocked, newly blocked ones included (bool per joint).

        A joint is never blocked while its bias change holds it off a clip limit it is within
        BLOCK_CLIP_BAND of (_holds_off_a_clip). Otherwise it is blocked once the hold's bias
        change on it, over kp, exceeds BLOCK_BIAS while
        it has moved less than BLOCK_MOVE_RATIO of that change along it from the farthest it got
        the other way since the hold began (so a joint still settling at the hold's start
        counts from where it settled), and
        it has rested (|dq| < BLOCK_REST_SPEED) for BLOCK_REST_TIME of robot time. It stays
        blocked until the hold ends; each newly blocked joint's starting bias is kept for the
        next goal's release (_release_blocked_bias).
        """
        steady = self._steady
        now = self.clock.now()
        resting = np.abs(dq_state) < BLOCK_REST_SPEED
        steady['rest_since'][~resting] = np.nan
        steady['rest_since'][resting & np.isnan(steady['rest_since'])] = now
        rested = (now - np.nan_to_num(steady['rest_since'], nan=np.inf)) >= BLOCK_REST_TIME
        kp = np.where(self._kp > 0.0, self._kp, np.inf)
        pushed = (self._tau_bias - steady['bias_start']) / kp
        steady['q_low'] = np.minimum(steady['q_low'], q_state)
        steady['q_high'] = np.maximum(steady['q_high'], q_state)
        moved = np.where(pushed > 0.0, q_state - steady['q_low'], steady['q_high'] - q_state)
        newly = (~steady['blocked'] & rested & (np.abs(pushed) > BLOCK_BIAS)
                 & (moved < BLOCK_MOVE_RATIO * np.abs(pushed))
                 & ~self._holds_off_a_clip(q_state, pushed))
        if newly.any():
            joints = np.nonzero(newly)[0]
            for joint in joints:
                self._blocked_release[int(joint)] = float(steady['bias_start'][joint])
                sign = 1.0 if pushed[joint] > 0.0 else -1.0
                anchor = float(q_state[joint])
                # SAFETY: flagged again the same way, the joint keeps its anchor if that is
                # further: a joint sagging under a load would otherwise move its anchor down by
                # every hold
                kept = self._lead.get(int(joint))
                if kept is not None and kept[0] == sign:
                    anchor = sign * max(sign * anchor, sign * kept[1])
                self._lead[int(joint)] = self._lead_next[int(joint)] = (sign, anchor)
            # SAFETY: the hold presses no further than BLOCK_LEAD past the joint's anchor
            steady['q'] = self._lead_limited(steady['target'])
            steady['blocked'] |= newly
            self._logger.info('The hold is blocked on ' + ', '.join(
                f'{self.profile.body_joints[joint]} (bias {pushed[joint] * 1e3:+.1f} mrad over '
                f'kp, moved {moved[joint] * 1e3:+.1f} mrad)' for joint in joints)
                + '; their bias stops integrating')
        return steady['blocked']

    def _advance_anchors(self):
        """Move each lead-limited joint's anchor to its measured position if that is further.

        Further means in the direction its blocked hold pushed it, so an anchor never moves
        back: a joint sagging against its push leaves it where it was.
        """
        measured = np.asarray(self.robot_model.state['q'], dtype=np.float64)
        for joint, (sign, anchor) in self._lead.items():
            q = float(measured[joint])
            if np.isfinite(q) and sign * (q - anchor) > 0.0:
                self._lead[joint] = (sign, q)
                if self._lead_next.get(joint, (None,))[0] == sign:
                    self._lead_next[joint] = (sign, q)

    def _lead_limited(self, q):
        """Return body command q with each lead-limited joint cut to BLOCK_LEAD past its anchor.

        The anchors are first moved on to the measured state (_advance_anchors). Only the
        direction its blocked hold pushed it is cut, and the result stays inside the clip
        range.
        """
        if not self._lead:
            return q
        self._advance_anchors()
        q = np.array(q, dtype=np.float64)
        low, high = self._q_clip_limits[:, 0], self._q_clip_limits[:, 1]
        for joint, (sign, anchor) in self._lead.items():
            limit = anchor + sign * BLOCK_LEAD
            if sign * (q[joint] - limit) > 0.0:
                q[joint] = min(max(limit, low[joint]), high[joint])
        return q

    def _tracking_time(self):
        """Return each joint's back-calculation tracking time (s): sqrt(Ti Td) = sqrt(kd / ki).

        Ti = kp / ki is the integral's time and Td = kd / kp the derivative's, the usual choice
        between them (Astrom and Hagglund): the bleed is about as fast as the PD answers and
        faster than the integral winds. A joint without ki (no integral) gets infinity.
        """
        ki = np.asarray(self.config['gains']['ki'], dtype=np.float64)
        kd = np.asarray(self.config['gains']['kd'], dtype=np.float64)
        with np.errstate(divide='ignore'):
            return np.where(ki > 0.0, np.sqrt(kd / np.where(ki > 0.0, ki, 1.0)), np.inf)

    def _motor_torque(self, q_cmd, q_state, dq_state):
        """Return the torque (N*m per body joint) the motors are asked for: kp e - kd dq + tau_ff.

        tau_ff is the hold's feed-forward, the gravity torque at q_state plus the bias.
        """
        kd = np.asarray(self.config['gains']['kd'], dtype=np.float64)
        tau_ff = self.robot_model.dynamics.get_gravity_compensation(q_state) + self._tau_bias
        return (self._kp * (np.asarray(q_cmd, dtype=np.float64) - q_state) - kd * dq_state
                + tau_ff)

    def _holds_off_a_clip(self, q, push):
        """Return, per joint, whether a bias change push holds q (rad) off a clip limit.

        True where q is within BLOCK_CLIP_BAND of, or past, the clip limit push points away
        from; only push's sign counts (N*m or rad).
        """
        low, high = self._q_clip_limits[:, 0], self._q_clip_limits[:, 1]
        return (((push > 0.0) & (q - low < BLOCK_CLIP_BAND))
                | ((push < 0.0) & (high - q < BLOCK_CLIP_BAND)))

    def steady_state_step(self, threshold=1e-3):
        """Command one integral-control tick of the hold; return whether it has converged.

        Converged: every upper joint within threshold (rad) of its held target. The command is
        the target cut by _lead_limited, again every tick, so a lead-limited joint closes in on
        its target as fast as its anchor moves on, and the integral, the motor torque and the
        bias bound all count from the cut command. A hold pinned
        against a joint position limit cannot converge: the integral term is frozen,
        steady_state_limited_joints names the joints, and this returns False. With
        bias_joints set, only those joints' bias integrates, and no joint's grows while its
        motor is saturated the same way (saturated_increment: the PD plus the feed-forward at
        or past the motors' torque limit, tau_limit), while a saturated motor's bias bleeds back by
        the excess over its tracking time (back_calculation). A joint the hold finds blocked
        (_blocked_in_hold) stops integrating, and stays as it is, unconverged, not pinned: the
        goal runs to its timeout or its caller's cancel. Each joint's bias is then bounded
        toward its clip limits (_bound_bias), so a joint whose bias stops at the bound short
        of its clip holds there, unconverged and not pinned: the goal runs to its timeout or
        its caller's cancel (golem_skills' stable-stop).
        """
        self.check_state_fresh()
        if self._steady is None:
            self.init_steady_state()
        steady = self._steady
        # SAFETY: the hold presses a lead-limited joint no further than BLOCK_LEAD past its anchor
        steady['q'] = self._lead_limited(steady['target'])
        q_state = np.asarray(self.robot_model.state['q'], dtype=np.float64)
        tau_bias_increment = steady['ki'] * (steady['q'] - q_state) * self.dt
        if self.bias_joints is not None:
            kept = np.ones(self.robot_model.num_motor, dtype=bool)
            kept[self.bias_joints] = False
            tau_bias_increment[kept] = 0.0
        self.steady_state_limited_joints = self._steady_state_limited_joints(
            q_state, tau_bias_increment, threshold)
        # the pinned test above sees the increment before the blocked joints' is dropped
        dq_state = np.asarray(self.robot_model.state['dq'], dtype=np.float64)
        blocked = self._blocked_in_hold(q_state, dq_state)
        # SAFETY: a blocked joint pushed into the band of a clip it was not near when it blocked
        # integrates away from that clip again
        frozen = blocked & ~self._holds_off_a_clip(q_state, tau_bias_increment)
        tau_bias_increment[frozen] = 0.0
        # SAFETY: no integral growth into a saturated motor (saturated_increment), and the
        # bias a saturated motor carries bleeds off (back_calculation, the bias joints only)
        tau_motor = self._motor_torque(steady['q'], q_state, dq_state)
        tau_bias_increment = saturated_increment(tau_bias_increment, tau_motor, self._tau_limit)
        bleed = back_calculation(tau_motor, self._tau_limit, steady['t_track'], self.dt)
        if self.bias_joints is not None:
            kept = np.ones(self.robot_model.num_motor, dtype=bool)
            kept[self.bias_joints] = False
            bleed[kept] = 0.0
        tau_bias_increment = tau_bias_increment + bleed
        if not self.steady_state_limited_joints:
            self._tau_bias = np.clip(self._tau_bias + tau_bias_increment,
                                     -steady['tau_bias_limit'], steady['tau_bias_limit'])
        self._bound_bias(steady['q'])
        tau = self.robot_model.dynamics.get_gravity_compensation(q_state) + self._tau_bias
        self._command(steady['q'], steady['dq'], tau)
        self.update_robot_model()
        if self.steady_state_limited_joints:
            return False
        q_error = self._steady['target'] - self.robot_model.state['q']
        return bool(np.max(np.abs(q_error[self.upper_ids])) < threshold)

    def _limit_joint_vel(self, vel):
        """Return vel with each arm scaled under dq_lim, v_lim and w_lim.

        Each arm's joints are scaled together, so its direction is kept; the other joints
        pass through.
        """
        dynamics = self.robot_model.dynamics
        vel_scaled = np.array(vel, dtype=np.float64)
        for frame, arm in ((self.left_ee_name, self.robot_model.left_arm_index),
                           (self.right_ee_name, self.robot_model.right_arm_index)):
            twist = dynamics.compute_frame_twist(frame, vel)
            scaler = min([
                1.0,
                np.min(self.dq_lim / (np.abs(vel[arm]) + 1e-6)),
                self.v_lim / (np.linalg.norm(twist[:3]) + 1e-6),
                self.w_lim / (np.linalg.norm(twist[3:]) + 1e-6),
            ])
            vel_scaled[arm] = scaler * vel[arm]
        return vel_scaled

    def _limit_joint_acc(self, vel, vel_ik, capped=False):
        """Return vel within ACCEL_LIMIT of the last IK step, braking into the IK's goal.

        vel: the step's body joint velocity within the speed limits, rad/s; vel_ik: the IK's
        velocity without JOINT_SPEED_CAP or the speed limits, whose step is the distance left
        to the goal. The IK joints take the step nearest vel's that changes each joint's step
        by at most ACCEL_LIMIT * dt^2 from its last and lets it stop within its distance left
        (step_bounds), and that keeps the IK's position-limit brake, velocity limits (capped,
        also JOINT_SPEED_CAP) and self-collision barrier (IKSolver.limited_step); where those
        need a harder change, the step keeps them and leaves the acceleration limit by the
        least it can. When the QP solver finds no step, each arm's step is scaled along vel's
        instead (accel_scale), the IK's limits winning. The other joints pass through.
        """
        dt = self.dt
        change = ACCEL_LIMIT * dt * dt
        mask = self.robot_model.reduced_mask
        vel = np.array(vel, dtype=np.float64)
        step, remaining = vel[mask] * dt, np.asarray(vel_ik, dtype=np.float64)[mask] * dt
        low, high = step_bounds(remaining, self._last_step[mask], change)
        limited = None
        if np.all(low <= high):
            limited = self.ik_solver.limited_step(step, low, high, capped)
        if limited is not None:
            vel[mask] = limited / dt
            return vel
        for arm in (self.robot_model.left_arm_index, self.robot_model.right_arm_index):
            vel[arm] *= accel_scale(vel[arm] * dt, np.asarray(vel_ik)[arm] * dt,
                                    self._last_step[arm], change)
        return vel

    def _bound_bias(self, q):
        """Bound each joint's torque bias toward its clip limits for the command q (rad).

        SAFETY: a joint's bias toward a clip limit is at most kp times q's distance inside
        that limit plus BIAS_PAST_CLIP, so the bias alone holds the joint no further than
        BIAS_PAST_CLIP past the clip, whatever bias a hold integrated or a move carried in.
        q is per body joint, taken as the command carries it: clipped, the held joints at
        their hold angles.
        """
        low, high = self._q_clip_limits[:, 0], self._q_clip_limits[:, 1]
        q = np.clip(np.asarray(q, dtype=np.float64), low, high)
        q[self._held_ids] = self.low_cmd_handler.hold
        self._tau_bias = np.clip(self._tau_bias,
                                 -self._kp * (q - low + BIAS_PAST_CLIP),
                                 self._kp * (high - q + BIAS_PAST_CLIP))

    def _apply_joint_position(self, q):
        """Command q with dq 0 and the gravity torque plus the bias, which fades by one step.

        q is kept as asked (the next hold's target), then lead-limited (_lead_limited), then
        the bias bounded for it (_bound_bias). Only the bias_joints' bias fades, when the goal
        names them.
        """
        self._asked = np.array(q, dtype=np.float64)
        q = self._lead_limited(q)
        self._bound_bias(q)
        tau = self.robot_model.dynamics.get_gravity_compensation(self.robot_model.state['q'])
        tau = tau + self._tau_bias
        if self.bias_joints is None:
            self._tau_bias *= self._tau_bias_decay
        else:
            self._tau_bias[self.bias_joints] *= self._tau_bias_decay
        self._command(q, np.zeros(self.robot_model.num_motor), tau)

    def _apply_velocity_command(self, vel):
        """Integrate vel into the IK, command the result, and return vel.

        The step the IK took (clamped into the position limits) is the next step's last step,
        unless the follow gate held the command back.
        """
        q_before = self.ik_solver.q
        self.ik_solver.integrate(vel)
        step = self.ik_solver.q - q_before
        self._apply_joint_position(self.ik_solver.q)
        if self.low_cmd_handler.following:
            self._last_step = step
        self.update_robot_model()
        return vel

    def _command(self, q, dq, tau):
        """Send q, dq and tau to the handler, then sync the IK to what the gate let through.

        The last IK step is 0 after it (_apply_velocity_command sets it after its command).
        """
        self.low_cmd_handler.set_joint_commands(q, dq, tau)
        self._last_step = np.zeros(self.robot_model.num_motor)
        self._sync_to_command()

    def _sync_to_command(self):
        """Restart the IK and the hold target from the gated command until golem_safety relays.

        So none of them runs ahead of the robot while the follow gate is shut (the held
        joints' hold restarts in the handler); once it is open, nothing is synced.
        """
        if self.low_cmd_handler.following:
            return
        q_cmd = self.low_cmd_handler.q_cmd.astype(np.float64)
        self.ik_solver.configuration.update(q_cmd)
        self.ik_solver.configuration_reduced.update(q_cmd[self.robot_model.reduced_mask])
        if self._steady is not None:
            self._steady['q'] = q_cmd
            self._steady['target'] = q_cmd.copy()

    def shutdown(self):
        """Send the shutdown command and stop publishing, then stop planning and the state.

        SAFETY: the shutdown command (LowCmdHandler.shutdown) goes first; publishing stops
        before the state source is detached, since a detached source would leave the follow
        gate nothing to hold the commands near. A plan request waiting for its reply ends
        ('planner shut down'), and the state source is stopped, even when an earlier step
        raises; the error propagates.
        Then the robot clock closes, after the publisher has stopped: a goal waiting on a
        stopped /clock ends with an error instead of waiting for ever. Calling it again does
        nothing more.
        """
        try:
            if self.low_cmd_handler is not None:
                self.low_cmd_handler.shutdown()
        finally:
            try:
                if self.planner is not None:
                    self.planner.shutdown()
            finally:
                try:
                    self.robot_model.shutdown()
                finally:
                    self.clock.close()
