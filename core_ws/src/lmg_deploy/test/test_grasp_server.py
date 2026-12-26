"""Test /grasp_frame_target's server and the grasp-frame pose topics against a stand-in controller, over ROS.

    ROS_DOMAIN_ID=<not 0> python -m pytest test/test_grasp_server.py

GraspGoalServer runs on a node of its own as marl_deploy_node runs it; the test plays the control tick (step() with
its own robot time) on the H1-2 kinematics, and a client sends goals. The test publishes on the DDS domain, so it is
skipped on domain 0 (the real robots' bus).
"""

import os
import threading
import time

import numpy as np
import pytest
import rclpy
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from tf2_ros import StaticTransformBroadcaster

from lmg_deploy import rotations as R
from lmg_deploy.goal_planner import REFUSED_RETRY, GoalRefused, Motion
from lmg_deploy.grasp_goal import GRASP_FRAMES
from lmg_deploy.grasp_server import GOALS_IN_FLIGHT, GraspGoalServer
from lmg_deploy.kinematics import ArmKinematics
from shipped_policy import URDF, shipped_cfg

Result = GraspFrameTarget.Result  # the outcome constants
TOLERANCE = {"tolerance_m": 0.01, "tolerance_rad": 0.1, "settle_s": 0.2, "default_timeout_s": 1.0}
DT = 0.01   # s of the test's robot time per tick


class StandInController:
    """Record the arm goals and holds the server asks for, as MarlController's interface takes them."""

    def __init__(self):
        """Start with no command."""
        self.believed = np.zeros((2, 7))
        self.goals, self.holds, self.motions = [], [], []
        self.ik_q, self.last_state = np.zeros(15), None

    def observed_command(self):
        """Return no velocity command: the robot stands."""
        return np.zeros(3)

    def stance_frame(self, state):
        """Return the stance frame at the pelvis."""
        return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])

    def request_motion(self, poses, arms, path, dt, center_torso=True):
        """Record a checked motion and command the targeted arms' poses."""
        self.motions.append((np.array(path), dt))
        self.center_torso = center_torso
        for arm in arms:
            self.believed[arm] = poses[arm]

    def request_arm_goal(self, poses, arms=None):
        """Record a goal, its wrist poses and its arms, and command the targeted arms' poses."""
        self.goals.append((np.array(poses), list(arms)))
        for arm in arms:
            self.believed[arm] = poses[arm]

    def hold_joints(self, q, arms=None):
        """Record a hold: the measured joints and the arms that stop there."""
        self.holds.append((np.array(q), arms))


class Rig:
    """Hold a control node with the server, a client node, the kinematics and the test's robot time."""

    def __init__(self, ready=lambda: None, planner=None):
        """Start both nodes; the client node spins on its own thread, the server on its."""
        rclpy.init()
        cfg = shipped_cfg()
        names = cfg["joint_names"]
        self.kin = ArmKinematics(URDF, names, cfg["arms"]["ee_frames"], [names[13:20], names[20:]],
                                 extra_frames=list(GRASP_FRAMES))
        self.q = np.array(cfg["default_joint_pos"], dtype=np.float64)
        self.kin.update(self.q)
        self.node = rclpy.create_node("grasp_server_test_control")
        self.server = GraspGoalServer(self.node, self.kin, ready=ready, planner=planner, **TOLERANCE)
        self.ctrl = StandInController()
        self.client_node = rclpy.create_node("grasp_server_test_client")
        self.client = ActionClient(self.client_node, GraspFrameTarget, "/grasp_frame_target")
        self.poses = {}
        for arm, topic in enumerate(("/left_grasp_frame_pose", "/right_grasp_frame_pose")):
            self.client_node.create_subscription(PoseStamped, topic,
                                                 lambda msg, arm=arm: self.poses.__setitem__(arm, msg), 10)
        self.tf = StaticTransformBroadcaster(self.client_node)
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.client_node)
        self.executor.add_node(self.node)
        self.spinner = threading.Thread(target=self.executor.spin, daemon=True)
        self.spinner.start()
        self.now = 100.0
        assert self.client.wait_for_server(timeout_sec=10.0)

    def grasp_pose(self, arm):
        """Return the arm's grasp-frame pose (position, quaternion wxyz) at the rig's joints."""
        return self.kin.frame_poses(self.q, list(GRASP_FRAMES))[arm]

    def send(self, targets, frame_id="pelvis", timeout=0.0, feedback=None, plan=False):
        """Send a goal {arm: (position, quaternion wxyz)}; return its goal handle."""
        goal = GraspFrameTarget.Goal(plan=plan)
        for arm, (pos, quat) in targets.items():
            stamped = goal.left if arm == 0 else goal.right
            stamped.header.frame_id = frame_id
            stamped.pose.position.x, stamped.pose.position.y, stamped.pose.position.z = (float(v) for v in pos)
            o = stamped.pose.orientation
            o.x, o.y, o.z, o.w = (float(v) for v in R.wxyz_to_xyzw(quat))
        goal.timeout.sec, goal.timeout.nanosec = int(timeout), int(round((timeout % 1.0) * 1e9))
        future = self.client.send_goal_async(goal, feedback_callback=feedback)
        assert self._wait(future.done, 10.0)
        handle = future.result()
        assert handle.accepted
        return handle

    def tick(self, seconds, until=lambda: False):
        """Tick the server for seconds of robot time (real-time paced), stopping early once until()."""
        for _ in range(int(round(seconds / DT))):
            if until():
                return
            self.server.step(self.now, self.ctrl, self.q)
            self.now += DT
            time.sleep(DT)

    def run(self, handle, seconds):
        """Tick the server for up to seconds of robot time, until the goal ends; return its result."""
        result = handle.get_result_async()
        self.tick(seconds, until=result.done)
        assert self._wait(result.done, 5.0)
        return result.result()

    @staticmethod
    def _wait(cond, seconds):
        """Wait up to seconds (wall) for cond()."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and not cond():
            time.sleep(0.01)
        return cond()

    def close(self):
        """Stop the server and both nodes and shut rclpy down."""
        self.server.shutdown()
        self.executor.shutdown()
        self.client_node.destroy_node()
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def rig():
    """Yield a Rig, skipped on domain 0 (the real robots' bus)."""
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        pytest.skip("publishes on ROS: set ROS_DOMAIN_ID to a non-zero domain")
    r = Rig()
    try:
        yield r
    finally:
        r.close()


def test_a_goal_on_the_grasp_frame_succeeds_after_the_settle_and_sends_its_wrist_goal(rig):
    """A one-arm goal sends the wrist goal that puts the grasp frame on the target for that arm alone, publishes its
    errors (0 for the other arm) and succeeds once within the tolerance for settle_s."""
    pos, quat = rig.grasp_pose(0)
    feedback = []
    handle = rig.send({0: (pos, quat)}, feedback=lambda m: feedback.append(m.feedback))
    wrapped = rig.run(handle, 2.0)
    assert wrapped.status == 4 and wrapped.result.success, wrapped.result.message   # SUCCEEDED
    assert wrapped.result.outcome == Result.REACHED
    assert wrapped.result.message.startswith("reached")
    poses, arms = rig.ctrl.goals[0]
    assert arms == [0]
    np.testing.assert_allclose(rig.server.frames.grasp_pose(0, poses[0, :3], poses[0, 3:])[0], pos, atol=1e-9)
    assert feedback and feedback[-1].left_error_m < 1e-6 and feedback[-1].right_error_m == 0.0
    assert rig.ctrl.holds == []


def test_a_goal_off_reach_times_out_and_holds_the_measured_joints(rig):
    """A target the arm does not reach aborts at the timeout (robot time) and stops the upper body where it is."""
    pos, quat = rig.grasp_pose(1)
    start = rig.now
    wrapped = rig.run(rig.send({1: (pos + [0.1, 0.0, 0.0], quat)}, timeout=0.5), 2.0)
    assert wrapped.status == 6 and "timed out after 0.5 s" in wrapped.result.message   # ABORTED
    assert wrapped.result.outcome == Result.NOT_REACHED and not wrapped.result.success
    assert rig.now - start == pytest.approx(0.5, abs=2 * DT)
    ((held, arms),) = rig.ctrl.holds
    np.testing.assert_array_equal(held, rig.q)
    assert arms == [1]


def test_a_cancel_holds_the_measured_joints(rig):
    """A cancel mid-goal ends it canceled and stops the upper body where it is."""
    pos, quat = rig.grasp_pose(0)
    handle = rig.send({0: (pos + [0.1, 0.0, 0.0], quat), 1: rig.grasp_pose(1)}, timeout=5.0)
    rig.tick(0.2)
    handle.cancel_goal_async()
    wrapped = rig.run(handle, 1.0)
    assert wrapped.status == 5 and "canceled" in wrapped.result.message   # CANCELED
    assert wrapped.result.outcome == Result.CANCELED and not wrapped.result.success
    ((held, arms),) = rig.ctrl.holds
    np.testing.assert_array_equal(held, rig.q)
    assert arms == [0, 1]


def test_a_world_frame_target_is_resolved_through_tf_and_a_missing_frame_aborts(rig):
    """A target in another frame is taken into the pelvis frame through TF when the goal starts; a frame TF does not
    have aborts the goal, naming it, and moves nothing."""
    pos, quat = rig.grasp_pose(0)
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = "pelvis", "test_world"
    t.transform.translation.x, t.transform.rotation.z, t.transform.rotation.w = 0.5, np.sin(0.2), np.cos(0.2)
    rig.tf.sendTransform(t)
    q_pw = np.array([np.cos(0.2), 0.0, 0.0, np.sin(0.2)])
    world_pos = R.quat_apply(R.quat_conjugate(q_pw), pos - np.array([0.5, 0.0, 0.0]))
    world_quat = R.quat_mul(R.quat_conjugate(q_pw), quat)
    wrapped = rig.run(rig.send({0: (world_pos, world_quat)}, frame_id="test_world"), 2.0)
    assert wrapped.status == 4, wrapped.result.message
    wrapped = rig.run(rig.send({0: (pos, quat)}, frame_id="nowhere"), 2.0)
    assert wrapped.status == 6 and "nowhere" in wrapped.result.message
    assert wrapped.result.outcome == Result.FAILED
    assert len(rig.ctrl.goals) == 1


def test_a_queued_goal_canceled_before_it_starts_ends_canceled(rig):
    """A goal canceled while another runs ends CANCELED without moving its arm."""
    pos, quat = rig.grasp_pose(0)
    first = rig.send({0: (pos + [0.1, 0.0, 0.0], quat)}, timeout=5.0)
    second = rig.send({1: rig.grasp_pose(1)}, timeout=5.0)
    rig.tick(0.1)
    second.cancel_goal_async()
    wrapped = rig.run(second, 1.0)
    assert wrapped.status == 5 and wrapped.result.outcome == Result.CANCELED   # CANCELED
    assert wrapped.result.message.startswith("canceled before it started")
    assert [arms for _, arms in rig.ctrl.goals] == [[0]]
    rig.server.abort_all("test over")
    rig.run(first, 0.1)


def test_with_a_full_queue_a_further_goal_is_refused_and_every_cancel_is_taken(rig):
    """SAFETY: however many goals are sent, the cancels of those that run or wait end them within a moment; a goal too
    many ends FAILED with the reason and moves nothing, and once the others have ended a new one runs."""
    pos, quat = rig.grasp_pose(0)
    sent = [rig.send({0: (pos + [0.1, 0.0, 0.0], quat)}, timeout=30.0) for _ in range(GOALS_IN_FLIGHT)]
    rig.tick(0.1)
    for _ in range(3):
        wrapped = rig.run(rig.send({1: rig.grasp_pose(1)}), 1.0)
        assert wrapped.status == 6 and wrapped.result.outcome == Result.FAILED
        assert "already run or wait" in wrapped.result.message
    ends = [handle.get_result_async() for handle in sent]
    for handle in reversed(sent):
        handle.cancel_goal_async()
    rig.tick(1.0, until=lambda: all(end.done() for end in ends))
    assert [end.result().result.outcome for end in ends if end.done()] == [Result.CANCELED] * GOALS_IN_FLIGHT
    assert [arms for _, arms in rig.ctrl.goals] == [[0]]
    assert rig.run(rig.send({1: rig.grasp_pose(1)}), 2.0).result.outcome == Result.REACHED


def test_goals_run_one_at_a_time_in_order(rig):
    """A goal sent while another runs waits for it; abort_all ends both."""
    pos, quat = rig.grasp_pose(0)
    first = rig.send({0: (pos + [0.1, 0.0, 0.0], quat)}, timeout=5.0)
    second = rig.send({1: rig.grasp_pose(1)}, timeout=5.0)
    rig.tick(0.1)
    assert [arms for _, arms in rig.ctrl.goals] == [[0]]
    rig.server.abort_all("test fault")
    for handle in (first, second):
        wrapped = rig.run(handle, 0.1)
        assert wrapped.status == 6 and wrapped.result.message == "test fault"
        assert wrapped.result.outcome == Result.FAILED


def test_the_grasp_frame_poses_are_published_in_the_pelvis_frame(rig):
    """publish_poses() sends each grasp frame's pose at the joints, frame pelvis."""
    rig.server.publish_poses(rig.q, rig.node.get_clock().now().to_msg())
    assert rig._wait(lambda: len(rig.poses) == 2, 5.0)
    for arm in range(2):
        msg = rig.poses[arm]
        assert msg.header.frame_id == "pelvis"
        pos, quat = rig.grasp_pose(arm)
        p, o = msg.pose.position, msg.pose.orientation
        np.testing.assert_allclose([p.x, p.y, p.z], pos, atol=1e-12)
        np.testing.assert_allclose([o.w, o.x, o.y, o.z], quat, atol=1e-12)


def test_the_stance_frame_is_broadcast_as_a_child_of_the_pelvis(rig):
    """publish_stance() broadcasts pelvis -> stance at the pose given, and a target in the stance frame is taken
    into the pelvis frame through it while it is broadcast."""
    from tf2_msgs.msg import TFMessage
    heard = []
    rig.client_node.create_subscription(TFMessage, "/tf", lambda m: heard.extend(m.transforms), 10)
    stance_pos, stance_quat = np.array([0.02, -0.01, 0.15]), np.array([np.cos(0.05), 0.0, np.sin(0.05), 0.0])

    def broadcast():
        rig.server.publish_stance(stance_pos, stance_quat, rig.node.get_clock().now().to_msg())
        return any(t.child_frame_id == "stance" for t in heard)

    assert rig._wait(broadcast, 5.0)
    msg = [t for t in heard if t.child_frame_id == "stance"][-1]
    assert msg.header.frame_id == "pelvis"
    t, r = msg.transform.translation, msg.transform.rotation
    np.testing.assert_allclose([t.x, t.y, t.z], stance_pos, atol=1e-12)
    np.testing.assert_allclose([r.w, r.x, r.y, r.z], stance_quat, atol=1e-12)
    # the grasp frame's pose, given in the stance frame, starts the same pelvis-frame goal
    pos, quat = rig.grasp_pose(0)
    in_stance = (R.quat_apply(R.quat_conjugate(stance_quat), pos - stance_pos),
                 R.quat_mul(R.quat_conjugate(stance_quat), quat))
    stop = threading.Event()

    def keep_broadcasting():
        while not stop.wait(0.02):
            broadcast()

    thread = threading.Thread(target=keep_broadcasting, daemon=True)
    thread.start()
    try:
        wrapped = rig.run(rig.send({0: in_stance}, frame_id="stance"), 2.0)
    finally:
        stop.set()
        thread.join()
    assert wrapped.status == 4, wrapped.result.message
    poses, _ = rig.ctrl.goals[0]
    np.testing.assert_allclose(rig.server.frames.grasp_pose(0, poses[0, :3], poses[0, 3:])[0], pos, atol=1e-6)


def test_a_goal_the_node_refuses_aborts_with_its_reason():
    """While ready() gives a reason (the node not engaged), a goal aborts with it and moves nothing."""
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        pytest.skip("publishes on ROS: set ROS_DOMAIN_ID to a non-zero domain")
    rig = Rig(ready=lambda: "the policy is not engaged yet")
    try:
        wrapped = rig.run(rig.send({0: rig.grasp_pose(0)}), 1.0)
        assert wrapped.status == 6 and wrapped.result.message == "the policy is not engaged yet"
        assert wrapped.result.outcome == Result.FAILED
        assert rig.ctrl.goals == []
    finally:
        rig.close()


def test_a_goal_waits_while_the_arms_are_being_stopped(rig):
    """While may_start is False a queued goal moves nothing and stays pending; then it starts."""
    handle = rig.send({0: rig.grasp_pose(0)})
    result = handle.get_result_async()
    for _ in range(10):
        rig.server.step(rig.now, rig.ctrl, rig.q, may_start=False)
        rig.now += DT
        time.sleep(DT)
    assert rig.server.busy and rig.ctrl.goals == [] and not result.done()
    rig.tick(1.0, until=lambda: bool(rig.ctrl.goals))
    assert len(rig.ctrl.goals) == 1


class StandInPlanner:
    """Answer as GoalPlanner: a motion to one joint pose, or a refusal, after a delay."""

    def __init__(self, refusal=None, delay=0.0):
        """refusal: the reason every goal is refused for, or None."""
        self.refusal, self.delay, self.asked, self.untils = refusal, delay, [], []
        self.starts, self.aims = [], None   # each request's snapshot joints; Motion.aims of the answers

    def motion(self, poses, snapshot, planned, until, ended):
        """Record the request and answer it."""
        self.asked.append(planned)
        self.untils.append(until)
        self.starts.append(snapshot.joints.copy())
        time.sleep(self.delay)
        if self.refusal:
            raise GoalRefused(self.refusal)
        return Motion(np.stack([snapshot.joints, np.full(15, 0.3)]), 0.0, self.aims)


@pytest.fixture
def planned_rig(request):
    """Return a Rig whose goals go through the StandInPlanner given as the fixture's parameter."""
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0"):
        pytest.skip("publishes on ROS: set ROS_DOMAIN_ID to a non-zero domain")
    rig = Rig(planner=StandInPlanner(**request.param))
    rig.planner = rig.server._planner
    yield rig
    rig.close()


@pytest.mark.parametrize("planned_rig", [{}], indirect=True)
@pytest.mark.parametrize("plan", [True, False])
def test_a_goal_runs_the_motion_the_planner_checked(planned_rig, plan):
    """The arms get the planner's motion, asked for with the goal's plan flag, and never an unchecked goal."""
    result = planned_rig.run(planned_rig.send({0: planned_rig.grasp_pose(0)}, plan=plan), 3.0)
    assert result.result.outcome == Result.REACHED
    assert planned_rig.planner.asked == [plan]
    assert len(planned_rig.ctrl.motions) == 1 and planned_rig.ctrl.goals == []


@pytest.mark.parametrize("planned_rig", [{"refusal": "no clear path"}], indirect=True)
def test_a_refused_goal_moves_nothing_and_says_why(planned_rig):
    """A goal without a clear motion fails with the planner's reason; the arms get no command."""
    result = planned_rig.run(planned_rig.send({0: planned_rig.grasp_pose(0)}), 3.0)
    assert result.result.outcome == Result.FAILED and result.result.message == "arm planner: no clear path"
    assert planned_rig.ctrl.motions == [] and planned_rig.ctrl.goals == [] and planned_rig.ctrl.holds == []
    assert not planned_rig.server.busy


@pytest.mark.parametrize("planned_rig", [{"delay": 0.5}], indirect=True)
def test_a_goal_canceled_while_it_is_planned_never_starts(planned_rig):
    """A cancel during the planning ends the goal as CANCELED, and the late motion is dropped."""
    handle = planned_rig.send({0: planned_rig.grasp_pose(0)})
    planned_rig.tick(0.2)
    handle.cancel_goal_async()
    result = planned_rig.run(handle, 3.0)
    planned_rig.tick(0.6)
    assert result.result.outcome == Result.CANCELED
    assert planned_rig.ctrl.motions == [] and not planned_rig.server.busy


@pytest.mark.parametrize("planned_rig", [{"delay": 0.2}], indirect=True)
def test_a_motion_the_arms_have_left_is_planned_again(planned_rig):
    """If the arms' command moved off the motion's start while it was planned, it is planned from the new one."""
    handle = planned_rig.send({0: planned_rig.grasp_pose(0)})
    planned_rig.tick(0.1)
    planned_rig.ctrl.ik_q = np.full(15, 0.2)
    planned_rig.run(handle, 3.0)
    (path, _), = planned_rig.ctrl.motions
    np.testing.assert_allclose(path[0], 0.2)
    assert len(planned_rig.planner.asked) == 2
    assert len(set(planned_rig.planner.untils)) == 1   # one search time for the goal, not one per try


@pytest.mark.parametrize("planned_rig", [{"delay": 0.05}], indirect=True)
def test_arms_that_never_settle_are_refused_as_worth_a_retry(planned_rig):
    """If every motion's start is left before it can run, the goal fails with the marker callers retry on."""
    handle = planned_rig.send({0: planned_rig.grasp_pose(0)})
    result = handle.get_result_async()
    for tick in range(300):
        planned_rig.ctrl.ik_q = np.full(15, 0.05 * tick)
        planned_rig.tick(0.01)
        if result.done():
            break
    assert result.result().result.message.startswith(REFUSED_RETRY)
    assert planned_rig.ctrl.motions == []


@pytest.mark.parametrize("planned_rig", [{"delay": 0.05}], indirect=True)
def test_a_queued_goal_is_planned_from_where_the_goal_before_it_ended(planned_rig):
    """A goal queued during the first one's search gets its motion from the joints the first one left, not from its
    start: the arm it does not target would go back there."""
    ctrl = planned_rig.ctrl
    inner = ctrl.request_motion

    def request_motion(poses, arms, path, dt, center_torso):
        """Move at once, by less than the start tolerance."""
        inner(poses, arms, path, dt, center_torso)
        ctrl.ik_q = ctrl.ik_q + 0.05

    ctrl.request_motion = request_motion
    first = planned_rig.send({0: planned_rig.grasp_pose(0)})
    second = planned_rig.send({1: planned_rig.grasp_pose(1)})
    planned_rig.run(first, 3.0)
    planned_rig.run(second, 3.0)
    assert [start[0] for start in planned_rig.planner.starts] == pytest.approx([0.0, 0.05])


@pytest.mark.parametrize("planned_rig", [{"delay": 0.3}], indirect=True)
def test_a_planned_goal_is_refused_if_the_robot_walks_during_its_search(planned_rig):
    """The robot stands as the search begins, then walks for a moment: the arms do not start, and a retry may pass."""
    handle = planned_rig.send({0: planned_rig.grasp_pose(0)}, plan=True)
    planned_rig.tick(0.1)
    planned_rig.ctrl.observed_command = lambda: np.array([0.3, 0.0, 0.0])
    planned_rig.tick(0.05)
    planned_rig.ctrl.observed_command = lambda: np.zeros(3)
    result = planned_rig.run(handle, 3.0).result
    assert result.outcome == Result.FAILED and result.message.startswith(REFUSED_RETRY)
    assert planned_rig.ctrl.motions == [] and not planned_rig.server.busy


@pytest.mark.parametrize("planned_rig", [{}], indirect=True)
def test_a_direct_goal_in_the_pelvis_frame_runs_while_the_robot_walks(planned_rig):
    """Its target walks with the robot, as the skills' servo steps need."""
    planned_rig.ctrl.observed_command = lambda: np.array([0.3, 0.0, 0.0])
    result = planned_rig.run(planned_rig.send({0: planned_rig.grasp_pose(0)}), 3.0).result
    assert result.outcome == Result.REACHED


@pytest.mark.parametrize("planned_rig", [{}], indirect=True)
def test_a_goal_out_of_reach_ends_at_the_nearer_pose_with_the_errors_left(planned_rig):
    """The controller is sent to Motion.aims; it ends REACHED_APPROXIMATE once settled there, never REACHED, and the errors are the goal's own."""
    server, feedback = planned_rig.server, []
    pos, quat = planned_rig.grasp_pose(0)
    aims = np.zeros((2, 7))
    aims[0] = server.frames.wrist_goal(0, pos, quat)       # where the arm is
    planned_rig.planner.aims = aims
    turned = R.quat_mul(R.quat_from_rotvec(np.array([0.0, 0.0, 0.3])), quat)
    handle = planned_rig.send({0: (pos + [0.05, 0.0, 0.0], turned)}, feedback=lambda m: feedback.append(m.feedback))
    result = planned_rig.run(handle, 3.0).result
    np.testing.assert_allclose(planned_rig.ctrl.believed[0], aims[0], atol=1e-9)
    assert not planned_rig.ctrl.center_torso
    assert result.outcome == Result.REACHED_APPROXIMATE and not result.success
    assert "out of reach" in result.message and "left 50.0 mm 0.300 rad" in result.message
    assert feedback[-1].left_error_m == pytest.approx(0.05, abs=1e-6)
    assert feedback[-1].left_error_rad == pytest.approx(0.3, abs=1e-6)


@pytest.mark.parametrize("planned_rig", [{"delay": 0.7}], indirect=True)
def test_an_old_goal_in_a_world_frame_is_refused_if_the_robot_walked_since(planned_rig):
    """Its target was resolved where the robot stood, over TF_MAX_AGE_S before the arms could start."""
    msg = TransformStamped()
    msg.header.frame_id, msg.child_frame_id = "map", "pelvis"
    msg.transform.rotation.w = 1.0
    planned_rig.tf.sendTransform(msg)
    handle = planned_rig.send({0: planned_rig.grasp_pose(0)}, frame_id="map")
    planned_rig.ctrl.observed_command = lambda: np.array([0.3, 0.0, 0.0])
    result = planned_rig.run(handle, 5.0).result
    assert result.outcome == Result.FAILED and result.message.startswith(REFUSED_RETRY + "the robot walked")
    assert planned_rig.ctrl.motions == []


@pytest.mark.parametrize("planned_rig", [{}], indirect=True)
def test_an_abort_forgets_where_the_arms_were(planned_rig):
    """A guard stop moves the arms' command and aborts the goals: the next goal must not be planned from before it."""
    planned_rig.server._snapshot = object()
    planned_rig.server.abort_all("stopped")
    assert planned_rig.server._snapshot is None


@pytest.mark.parametrize("planned_rig", [{}], indirect=True)
def test_a_goal_out_of_reach_that_stops_short_of_the_nearer_pose_times_out(planned_rig):
    """The arms never get to Motion.aims: NOT_REACHED at the timeout, not REACHED_APPROXIMATE."""
    pos, quat = planned_rig.grasp_pose(0)
    aims = np.zeros((2, 7))
    aims[0] = planned_rig.server.frames.wrist_goal(0, pos + [0.04, 0.0, 0.0], quat)
    planned_rig.planner.aims = aims
    result = planned_rig.run(planned_rig.send({0: (pos + [0.08, 0.0, 0.0], quat)}), 3.0).result
    assert result.outcome == Result.NOT_REACHED and len(planned_rig.ctrl.holds) == 1
