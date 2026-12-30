"""Check the apply-wrench skill on a hand held by a spring: how it ends and that it lets go."""

from types import SimpleNamespace

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from custom_ros_messages.action import GraspFrameTarget, SkillApplyWrench
from custom_ros_messages.msg import HandWrench
from golem_skills.perception_utils import matrix_to_pose, pose_to_matrix
from golem_skills.robots import robot_profile
from golem_skills.skills import apply_wrench
from golem_skills.skills.apply_wrench import ApplyWrenchSkill
import numpy as np
import pytest
from rclpy.task import Future

R = SkillApplyWrench.Result
# a hand frame turned a quarter about z: its x axis is the pelvis's y axis
TURNED = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
START = np.array([0.3, 0.2, 0.1])


class Goal:
    """Stand in for the skill's goal handle."""

    def __init__(self, force=(0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.0), frame='pelvis', **fields):
        """Ask for a wrench in `frame`; `fields` are the goal's other fields."""
        self.request = SkillApplyWrench.Goal(arm='left', **fields)
        self.request.wrench.header.frame_id = frame
        f, t = self.request.wrench.wrench.force, self.request.wrench.wrench.torque
        f.x, f.y, f.z = force
        t.x, t.y, t.z = torque
        self.is_cancel_requested, self.ended, self.phases = False, None, []

    def publish_feedback(self, feedback):
        """Keep the phases in order."""
        if self.phases[-1:] != [feedback.phase]:
            self.phases.append(feedback.phase)

    def succeed(self):
        """Note the end."""
        self.ended = 'succeeded'

    def abort(self):
        """Note the end."""
        self.ended = 'aborted'

    def canceled(self):
        """Note the end."""
        self.ended = 'canceled'


class Robot(ApplyWrenchSkill):
    """
    Run the skill on a hand that follows its goal and a spring that holds it back.

    The hand's force on the spring is `stiffness` times the goal's lead over `anchor`, the
    place where the spring begins to act; each sleep of the skill passes that much robot time.
    """

    def __init__(self, monkeypatch, stiffness=1000.0, slack=0.0):
        """Hold the hand after `slack` m of way with `stiffness` N/m."""
        self.robot, self.now, self.t = robot_profile('h12'), 100.0, 0
        self.stiffness, self.slack = stiffness, slack
        self.hand = np.eye(4)
        self.hand[:3, :3], self.hand[:3, 3] = TURNED, START
        self.goal, self.force = self.hand.copy(), np.zeros(3)
        self.extra, self.valid, self.pelvis = np.zeros(6), True, np.zeros(3)
        self.halt = self.balance = None
        self._sim_time = True
        self.goals, self.canceled, self.ends, self.hook = [], 0, None, lambda: None
        self.tare = np.array([1.0, -2.0, 3.0, 0.1, 0.2, -0.1])   # the estimate's error at rest
        self._grasp_poses, self._hand_wrenches = {}, {}
        self.context = SimpleNamespace(ok=lambda: True)
        self.grasp_target_cli = None
        monkeypatch.setattr(apply_wrench.time, 'sleep', self.sleep)
        self.sleep(0.1)

    def sleep(self, seconds):
        """Pass robot time in steps of 10 ms: hand, force, estimate."""
        for _ in range(max(1, round(seconds / 0.01))):
            self.now += 0.01
            self.hook()
            way = self.goal[:3, 3] - START
            size = np.linalg.norm(way)
            unit = way / size if size > 1e-9 else np.zeros(3)
            held = min(size, self.slack)
            self.hand[:3, 3] += (START + unit * held - self.hand[:3, 3]) * 0.1
            self.force += (unit * (size - held) * self.stiffness - self.force) * 0.1
            self._grasp_poses['left'] = (matrix_to_pose(self.hand), self.now)
            felt = np.concatenate([-TURNED.T @ self.force, np.zeros(3)]) + self.tare + self.extra
            msg = HandWrench(valid=self.valid, reason='' if self.valid else 'a wrist stop')
            msg.covariance = (np.diag([9.0] * 3 + [0.1] * 3) / 4).ravel().tolist()
            f, t = msg.wrench.force, msg.wrench.torque
            f.x, f.y, f.z, t.x, t.y, t.z = (float(v) for v in felt)
            self._on_hand_wrench('left', msg)

    def robot_now(self):
        """Return the robot time."""
        return self.now

    def get_logger(self):
        """Return a logger that says nothing."""
        return SimpleNamespace(info=lambda *a, **k: None, warn=lambda *a, **k: None,
                               error=lambda *a, **k: None)

    def get_clock(self):
        """Return a clock whose stamps are not looked at."""
        from builtin_interfaces.msg import Time
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))

    def _timeout_sec(self, goal):
        """Return the goal's timeout, 60 s without one."""
        return goal.timeout.sec or 60.0

    def arm_halt_reason(self):
        """Return the test's halt."""
        return self.halt

    def balance_halt_reason(self):
        """Return the test's balance warning."""
        return self.balance

    def measured_frame_pose(self, frame):
        """Return the hand's pose."""
        return matrix_to_pose(self.hand)

    def _pelvis_in_room(self):
        """Return the pelvis in odom, None when the odometry is silent."""
        if self.pelvis is None:
            return None
        at = np.eye(4)
        at[:3, 3] = self.pelvis
        return at

    def _axes_of(self, frame, parent):
        """Know the pelvis and the hand's frame only."""
        return {'pelvis': np.eye(4), 'left_grasp_frame': self.hand.copy()}.get(frame)

    def _grasp_goal(self, targets, seconds):
        """Return the hand's goal as a matrix."""
        assert list(targets) == ['left']
        return pose_to_matrix(targets['left'])

    def _start_action(self, client, goal, accept_timeout=None, halt_check=None):
        """Follow the newest goal; end it as `ends` says."""
        if halt_check() is not None:
            return None
        self.goal, result = goal, Future()
        self.goals.append((self.now, goal, self.hand.copy()))
        if self.ends is not None:
            result.set_result(SimpleNamespace(
                status=GoalStatus.STATUS_ABORTED,
                result=GraspFrameTarget.Result(outcome=self.ends, message='told')))
        return SimpleNamespace(get_result_async=lambda: result)

    def _cancel_action(self, handle):
        """Hold the hand where it is, as the arm controller does."""
        self.canceled += 1
        self.goal = self.goal.copy()


def _at(robot, force, then):
    """Do `then` once the hand presses with `force` N."""
    def hook():
        if np.linalg.norm(robot.force) > force:
            robot.hook = lambda: None
            then()
    robot.hook = hook


@pytest.mark.parametrize('frame, force', [('pelvis', (0.0, 15.0, 0.0)),
                                          ('left_grasp_frame', (15.0, 0.0, 0.0))])
def test_the_hand_pushes_along_the_asked_axes_and_lets_go(monkeypatch, frame, force):
    """Prove the sign and the frame: the hand's x axis is the pelvis's y, and 15 N come."""
    robot, gh, most = Robot(monkeypatch), Goal(force, frame=frame), []
    robot.hook = lambda: most.append(robot.force.copy())
    gh.request.hold_time = Duration(sec=1)
    result = robot._exec_apply_wrench(gh)
    assert result.outcome == R.REACHED and result.success and gh.ended == 'succeeded'
    most = np.array(most)
    assert 13.5 < most[:, 1].max() < 16.0 and np.abs(most[:, [0, 2]]).max() < 0.1
    assert np.linalg.norm(robot.force) < 2.0 and robot.canceled == 1
    assert gh.phases == ['raise', 'hold', 'release', 'done']
    reached = result.reached.wrench.force
    assert (reached.x, reached.y, reached.z) == pytest.approx(force, abs=1.5)


@pytest.mark.parametrize('change, told', [
    (dict(arm='both'), 'invalid arm'), (dict(max_way=0.5), 'max_way'),
    (dict(max_turn=-0.1), 'max_turn')])
def test_a_wrong_goal_is_refused_before_the_hand_moves(monkeypatch, change, told):
    """Prove that a goal out of bounds sends nothing to the arm."""
    robot, gh = Robot(monkeypatch), Goal((10.0, 0.0, 0.0))
    for field, value in change.items():
        setattr(gh.request, field, value)
    result = robot._exec_apply_wrench(gh)
    assert result.outcome == R.REFUSED and told in result.message and not robot.goals


@pytest.mark.parametrize('frame, told', [('', 'frame_id is empty'), ('nowhere', 'nowhere')])
def test_a_wrench_without_a_known_frame_is_refused(monkeypatch, frame, told):
    """Prove that the caller must say whose axes the wrench is in."""
    robot = Robot(monkeypatch)
    result = robot._exec_apply_wrench(Goal((10.0, 0.0, 0.0), frame=frame))
    assert result.outcome == R.REFUSED and told in result.message and not robot.goals


def test_without_an_estimate_nothing_is_pushed(monkeypatch):
    """SAFETY: no push without an estimate at rest, as on the G1, which has none."""
    robot = Robot(monkeypatch)
    robot.valid = False
    result = robot._exec_apply_wrench(Goal((10.0, 0.0, 0.0)))
    assert result.outcome == R.REFUSED and 'wrist' in result.message and not robot.goals


def test_without_fresh_odometry_nothing_is_pushed(monkeypatch):
    """SAFETY: a robot that walks off would not be seen, so the push does not begin."""
    robot = Robot(monkeypatch)
    robot.pelvis = None
    result = robot._exec_apply_wrench(Goal((10.0, 0.0, 0.0)))
    assert result.outcome == R.REFUSED and 'odometry' in result.message and not robot.goals


@pytest.mark.parametrize('to, ends', [((0.06, 0.0), True), ((0.0, 0.06), True),
                                      ((0.04, 0.01), False)])
def test_a_robot_that_walks_off_ends_the_push_whichever_way(monkeypatch, to, ends):
    """SAFETY: more than 5 cm aside of or against the push lets go; less goes on."""
    robot = Robot(monkeypatch)
    _at(robot, 10.0, lambda: setattr(robot, 'pelvis', np.array([*to, 0.0])))
    result = robot._exec_apply_wrench(Goal((0.0, 20.0, 0.0), max_way=0.2))
    assert ('from where the push began' in result.message) == ends, result.message
    assert (result.outcome == R.UNSTEADY) == ends and np.linalg.norm(robot.force) < 3.0


@pytest.mark.parametrize('happens, outcome', [
    (lambda r, g: setattr(r, 'valid', False), R.ESTIMATE_LOST),
    (lambda r, g: setattr(r, 'extra', np.array([0.0, 0, 15, 0, 0, 0])), R.ESTIMATE_LOST),
    (lambda r, g: setattr(r, 'pelvis', np.array([0.0, -0.03, 0])), R.UNSTEADY),
    (lambda r, g: setattr(r, 'pelvis', None), R.UNSTEADY),
    (lambda r, g: setattr(r, 'balance', 'a leg is near its limit'), R.UNSTEADY),
    (lambda r, g: setattr(g, 'is_cancel_requested', True), R.CANCELED)])
def test_what_goes_wrong_while_pushing_ends_in_a_release(monkeypatch, happens, outcome):
    """SAFETY: whatever ends the push, the force goes; a balance warning does not block that."""
    robot, gh = Robot(monkeypatch), Goal((0.0, 20.0, 0.0))
    _at(robot, 10.0, lambda: happens(robot, gh))
    result = robot._exec_apply_wrench(gh)
    assert result.outcome == outcome and not result.success, result.message
    assert np.linalg.norm(robot.force) < 3.0 and robot.canceled == 1


def test_letting_go_never_orders_the_hand_outward(monkeypatch):
    """SAFETY: after a pull that moved the hand, no goal of the release lies beyond the hand."""
    robot, gh = Robot(monkeypatch, slack=0.03), Goal((-20.0, 0.0, 0.0))
    released = []
    _at(robot, 15.0, lambda: (setattr(robot, 'balance', 'leaning'), released.append(robot.now)))
    result = robot._exec_apply_wrench(gh)
    assert result.outcome == R.UNSTEADY and result.way == pytest.approx(0.03, abs=0.005)
    after = [(goal, hand) for at, goal, hand in robot.goals if at > released[0] + 0.2]
    assert after and all(goal[0, 3] <= hand[0, 3] + 0.002 for goal, hand in after)


def test_a_push_that_meets_nothing_uses_up_its_way(monkeypatch):
    """Prove that a hand in the air stops at max_way."""
    robot = Robot(monkeypatch, slack=1.0)
    result = robot._exec_apply_wrench(Goal((0.0, 0.0, -10.0), max_way=0.02))
    assert result.outcome == R.WAY_USED and result.way == pytest.approx(0.02, abs=0.005)


def test_a_push_ends_with_its_time(monkeypatch):
    """Prove that the timeout ends a push and lets go."""
    robot, gh = Robot(monkeypatch), Goal((0.0, 20.0, 0.0), timeout=Duration(sec=4))
    result = robot._exec_apply_wrench(gh)
    assert result.outcome == R.TIMEOUT and np.linalg.norm(robot.force) < 3.0


@pytest.mark.parametrize('happens', [
    lambda r: setattr(r, 'halt', 'no heartbeat'),
    lambda r: setattr(r, 'ends', GraspFrameTarget.Result.FAILED)])
def test_a_halt_stops_the_push_and_the_release(monkeypatch, happens):
    """SAFETY: without a heartbeat or after a controller fault no more goals are sent."""
    robot, sent = Robot(monkeypatch), []
    _at(robot, 10.0, lambda: (happens(robot), sent.append(len(robot.goals))))
    result = robot._exec_apply_wrench(Goal((0.0, 20.0, 0.0)))
    assert result.outcome == R.HALTED and len(robot.goals) <= sent[0] + 1


@pytest.mark.parametrize('ends', [GraspFrameTarget.Result.NOT_REACHED])
def test_a_goal_that_ends_short_does_not_end_the_push(monkeypatch, ends):
    """Prove that the arm controller's own end of a goal the wall stops is expected."""
    robot = Robot(monkeypatch)
    robot.ends = ends
    assert robot._exec_apply_wrench(Goal((0.0, 15.0, 0.0))).outcome == R.REACHED


def test_the_real_robot_is_refused(monkeypatch):
    """SAFETY: on hardware no goal goes to the arm."""
    robot = Robot(monkeypatch)
    robot._sim_time = False
    goal = Goal(force=(10.0, 0.0, 0.0))
    result = robot._exec_apply_wrench(goal)
    assert result.outcome == R.REFUSED and goal.ended == 'aborted' and not robot.goals
    assert 'real robot' in result.message
