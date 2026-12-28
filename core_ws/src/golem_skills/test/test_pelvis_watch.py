"""Test that an arm move stops once the pelvis has moved pelvis_shift_limit since it began."""

from geometry_msgs.msg import TransformStamped
from golem_skills.balance_guard import arm_extension
from golem_skills.base import PELVIS_MAX_AGE_SEC, SkillsBase
from golem_skills.grasp_synthesis.common import pose_at
import pytest
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from test_balance_retract import FakeSkills
from test_heartbeat_halt import skills  # noqa: F401


class Drifting(FakeSkills):
    """Stand in for SkillsBase on a robot whose pelvis moves `per_goal` m with every arm goal."""

    def __init__(self, hand, per_goal, limit=0.05):
        """Start the right hand at `hand` with sound leg margins and the watch at `limit` m."""
        super().__init__(hand, margin=0.25)
        self.per_goal, self.limit = per_goal, limit

    def get_parameter(self, _name):
        """Return pelvis_shift_limit."""
        return Parameter('pelvis_shift_limit', value=self.limit)

    def _pelvis_xy(self):
        """Return where the pelvis is after the goals sent so far."""
        return self.per_goal * len(self.sent), 0.0

    _watch_pelvis = SkillsBase._watch_pelvis
    _pelvis_halt_reason = SkillsBase._pelvis_halt_reason


def _reach_out(node):
    """Send the right hand 0.4 m out in unplanned goals of at most 0.1 m; return reached."""
    return node._send_grasp_move({'right': pose_at((0.60, -0.20, 0.05))}, 10, None, False, 'out')


def test_the_shift_counts_over_the_whole_move():
    """SAFETY: 2 cm with each goal stop the move at the third one, with the legs still sound."""
    node = Drifting((0.20, -0.20, 0.05), per_goal=0.02)
    start = node.hand()
    assert not _reach_out(node)
    outward = [tag for tag, _ in node.sent if 'retract' not in tag]
    assert outward == ['out 1/4', 'out 2/4', 'out 3/4']
    assert node._last_move_tripped
    assert 'pelvis moved 6.0 cm' in node._stance_halt
    # the arm came back in: goals that relieve the lean run although the pelvis is still off
    assert arm_extension('right', pose_at(node.hand())) == pytest.approx(
        arm_extension('right', pose_at(start)))


def test_each_move_counts_from_its_own_start():
    """A pelvis that was already off as the move began does not stop it."""
    node = Drifting((0.20, -0.20, 0.05), per_goal=0.01)
    for _ in range(4):
        node._grasp_poses['right'] = (pose_at((0.20, -0.20, 0.05)), 0.0)
        assert _reach_out(node)


def test_the_watch_is_off_by_default(skills):  # noqa: F811
    """Without the parameter nothing is watched, however far the pelvis goes."""
    assert skills.get_parameter('pelvis_shift_limit').value == 0.0
    node = Drifting((0.20, -0.20, 0.05), per_goal=0.5, limit=0.0)
    assert _reach_out(node)


def test_only_recent_odometry_is_judged(skills):  # noqa: F811
    """The reason comes from TF's camera_init -> pelvis; odometry that stopped judges nothing."""
    skills.set_parameters([Parameter('pelvis_shift_limit', value=0.05)])

    def odometry(x, age=0.0):
        """Publish the pelvis at `x` m, measured `age` s ago, into the node's TF buffer."""
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = skills.world_frame, 'pelvis'
        tf.header.stamp = (
            skills.get_clock().now() - Duration(seconds=age)).to_msg()
        tf.transform.translation.x, tf.transform.rotation.w = x, 1.0
        skills.tf_buffer.clear()
        skills.tf_buffer.set_transform(tf, 'test')

    skills._watch_pelvis('out')
    assert skills._pelvis_start is None and skills._pelvis_halt_reason() is None
    odometry(1.0)
    skills._watch_pelvis('out')
    odometry(1.04)
    assert skills._pelvis_halt_reason() is None
    odometry(1.06)
    assert 'pelvis moved 6.0 cm' in skills._pelvis_halt_reason()
    odometry(1.06, age=PELVIS_MAX_AGE_SEC + 0.2)
    assert skills._pelvis_halt_reason() is None
