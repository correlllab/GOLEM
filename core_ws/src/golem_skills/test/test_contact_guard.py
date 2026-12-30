"""Test the contact guard: clip proximity, the logged tracking error, its tags and back-off."""

import types

from golem_skills.base import CONTACT_BACKOFF_TAG, SkillsBase
from golem_skills.contact_guard import ContactGuard, guarded, load_arm_joints
from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.perception_utils import pose_xyz
from golem_skills.robots import robot_profile
import numpy as np
import pytest

JOINTS = {'left': {'left_elbow_joint': (16, -1.0, 3.0),
                   'left_wrist_pitch_joint': (18, -0.5, 0.5),
                   'left_shoulder_roll_joint': (14, -0.3, 3.0)},
          'right': {'right_elbow_joint': (23, -1.0, 3.0)}}
INSET = 0.1  # rad: every clip 0.1 inside its limit (left wrist pitch: +-0.4)


def _guard():
    """Return a guard on JOINTS: past the clip for 50 ms trips; 0.15 rad for 0.1 s logs."""
    g = ContactGuard(JOINTS, INSET, 0.05, 0.15, 0.1)
    g.set_targets([0.0] * 27)
    return g


def test_a_joint_past_its_clip_for_the_window_trips_its_arm():
    """A wrist 0.02 rad past its clip for 50 ms trips the left arm and names the joint."""
    g = _guard()
    for k in range(7):
        g.update(k * 0.01, {'left_wrist_pitch_joint': 0.42, 'right_elbow_joint': 0.0})
    assert g.past_clip(['right'], 0.06) is None
    arm, joint, rad = g.past_clip(['left', 'right'], 0.06)
    assert (arm, joint) == ('left', 'left_wrist_pitch_joint')
    assert rad == pytest.approx(0.02)


def test_the_lower_side_and_any_arm_joint_count():
    """A shoulder past its lower clip trips too: every arm joint is watched."""
    g = _guard()
    for k in range(7):
        g.update(k * 0.01, {'left_shoulder_roll_joint': -0.21})
    assert g.past_clip(['left'], 0.06)[1] == 'left_shoulder_roll_joint'


def test_a_short_crossing_or_a_large_tracking_error_inside_the_clip_does_not_trip():
    """Past the clip for under 50 ms, or far off target but inside the clip, never trips."""
    g = _guard()
    for k in range(7):
        g.update(k * 0.01, {'left_wrist_pitch_joint': 0.45 if k >= 4 else 0.3})
    assert g.past_clip(['left'], 0.06) is None
    assert g.tracking(['left'], 0.06) is None
    for k in range(7, 20):
        g.update(k * 0.01, {'left_wrist_pitch_joint': 0.3})
    assert g.past_clip(['left'], 0.19) is None
    arm, err = g.tracking(['left'], 0.19)
    assert arm == 'left' and err == pytest.approx(0.3)


def test_no_judgement_without_a_full_window_or_a_fresh_sample():
    """A window shorter than its length, or a stale reading, never trips."""
    g = _guard()
    g.update(0.0, {'left_wrist_pitch_joint': 0.49})
    g.update(0.03, {'left_wrist_pitch_joint': 0.49})
    assert g.past_clip(['left'], 0.03) is None
    g.update(0.05, {'left_wrist_pitch_joint': 0.49})
    assert g.past_clip(['left'], 0.05) is not None
    assert g.past_clip(['left'], 0.5) is None


def test_no_tracking_error_without_targets():
    """Without a /lowcmd target only proximity is judged."""
    g = ContactGuard(JOINTS, INSET, 0.05, 0.15, 0.1)
    for k in range(12):
        g.update(k * 0.01, {'left_elbow_joint': 1.0})
    assert g.tracking(['left'], 0.11) is None


def test_reset_forgets_the_history():
    """After reset a new move needs its own full window past the clip."""
    g = _guard()
    for k in range(7):
        g.update(k * 0.01, {'left_wrist_pitch_joint': 0.45})
    g.reset()
    g.update(0.07, {'left_wrist_pitch_joint': 0.45})
    assert g.past_clip(['left'], 0.07) is None


def test_the_guard_judges_servo_descent_and_climb_moves_only():
    """Servo, descent, release and climb moves are guarded; postures and transits are not."""
    assert guarded('left_graspgenx_frame | visual servo correction iter 3 via left_grasp_frame')
    assert guarded('left_graspgenx_frame | descent to the release pose 1/2 via left_grasp_frame')
    assert guarded('left_graspgenx_frame | climb after the release 2/6 via left_grasp_frame')
    assert not guarded("posture 'prep'")
    assert not guarded('left_graspgenx_frame | transit to pre-grasp 1/3 via left_grasp_frame')


def test_the_profile_gives_each_arm_its_seven_joints():
    """golem_safety's H1-2 profile gives each arm its seven joints, slots 13-19 and 20-26."""
    joints = load_arm_joints('h12')
    if not joints:
        pytest.skip('golem_safety not installed')
    assert sorted(s for s, _, _ in joints['left'].values()) == list(range(13, 20))
    assert sorted(s for s, _, _ in joints['right'].values()) == list(range(20, 27))
    assert joints['left']['left_wrist_pitch_joint'][1:] == pytest.approx((-0.4908, 0.4882))


class _Log:
    """Swallow log lines."""

    def info(self, *_a, **_k):
        """Drop an info line."""

    def warn(self, *_a, **_k):
        """Drop a warning."""

    def error(self, *_a, **_k):
        """Drop an error."""


class FakeSkills:
    """Stand in for SkillsBase around one guarded move whose goal the guard stops."""

    def __init__(self, hand):
        """Start the left hand at `hand` (x, y, z)."""
        self.robot = robot_profile('h12')
        self._grasp_poses = {'left': (pose_at(hand), 0.0)}
        self.contact_guard_backoff_m = 0.02
        self.sent = []
        for name in ('_send_grasp_move', '_contact_back_off', '_latest_pinch_pose'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def measured_frame_pose(self, frame):
        """Return the hand's pose now."""
        return self._grasp_poses['left'][0]

    def _retract_after_trip(self, *_a):
        """Never called: no balance trip here."""
        raise AssertionError('no balance trip expected')

    def _send_split_or_planned(self, targets, starts, *_a):
        """Move the hand 3 cm of the way, then let the guard stop the move."""
        start = pose_xyz(starts['left'])
        goal = pose_xyz(targets['left'])
        d = (goal - start) / np.linalg.norm(goal - start)
        self._grasp_poses['left'] = (pose_at(start + 0.03 * d), 0.0)
        self._contact_trip = ('left', 'left_wrist_pitch_joint', 0.02,
                              'descent to the release pose')
        return False

    def _send_one_grasp_goal(self, targets, duration_sec, outer_gh, do_plan, tag, *_a):
        """Record the goal and move the hand there."""
        self.sent.append((tag, pose_xyz(targets['left'])))
        self._grasp_poses['left'] = (targets['left'], 0.0)
        return True


def test_a_contact_stop_backs_the_hand_off_along_the_reverse_of_the_move():
    """A descent stopped by contact fails and backs the hand 2 cm up the way it came."""
    s = FakeSkills((0.3, 0.2, 0.0))
    ok = s._send_grasp_move({'left': pose_at((0.3, 0.2, -0.1))}, 5.0, None, False,
                            'descent to the release pose')
    assert ok is False
    assert s.last_contact_trip[0] == 'left'
    tag, where = s.sent[-1]
    assert CONTACT_BACKOFF_TAG in tag
    assert where == pytest.approx([0.3, 0.2, -0.03 + 0.02])
    assert s._contact_trip is None


def test_a_contact_stop_of_a_turn_in_place_moves_the_hand_nowhere():
    """A move without a way has none to reverse: the hand stays and the move fails."""
    s = FakeSkills((0.3, 0.2, 0.0))
    s._contact_trip = ('left', 'left_wrist_yaw_joint', 0.0)
    s._contact_back_off({'left': pose_at((0.3, 0.2, 0.0))}, {'left': pose_at((0.3, 0.2, 0.0))},
                        'descent')
    assert not s.sent


def test_a_depth_needs_the_joint_that_far_past_the_clip():
    """With depth 0.07 a wrist 0.05 rad past its clip does not trip; 0.08 rad past does."""
    g = ContactGuard(JOINTS, INSET, 0.03, 0.15, 0.1, depth=0.07)
    for k in range(5):
        g.update(k * 0.01, {'left_wrist_pitch_joint': 0.45})
    assert g.past_clip(['left'], 0.04) is None
    for k in range(5, 10):
        g.update(k * 0.01, {'left_wrist_pitch_joint': 0.48})
    assert g.past_clip(['left'], 0.09)[2] == pytest.approx(0.08)
