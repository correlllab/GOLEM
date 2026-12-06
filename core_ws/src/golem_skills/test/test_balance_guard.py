"""Test the balance guard's leg-limit check."""

from golem_skills.balance_guard import LEG_MARGIN_RAD, leg_limit_reason, load_leg_limits

# the H1-2's ankle roll range, rad (golem_safety robots/h12.yaml)
LIMITS = {'left_ankle_roll_joint': (-0.261799, 0.261799),
          'right_ankle_roll_joint': (-0.261799, 0.261799)}


def test_settled_lean_passes():
    """The deepest settled lean measured (0.083 rad) leaves the arms moving."""
    assert leg_limit_reason({'left_ankle_roll_joint': 0.083,
                             'right_ankle_roll_joint': -0.083}, LIMITS) is None


def test_stumble_stops_the_arm():
    """An ankle roll within the margin of its limit names the joint and the remedy."""
    reason = leg_limit_reason({'left_ankle_roll_joint': 0.05,
                               'right_ankle_roll_joint': -0.242}, LIMITS)
    assert reason is not None
    assert 'right_ankle_roll_joint' in reason
    assert 'step closer' in reason


def test_worst_joint_named():
    """With two joints inside the margin, the one with less left is named."""
    reason = leg_limit_reason({'left_ankle_roll_joint': 0.19,
                               'right_ankle_roll_joint': 0.25}, LIMITS)
    assert 'right_ankle_roll_joint' in reason


def test_margin_edge():
    """A joint just outside the margin passes, just inside stops."""
    hi = LIMITS['left_ankle_roll_joint'][1]
    assert leg_limit_reason({'left_ankle_roll_joint': hi - LEG_MARGIN_RAD - 1e-3},
                            LIMITS) is None
    assert leg_limit_reason({'left_ankle_roll_joint': hi - LEG_MARGIN_RAD + 1e-3},
                            LIMITS) is not None


def test_unlimited_joints_ignored():
    """Arm joints and unknown names are not judged."""
    assert leg_limit_reason({'right_elbow_joint': 5.0}, LIMITS) is None


def test_profile_legs():
    """The H1-2 profile, when installed, gives the 12 leg joints with the ankle roll range."""
    limits = load_leg_limits('h12')
    if not limits:
        return
    assert len(limits) == 12
    assert limits['left_ankle_roll_joint'] == LIMITS['left_ankle_roll_joint']
    assert 'torso_joint' not in limits
