"""Test the step a skill asks for when it fails on a marginal stance."""

import re
import types

from golem_skills.balance_guard import stance_advice
from golem_skills.actions.execution import MotionRun

REASON = stance_advice('left_ankle_roll_joint', 0.12, 'warn margin 0.13 rad')
STEP = re.compile(r'step dx=([-+0-9.]+) dy=([-+0-9.]+)')


class _Log:
    """Swallow log lines."""

    def info(self, *_a, **_k):
        """Drop an info line."""

    def warn(self, *_a, **_k):
        """Drop a warning."""

    def error(self, *_a, **_k):
        """Drop an error."""


class _Gh:
    """Stand in for a skill goal handle."""

    is_cancel_requested = False

    def __init__(self):
        """Record the abort."""
        self.aborted = False

    def abort(self):
        """Record the abort."""
        self.aborted = True


def test_a_failed_skill_carries_the_step():
    """A skill that fails after a marginal-stance stop ends its message with the step."""
    node = types.SimpleNamespace(get_logger=lambda: _Log(), robot_now=lambda: 0.0,
                                 _timeout_sec=lambda goal: 1.0)
    goal = _Gh()
    goal.request = None
    action = types.SimpleNamespace(Feedback=types.SimpleNamespace, Result=types.SimpleNamespace)
    run = MotionRun(node, goal, action, 'grasp')
    node._stance_halt = REASON
    run.abort("move to 'prep' before detection failed")
    assert run.result.message.startswith("move to 'prep' before detection failed; ")
    assert STEP.search(run.result.message).groups() == ('-0.12', '+0.00')
