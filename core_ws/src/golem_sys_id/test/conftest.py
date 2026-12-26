"""Set up the tests: no other stack runs on the robot."""

from golem_safety import running_stack
import pytest


@pytest.fixture(autouse=True)
def no_other_stack(monkeypatch):
    """Find no running stack on the robot, so that the real launch files can be walked."""
    monkeypatch.setattr(running_stack, 'other_writers', dict)
