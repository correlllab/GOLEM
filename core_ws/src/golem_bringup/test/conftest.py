"""Set up the tests: ROS domain 94 (never 0, the real robots' bus), for the nodes some start."""
import os

from golem_safety import running_stack
import pytest

os.environ['ROS_DOMAIN_ID'] = '94'


@pytest.fixture(autouse=True)
def no_other_stack(monkeypatch):
    """Find no running stack or navigation, so that the real launch files can be walked."""
    monkeypatch.setattr(running_stack, 'other_writers', lambda *_, **__: {})
