"""Prove that a node's log lines cannot stop it while nobody reads its terminal."""

import os
import pty
import subprocess
import sys

from golem_safety.console import never_wait_for_terminal
import pytest

LINES = 2000        # of 100 characters: ten times what a terminal or a pipe holds
WAIT = 20.0         # s for them; a blocked child never ends
LOOP = """
import sys
from golem_safety.console import never_wait_for_terminal
if sys.argv[1] == 'safe':
    assert never_wait_for_terminal()
import rclpy
from rclpy.logging import get_logger
rclpy.init()
for n in range(int(sys.argv[2])):
    get_logger('loop').warning('x' * 100)
print('ended', flush=True)
"""


def _unread(kind):
    """Return the reading and the writing end of a terminal or a pipe."""
    return pty.openpty() if kind == 'terminal' else os.pipe()


def _run(kind, how):
    """Run the logging loop with a stderr nobody reads; return what it printed, None if stuck."""
    reader, writer = _unread(kind)
    child = subprocess.Popen([sys.executable, '-c', LOOP, how, str(LINES)], stderr=writer,
                             stdout=subprocess.PIPE, text=True)
    try:
        return child.communicate(timeout=WAIT)[0]
    except subprocess.TimeoutExpired:
        return None
    finally:
        child.kill()
        child.communicate()
        os.close(reader)
        os.close(writer)


@pytest.mark.parametrize('kind', ['terminal', 'pipe'])
def test_a_loop_that_logs_ends_although_nobody_reads(kind):
    """Every step of a loop that logs through rclpy runs with a full terminal or pipe."""
    assert _run(kind, 'safe') == 'ended\n'


def test_the_loop_would_stop_without_it():
    """The same loop never ends with a stderr that waits: the test above can fail."""
    assert _run('terminal', 'plain') is None


@pytest.mark.parametrize('kind', ['terminal', 'pipe'])
def test_the_setting_stays_with_the_descriptor(kind):
    """Another descriptor of the same terminal or pipe, a shell's say, keeps waiting writes."""
    reader, writer = _unread(kind)
    shared = os.dup(writer)
    try:
        assert never_wait_for_terminal(writer)
        assert not os.get_blocking(writer)
        assert os.get_blocking(shared)
        os.write(writer, b'line')
        assert os.read(reader, 4) == b'line'
    finally:
        for fd in (reader, writer, shared):
            os.close(fd)


def test_a_file_and_a_closed_stderr_are_left_alone(tmp_path):
    """A log file is written on where it was, and a missing stderr is no error."""
    fd = os.open(tmp_path / 'log', os.O_WRONLY | os.O_CREAT)
    os.write(fd, b'first ')
    assert not never_wait_for_terminal(fd)
    os.write(fd, b'second')
    os.close(fd)
    assert (tmp_path / 'log').read_text() == 'first second'
    assert not never_wait_for_terminal(fd)
