"""
Ask the operator's workspace polygon before the base moves (golem_slam's workspace node).

ready(): the workspace a search may drive in, which needs a confirmed one.
inside_workspace(): whether one move may be made. It bounds nothing while no polygon is
confirmed, as Nav2 is then unbounded too.

SAFETY: a state not heard for STATE_MAX_AGE_SEC is not known. A search does not drive on it,
and a move is refused when the last state had a workspace in force.
"""

import threading
import time

from golem_slam.workspace import contains, edge_distance, WorkspaceState
import numpy as np
from std_msgs.msg import String

STATE_TOPIC = '/workspace/state'
# s of wall time: the node publishes at 10 Hz
STATE_MAX_AGE_SEC = 1.0
# m short of its goal Nav2 may stop (xy_goal_tolerance): a goal keeps it from the planner's limit
ARRIVAL_RESERVE = 0.25


def plannable(workspace, x, y, reserve=0.0):
    """
    Return whether Nav2's planner takes the robot's centre at (x, y) (map, m; arrays too).

    `reserve`: m to keep from its limit as well. Nav2 plans no way out from past the limit,
    although the guard still allows the robot to stand there.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return (contains(workspace.polygon, x, y)
            & (edge_distance(workspace.polygon, x, y) >= workspace.centre_margin + reserve))


class WorkspaceBounds:
    """Keep the workspace node's last state; callable from any thread."""

    def __init__(self, node, callback_group=None, clock=time.monotonic):
        """Subscribe on `node`; `clock` gives s that go on while the simulation is paused."""
        self._clock = clock
        self._lock = threading.Lock()
        self._state, self._heard = None, None
        self._sub = node.create_subscription(String, STATE_TOPIC, self.on_state, 1,
                                             callback_group=callback_group)

    def on_state(self, msg):
        """Take one state message."""
        state = WorkspaceState.from_json(msg.data)
        with self._lock:
            self._state, self._heard = state, self._clock()

    def _latest(self):
        """Return (the last state or None, whether it is recent)."""
        with self._lock:
            return self._state, (self._heard is not None
                                 and self._clock() - self._heard <= STATE_MAX_AGE_SEC)

    def ready(self):
        """Return (golem_slam.workspace.Workspace, None) to search in, or (None, why)."""
        state, recent = self._latest()
        if not recent:
            return None, f'no workspace state on {STATE_TOPIC} (is golem_slam running?)'
        return (state.workspace, None) if state.ready else (None, state.reason)

    def in_doubt(self):
        """
        Return why nothing may drive now although a workspace was in force, or None.

        None too while no polygon is confirmed: then nothing here bounds the robot.
        """
        state, recent = self._latest()
        if state is None or state.workspace is None:
            return None
        if not recent:
            return 'the workspace node has gone silent'
        return None if state.ready else state.reason

    def stopped(self):
        """Return why the workspace node ended the last drive a moment ago, or ''."""
        state, recent = self._latest()
        return state.stopped if recent else ''

    def arms_block(self):
        """Return why no goal can be driven to with the arms where they are, or None."""
        state, recent = self._latest()
        return state.stopped if recent and state.arms_block else None

    def inside_workspace(self, x, y, yaw, start=None):
        """
        Return (True, '') when the base may move to (x, y, yaw) in map (m, rad), or (False, why).

        `start`, (x, y, yaw) in map: the straight way from there is checked too, and a start
        already past the margin may move inwards only. The margin is the workspace's stop
        margin: it has to cover how far the move can miss its target.
        """
        why = self.in_doubt()
        if why is not None:
            return False, why
        state, _ = self._latest()
        if state is None or state.workspace is None:
            return True, ''
        return state.workspace.fits(x, y, yaw, start)
