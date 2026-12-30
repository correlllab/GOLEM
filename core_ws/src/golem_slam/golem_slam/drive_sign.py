"""
Tell golem_slam.workspace_node that the program which sent a Nav2 goal still lives.

SAFETY: Nav2 drives a goal to its end though nobody is left who could cancel it. A program that
sends one signs it here, from the loop or timer in which it would also notice that it has to
cancel, while the goal runs. Once signs for a goal have come and then stop for SIGN_MAX_AGE, the
workspace node ends that drive. A goal that was never signed, as RViz's, runs on as before.
"""

import time

from unique_identifier_msgs.msg import UUID

SIGN_TOPIC = '/workspace/drive_sign'
# the Nav2 actions whose goals programs send and sign
SIGNED_ACTIONS = ('navigate_to_pose', 'navigate_through_poses')
# s between two signs, whatever the loop's own period
SIGN_PERIOD = 0.2
# s of steady time. At 0.3 m/s the robot walks 0.6 m in it; a busy sender must not lose its drive
SIGN_MAX_AGE = 2.0


class DriveSign:
    """Send the signs of one node's Nav2 goals."""

    def __init__(self, node):
        """Advertise the topic on node."""
        self._publisher = node.create_publisher(UUID, SIGN_TOPIC, 10)
        self._last = None, 0.0   # the goal signed last, and when (monotonic s)

    def sign(self, handle):
        """Sign the goal of an accepted client goal handle; call it as often as you like."""
        goal, now = bytes(handle.goal_id.uuid), time.monotonic()
        if goal != self._last[0] or now - self._last[1] >= SIGN_PERIOD:
            self._last = goal, now
            self._publisher.publish(handle.goal_id)


class SignedDrives:
    """Know which running Nav2 goals were signed, and whose signs have stopped."""

    def __init__(self):
        """Start with none."""
        self._signs = {}      # goal id (bytes): monotonic s of its newest sign
        self._running = {}    # status topic: the goal ids that run

    def on_sign(self, msg):
        """Take a sign (UUID)."""
        self._signs[bytes(msg.uuid)] = time.monotonic()
        while len(self._signs) > 20:   # only one drives; the rest is over
            del self._signs[min(self._signs, key=self._signs.get)]

    def on_status(self, topic, msg):
        """Take a Nav2 action's GoalStatusArray."""
        self._running[topic] = {bytes(s.goal_info.goal_id.uuid) for s in msg.status_list
                                if s.status in (s.STATUS_ACCEPTED, s.STATUS_EXECUTING)}

    def abandoned(self):
        """Return why a running drive has nobody left who could end it, or ''."""
        now = time.monotonic()
        for goal in set().union(*self._running.values()):
            age = now - self._signs.get(goal, now)
            if age > SIGN_MAX_AGE:
                return (f'the program that sent this drive has not signed it for {age:.1f} s: '
                        'it is dead, hangs or is out of reach')
        return ''
