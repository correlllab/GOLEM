"""
Record the arm joints' measured and ordered angles while a skill moves the arms.

A JointLog's thread writes `joints.csv` into the run's directory (run_telemetry.py) at
JOINT_RATE_HZ of wall clock: t_wall (s since the log began), t_ros (s of robot time), then every
arm joint's measured angle and its order (`<joint>_order`), rad. The measured angles are the
node's latest of /joint_states, the orders those golem_safety relays on /lowcmd. One that is
missing, or older than STALE_SEC, leaves its cell empty.

Recording is best-effort: no error of it stops a skill.
"""

import csv
import struct
import threading
import time

from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

JOINT_RATE_HZ = 100.0
# s an angle may be old and still be written
STALE_SEC = 0.1
# rows between two writes to the disk
FLUSH_ROWS = 100
# bytes: motor i's q in a serialized unitree_hg/LowCmd (CDR), and what one motor takes. Reading
# the few wanted floats costs far less than making the message
ORDER_START, ORDER_STEP = 8, 28


def order_of(raw, slot):
    """Return the ordered angle (rad) of motor `slot` in a serialized unitree_hg/LowCmd."""
    little = raw[1] & 1     # the CDR header's second byte
    return struct.unpack_from('<f' if little else '>f', raw, ORDER_START + ORDER_STEP * slot)[0]


class OrderReader:
    """Take the newest /lowcmd when asked, outside the skills node's executor."""

    def __init__(self, context=None):
        """
        Subscribe to /lowcmd; without unitree_hg every order is None.

        /lowcmd comes hundreds of times a second. This node is never spun, so that only the
        samples a log asks for cost anything.
        """
        self._node = Node('golem_skills_joint_log', context=context,
                          use_global_arguments=False, start_parameter_services=False)
        self._raw, self._at = None, 0.0
        try:
            from unitree_hg.msg import LowCmd
        except ImportError:
            self._sub = None
            return
        self._kind = LowCmd
        self._sub = self._node.create_subscription(
            LowCmd, '/lowcmd', lambda _msg: None,
            QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                       reliability=ReliabilityPolicy.BEST_EFFORT))

    def latest(self):
        """Return the serialized /lowcmd of the last STALE_SEC, or None."""
        if self._sub is None:
            return None
        with self._sub.handle:
            got = self._sub.handle.take_message(self._kind, True)
        now = time.monotonic()
        if got is not None:
            self._raw, self._at = got[0], now
        return self._raw if self._raw is not None and now - self._at <= STALE_SEC else None

    def close(self):
        """Leave the graph."""
        self._node.destroy_node()


class JointLog:
    """Write one skill run's joints.csv from start() until stop()."""

    def __init__(self, path, slots, measured, orders, robot_now):
        """
        Prepare a log at `path`.

        `slots`: joint name -> its motor's slot; `measured()`: {name: (rad, s of robot time)};
        `orders()`: the newest serialized /lowcmd or None; `robot_now()`: s of robot time.
        """
        self._path, self._slots = path, dict(slots)
        self._measured, self._orders, self._now = measured, orders, robot_now
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name='joint_log', daemon=True)
        self.rows = 0
        # why the log ended early, or None
        self.error = None

    def start(self):
        """Start writing; return self."""
        self._thread.start()
        return self

    def stop(self):
        """End the log and close its file."""
        self._stop.set()
        self._thread.join(timeout=2.0)

    def row(self, t_wall):
        """Return one row: the times, then each joint's measured and ordered angle ('' unknown)."""
        now, measured, raw = self._now(), self._measured(), self._orders()
        cells = [f'{t_wall:.3f}', f'{now:.3f}']
        for name, slot in self._slots.items():
            q, at = measured.get(name, (None, 0.0))
            cells.append('' if q is None or now - at > STALE_SEC else f'{q:.4f}')
            cells.append('' if raw is None else f'{order_of(raw, slot):.4f}')
        return cells

    def _loop(self):
        """Write the header, then a row every 1/JOINT_RATE_HZ s, never two to catch up."""
        try:
            with open(self._path, 'w', newline='') as file:
                out = csv.writer(file)
                out.writerow(['t_wall', 't_ros'] + [
                    column for name in self._slots for column in (name, f'{name}_order')])
                start = due = time.monotonic()
                while not self._stop.wait(max(0.0, due - time.monotonic())):
                    now = time.monotonic()
                    out.writerow(self.row(now - start))
                    self.rows += 1
                    if self.rows % FLUSH_ROWS == 0:
                        file.flush()
                    due = max(due + 1.0 / JOINT_RATE_HZ, now)
        except Exception as error:     # a full disk, a node that is shutting down
            self.error = str(error)
