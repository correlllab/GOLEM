"""
Put the lidar's scans together over time, so that nothing depends on how many come a second.

The MID-360 fires 200,000 points a second in a pattern that does not repeat, and its driver cuts
them into `publish_freq` scans: at 30 a second one scan holds a third of the points of one at 10,
and only part of what the lidar sees. What needs a full look gathers the scans of a time, and what
waits for a transform waits a time. Nothing here has to be told the driver's rate. No ROS here.
"""

import numpy as np

# s by which a stamp may come early: less than the time between two scans up to 30 a second
EARLY = 0.025
# s without a scan after which a first look starts anew
GAP = 0.3
# s of scans put together for one look at the floor: together they show what the lidar can see
LOOK = 0.1


def seconds_of(msg):
    """Return the stamp of a message in s."""
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def drop_old(queue, span):
    """
    Drop from a deque of messages those `span` s or more older than the newest; return how many.

    Those from no earlier time than the newest go too: the clock was set back, or stands.
    """
    last, count = queue.pop(), len(queue)
    keep = [msg for msg in queue if 0.0 < seconds_of(last) - seconds_of(msg) < span - 1e-6]
    if len(keep) < count:
        queue.clear()
        queue.extend(keep)
    queue.append(last)
    return count - len(keep)


class Gather:
    """Put scans together until they cover `span` s, and then again from there."""

    def __init__(self, span):
        """Start without a scan; span: s."""
        self.span = span
        self._since = None   # s, stamp of the last scan of the look before; None: no look yet
        self._scans = []     # (stamp s, points) of those after it

    def add(self, stamp, points):
        """
        Take one scan; return the points (n, 3) of the whole look when it ends one, else None.

        stamp: s. SAFETY: the first look is never a part of one: it counts from its first scan,
        and anew after a GAP. A later look counts from the one before, as one scan may be all of
        it, and leaves out what is older than `span`: after a pause it may hold little.
        """
        last = self._scans[-1][0] if self._scans else self._since
        if last is not None and stamp < last:   # the clock was set back
            self._since, self._scans = None, []
        elif self._scans and stamp == last:
            self._scans.pop()
        elif self._since is None and self._scans and stamp - last > GAP:
            self._scans = []
        elif self._since is not None:
            self._scans = [s for s in self._scans if stamp - s[0] <= self.span + EARLY]
        self._scans.append((stamp, points))
        since = self._scans[0][0] if self._since is None else self._since
        if stamp - since < self.span - EARLY:
            return None
        look = np.vstack([points for _, points in self._scans])
        self._since, self._scans = stamp, []
        return look
