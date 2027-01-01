"""
Hold a level frame on the floor the lidar sees, slowly, against FAST-LIO's drift.

FAST-LIO's height wanders by centimetres and its tilt by a degree over minutes. The floor round the
robot shows both. FloorHold turns the clouds of a frame that ought to be level, with the floor at
z = 0, into small corrections of that frame. No ROS here: golem_slam.level_odom feeds it, and a
cloud is scan_time.LOOK s of scans, as one scan of a fast driver shows too little.

SAFETY: a correction is no motion of the robot. It turns the frame about the pelvis, so the
robot's x and y stay, and it is slower than any limit of golem_slam.odometry_watch, so an odometry
that jumps or runs away still trips it. What lies farther off than a drift can is left as it is
and told to the caller.
"""

from collections import deque

import numpy as np

# m round the robot in which the floor is looked for, and m over or under z = 0
REACH, BAND = 3.5, 0.2
# m: the floor's points lie this far off its plane at most
NOISE = 0.04
# m: this near to the robot there must be floor too. A lower floor beyond an edge is not its own
NEAR = 1.6
# what a floor must show: points, and eighths of the circle round the robot with SECTOR_POINTS,
# in all and within NEAR
POINTS, SECTOR_POINTS, SECTORS, NEAR_SECTORS = 250, 12, 4, 2
# SAFETY: the most points, as shares of the floor's, that may lie under it (a step down, a mirror)
# and just over it (a platform, a ramp's foot)
UNDER, OVER = 0.03, 0.5
# SAFETY: m and rad the floor may be off. More is another surface, a ramp or a runaway
MAX_OFF, MAX_TILT = 0.08, np.radians(2.0)
# SAFETY: m and rad of all corrections together
MAX_OFF_SUM, MAX_TILT_SUM = 0.3, np.radians(3.0)
# clouds in a row that must agree, within this many m, and s they may span
CLOUDS, AGREE, SPAN = 5, 0.025, 1.5
# m/s and rad/s of a correction at most, and s in which it takes up what is less
RATE, TILT_RATE, SETTLE = 0.01, np.radians(0.2), 1.0
# s a correction counts for at most, so that it is no jump after a pause of the clouds
PAUSE = 0.2


def see_floor(points):
    """
    Return ((height m, slope x, slope y), '') of the floor in one cloud, or (None, why not).

    points: (n, 3) m without the robot's body, x and y from the robot's place, z from where the
    floor ought to be. The floor is the lowest level surface round the robot.
    """
    r = np.hypot(points[:, 0], points[:, 1])
    points, r = points[r < REACH], r[r < REACH]
    low = np.abs(points[:, 2]) < BAND
    around, r = points[low], r[low]
    if len(around) < POINTS:
        return None, 'too few points of a floor'
    counts, edges = np.histogram(around[:, 2], np.arange(-BAND, BAND + 0.02, 0.02))
    # two bins together, as a floor can lie on the edge between them
    pairs = counts[:-1] + counts[1:]
    plane = np.array([edges[np.flatnonzero(pairs >= 0.4 * pairs.max())[0] + 1], 0.0, 0.0])
    a = np.column_stack([np.ones(len(around)), around[:, :2]])
    # wide at first, as a floor tilted by MAX_TILT leaves its mean height by 0.1 m at REACH
    for width in (0.1, 0.07, NOISE, NOISE, NOISE):
        on = np.abs(around[:, 2] - a @ plane) < width
        if on.sum() < POINTS:
            return None, 'too few points of a floor'
        plane = np.linalg.lstsq(a[on], around[on, 2], rcond=None)[0]
    over = around[:, 2] - a @ plane
    on = np.abs(over) < NOISE
    eighth = np.floor(np.arctan2(around[on, 1], around[on, 0]) / (np.pi / 4.0)).astype(int) % 8
    seen = np.bincount(eighth, minlength=8) >= SECTOR_POINTS
    near = np.bincount(eighth[r[on] < NEAR], minlength=8) >= SECTOR_POINTS
    if seen.sum() < SECTORS or near.sum() < NEAR_SECTORS:
        return None, 'no floor on enough sides'
    under = points[:, 2] - plane[0] - points[:, :2] @ plane[1:] < -NOISE
    if under.sum() > UNDER * on.sum():
        return None, 'something lies below the floor'
    if (over > NOISE).sum() > OVER * on.sum():
        return None, 'something low covers the floor'
    return plane, ''


class FloorHold:
    """Correct a frame, cloud by cloud, until the floor round the robot is level at z = 0."""

    def __init__(self):
        """Start without a cloud."""
        self._seen = deque(maxlen=CLOUDS)   # (stamp s, plane)
        self._stamp = None                  # s, of the last correction
        self.total = np.zeros(3)            # m, and slopes, of all corrections
        self.away = 0.0                     # s since the cloud before that showed a floor
        self._floor_at = None               # s, stamp of the last cloud that did
        self.lost = False                   # the floor is farther off than a drift can bring it

    def add(self, stamp, points):
        """
        Take one cloud; return (the correction or None, why there is none).

        stamp: s; points: as in see_floor(), in the frame as it was corrected last. The correction
        is (height m, slope x, slope y) of the plane to be taken for level and 0: correction().
        """
        plane, why = see_floor(points)
        if plane is None:   # nothing is known of a lost floor either: it stays lost
            self._seen.clear()
            return None, why
        self.away = 0.0 if self._floor_at is None else stamp - self._floor_at
        self._floor_at = stamp
        self.lost = False
        if abs(plane[0]) > MAX_OFF or np.hypot(*plane[1:]) > np.tan(MAX_TILT):
            self._seen.clear()
            self.lost = True
            return None, (f'the floor is {plane[0]:+.2f} m and '
                          f'{np.degrees(np.arctan(np.hypot(*plane[1:]))):.1f} deg off: '
                          'more than a drift')
        if self._seen and not 0.0 < stamp - self._seen[-1][0] <= SPAN:
            self._seen.clear()
            self._stamp = None
        self._seen.append((stamp, plane))
        planes = np.array([p for _, p in self._seen])
        if len(planes) < CLOUDS or stamp - self._seen[0][0] > SPAN or np.ptp(planes[:, 0]) > AGREE:
            return None, ''
        last = self._seen[-2][0] if self._stamp is None else max(self._stamp, self._seen[-2][0])
        dt, off = min(PAUSE, stamp - last), np.median(planes, axis=0)
        self._stamp = stamp
        step = off * min(1.0, dt / SETTLE)
        step[0] = np.clip(step[0], -RATE * dt, RATE * dt)
        step[1:] *= min(1.0, TILT_RATE * dt / max(np.hypot(*step[1:]), 1e-9))
        total = self.total + step
        if (abs(total[0]) > max(MAX_OFF_SUM, abs(self.total[0]))
                or np.hypot(*total[1:]) > max(MAX_TILT_SUM, np.hypot(*self.total[1:]))):
            self.lost = True
            return None, (f'the floor has moved {total[0]:+.2f} m and '
                          f'{np.degrees(np.hypot(*total[1:])):.1f} deg since the start')
        self.total = total
        self._seen = deque(((t, p - step) for t, p in self._seen), maxlen=CLOUDS)
        return step, ''


def correction(step, pelvis):
    """
    Return (rot, trans) that makes the plane `step` level and puts it at z = 0.

    step: (height m under the robot, slope x, slope y); pelvis: (x, y, z) m, which keeps its x
    and y: the frame turns about it.
    """
    height, sx, sy = step
    angle = np.arctan(np.hypot(sx, sy))
    rot = np.eye(3)
    if angle > 0.0:
        x, y = np.array([-sy, sx]) / np.hypot(sx, sy)   # the axis, level
        k = np.array([[0.0, 0.0, y], [0.0, 0.0, -x], [-y, x, 0.0]])
        rot += np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k
    pelvis = np.asarray(pelvis, dtype=float)
    return rot, pelvis - rot @ pelvis - np.array([0.0, 0.0, height])
