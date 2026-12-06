"""
Remember where each named object was last seen, as a coarse hint to aim a hand camera.

ObjectMemory keeps one Entry per object name (perception_name, case-folded): its last
known point in the skills' world frame (FAST-LIO's camera_init), the robot time it was
written, what wrote it (a camera, a place, or a grasp holding it) and the pelvis's
world position then. The grasp, place and locate skills write it on every successful
detection, a grasp marks the object held by its arm, and a place moves it to where the
hand released it. A hold the gripper no longer reads (it closed on nothing or opened)
is let go by the reader (hand_look.find_target).

The trust policy (hint): an entry is a hint for WHERE TO LOOK, never a grasp or release
target; the skills always detect again before they move toward an object. It is refused
when the object is held (the caller says so instead of searching the table), when it is
older than MEMORY_MAX_AGE_SEC (the scene may have changed), and when the pelvis has
moved more than MEMORY_MAX_MOVED_M in the world frame since it was written: the world
frame drifts about 2 % of the path walked, and the straight distance is a lower bound on
that path, so past it the drift can exceed the aimed look's margin (AIM_MARGIN_M).

This module imports no ROS package.
"""

from dataclasses import dataclass, replace
import threading
from typing import Optional

import numpy as np


# s of robot time an entry stays a usable hint: long enough for a locate, a step in
# and a few grasps; a scene untouched for longer is not trusted to be unchanged
MEMORY_MAX_AGE_SEC = 900.0
# m: the half-width a remembered point may be off and still fall in the unoccluded
# part of an aimed hand image (look_aim.AIM_PIXEL's margin to the occluded edge at
# look_aim.AIM_DEPTHS_M[0]); the drift budget below is set from it
AIM_MARGIN_M = 0.05
# m the pelvis may have moved in the world frame since an entry was written: 2 % drift
# of the path walked stays under AIM_MARGIN_M up to 2.5 m
MEMORY_MAX_MOVED_M = 2.5
# what may write an entry
SOURCES = ('head', 'left_hand', 'right_hand', 'placed', 'grasped')


def memory_key(name):
    """Return the memory's key for an object name: lower-case, single-spaced."""
    return ' '.join(str(name).lower().split())


@dataclass(frozen=True)
class Entry:
    """Hold what the memory knows of one object."""

    name: str
    # (x, y, z) m in `frame`
    point: tuple
    # the anchor frame of `point` (the skills' world frame, or 'pelvis' without one)
    frame: str
    # s of robot time it was written
    stamp: float
    # one of SOURCES
    source: str
    # (x, y, z) m of the pelvis in `frame` when it was written, or None
    pelvis: Optional[tuple] = None
    # the arm holding the object, or None
    held_by: Optional[str] = None


class ObjectMemory:
    """Keep the last known Entry of each named object; thread-safe."""

    def __init__(self):
        """Start empty."""
        self._lock = threading.Lock()
        self._entries = {}

    def remember(self, name, point, frame, stamp, source, pelvis=None):
        """Store where `name` was seen (`source`: one of SOURCES); it is no longer held."""
        if source not in SOURCES:
            raise ValueError(f'unknown memory source {source!r}')
        entry = Entry(name, tuple(float(v) for v in point), frame, float(stamp), source,
                      None if pelvis is None else tuple(float(v) for v in pelvis))
        with self._lock:
            self._entries[memory_key(name)] = entry
        return entry

    def hold(self, name, arm, stamp):
        """Mark `name` held by `arm`; any other object that arm held is released in place."""
        key = memory_key(name)
        with self._lock:
            for k, e in list(self._entries.items()):
                if e.held_by == arm and k != key:
                    self._entries[k] = replace(e, held_by=None)
            old = self._entries.get(key)
            self._entries[key] = (replace(old, held_by=arm, stamp=float(stamp), source='grasped')
                                  if old is not None else
                                  Entry(name, (np.nan,) * 3, '', float(stamp), 'grasped',
                                        None, arm))

    def release(self, arm, point, frame, stamp, pelvis=None):
        """Put the object `arm` holds at `point`; return its name, or None if none was held."""
        with self._lock:
            for k, e in self._entries.items():
                if e.held_by == arm:
                    self._entries[k] = Entry(
                        e.name, tuple(float(v) for v in point), frame, float(stamp), 'placed',
                        None if pelvis is None else tuple(float(v) for v in pelvis))
                    return e.name
        return None

    def let_go(self, name):
        """Mark `name` no longer held, its point left where it was last seen."""
        key = memory_key(name)
        with self._lock:
            e = self._entries.get(key)
            if e is not None:
                self._entries[key] = replace(e, held_by=None)

    def held_by(self, arm):
        """Return the name of the object `arm` holds, or None."""
        with self._lock:
            for e in self._entries.values():
                if e.held_by == arm:
                    return e.name
        return None

    def recall(self, name):
        """Return the Entry of `name`, or None."""
        with self._lock:
            return self._entries.get(memory_key(name))

    def hint(self, name, now, pelvis=None):
        """
        Return (Entry, None) when `name`'s entry may aim a look, else (None, why).

        `now`: s of robot time; `pelvis`: the pelvis's (x, y, z) in the entry's frame
        now, or None when unknown (the distance check is then skipped). See the module
        docstring for the policy.
        """
        e = self.recall(name)
        if e is None:
            return None, f'{name!r} is not in memory'
        if e.held_by is not None:
            return None, f'{name!r} is held in the {e.held_by} hand'
        age = now - e.stamp
        if age > MEMORY_MAX_AGE_SEC:
            return None, (f'{name!r} was last seen {age:.0f} s ago, more than '
                          f'{MEMORY_MAX_AGE_SEC:.0f} s')
        if pelvis is not None and e.pelvis is not None:
            moved = float(np.linalg.norm(np.subtract(pelvis, e.pelvis)))
            if moved > MEMORY_MAX_MOVED_M:
                return None, (f'the robot has moved {moved:.1f} m since {name!r} was seen, '
                              f'more than {MEMORY_MAX_MOVED_M:.1f} m')
        return e, None
