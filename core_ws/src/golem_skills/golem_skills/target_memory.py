"""
Remember where each named object was last seen, as a coarse hint to aim a hand camera.

ObjectMemory keeps one Entry per object name (perception_name, case-folded): its last
known point in the skills' world frame (FAST-LIO's camera_init), the robot time it was
written, what wrote it (a camera, a place, or a grasp holding it) and the pelvis's
world position then. The grasp, place and locate skills write it on every successful
detection, a grasp marks the object held by its arm, and a place moves it to where the
hand released it. A hold the gripper no longer reads (it closed on nothing or opened)
is let go by the reader (hand_look.find_target).

Two trust rules. hint(): an entry may aim a hand camera (the aimed look). It is refused
when the object is held (the caller says so instead of searching the table), when it is
older than MEMORY_MAX_AGE_SEC (the scene may have changed), and when the pelvis has
moved more than MEMORY_MAX_MOVED_M in the world frame since it was written: the world
frame drifts about 2 % of the path walked, and the straight distance is a lower bound on
that path, so past it the drift can exceed the aimed look's margin (AIM_MARGIN_M).
fresh(): an entry may stand in for a detection, as /skill/place's target (its `top`):
seen by a hand camera (a close, top-down view of the top face), or set down by
/skill/place with its top known from the release (the hand at the opening, the grasp's
bottom point and the object's height), at most FRESH_MAX_AGE_SEC ago, with the pelvis
within FRESH_MAX_MOVED_M of where it was then, and not moved since (not held). An
entry of an object something was placed on keeps the object's own top, not the stack's.
known(): an entry may say which object a name means: its `corners`, projected into a
picture, are where to look for it (target_view.py). It takes a usable hint with corners
that no search has missed since (doubt()). `by_name` tells that nobody pointed at the
object: it was the only one of its name in the picture where it was found.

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
# part of an aimed hand image (look_aim.AIM_XY's margin to the occluded edge at
# look_aim.LOOK_DEPTH_M[0]); the drift budget below is set from it
AIM_MARGIN_M = 0.05
# m the pelvis may have moved in the world frame since an entry was written: 2 % drift
# of the path walked stays under AIM_MARGIN_M up to 2.5 m
MEMORY_MAX_MOVED_M = 2.5
# s of robot time a hand-camera entry may stand in for a detection: a grasp, its lift
# and the carry toward the target take 60-120 s in the Blocks sim
FRESH_MAX_AGE_SEC = 180.0
# m the pelvis may have moved in the world frame since a fresh entry was written: the
# 2 % drift of 0.15 m is 3 mm, below what the place's descent corrects (5 mm); a step
# of the base walks further and makes the entry a hint only
FRESH_MAX_MOVED_M = 0.15
# what may write an entry
SOURCES = ('head', 'left_hand', 'right_hand', 'placed', 'grasped', 'pointed')
# the sources that are a camera's view of the object, where it stood then
SEEN_SOURCES = ('head', 'left_hand', 'right_hand')
# the sources whose entries fresh() accepts: a hand camera's view of the top face, or
# a place's release with the top known (in the Blocks sim the released blocks stood
# 1-9 mm from where the release put them; the verification look's own measure of the
# placed block erred by 26-46 mm), the place's best estimate when no camera sees it, or a
# free spot a caller pointed at (skills/point_object.py)
FRESH_SOURCES = ('left_hand', 'right_hand', 'placed', 'pointed')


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
    # (x, y, z) m in `frame`: the centre of its top face, or None
    top: Optional[tuple] = None
    # (x, y, z) m in `frame`: the point of its bottom face under its centre (the
    # support seen around it, grasp.held_object_bottom), or None
    bottom: Optional[tuple] = None
    # 8 x (x, y, z) m in `frame`: the box around its points (target_view.cloud_corners), or
    # None
    corners: Optional[tuple] = None
    # whether it was found by its name alone, not pointed at
    by_name: bool = True
    # whether the entry no longer says which object the name means: a search did not find it
    # there, or the name fitted several
    doubted: bool = False
    # whether the picture's edge cut the object: the fields are those of the part in view
    cut: bool = False
    # m the held object reaches from the hand's pinch point, as measured at its grasp, or None
    reach: Optional[float] = None

    def corners_at(self, point):
        """Return `corners` moved so that their centre is `point` (in `frame`), or None."""
        if self.corners is None:
            return None
        c = np.asarray(self.corners, dtype=float)
        return xyz_rows(c - c.mean(axis=0) + np.asarray(point, dtype=float))


def xyz_rows(points):
    """Return points as a tuple of float (x, y, z) tuples, or None for None."""
    return None if points is None else tuple(tuple(float(v) for v in p) for p in points)


class ObjectMemory:
    """Keep the last known Entry of each named object; thread-safe."""

    def __init__(self):
        """Start empty."""
        self._lock = threading.Lock()
        self._entries = {}
        # key -> the name as first given, for every object remembered or noted
        self._names = {}

    def remember(self, name, point, frame, stamp, source, pelvis=None, top=None, bottom=None,
                 corners=None, by_name=True, doubted=False, cut=False):
        """Store where `name` was seen (Entry's fields); it is no longer held."""
        if source not in SOURCES:
            raise ValueError(f'unknown memory source {source!r}')
        entry = Entry(name, tuple(float(v) for v in point), frame, float(stamp), source,
                      None if pelvis is None else tuple(float(v) for v in pelvis), None,
                      None if top is None else tuple(float(v) for v in top),
                      None if bottom is None else tuple(float(v) for v in bottom),
                      xyz_rows(corners), by_name, doubted, cut)
        with self._lock:
            self._entries[memory_key(name)] = entry
            self._names.setdefault(memory_key(name), name)
        return entry

    def note(self, name):
        """Add `name` to the names a look refreshes (names(), a goal's target), if new."""
        with self._lock:
            self._names.setdefault(memory_key(name), name)

    def clear(self):
        """Forget every object, its entry and its hold; return (entries, holds) forgotten."""
        with self._lock:
            held = sum(1 for e in self._entries.values() if e.held_by is not None)
            n = len(self._names)
            self._entries = {}
            self._names = {}
        return n, held

    def names(self):
        """Return every object name the memory knows (remembered or noted), oldest first."""
        with self._lock:
            return list(self._names.values())

    def hold(self, name, arm, stamp, reach=None):
        """
        Mark `name` held by `arm`; any other object that arm held is released in place.

        `reach`: m it reaches from the hand's pinch point, None when nobody measured it.
        """
        key = memory_key(name)
        with self._lock:
            for k, e in list(self._entries.items()):
                if e.held_by == arm and k != key:
                    self._entries[k] = replace(e, held_by=None)
            old = self._entries.get(key)
            self._entries[key] = (replace(old, held_by=arm, stamp=float(stamp), source='grasped',
                                          reach=reach)
                                  if old is not None else
                                  Entry(name, (np.nan,) * 3, '', float(stamp), 'grasped',
                                        None, arm, reach=reach))

    def release(self, arm, point, frame, stamp, pelvis=None, top=None, bottom=None):
        """
        Put the object `arm` holds at `point`; return its name, or None if none was held.

        `top`, `bottom`: its top-face centre and bottom point in `frame`, when the
        place knows them (then fresh() accepts the entry); None otherwise. With them
        `point` is its middle, and its corners move there with it.
        """
        def xyz(v):
            """Return `v` as a float tuple, or None."""
            return None if v is None else tuple(float(c) for c in v)

        with self._lock:
            for k, e in self._entries.items():
                if e.held_by == arm:
                    self._entries[k] = Entry(e.name, xyz(point), frame, float(stamp), 'placed',
                                             xyz(pelvis), None, xyz(top), xyz(bottom),
                                             None if top is None else e.corners_at(point),
                                             e.by_name, e.doubted)
                    return e.name
        return None

    def let_go(self, name):
        """Mark `name` no longer held, its point left where it was last seen."""
        key = memory_key(name)
        with self._lock:
            e = self._entries.get(key)
            if e is not None:
                self._entries[key] = replace(e, held_by=None)

    def doubt(self, name):
        """Keep `name`'s entry as a hint only: it was not found there."""
        key = memory_key(name)
        with self._lock:
            e = self._entries.get(key)
            if e is not None:
                self._entries[key] = replace(e, doubted=True)

    def held_reach(self, arm):
        """Return the m what `arm` holds reaches from its pinch point, or None (hold())."""
        with self._lock:
            return next((e.reach for e in self._entries.values() if e.held_by == arm), None)

    def held_by(self, arm):
        """Return the name of the object `arm` holds, or None."""
        with self._lock:
            for e in self._entries.values():
                if e.held_by == arm:
                    return e.name
        return None

    def with_bottom(self):
        """Return the entries whose bottom is known, of objects not held."""
        with self._lock:
            return [e for e in self._entries.values()
                    if e.bottom is not None and e.held_by is None]

    def with_top(self):
        """Return the entries whose top-face centre is known, of objects not held."""
        with self._lock:
            return [e for e in self._entries.values()
                    if e.top is not None and e.held_by is None]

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

    def known(self, name, now, pelvis=None):
        """Return `name`'s Entry when it says which object is meant and where, else None."""
        e, _ = self.hint(name, now, pelvis)
        return None if e is None or e.corners is None or e.doubted else e

    def fresh(self, name, now, pelvis):
        """
        Return (Entry, None) when `name`'s entry may stand in for a detection, else (None, why).

        `now`: s of robot time; `pelvis`: the pelvis's (x, y, z) in the entry's frame now,
        or None (then nothing is fresh). See the module docstring for the rule.
        """
        e = self.recall(name)
        if e is None:
            return None, f'{name!r} is not in memory'
        if e.held_by is not None:
            return None, f'{name!r} is held in the {e.held_by} hand'
        if e.source not in FRESH_SOURCES or e.top is None:
            return None, (f'{name!r} was last seen by the {e.source}' + (
                ', its top unknown' if e.source in FRESH_SOURCES else ', not a hand camera'))
        age = now - e.stamp
        if age > FRESH_MAX_AGE_SEC:
            return None, f'{name!r} was seen {age:.0f} s ago, more than {FRESH_MAX_AGE_SEC:.0f} s'
        if pelvis is None or e.pelvis is None:
            return None, 'the pelvis position is unknown'
        moved = float(np.linalg.norm(np.subtract(pelvis, e.pelvis)))
        if moved > FRESH_MAX_MOVED_M:
            return None, (f'the pelvis has moved {moved:.2f} m since {name!r} was seen, '
                          f'more than {FRESH_MAX_MOVED_M:.2f} m')
        return e, None
