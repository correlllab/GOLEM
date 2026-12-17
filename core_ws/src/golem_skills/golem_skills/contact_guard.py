"""
Judge each arm for the contact guard: a hand held or pushed off its target by contact.

Two signals per arm, each judged once it has lasted its window:

- proximity, the trigger: how far an arm joint's measured q (/joint_states) is past its target
  clip, the arm policy's limit `clip_inset` inside the joint's profile limit (golem_safety's
  e-stop 1 deg inside it, the clip 0.084 rad inside that). The arm controllers never command
  past the clip, so a joint there is pushed by contact or load toward the e-stop; in the Blocks
  sim every wrist e-stop latched after 140 ms or more past the clip.
- tracking error, logged only: the largest |q - q_target| over the arm's elbow and wrist
  joints, q_target the latest /lowcmd target golem_safety relays. Moves in free air keep it
  small (in the Blocks sim under lmg_deploy, servo, descent and climb goals: median 0.06 rad,
  p95 0.16 rad of 100 ms-sustained error), but 1 in 18 such moves crossed 0.15 rad without
  coming near an e-stop, too often to stop on.
"""
import os
from collections import deque

import yaml

# the joints whose tracking error is logged, by golem_safety profile name suffix
TRACKED = ('elbow_joint', 'wrist_roll_joint', 'wrist_pitch_joint', 'wrist_yaw_joint')
# the arm joints, by name prefix and the profile's arm slots (13-26 on the H1-2)
ARM_PREFIX = {'left': 'left_', 'right': 'right_'}
ARM_SLOT_NAMES = ('shoulder', 'elbow', 'wrist')
# the arm moves it judges, by the skills' move tags: the hand near an object or support
GUARDED_TAGS = ('visual servo', 'place servo', 'descent', 'onto the release',
                'climb after')


def guarded(tag):
    """Return whether an arm move tagged `tag` is one the contact guard judges."""
    return any(key in tag for key in GUARDED_TAGS)


def load_arm_joints(robot):
    """
    Return {arm: {joint name: (slot, lower, upper)}} of every arm joint in golem_safety's profile.

    Limits in rad. Returns {} when golem_safety is not installed, so the guard is off
    rather than the skills down.
    """
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('golem_safety'),
                            'robots', f'{robot}.yaml')
        with open(path) as f:
            profile = yaml.safe_load(f)
    except (LookupError, OSError, ImportError):
        return {}
    out = {}
    for joint in profile['joints']:
        name = joint['name']
        for arm, prefix in ARM_PREFIX.items():
            if name.startswith(prefix) and any(k in name for k in ARM_SLOT_NAMES):
                lo, hi = joint['position']
                out.setdefault(arm, {})[name] = (int(joint['slot']), float(lo), float(hi))
    return out


class _Window:
    """Keep one arm signal's recent samples and give its least value over a window."""

    def __init__(self, sustain_sec):
        """`sustain_sec`: s of robot time the signal must last."""
        self.sustain_sec = float(sustain_sec)
        self.samples = deque()

    def add(self, now, value):
        """Add a sample at robot time `now` [s]."""
        self.samples.append((now, value))
        while self.samples and self.samples[0][0] < now - 2.0 * self.sustain_sec - 0.5:
            self.samples.popleft()

    def sustained(self, now):
        """
        Return the least value over the last sustain_sec, or None.

        None without a sample at or before the window's start (the window does not span
        sustain_sec) or when the newest sample is older than sustain_sec.
        """
        if not self.samples or now - self.samples[-1][0] > self.sustain_sec:
            return None
        if self.samples[0][0] > now - self.sustain_sec:
            return None
        return min(v for t, v in self.samples if t >= now - self.sustain_sec)


class ContactGuard:
    """Track each arm's clip proximity and tracking error; say when either has lasted."""

    def __init__(self, arm_joints, clip_inset, proximity_sec, track_threshold, track_sec,
                 depth=0.0):
        """
        Set up the clips and the windows of every arm in `arm_joints`.

        `arm_joints`: load_arm_joints's map. `clip_inset` [rad]: the clip's distance inside
        each profile limit. `proximity_sec`: s past the clip that trips. `track_threshold`
        [rad] and `track_sec` [s]: the tracking error that is logged. `depth` [rad]: how far
        past the clip a joint must be to count.
        """
        self.depth = float(depth)
        self.clips = {arm: {name: (lo + clip_inset, hi - clip_inset)
                            for name, (_, lo, hi) in joints.items()}
                      for arm, joints in arm_joints.items()}
        self.tracked = {arm: {name: slot for name, (slot, _, _) in joints.items()
                              if name.endswith(TRACKED)}
                        for arm, joints in arm_joints.items()}
        self.track_threshold = float(track_threshold)
        self._targets = None
        self._past = {arm: _Window(proximity_sec) for arm in arm_joints}
        self._error = {arm: _Window(track_sec) for arm in arm_joints}
        # arm -> (joint, rad past its clip) of the latest sample
        self._worst = {}

    def set_targets(self, targets):
        """Keep the latest relayed targets: a sequence of q [rad] indexed by slot."""
        self._targets = list(targets)

    def update(self, now, positions):
        """Add one sample per arm from {joint name: q [rad]} at robot time `now` [s]."""
        for arm, clips in self.clips.items():
            past = [(max(lo - positions[name], positions[name] - hi), name)
                    for name, (lo, hi) in clips.items() if name in positions]
            if past:
                worst = max(past)
                self._worst[arm] = (worst[1], worst[0])
                self._past[arm].add(now, worst[0])
            if self._targets is not None:
                errs = [abs(positions[name] - self._targets[slot])
                        for name, slot in self.tracked[arm].items()
                        if name in positions and slot < len(self._targets)]
                if errs:
                    self._error[arm].add(now, max(errs))

    def past_clip(self, arms, now):
        """Return (arm, joint, rad past its clip) of the first of `arms` past depth long enough."""
        for arm in arms:
            value = self._past[arm].sustained(now) if arm in self._past else None
            if value is not None and value > self.depth:
                return arm, self._worst[arm][0], value
        return None

    def tracking(self, arms, now):
        """Return (arm, sustained error) of the first of `arms` over the threshold, or None."""
        for arm in arms:
            value = self._error[arm].sustained(now) if arm in self._error else None
            if value is not None and value > self.track_threshold:
                return arm, value
        return None

    def reset(self):
        """Forget the history (a new move starts from a clean window)."""
        for window in list(self._past.values()) + list(self._error.values()):
            window.samples.clear()
