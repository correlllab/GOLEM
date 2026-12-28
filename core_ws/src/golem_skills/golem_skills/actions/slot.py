"""Let one skill at a time move the robot."""

import threading


class SkillSlot:
    """Hold which skill runs now."""

    def __init__(self):
        """Start free."""
        self._lock = threading.Lock()
        self._owner = None

    def enter(self, name):
        """Take the slot for `name`; return None, or why not. One that is in must leave()."""
        with self._lock:
            if self._owner is not None:
                return f'busy: {self._owner} is running'
            self._owner = name
            return None

    def leave(self):
        """Free the slot."""
        with self._lock:
            self._owner = None
