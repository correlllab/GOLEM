"""
Decide when a control node releases the sim's elastic band, with no ROS.

By default the policy must be running, and the arm controller up (its first
/left_grasp_frame_pose) or band.max_wait passed since start (poll). With
band.release_before_policy the release comes first, once the policy may start, and the
policy waits for its confirmed release (poll_first).
"""

__all__ = ['BandRelease']


class BandRelease:
    """
    Request /elastic_band/toggle at most once and treat its reply as final.

    SAFETY: /elastic_band/toggle flips the band state, so a second call could hang a free
    robot or drop a held one.
    """

    def __init__(self, enabled: bool, max_wait: float):
        """Ask only when enabled; max_wait s of robot time after start with no arm pose."""
        self.enabled = enabled
        self.max_wait = max_wait
        self.released = False
        self.service_missing = False
        self._in_flight = False
        self._called = False

    def poll(
        self,
        now: float,
        running_since: float | None,
        arm_pose_seen: bool,
        service_ready: bool,
    ) -> str | None:
        """Return reason to call /elastic_band/toggle now and mark in flight, else None."""
        if not self.enabled or self._called or running_since is None:
            return None
        if arm_pose_seen:
            reason = 'the policy runs and the arm controller is up (/left_grasp_frame_pose)'
        elif now - running_since >= self.max_wait:
            reason = (
                f'the policy has run for {self.max_wait:.0f} s, the maximum wait '
                '(band.max_wait), with no /left_grasp_frame_pose from the arm controller'
            )
        else:
            return None
        self.service_missing = not service_ready
        if not service_ready:
            return None
        self._in_flight = self._called = True
        return reason

    def poll_first(self, may_start: bool, service_ready: bool) -> bool:
        """Return whether to call /elastic_band/toggle before starting the policy."""
        if not self.enabled or self._called or not may_start:
            return False
        self.service_missing = not service_ready
        if not service_ready:
            return False
        self._in_flight = self._called = True
        return True

    @property
    def awaiting(self) -> bool:
        """Return whether the single call is currently in flight."""
        return self._in_flight

    @property
    def called(self) -> bool:
        """Return whether the single call has been asked for."""
        return self._called

    def result(self, released: bool) -> bool:
        """Record the single call's outcome; return True only if it was awaited."""
        if not self._in_flight:
            return False
        self._in_flight = False
        self.released = released
        return True
