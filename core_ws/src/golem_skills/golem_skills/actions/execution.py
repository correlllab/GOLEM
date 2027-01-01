"""Track the deadline, feedback and terminal result of one skill goal."""


class GoalRun:
    """Manage a goal using its caller's clock and timeout in seconds."""

    def __init__(self, node, goal_handle, action_type, now, timeout):
        """Allocate separate feedback and result messages for this goal."""
        self._node = node
        self._gh = goal_handle
        self._now = now
        self.feedback = action_type.Feedback()
        self.result = action_type.Result()
        self.deadline = now() + timeout

    def remaining(self):
        """Return seconds left, clamped to zero."""
        return max(0.0, self.deadline - self._now())

    def _finish_canceled(self):
        """Acknowledge a requested cancellation before returning its result."""
        self.result.success = False
        self.result.message = 'canceled'
        self._gh.canceled()
        self._node.get_logger().info(self._message('canceled'))
        return self.result

    def _message(self, text):
        """Format a log entry without changing the action result."""
        return text

    def check(self):
        """Finish a canceled or expired goal before starting another phase."""
        if self._gh.is_cancel_requested:
            self._finish_canceled()
            return False
        if self._now() > self.deadline:
            self._abort('skill timeout')
            return False
        return True

    def phase(self, name, progress):
        """Publish feedback only while this goal is still running."""
        if not self.check():
            return False
        self.feedback.phase = name
        self.feedback.progress = float(progress)
        self._gh.publish_feedback(self.feedback)
        return True

    def say(self, text):
        """Publish `text` as the feedback's phase, its progress kept; the goal's state stays."""
        self.feedback.phase = text
        self._gh.publish_feedback(self.feedback)

    def _abort(self, message):
        """Publish a failure without adding motion-specific recovery advice."""
        self.result.success = False
        self.result.message = message
        self._gh.abort()
        self._node.get_logger().error(self._message(message))
        return self.result

    def abort(self, message):
        """Prefer an outstanding cancellation over a failure result."""
        if self._gh.is_cancel_requested:
            return self._finish_canceled()
        return self._abort(message)

    def succeed(self, message='ok'):
        """Complete a goal unless cancellation was requested during the last phase."""
        if self._gh.is_cancel_requested:
            return self._finish_canceled()
        self.feedback.phase = 'done'
        self.feedback.progress = 1.0
        self._gh.publish_feedback(self.feedback)
        self.result.success = True
        self.result.message = message
        self._node.get_logger().info(self._message(message))
        self._gh.succeed()
        return self.result


def clear_halts(node):
    """
    Forget the halts the preceding skill goal latched, as the next one starts.

    SAFETY: call it before anything else of the skill, so that a halt that comes meanwhile
    counts. The estop's latch and a silent heartbeat are not touched (arm_halt_reason).
    """
    node._arm_halt_reason = None
    node._stance_halt = None
    node._slid = None


class MotionRun(GoalRun):
    """Apply motion-specific halt handling and robot time to one skill goal."""

    def __init__(self, node, goal_handle, action_type, label):
        """Start a motion goal and clear the preceding goal's halt reasons."""
        super().__init__(node, goal_handle, action_type, node.robot_now,
                         node._timeout_sec(goal_handle.request))
        self._label = label
        clear_halts(node)

    def _message(self, text):
        """Identify the skill in a shared node log."""
        return f'[{self._label}] {text}'

    def phase(self, name, progress):
        """Report motion phase transitions to the operator."""
        if not super().phase(name, progress):
            return False
        self._node.get_logger().info(self._message(f'phase={name}'))
        return True

    def abort(self, message):
        """Include the balance guard's suggested recovery step at most once."""
        stance = getattr(self._node, '_stance_halt', None)
        if stance and 'step dx=' not in message:
            message = f'{message}; {stance}'
        return super().abort(message)
