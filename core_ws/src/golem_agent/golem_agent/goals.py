"""Follow one action goal from its request to its result, and cancel it at any point."""

import threading

from action_msgs.msg import GoalStatus


class Refused(RuntimeError):
    """Say why a goal or call was not sent."""


class GoalCall:
    """
    Track one sent goal; every method is callable from any thread.

    feedback is the newest feedback message, None before the first. After done(), result is the
    action's result message and status its GoalStatus, or both are None and error says why the
    server never ran the goal. STATUS_SUCCEEDED only says how the goal ended: read the result's
    own success and message too.
    """

    def __init__(self, name, client, goal, logger):
        """Send `goal`."""
        self.name = name
        self.feedback = None
        self.result = None
        self.status = None
        self.error = ''
        self._client = client
        self._logger = logger
        self._lock = threading.Lock()
        self._handle = None
        self._cancel_requested = False
        self._ended = threading.Event()
        client.send_goal_async(goal, feedback_callback=self._on_feedback).add_done_callback(
            self._on_reply)

    def done(self):
        """Return whether the goal has ended."""
        return self._ended.is_set()

    def wait(self, timeout=None):
        """
        Block up to `timeout` s of wall time for the end; return done().

        Never call it from a callback of the node: it would stop the executor that ends it.
        """
        return self._ended.wait(timeout)

    @property
    def succeeded(self):
        """Return whether the action ended as succeeded."""
        return self.status == GoalStatus.STATUS_SUCCEEDED

    @property
    def handle(self):
        """Return the client goal handle, None until the server has accepted."""
        with self._lock:
            return self._handle

    def cancel(self):
        """Ask the server to cancel, as soon as it has accepted; the goal ends later (done())."""
        with self._lock:
            if self._cancel_requested or self.done():
                return
            self._cancel_requested = True
            handle = self._handle
        if handle is not None:
            self._send_cancel(handle)

    def drop_if_lost(self):
        """End the goal when its server is gone, as no result can come any more."""
        if not self.done() and not self._client.server_is_ready():
            # SAFETY: the server may only be out of reach, its goal still running
            self.cancel()
            self._end(error='the action server is gone')

    def _on_feedback(self, message):
        """Keep the newest feedback."""
        self.feedback = message.feedback

    def _on_reply(self, future):
        """Take the server's answer to the goal request."""
        try:
            handle = future.result()
        except Exception as exc:
            self._end(error=f'the goal request failed: {exc}')
            return
        if not handle.accepted:
            self._end(error='the server rejected the goal')
            return
        with self._lock:
            self._handle = handle
            cancel = self._cancel_requested
        handle.get_result_async().add_done_callback(self._on_result)
        # SAFETY: a cancel asked for before the acceptance must still reach the server
        if cancel:
            self._send_cancel(handle)

    def _send_cancel(self, handle):
        """Send the cancel request and report one the server does not take."""
        def check(future):
            """Log a refused or failed cancel."""
            try:
                taken = bool(future.result().goals_canceling)
            except Exception as exc:
                self._logger.error(f'{self.name}: cancel failed: {exc}')
                return
            if not taken and not self.done():
                self._logger.error(f'{self.name}: the server did not take the cancel')

        handle.cancel_goal_async().add_done_callback(check)

    def _on_result(self, future):
        """Take the goal's result."""
        try:
            response = future.result()
        except Exception as exc:
            self._end(error=f'the result request failed: {exc}')
            return
        self._end(response.result, response.status)

    def _end(self, result=None, status=None, error=''):
        """Record how the goal ended, once."""
        with self._lock:
            if self.done():
                return
            self.result, self.status, self.error = result, status, error
            self._ended.set()
