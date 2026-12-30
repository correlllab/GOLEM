"""Wait for ROS services and nested actions using the appropriate clock."""

import threading
import time

from rclpy.action import CancelResponse

# Zero duration means unbounded unless the skill supplies its own default.
DEFAULT_SKILL_TIMEOUT = float('inf')
# s of steady time: the longest a robot-time wait goes without checking its stop event
ROBOT_WAIT_POLL_SEC = 0.01


def await_acceptance(pending, wait, logger):
    """Cancel a late acceptance asynchronously if the caller has already stopped waiting."""
    def cancel_late(reply):
        """Cancel only this request, even if another goal has since been sent."""
        try:
            handle = reply.result()
            if handle is not None and handle.accepted:
                logger.warn('canceling action accepted after the caller stopped waiting')
                handle.cancel_goal_async().add_done_callback(check_cancel)
        except Exception as exc:
            logger.error(f'late action response or cancel failed: {exc}')

    def check_cancel(reply):
        """Report a refused or failed cancellation without blocking the executor."""
        try:
            response = reply.result()
            if response is None or not response.goals_canceling:
                logger.error('late action cancellation was not confirmed')
        except Exception as exc:
            logger.error(f'late action cancellation failed: {exc}')

    handle = None
    try:
        handle = wait(pending)
        return handle
    finally:
        # add_done_callback also runs for a reply received between timeout and registration.
        if handle is None:
            pending.add_done_callback(cancel_late)


class SkillClients:
    """Provide interruptible waits for a node running on a multithreaded executor."""

    def _on_skill_cancel(self, _cancel_request):
        """Accept every cancel request of a skill goal."""
        return CancelResponse.ACCEPT

    def robot_now(self):
        """Return robot time, s: the node's clock under use_sim_time, else the steady clock."""
        if self._sim_time:
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _sleep_robot(self, seconds, stop):
        """
        Wait `seconds` of robot time, or less once `stop` (a threading.Event) is set.

        Return whether `stop` is set. Without use_sim_time it is stop.wait(seconds); under
        it the wait ends with the deadline of sim time, so it lasts while /clock stands
        still, and checks `stop` every ROBOT_WAIT_POLL_SEC of steady time.
        """
        if not self._sim_time:
            return stop.wait(seconds)
        end = self.robot_now() + seconds
        while self.robot_now() < end:
            if stop.wait(ROBOT_WAIT_POLL_SEC):
                return True
        return stop.is_set()

    def _timeout_sec(self, goal, default=DEFAULT_SKILL_TIMEOUT):
        """Return goal.timeout in seconds, or `default` when it is zero."""
        t = float(goal.timeout.sec) + float(goal.timeout.nanosec) * 1e-9
        return t if t > 0.0 else default

    def _wait_future(self, future, timeout_sec, outer_gh=None, stop_event=None,
                     halt_check=None, robot_time=False):
        """
        Block this executor worker thread until `future` resolves; return its result or None.

        Safe under the MultiThreadedExecutor: the other threads keep spinning.
        Polls every 0.1 s of steady time and returns None on timeout, when the
        outer skill goal `outer_gh` is asked to cancel, when `stop_event` (a
        threading.Event) is set, or when `halt_check` (a callable) returns a
        reason. `timeout_sec` is s of steady time (a service's or a link's
        latency), or of robot time with `robot_time` (a robot's motion). A
        wait on sim time also returns None once the node's context has shut
        down, so a stopped /clock cannot hold it at exit.
        """
        now = self.robot_now if robot_time else time.monotonic
        on_sim_time = robot_time and self._sim_time
        event = threading.Event()
        future.add_done_callback(lambda _f: event.set())
        deadline = now() + max(0.0, timeout_sec)
        while not event.is_set():
            if outer_gh is not None and outer_gh.is_cancel_requested:
                return None
            if stop_event is not None and stop_event.is_set():
                return None
            if halt_check is not None and halt_check() is not None:
                return None
            if on_sim_time and not self.context.ok():
                return None
            remaining = deadline - now()
            if remaining <= 0.0:
                return None
            event.wait(timeout=min(0.1, remaining))
        return future.result()

    def _call_service(self, client, request, name, timeout_sec=30.0, outer_gh=None):
        """
        Call `client` and block (executor-safe) for the response; return it or None.

        Returns None at once when the service is not ready. Pass the skill's
        goal handle as `outer_gh` so a cancel of that goal ends the wait.
        """
        if not client.service_is_ready():
            self.get_logger().error(f'{name} service not available')
            return None
        result = self._wait_future(
            client.call_async(request), timeout_sec, outer_gh)
        if result is None:
            self.get_logger().error(f'{name} call failed or timed out')
        return result

    def _send_action(self, client, goal, feedback_cb=None,
                     accept_timeout=10.0, result_timeout=120.0, outer_gh=None,
                     stop_event=None, halt_check=None, sign=None):
        """
        Send an action goal, wait for acceptance, then for the result; return it or None.

        The result response has .status and .result. `accept_timeout` is s of
        steady time, `result_timeout` s of robot time. When the result wait
        ends early (timeout, outer-skill cancel, `stop_event` set or
        `halt_check` returning a reason), the goal is canceled ON THE SERVER.
        Arm goals pass `halt_check=self.arm_halt_reason`. `sign` is called with the
        goal's handle every 0.1 s while it runs (golem_slam.drive_sign, for Nav2 goals).
        The result of a goal that was canceled stays in _open_results: the cancel's
        answer does not say that the motion has ended.
        """
        if result_timeout <= 0.05:
            self.get_logger().error('no time left to send action goal')
            return None
        handle = self._start_action(client, goal, feedback_cb, accept_timeout, outer_gh,
                                    stop_event, halt_check)
        if handle is None:
            return None
        if sign is not None:
            halted = halt_check or (lambda: None)

            def halt_check():
                """Sign the goal from the loop that would also cancel it."""
                sign(handle)
                return halted()
        # the result comes when the robot has moved: robot time
        response = self._wait_future(handle.get_result_async(), result_timeout,
                                     outer_gh, stop_event=stop_event,
                                     halt_check=halt_check, robot_time=True)
        if response is None:
            # SAFETY: cancel on the server; dropping the local future would
            # leave the robot executing an orphaned goal
            self._cancel_action(handle)
        return response

    def _start_action(self, client, goal, feedback_cb=None, accept_timeout=10.0, outer_gh=None,
                      stop_event=None, halt_check=None):
        """
        Send an action goal and return its handle once accepted, or None (see _send_action).

        SAFETY: the goal runs on after this returns; the caller must see it end or cancel it.
        """
        handle = await_acceptance(
            client.send_goal_async(goal, feedback_callback=feedback_cb),
            lambda pending: self._wait_future(
                pending, accept_timeout, outer_gh, stop_event=stop_event, halt_check=halt_check),
            self.get_logger())
        if handle is None or not handle.accepted:
            self.get_logger().error('action goal rejected or send timed out')
            return None
        return handle

    def _cancel_action(self, handle):
        """
        Cancel the goal of `handle` on the server and wait up to 2 s for the answer.

        SAFETY: its result is kept in _open_results: the skill has not ended before the goal has.
        """
        self.get_logger().warn('canceling in-flight inner action goal')
        self._open_results = [r for r in self._open_results if not r.done()] + [
            handle.get_result_async()]
        self._wait_future(handle.cancel_goal_async(), 2.0)
