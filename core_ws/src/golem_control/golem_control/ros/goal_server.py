"""Serve an action whose status messages stay short however many goals it has had."""

from collections import deque
import time

from rclpy.action import ActionServer

__all__ = ['GoalServer', 'RESULT_KEPT_S']

# s. A goal leaves the status messages this long after it was accepted, or when it ends if that
# is later, and its result can be fetched for as long again. Each client and subscriber unpacks
# the whole list three times per goal; rclpy keeps a goal in it for 900 s
RESULT_KEPT_S = 10


class GoalServer(ActionServer):
    """
    Forget an ended goal after RESULT_KEPT_S instead of rclpy's 900 s.

    rcl counts result_timeout from a goal's acceptance, so it gives up a longer goal in the moment
    it ends, and rclpy then deletes the future that is still to carry the result: the client would
    never hear of the end. Here a goal that rcl has given up keeps its handle and its result until
    the result is set and RESULT_KEPT_S have passed.
    """

    def __init__(self, *args, **kwargs):
        """Take ActionServer's arguments, except result_timeout."""
        # (time.monotonic() when rcl gave the goal up, the GoalInfo), oldest first; set before
        # the server runs, as its callbacks may come at once
        self._given_up = deque()
        super().__init__(*args, result_timeout=RESULT_KEPT_S, **kwargs)

    async def _execute_expire_goals(self, expired_goals):
        """Note the goals rcl has given up, and let rclpy forget those whose time is over."""
        now = time.monotonic()
        self._given_up.extend((now, goal) for goal in expired_goals)
        over = []
        for _ in range(len(self._given_up)):
            # one popleft at a time: callbacks may run in several threads
            try:
                entry = self._given_up.popleft()
            except IndexError:
                break
            since, goal = entry
            future = self._result_futures[bytes(goal.goal_id.uuid)]
            if future.done() and now - since > RESULT_KEPT_S:
                over.append(goal)
            else:
                self._given_up.append(entry)
        await super()._execute_expire_goals(over)
