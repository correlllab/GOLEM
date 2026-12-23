"""Time marl_deploy_node's ticks, without ROS: rclpy's catch-up tick, the gait clock's advance, the ticks lost."""

import numpy as np

REPORT_S = 1.0       # s between two reports of lost or slow ticks
SUMMARY_S = 30.0     # s of policy steps the summary after an engage covers
SLOW_SHARE = 0.8     # of the period: a tick this long is reported although it lost none
MAX_ADVANCE = 3.0    # periods: the most the gait clock moves on at one step (GaitTime)


def is_catch_up(now: float, last_start: float | None, last_publish: float | None, overrun: float,
                min_gap: float) -> bool:
    """Return whether a tick starting at now is rclpy's catch-up for a slot the previous tick overran, to be skipped.

    now, last_start, last_publish: monotonic s, this tick's start and the previous command's tick start and publish;
    overrun: s, the shortest tick whose catch-up is skipped, a whole period or more; min_gap: s. After a tick that ran a
    period or longer, rclpy runs the missed tick at once, within min_gap of the late command: that tick is the catch-up.
    A tick that started on the grid after a long but not overrunning one (its publish late in the period) is not.
    """
    if last_start is None or last_publish is None:
        return False
    return now - last_publish < min_gap and last_publish - last_start >= overrun


class GaitTime:
    """Say how far the gait clock moves on at each policy step, so that it follows real time when steps come late.

    On time, it is exactly 1 period a step, whatever the timer's jitter. A clock that counted steps would run the gait
    slower than the policy trained with whenever steps are lost, which made the robot fall in sim.
    """

    def __init__(self, period: float):
        """period: s, the control period."""
        self._period = period
        self.reset()

    def reset(self) -> None:
        """Forget the last step: the next one starts an episode."""
        self._last: float | None = None   # s, the last step's start
        self._behind = 0.0                # periods of real time the clock has not moved on by
        self._off_grid = False            # the last step started right after a late one, not on the timer's grid
        self.left_out = 0.0               # s of the last gap the clock did not move on by (MAX_ADVANCE)

    @property
    def running(self) -> bool:
        """Return whether a step was made since the reset."""
        return self._last is not None

    def advance(self, start: float, took: float) -> float:
        """Return the periods the gait clock moves on by at the step that starts at start (s).

        took: s the previous step's tick ran until its command went out. After a gap over MAX_ADVANCE periods the clock
        moves on by that much only: the legs held their last targets meanwhile, so the gait goes on near where it
        stopped. A time that went back counts as one period.
        """
        self.left_out = 0.0
        if self._last is None:
            self._last = start
            return 1.0
        self._behind += (start - self._last) / self._period - 1.0
        self._last = start
        late, self._off_grid = self._off_grid, took >= self._period
        if not (late or self._off_grid or abs(self._behind) >= 0.5):
            return 1.0
        periods, self._behind = 1.0 + self._behind, 0.0
        if periods < 0.0:
            return 1.0
        self.left_out = max(0.0, periods - MAX_ADVANCE) * self._period
        return min(periods, MAX_ADVANCE)


class TickMeter:
    """Count the policy steps an engaged node made and lost, and how long its ticks took.

    A step is lost for each period of real time in which the node made none: every sixth with ticks of 12 ms, which
    follow each other at once.
    """

    def __init__(self, period: float):
        """period: s, the control period."""
        self._period = period
        self._report: list[float] = []     # s, the ticks since the last report
        self._summary: list[float] | None = []
        self._last: float | None = None    # s, the last policy step's start
        self._since: float | None = None   # s, when the reported ticks began
        self._first: float | None = None
        self._behind = 0.0                 # periods of real time without a step, not yet counted as lost
        self._lost = self._all_lost = 0

    def step(self, start: float, end: float) -> list[str]:
        """Note a tick that stepped the policy from start to end (monotonic s); return the lines to log, mostly none."""
        if self._last is None:
            self._since = self._first = start
        else:
            self._behind += (start - self._last) / self._period - 1.0
            self._lost += (lost := max(0, round(self._behind)))
            self._behind -= lost
            self._all_lost += lost
        self._last = start
        self._report.append(end - start)
        lines = []
        if self._summary is not None:
            self._summary.append(end - start)
            if start - self._first >= SUMMARY_S:
                lines.append(f"control ticks, first {SUMMARY_S:.0f} s: {self._text(self._summary, self._all_lost)}")
                self._summary = None
        if start - self._since >= REPORT_S:
            if self._lost or max(self._report) >= SLOW_SHARE * self._period:
                lines.append(f"control ticks, last {start - self._since:.1f} s: {self._text(self._report, self._lost)}")
            self._report, self._lost, self._since = [], 0, start
        return lines

    @staticmethod
    def _text(ticks: list[float], lost: int) -> str:
        """Return the share of steps lost and the ticks' times as text."""
        median, worst = 1e3 * np.median(ticks), 1e3 * max(ticks)
        return (f"{lost} of {len(ticks) + lost} policy steps lost ({100.0 * lost / (len(ticks) + lost):.1f} %), a tick "
                f"takes {median:.1f} ms (median), {worst:.1f} ms at worst")
