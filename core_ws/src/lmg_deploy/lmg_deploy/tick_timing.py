"""Tell rclpy's catch-up tick from an on-time one, and count the ticks lost, without ROS (marl_deploy_node's ticks)."""

import numpy as np

REPORT_S = 1.0       # s between two reports of lost or slow ticks
SUMMARY_S = 30.0     # s of policy steps the summary after an engage covers
SLOW_SHARE = 0.8     # of the period: a tick this long is reported although it lost none


def is_catch_up(now: float, last_start: float | None, last_publish: float | None, period: float,
                min_gap: float) -> bool:
    """Return whether a tick starting at now is rclpy's catch-up for a slot the previous tick overran.

    now, last_start, last_publish: monotonic s, this tick's start and the previous command's tick start and publish;
    period: s, the control period; min_gap: s. After a tick that ran a whole period or longer, rclpy runs the missed
    tick at once, which would send the next targets within min_gap of the late ones: that tick is the catch-up. A tick
    that started on the grid after a long but not overrunning one (its publish late in the period) is not.
    """
    if last_start is None or last_publish is None:
        return False
    return now - last_publish < min_gap and last_publish - last_start >= period


class TickMeter:
    """Count the policy steps an engaged node made and lost, and how long its ticks took.

    A tick that runs a whole period makes the node drop the next one, so a node that is just too slow loses every other
    policy step. The policy's gait clock counts steps, so it falls behind by a period with each one lost.
    """

    def __init__(self, period: float):
        """period: s, the control period."""
        self._period = period
        self._report: list[float] = []     # s, the ticks since the last report
        self._summary: list[float] | None = []
        self._last: float | None = None    # s, the last policy step's start
        self._since: float | None = None   # s, when the reported ticks began
        self._first: float | None = None
        self._lost = self._all_lost = 0

    def step(self, start: float, end: float) -> list[str]:
        """Note a tick that stepped the policy from start to end (monotonic s); return the lines to log, mostly none."""
        if self._last is None:
            self._since = self._first = start
        else:
            self._lost += (lost := max(0, round((start - self._last) / self._period) - 1))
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
