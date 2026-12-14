"""Tell rclpy's catch-up tick from an on-time one, without ROS (marl_deploy_node's tick guard)."""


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
