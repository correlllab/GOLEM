"""Test the joint log's rows, its rate and its reader of /lowcmd."""

import csv
import time

from golem_skills.joint_log import JointLog, order_of, OrderReader
import pytest
import rclpy
from rclpy.serialization import serialize_message

LowCmd = pytest.importorskip('unitree_hg.msg').LowCmd
SLOTS = {'left_elbow_joint': 16, 'right_wrist_yaw_joint': 26}


def _command():
    """Return a LowCmd whose motor i is ordered to i / 100 rad."""
    msg = LowCmd()
    for i, motor in enumerate(msg.motor_cmd):
        motor.q, motor.kp = i / 100.0, 40.0
    return msg


def test_the_order_is_read_from_the_serialized_message():
    """The float at each slot's place is that motor's q, so the layout is understood."""
    raw = serialize_message(_command())
    for slot in (0, 1, 16, 26, len(_command().motor_cmd) - 1):
        assert order_of(raw, slot) == pytest.approx(slot / 100.0)


def test_a_log_writes_100_rows_a_second_with_blanks_for_what_is_missing(tmp_path):
    """A joint never heard, one gone silent and a missing /lowcmd leave empty cells."""
    raw = serialize_message(_command())
    heard = {'left_elbow_joint': (0.5, 100.0)}
    orders = [raw]
    log = JointLog(tmp_path / 'joints.csv', SLOTS, lambda: heard, lambda: orders[0],
                   lambda: 100.05)
    assert log.row(1.0) == ['1.000', '100.050', '0.5000', '0.1600', '', '0.2600']
    heard['left_elbow_joint'], orders[0] = (0.5, 99.0), None
    assert log.row(1.0)[2:] == ['', '', '', '']
    log.start()
    time.sleep(1.0)
    log.stop()
    rows = list(csv.reader(open(tmp_path / 'joints.csv')))
    assert rows[0][2:] == ['left_elbow_joint', 'left_elbow_joint_order',
                           'right_wrist_yaw_joint', 'right_wrist_yaw_joint_order']
    assert log.error is None and 60 <= log.rows <= 103 and len(rows) == log.rows + 1


def test_a_log_that_cannot_write_ends_quietly(tmp_path):
    """A missing directory (or a full disk) is kept as the reason and raises nowhere."""
    log = JointLog(tmp_path / 'gone' / 'joints.csv', SLOTS, dict, lambda: None, time.time).start()
    log.stop()
    assert log.rows == 0 and 'gone' in log.error


def test_the_reader_takes_the_newest_lowcmd_without_being_spun():
    """The newest of several messages is returned, and none once the topic is silent."""
    context = rclpy.Context()
    rclpy.init(context=context)
    try:
        reader, node = OrderReader(context), rclpy.create_node('orders', context=context)
        pub = node.create_publisher(LowCmd, '/lowcmd', 1)
        msg, raw, end = _command(), None, time.monotonic() + 10.0
        while raw is None and time.monotonic() < end:
            msg.motor_cmd[16].q = 0.75
            pub.publish(msg)
            time.sleep(0.02)
            raw = reader.latest()
        assert raw is not None and order_of(raw, 16) == pytest.approx(0.75)
        time.sleep(0.2)
        reader.latest()
        time.sleep(0.2)
        assert reader.latest() is None
        reader.close()
        node.destroy_node()
    finally:
        rclpy.shutdown(context=context)
