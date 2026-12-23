"""Test set_zero_torque's command and the zero-torque safety config golem_safety loads."""

import json
import os
import subprocess

from ament_index_python.packages import get_package_prefix
from golem_sys_id.set_zero_torque import body_slots, zero_torque_command
import pytest

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'h12', 'zero_torque_full.yaml')


def test_body_slots_are_the_h12_profile():
    """The H1-2's body slots are 0-26, from golem_safety's profile."""
    assert body_slots('h12') == list(range(27))


def test_unknown_robot_is_refused():
    """A robot without a golem_safety profile is refused."""
    with pytest.raises(ValueError):
        body_slots('no_such_robot')


@pytest.mark.parametrize('mode', [0, 1])
def test_command_is_zero_torque_on_every_body_slot(mode):
    """Every body slot carries the mode and 0 for q, dq, tau, kp and kd; the rest are off."""
    slots = body_slots('h12')
    msg = zero_torque_command(slots, mode)
    for index, motor in enumerate(msg.motor_cmd):
        assert motor.mode == (mode if index in slots else 0)
        assert (motor.q, motor.dq, motor.tau, motor.kp, motor.kd) == (0.0,) * 5


def test_bad_motor_mode_is_refused():
    """A motor mode other than 0 or 1 is refused."""
    with pytest.raises(ValueError):
        zero_torque_command(body_slots('h12'), 10)


def test_safety_config_loads_with_zero_gains_and_torque():
    """golem_safety loads the config, clips kp, kd and tau to 0 and widens the estop range."""
    tool = os.path.join(get_package_prefix('golem_safety'), 'lib', 'golem_safety',
                        'golem_safety_dump_config')
    out = subprocess.run([tool, 'h12', os.path.abspath(CONFIG)], check=True,
                         capture_output=True, text=True).stdout
    config = json.loads(out)
    text = json.dumps(config)
    assert config['mode'] == 'full_body_mode', text
    limits = config['limits']
    assert limits['kp_max'] == 0.0 and limits['kd_max'] == 0.0, text
    assert all(tau == 0.0 for tau in limits['tau_clip']), text
    # left knee: its measured stops [-0.1374, 2.0852] widened by 0.5 rad at each end
    assert limits['q_estop_low'][3] == pytest.approx(-0.6374), text
    assert limits['q_estop_high'][3] == pytest.approx(2.5852), text
