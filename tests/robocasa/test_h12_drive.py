"""Check the H1-2 sim's drive model (golem_robocasa/h12_drive.py; on unless GOLEM_H12_DRIVE_MODEL=0).

The series-elastic hip roll's response against its closed form, the command delay, the reported rotor state, the
drivers' velocity low-pass and tau_est, on test_h12_unitree_interface's stand-in model with the DDS faked. Runs in
the standard runner (tests/robocasa/run_in_container.sh).
"""
import contextlib
import io
import os
import unittest
from unittest import mock

import mujoco
import numpy as np

import sys
import types

import h12_drive
import unitree_interface as ui
from dds_fakes import FakeSubscriber, fake_dds
from test_h12_unitree_interface import N, lowcmd, model_and_resolver


class SeriesDriveTests(unittest.TestCase):
    """SeriesDrive alone, its links held still."""

    def test_rotor_follows_the_closed_form_at_20_hz(self):
        """With the link held, the rotor's response to a 20 Hz target is kp / (kp + k - J w^2 + j w (kd + c))."""
        drive = h12_drive.SeriesDrive(slots=(0,))
        drive.reset(np.zeros(1), np.zeros(1))
        kp, kd, f, dt, amp = 250.0, 6.5, 20.0, 0.002, 0.01
        w = 2 * np.pi * f
        n = int(3.0 / dt)
        th = []
        for i in range(n):
            c = _Cmd(q=amp * np.sin(w * i * dt), kp=kp, kd=kd)
            drive.step(c, np.zeros(1), np.zeros(1), np.array([1e4]), dt)
            th.append(drive.th[0])
        th = np.array(th[n // 2:])
        t = (np.arange(n)[n // 2:] + 1) * dt   # th is recorded at the end of its step
        # least-squares amplitude and phase of the rotor at w
        a, b = np.linalg.lstsq(np.stack([np.sin(w * t), np.cos(w * t)], 1), th, rcond=None)[0]
        got = complex(a, b) / amp
        J, k, c = h12_drive.DRIVE_J, h12_drive.DRIVE_K, h12_drive.DRIVE_C
        # the target held over each step lags it half a step
        want = kp / (kp + k - J * w * w + 1j * w * (kd + c)) * np.exp(-0.5j * w * dt)
        self.assertAlmostEqual(abs(got), abs(want), delta=0.05 * abs(want))
        self.assertAlmostEqual(np.angle(got), np.angle(want), delta=0.05)

    def test_motors_off_means_no_pd_torque(self):
        """Without a command the PD torque is zero and the rotor only follows the spring."""
        drive = h12_drive.SeriesDrive(slots=(0,))
        drive.reset(np.zeros(1), np.zeros(1))
        drive.step(None, np.zeros(1), np.zeros(1), np.array([1e4]), 0.002)
        self.assertEqual(drive.tau_pd[0], 0.0)


class _Cmd:
    """A one-motor MotorCommand stand-in."""

    def __init__(self, q, kp, kd):
        self.on = np.array([True])
        self.q, self.dq, self.tau = np.array([q]), np.zeros(1), np.zeros(1)
        self.kp, self.kd = np.array([kp]), np.array([kd])


class DriveInterfaceTests(unittest.TestCase):
    """The drive's SimInterface on the stand-in model."""

    def setUp(self):
        """Fake the DDS channels and make the drive's interface."""
        fake_dds(self, ui)
        self.model, self.r = model_and_resolver()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        with contextlib.redirect_stdout(io.StringIO()):
            self.iface = h12_drive.make_interface(self.model, self.data, self.r)
        self.deliver = FakeSubscriber.by_topic['rt/lowcmd'].handler

    def step(self, n=1):
        """Run n physics steps through the interface."""
        for _ in range(n):
            self.iface.write_ctrl()
            mujoco.mj_step(self.model, self.data)
            self.iface.after_step()

    def test_command_reaches_the_motors_delay_steps_late(self):
        """Legs/torso act cmd_delay steps late (within DELAY_STEPS_RANGE); arms act ARM_EXTRA_DELAY_STEPS later."""
        lo, hi = h12_drive.DELAY_STEPS_RANGE
        self.assertGreaterEqual(self.iface.cmd_delay, lo)
        self.assertLessEqual(self.iface.cmd_delay, hi)
        with contextlib.redirect_stdout(io.StringIO()):
            self.deliver(lowcmd(q=0.3, dq=0.0, kp=40.0, kd=2.0, tau=0.0))
        leg_delay = self.iface.cmd_delay
        arm_delay = leg_delay + h12_drive.ARM_EXTRA_DELAY_STEPS
        ctrl = []
        for _ in range(arm_delay + 1):
            self.iface.write_ctrl()
            ctrl.append(self.data.ctrl[self.r.motor_ctrl].copy())
        arms = set(h12_drive.ARM_SLOTS)
        legs_rigid = [s for s in range(N) if s not in h12_drive.DRIVE_SLOTS and s not in arms]
        arm_slots = list(h12_drive.ARM_SLOTS)
        for c in ctrl[:leg_delay]:
            self.assertTrue(np.all(c[legs_rigid] == 0.0))
        self.assertTrue(np.all(ctrl[leg_delay][legs_rigid] != 0.0))
        for c in ctrl[:arm_delay]:
            self.assertTrue(np.all(c[arm_slots] == 0.0))
        self.assertTrue(np.all(ctrl[arm_delay][arm_slots] != 0.0))

    def test_lowstate_reports_rotors_lagged_dq_and_pd_torque(self):
        """rt/lowstate carries the hip rolls' rotor angles and PD torque, LAG_SLOTS' low-passed velocity,
        and fresh unlagged ankle velocities."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.deliver(lowcmd(q=0.3, dq=0.0, kp=40.0, kd=2.0, tau=0.0))
        self.step(60)
        msg = self.iface._low_state_pub.last()
        q = np.array([m.q for m in msg.motor_state[:N]])
        dq = np.array([m.dq for m in msg.motor_state[:N]])
        tau = np.array([m.tau_est for m in msg.motor_state[:N]])
        slots = list(h12_drive.DRIVE_SLOTS)
        np.testing.assert_allclose(q[slots], self.iface.drive.th, atol=1e-6)
        np.testing.assert_allclose(tau[slots], self.iface.drive.tau_pd, atol=1e-3)
        link = self.data.qpos[self.r.motor_qpos][slots]
        self.assertTrue(np.all(np.abs(q[slots] - link) > 0.0))   # the rotor is not the link
        lagged = [s for s in h12_drive.LAG_SLOTS if s not in slots]
        arms = set(h12_drive.ARM_SLOTS)
        unlagged_fast = [s for s in range(N) if s not in h12_drive.LAG_SLOTS and s not in arms]
        true = self.data.qvel[self.r.motor_qvel]
        np.testing.assert_allclose(dq[unlagged_fast], true[unlagged_fast], atol=1e-5)
        self.assertGreater(np.max(np.abs(dq[lagged] - true[lagged])), 1e-3)   # still accelerating: lagged

    def test_arm_bus_holds_state_and_disables_with_env_knob(self):
        """ARM_SLOTS refresh every ARM_HOLD_STEPS steps (~250 Hz); GOLEM_H12_ARM_BUS=0 disables hold & extra delay."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.deliver(lowcmd(q=0.3, dq=0.0, kp=40.0, kd=2.0, tau=0.0))
        self.step(20)
        arm_slots = list(h12_drive.ARM_SLOTS)
        # Step 20 refreshed (0-indexed 0,2,...,20 -> next is 21 which holds step 20? Let's inspect two consecutive)
        self.step(1)   # _arm_step 20 -> refresh
        m_refresh = self.iface._low_state_pub.last()
        q_refresh = np.array([m.q for m in m_refresh.motor_state[:N]])[arm_slots]
        self.step(1)   # _arm_step 21 -> held
        m_held = self.iface._low_state_pub.last()
        q_held = np.array([m.q for m in m_held.motor_state[:N]])[arm_slots]
        np.testing.assert_allclose(q_held, q_refresh, atol=1e-7)
        true_q = self.data.qpos[self.r.motor_qpos][arm_slots]
        self.assertGreater(np.max(np.abs(true_q - q_held)), 1e-6)

        with mock.patch.dict(os.environ, {'GOLEM_H12_ARM_BUS': '0'}):
            with contextlib.redirect_stdout(io.StringIO()):
                iface_off = h12_drive.make_interface(self.model, self.data, self.r)
            self.assertFalse(iface_off.arm_bus)
            self.assertEqual(iface_off.arm_cmds.maxlen, iface_off.cmd_delay + 1)

    def test_cmd_delay_default_random_range_and_env_override(self):
        """Default delay draws randomly in DELAY_STEPS_RANGE on reset; GOLEM_H12_CMD_DELAY_MS pins 'ms' or 'lo,hi'."""
        lo, hi = h12_drive.DELAY_STEPS_RANGE
        draws = set()
        for _ in range(64):
            self.iface.physics_reset()
            d = self.iface.cmd_delay
            self.assertGreaterEqual(d, lo)
            self.assertLessEqual(d, hi)
            self.assertEqual(self.iface.cmds.maxlen, d + 1)
            self.assertEqual(len(self.iface.cmds), d)
            self.assertEqual(self.iface.arm_cmds.maxlen, d + h12_drive.ARM_EXTRA_DELAY_STEPS + 1)
            self.assertEqual(len(self.iface.arm_cmds), d + h12_drive.ARM_EXTRA_DELAY_STEPS)
            draws.add(d)
        self.assertGreater(len(draws), 1)

        arms = set(h12_drive.ARM_SLOTS)
        legs_rigid = [s for s in range(N) if s not in h12_drive.DRIVE_SLOTS and s not in arms]
        arm_slots = list(h12_drive.ARM_SLOTS)
        for ms, want_steps in [('0', 0), ('4', 2), ('16', 8)]:
            with mock.patch.dict(os.environ, {'GOLEM_H12_CMD_DELAY_MS': ms}):
                data = mujoco.MjData(self.model)
                mujoco.mj_forward(self.model, data)
                with contextlib.redirect_stdout(io.StringIO()):
                    iface = h12_drive.make_interface(self.model, data, self.r)
                self.assertEqual(iface.cmd_delay_range, (want_steps, want_steps))
                self.assertEqual(iface.cmd_delay, want_steps)
                want_arm = want_steps + h12_drive.ARM_EXTRA_DELAY_STEPS
                self.assertEqual(iface.cmds.maxlen, want_steps + 1)
                self.assertEqual(iface.arm_cmds.maxlen, want_arm + 1)
                with contextlib.redirect_stdout(io.StringIO()):
                    FakeSubscriber.by_topic['rt/lowcmd'].handler(lowcmd(q=0.3, dq=0.0, kp=40.0, kd=2.0, tau=0.0))
                ctrl = []
                for _ in range(want_arm + 1):
                    iface.write_ctrl()
                    ctrl.append(data.ctrl[self.r.motor_ctrl].copy())
                for c in ctrl[:want_steps]:
                    self.assertTrue(np.all(c[legs_rigid] == 0.0))
                self.assertTrue(np.all(ctrl[want_steps][legs_rigid] != 0.0))
                for c in ctrl[:want_arm]:
                    self.assertTrue(np.all(c[arm_slots] == 0.0))
                self.assertTrue(np.all(ctrl[want_arm][arm_slots] != 0.0))
                iface.physics_reset()
                self.assertEqual(iface.cmd_delay, want_steps)
                self.assertEqual(len(iface.cmds), want_steps)
                self.assertEqual(len(iface.arm_cmds), want_arm)

        with mock.patch.dict(os.environ, {'GOLEM_H12_CMD_DELAY_MS': '6,10'}):
            with contextlib.redirect_stdout(io.StringIO()):
                iface_rng = h12_drive.make_interface(self.model, self.data, self.r)
            self.assertEqual(iface_rng.cmd_delay_range, (3, 5))
            seen = {iface_rng.cmd_delay}
            for _ in range(40):
                iface_rng.physics_reset()
                self.assertIn(iface_rng.cmd_delay, (3, 4, 5))
                seen.add(iface_rng.cmd_delay)
            self.assertGreater(len(seen), 1)

        for bad in ('-2', '10,4', 'nan', '1,2,3', '4,'):
            with mock.patch.dict(os.environ, {'GOLEM_H12_CMD_DELAY_MS': bad}):
                with self.assertRaises(ValueError):
                    h12_drive.make_interface(self.model, self.data, self.r)

    def test_sim_tests_recorder_sees_every_step(self):
        """The drive publishes through SimInterface.after_step, which the sim tests' recorder wraps."""
        calls, after_step = [], ui.SimInterface.after_step
        with mock.patch.object(ui.SimInterface, 'after_step', lambda s: (after_step(s), calls.append(1))):
            self.step(3)
        self.assertEqual(len(calls), 3)

    def test_physics_reset_restarts_the_drive(self):
        """After a physics reset the rotors sit on the links again and the delay line is empty."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.deliver(lowcmd(q=0.3))
        self.step(20)
        mujoco.mj_resetData(self.model, self.data)
        self.iface.physics_reset()
        self.assertTrue(all(c is None for c in self.iface.cmds))   # the delay line holds no command
        self.assertTrue(all(c is None for c in self.iface.arm_cmds))
        self.assertIsNone(self.iface._arm_held)
        self.iface.write_ctrl()
        np.testing.assert_allclose(self.iface.drive.th, self.data.qpos[self.r.motor_qpos][list(h12_drive.DRIVE_SLOTS)])


class KnobTests(unittest.TestCase):
    """GOLEM_H12_DRIVE_MODEL picks the interface; the drive by default, the ideal motors with 0."""

    def test_on_by_default_off_with_0(self):
        # h12_robot imports the gripper bridge, which needs the ROS workspace's magpie_msgs: a stand-in, as
        # test_sim_rate's gripper tests use one
        stand_in = types.ModuleType('magpie_hand_bridge')
        stand_in.MagpieHandBridge = type('MagpieHandBridge', (), {})
        with mock.patch.dict(sys.modules, {'magpie_hand_bridge': sys.modules.get('magpie_hand_bridge', stand_in)}):
            import h12_robot
        robot = h12_robot.H12Robot()
        with mock.patch.object(h12_robot, 'SimInterface') as plain, \
                mock.patch.object(h12_drive, 'make_interface') as drive:
            with mock.patch.dict(os.environ, {'GOLEM_H12_DRIVE_MODEL': ''}):
                robot.make_interface('m', 'd', 'r')
            self.assertEqual((plain.call_count, drive.call_count), (0, 1))
            with mock.patch.dict(os.environ, {'GOLEM_H12_DRIVE_MODEL': '0'}):
                robot.make_interface('m', 'd', 'r')
            self.assertEqual((plain.call_count, drive.call_count), (1, 1))


if __name__ == '__main__':
    unittest.main()
