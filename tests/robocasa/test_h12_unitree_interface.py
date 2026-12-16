"""Check the H1-2 RoboCasa sim's Unitree DDS command path (golem_robocasa/unitree_interface.py).

rt/lowcmd frames are validated and latched whole, every motor is off until the
first valid frame, the command timeout runs in sim time inside the physics step,
and rt/lowstate is published after every physics step. The model is a stand-in
for the robot (27 hinge motors and a free-floating IMU body, no kitchen), and
the DDS channels and cyclonedds' ddspy_write are in-process fakes
(dds_fakes.py) for the length of each test, so no DDS participant opens. It runs in the standard runner
(tests/robocasa/run_in_container.sh); see test_h12_mode_machine.py for a
throwaway-container command.
"""
import contextlib
import io
import math
import os
import subprocess
import sys
import time
import types
import unittest
from unittest import mock

import mujoco
import numpy as np

from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default
from unitree_sdk2py.utils.crc import CRC

import unitree_common
import unitree_interface as ui
from dds_fakes import FakeSubscriber, fake_dds

N = ui.MOTOR_NUM
CRC_ = CRC()
# rad: the IMU body's orientation, so that rpy is checked against known angles
ROLL, PITCH, YAW = 0.1, -0.2, 0.3


def quat_from_rpy(roll, pitch, yaw):
    """Return the WXYZ quaternion of yaw about z, then pitch about y, then roll about x."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def model_and_resolver():
    """Return a stand-in robot model and its resolver.

    N hinge motors with jointactuatorfrc sensors and a free body carrying the IMU sensors,
    resolved as sim_names.NameResolver resolves the robot.
    """
    # 0.1 m spheres give enough inertia for the tests' gains to stay stable at 2 ms steps.
    bodies = ''.join(f'<body><joint name="j{i}" axis="0 0 1"/><geom size="0.1"/></body>'
                     for i in range(N))
    quat = ' '.join(str(v) for v in quat_from_rpy(ROLL, PITCH, YAW))
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option timestep="0.002"><flag contact="disable"/></option>'
        f'<worldbody>{bodies}'
        f'<body name="pelvis" quat="{quat}"><freejoint/><geom size="0.05"/><site name="imu"/></body>'
        '</worldbody>'
        '<actuator>' + ''.join(f'<motor joint="j{i}"/>' for i in range(N)) + '</actuator>'
        '<sensor>' + ''.join(f'<jointactuatorfrc joint="j{i}"/>' for i in range(N))
        + '<framequat name="imu_quat" objtype="site" objname="imu"/>'
          '<gyro name="imu_gyro" site="imu"/><accelerometer name="imu_acc" site="imu"/>'
          '</sensor></mujoco>')

    def sensor(name):
        """Return a sensor's (sensordata address, dimension)."""
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return (int(model.sensor_adr[sid]), int(model.sensor_dim[sid]))

    resolver = types.SimpleNamespace(
        motor_qpos=model.jnt_qposadr[:N].copy(), motor_qvel=model.jnt_dofadr[:N].copy(),
        motor_tau=model.sensor_adr[:N].copy(), motor_ctrl=np.arange(N),
        sensor_adr={name: sensor(name) for name in ('imu_quat', 'imu_gyro', 'imu_acc')})
    return model, resolver


def lowcmd(q=0.3, dq=0.1, kp=40.0, kd=2.0, tau=0.5, mode=1, mode_machine=6, mode_pr=0):
    """Return a LowCmd_ giving every body motor the same command, with a valid CRC."""
    msg = LowCmd_default()
    msg.mode_machine, msg.mode_pr = mode_machine, mode_pr
    for c in msg.motor_cmd[:N]:
        c.mode, c.q, c.dq, c.tau, c.kp, c.kd = mode, q, dq, tau, kp, kd
    msg.crc = CRC_.Crc(msg)
    return msg


class H12UnitreeInterfaceTests(unittest.TestCase):
    """Run SimInterface on the stand-in model with the DDS channels faked."""

    def setUp(self):
        """Fake the DDS channels, make a SimInterface and keep its rt/lowcmd handler."""
        fake_dds(self, ui)
        self.model, self.r = model_and_resolver()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.iface = ui.SimInterface(self.model, self.data, resolver=self.r)
        self.deliver = FakeSubscriber.by_topic['rt/lowcmd'].handler

    def ctrl(self):
        """Return the motors' ctrl (torque, N*m)."""
        return self.data.ctrl[self.r.motor_ctrl]

    def state(self):
        """Return copies of the motors' positions and velocities."""
        return self.data.qpos[self.r.motor_qpos].copy(), self.data.qvel[self.r.motor_qvel].copy()

    def quiet(self, fn, *args):
        """Call fn(*args) with its printed lines captured, and return them."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fn(*args)
        return out.getvalue().splitlines()

    def test_motors_off_until_first_valid_lowcmd(self):
        """Every motor is off until the first valid rt/lowcmd, whatever the sim time."""
        self.data.qpos[self.r.motor_qpos] = np.linspace(-0.3, 0.3, N)
        self.data.qvel[self.r.motor_qvel] = 0.5
        self.data.ctrl[:] = 1.0  # whatever a previous step left
        for t in (0.0, 1.0, 100.0):
            self.data.time = t
            self.iface.write_ctrl()
            self.assertFalse(self.iface.commanded)
            self.assertTrue(np.all(self.ctrl() == 0.0))

    def test_invalid_lowcmd_ignored(self):
        """A bad CRC, the wrong mode_machine, mode_pr 1 or a non-finite value is dropped with a warning."""
        bad_crc = lowcmd()
        bad_crc.crc ^= 1
        bad = {'bad CRC': bad_crc, 'mode_machine 5': lowcmd(mode_machine=5),
               'mode_pr 1': lowcmd(mode_pr=1), 'NaN q': lowcmd(q=math.nan),
               'inf kp': lowcmd(kp=math.inf)}
        lines = []
        for reason, msg in bad.items():
            with self.subTest(reason):
                lines += self.quiet(self.deliver, msg)
                self.iface.write_ctrl()
                self.assertFalse(self.iface.commanded)
                self.assertIsNone(self.iface._lowcmd)
                self.assertTrue(np.all(self.ctrl() == 0.0))
        # One warning per reason; NaN and inf share "a value is not finite".
        self.assertEqual(len(lines), 4, lines)
        self.assertTrue(all('dropped rt/lowcmd' in line for line in lines), lines)
        self.quiet(self.deliver, lowcmd())
        self.assertTrue(self.iface.commanded)

    def test_drop_warnings_rate_limited_per_reason(self):
        """Drop warnings print once per reason per WARN_PERIOD_S, then count what they skipped."""
        bad_crc = lowcmd()
        bad_crc.crc ^= 1
        lines = self.quiet(lambda: [self.deliver(m) for m in [bad_crc] * 5 + [lowcmd(mode_pr=1)] * 3])
        self.assertEqual(len(lines), 2, lines)  # one per reason within WARN_PERIOD_S
        later = time.monotonic() + unitree_common.WARN_PERIOD_S + 1.0
        with mock.patch('time.monotonic', lambda: later):
            lines = self.quiet(self.deliver, bad_crc)
        self.assertEqual(len(lines), 1, lines)
        self.assertIn('(5 since the last warning)', lines[0])

    def test_first_valid_lowcmd_drives_motors(self):
        """The first valid frame drives each motor at tau + kp*(q - q_meas) + kd*(dq - dq_meas), unclipped, in mode 1 only.

        The -kd*dq_meas term is the joint's damping (implicit), the rest is ctrl.
        """
        self.data.qpos[self.r.motor_qpos] = np.linspace(-0.3, 0.3, N)
        self.data.qvel[self.r.motor_qvel] = 0.2
        lines = self.quiet(self.deliver, lowcmd(q=0.3, dq=0.1, kp=4000.0, kd=2.0, tau=0.5))
        self.assertTrue(self.iface.commanded)
        self.assertEqual(len(lines), 1, lines)
        self.assertIn('first valid rt/lowcmd', lines[0])
        self.iface.write_ctrl()
        q, dq = self.state()
        # No torque limit: kp 4000 over 0.6 rad is 2400 N*m.
        np.testing.assert_allclose(self.ctrl() - 2.0 * dq, 0.5 + 4000.0 * (0.3 - q) + 2.0 * (0.1 - dq))
        np.testing.assert_allclose(self.model.dof_damping[self.r.motor_qvel], 2.0)
        self.assertGreater(np.max(np.abs(self.ctrl())), 1000.0)
        # Motor mode 1 is on, every other mode off.
        for mode in (0, 2):
            self.quiet(self.deliver, lowcmd(mode=mode))
            self.iface.write_ctrl()
            self.assertTrue(np.all(self.ctrl() == 0.0), mode)

    def test_valid_frame_latched_whole_without_mjdata(self):
        """The handler swaps in a whole new command stamped with the last step's sim time.

        It reads nothing from MjData and never changes a latched command.
        """
        self.iface.sim_time = 1.25
        data, self.iface.data = self.iface.data, None  # any MjData access would raise
        try:
            self.quiet(self.deliver, lowcmd(q=0.3))
            first = self.iface._lowcmd
            self.quiet(self.deliver, lowcmd(q=-0.4))
            second = self.iface._lowcmd
            bad = lowcmd(q=0.9)
            bad.crc ^= 1
            self.quiet(self.deliver, bad)
        finally:
            self.iface.data = data
        self.assertIsNot(first, second)
        self.assertIs(self.iface._lowcmd, second)
        self.assertTrue(np.all(first.q == 0.3) and np.all(second.q == -0.4))
        self.assertEqual((first.time, second.time), (1.25, 1.25))
        with self.assertRaises(AttributeError):  # an immutable tuple
            second.q = first.q

    def test_lowcmd_timeout_turns_motors_off(self):
        """Motors turn off after the command timeout in sim time and on again when commands resume, each logged once."""
        timeout = self.iface.lowcmd_timeout
        self.assertEqual(timeout, unitree_common.LOWCMD_TIMEOUT)
        self.quiet(self.deliver, lowcmd())
        self.data.time = timeout - 0.01  # s of sim time, however long it took on the wall
        self.iface.write_ctrl()
        self.assertTrue(np.any(self.ctrl() != 0.0))
        self.data.time = timeout + 0.01
        lines = self.quiet(lambda: [self.iface.write_ctrl() for _ in range(3)])
        self.assertTrue(np.all(self.ctrl() == 0.0))
        self.assertEqual(len(lines), 1, lines)
        self.assertIn('silent', lines[0])
        self.iface.sim_time = float(self.data.time)
        self.quiet(self.deliver, lowcmd())  # commands resume
        lines = self.quiet(lambda: [self.iface.write_ctrl() for _ in range(3)])
        self.assertTrue(np.any(self.ctrl() != 0.0))
        self.assertEqual(len(lines), 1, lines)
        self.assertIn('back', lines[0])

    def test_holds_needs_every_slot_on_with_kp_and_a_fresh_frame(self):
        """holds() is true only while the latest frame drives every given slot in mode 1 with kp > 0."""
        legs = range(12)
        self.assertFalse(self.iface.holds(legs))   # no frame yet
        self.quiet(self.deliver, lowcmd(kp=0.0, kd=2.0))   # golem_safety's damping: no kp
        self.assertFalse(self.iface.holds(legs))
        self.quiet(self.deliver, lowcmd(mode=0))   # every motor off
        self.assertFalse(self.iface.holds(legs))
        one_off = lowcmd()
        one_off.motor_cmd[5].kp = 0.0
        one_off.crc = CRC_.Crc(one_off)
        self.quiet(self.deliver, one_off)
        self.assertFalse(self.iface.holds(legs))
        self.assertTrue(self.iface.holds(range(6, 12)))
        self.quiet(self.deliver, lowcmd())
        self.assertTrue(self.iface.holds(legs))
        self.iface.sim_time += self.iface.lowcmd_timeout + 0.01   # the frame has timed out
        self.assertFalse(self.iface.holds(legs))

    def test_timeout_knob_must_be_finite_and_positive(self):
        """GOLEM_CMD_TIMEOUT must be finite and positive, and a bad value stops the sim at import."""
        name = 'GOLEM_CMD_TIMEOUT'
        self.assertEqual(unitree_common.env_seconds(name, 0.5, {}), 0.5)
        self.assertEqual(unitree_common.env_seconds(name, 0.5, {name: ' '}), 0.5)
        self.assertEqual(unitree_common.env_seconds(name, 0.5, {name: '0.25'}), 0.25)
        for bad in ('nan', 'inf', '-inf', '-0.5', '0', 'fast'):
            with self.subTest(bad), self.assertRaises(ValueError) as caught:
                unitree_common.env_seconds(name, 0.5, {name: bad})
            self.assertIn(name, str(caught.exception))
            self.assertIn(repr(bad), str(caught.exception))
        # The sim refuses a bad value when it starts, which is when it imports the interface.
        env = dict(os.environ, GOLEM_CMD_TIMEOUT='nan', PYTHONDONTWRITEBYTECODE='1')
        run = subprocess.run([sys.executable, '-c', 'import unitree_interface'], env=env,
                             cwd=os.path.dirname(os.path.abspath(ui.__file__)),
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('GOLEM_CMD_TIMEOUT', run.stderr)

    def test_lowstate_per_step(self):
        """Each physics step publishes a LowState with a millisecond tick, mode_machine 6, a valid CRC, the motors and the IMU."""
        pub = self.iface._low_state_pub
        self.quiet(self.deliver, lowcmd(q=0.2, kp=30.0, kd=1.0, tau=0.3))
        for _ in range(5):
            self.iface.write_ctrl()
            mujoco.mj_step(self.model, self.data)
            self.iface.after_step()
        self.assertTrue(self.iface._low_state.fast)
        self.assertEqual(len(pub.sent), 5)
        msg = pub.last()
        self.assertEqual(msg.tick, round(self.data.time * 1000))
        self.assertEqual(msg.tick, 10)
        self.assertEqual((msg.mode_machine, msg.mode_pr), (6, 0))
        self.assertEqual(CRC_.Crc(msg), msg.crc)
        self.assertEqual(self.iface.sim_time, self.data.time)
        sd = self.data.sensordata
        np.testing.assert_allclose([m.q for m in msg.motor_state[:N]],
                                   self.data.qpos[self.r.motor_qpos], atol=1e-6)
        np.testing.assert_allclose([m.dq for m in msg.motor_state[:N]],
                                   self.data.qvel[self.r.motor_qvel], atol=1e-6)
        tau_est = [m.tau_est for m in msg.motor_state[:N]]
        # the actuator's torque less the kd 1.0 the joint's damping applied
        dq = self.data.qvel[self.r.motor_qvel]
        np.testing.assert_allclose(tau_est, sd[self.r.motor_tau] - 1.0 * dq, atol=1e-4)
        self.assertTrue(np.any(np.abs(tau_est) > 1.0))
        adr = {k: v[0] for k, v in self.r.sensor_adr.items()}
        np.testing.assert_allclose(msg.imu_state.quaternion, sd[adr['imu_quat']:][:4], atol=1e-6)
        np.testing.assert_allclose(msg.imu_state.gyroscope, sd[adr['imu_gyro']:][:3], atol=1e-5)
        np.testing.assert_allclose(msg.imu_state.accelerometer, sd[adr['imu_acc']:][:3], atol=1e-5)
        np.testing.assert_allclose(msg.imu_state.rpy, [ROLL, PITCH, YAW], atol=1e-5)

    def test_tick_wraps_at_32_bits(self):
        """The millisecond tick wraps at 2**32."""
        self.data.time = (2 ** 32 + 7) / 1000.0
        self.iface.after_step()
        self.assertEqual(self.iface._low_state_pub.last().tick, 7)

    def test_shutdown_closes_channels(self):
        """Shutdown closes both DDS channels."""
        self.iface.shutdown()
        self.assertTrue(self.iface._low_state_pub.closed)
        self.assertTrue(FakeSubscriber.by_topic['rt/lowcmd'].closed)

    def test_no_background_threads(self):
        """rt/lowstate and the command timeout run in the physics loop, not in threads."""
        self.assertFalse(hasattr(ui, 'RecurrentThread'))
        self.assertFalse([t for t in vars(self.iface).values() if hasattr(t, 'Start')])


class ImplicitKdTests(unittest.TestCase):
    """A driven motor's kd is its joint's damping for the step (GOLEM_H12_IMPLICIT_KD, on by default)."""

    def make(self, implicit='', frc=None):
        """Make a SimInterface on the stand-in model; frc (N m) limits every motor joint's actuatorfrcrange."""
        fake_dds(self, ui)
        self.model, self.r = model_and_resolver()
        if frc is not None:
            self.model.jnt_actfrclimited[:N] = 1
            self.model.jnt_actfrcrange[:N] = (-frc, frc)
        self.model.dof_damping[self.r.motor_qvel] = 0.3   # the joints' own, passive damping
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        with mock.patch.dict(os.environ, {'GOLEM_H12_IMPLICIT_KD': implicit}):
            self.iface = ui.SimInterface(self.model, self.data, resolver=self.r)
        self.deliver = FakeSubscriber.by_topic['rt/lowcmd'].handler

    def send(self, **kw):
        """Deliver one lowcmd frame, its log line swallowed."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.deliver(lowcmd(**kw))

    def damping(self):
        """Return the motors' joint damping (N m s/rad)."""
        return self.model.dof_damping[self.r.motor_qvel]

    def ring(self, kd, steps=1000):
        """Return the largest |dq| (rad/s) over the last half of steps under kd, from a 0.05 rad offset; inf once it diverges."""
        self.data.qpos[self.r.motor_qpos] = 0.05
        self.send(q=0.0, dq=0.0, kp=100.0, kd=kd, tau=0.0)
        peak = 0.0
        with contextlib.redirect_stdout(io.StringIO()):
            for k in range(steps):
                self.iface.write_ctrl()
                mujoco.mj_step(self.model, self.data)
                self.iface.after_step()
                dq = self.data.qvel[self.r.motor_qvel]
                # MuJoCo resets a diverged simulation to rest, counting a bad-acceleration warning
                if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
                    return math.inf
                if k >= steps // 2:
                    peak = max(peak, float(np.max(np.abs(dq))))
        return peak

    def test_kd_is_the_joints_damping_and_off_motors_keep_their_own(self):
        """kd joins the passive damping while a motor is on, and only the passive damping is left when it is off."""
        self.make()
        np.testing.assert_allclose(self.damping(), 0.3)
        self.send(kd=2.0)
        self.iface.write_ctrl()
        np.testing.assert_allclose(self.damping(), 2.3)
        self.send(kd=2.0, mode=0)   # motors off
        self.iface.write_ctrl()
        np.testing.assert_allclose(self.damping(), 0.3)
        self.assertTrue(np.all(self.data.ctrl[self.r.motor_ctrl] == 0.0))
        self.send(kd=2.0)
        self.data.time = self.iface.lowcmd_timeout + 0.01   # silent past the timeout
        with contextlib.redirect_stdout(io.StringIO()):
            self.iface.write_ctrl()
        np.testing.assert_allclose(self.damping(), 0.3)

    def test_a_motor_at_its_torque_limit_keeps_the_explicit_pd(self):
        """A motor whose whole PD torque passes its joint's limit gets it all in ctrl (MuJoCo clamps it), no added damping."""
        self.make(frc=19.0)
        self.data.qvel[self.r.motor_qvel] = 0.5
        self.send(q=0.0, dq=0.0, kp=100.0, kd=12.0, tau=0.0)
        self.data.qpos[self.r.motor_qpos] = np.where(np.arange(N) % 2, 0.5, 0.01)   # odd slots saturate
        self.iface.write_ctrl()
        q, dq = self.data.qpos[self.r.motor_qpos], self.data.qvel[self.r.motor_qvel]
        full = 100.0 * (0.0 - q) + 12.0 * (0.0 - dq)
        odd, even = np.arange(N) % 2 == 1, np.arange(N) % 2 == 0
        np.testing.assert_allclose(self.data.ctrl[self.r.motor_ctrl][odd], full[odd])
        np.testing.assert_allclose(self.damping()[odd], 0.3)
        np.testing.assert_allclose(self.data.ctrl[self.r.motor_ctrl][even], full[even] + 12.0 * dq[even])
        np.testing.assert_allclose(self.damping()[even], 12.3)

    def test_settles_where_an_explicit_kd_rings(self):
        """kd 30 on the stand-in's 0.017 kg m^2 joints (kd dt / I 3.6) settles implicitly and rings explicitly."""
        self.make()
        self.assertLess(self.ring(30.0), 1e-3)
        self.make(implicit='0')
        self.assertGreater(self.ring(30.0), 1.0)

    def test_matches_the_explicit_pd_where_both_are_stable(self):
        """At kd dt / I 0.24 the implicit and explicit kd give the same motion within 5 % of the offset.

        The two integrate the damping differently (backward against forward Euler), which at
        this ratio differs by a few percent of the motion.
        """
        runs = []
        for implicit in ('', '0'):
            self.make(implicit)
            self.data.qpos[self.r.motor_qpos] = 0.05
            self.send(q=0.0, dq=0.0, kp=100.0, kd=2.0, tau=0.0)
            trace = []
            for _ in range(200):
                self.iface.write_ctrl()
                mujoco.mj_step(self.model, self.data)
                trace.append(self.data.qpos[self.r.motor_qpos][0])
            runs.append(np.array(trace))
        self.assertLess(np.max(np.abs(runs[0] - runs[1])), 0.05 * 0.05)

    def test_knob_0_keeps_every_kd_explicit(self):
        """GOLEM_H12_IMPLICIT_KD=0: the whole PD torque in ctrl and the passive damping untouched."""
        self.make(implicit='0')
        self.data.qvel[self.r.motor_qvel] = 0.2
        self.send(q=0.3, dq=0.1, kp=40.0, kd=2.0, tau=0.5)
        self.iface.write_ctrl()
        q, dq = self.data.qpos[self.r.motor_qpos], self.data.qvel[self.r.motor_qvel]
        np.testing.assert_allclose(self.data.ctrl[self.r.motor_ctrl], 0.5 + 40.0 * (0.3 - q) + 2.0 * (0.1 - dq))
        np.testing.assert_allclose(self.damping(), 0.3)


if __name__ == '__main__':
    unittest.main()
