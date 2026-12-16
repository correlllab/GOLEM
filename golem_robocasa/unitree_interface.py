"""Serve the simulated H1-2's Unitree DDS topics, as its own computers do.

  rt/lowstate  published after every physics step
  rt/lowcmd    subscribed; PD on the 27 body motors

Every motor is off (zero torque) until the first rt/lowcmd frame with a valid
CRC, mode_machine 6, mode_pr 0 and finite values on the 27 body motors; other
frames are dropped. From then on rt/lowcmd drives the body: motor mode 1 turns
a motor's PD on, any other mode turns it off. Until a command drives it the
robot hangs from the sim's elastic band (h12_robot).

Every torque is recomputed every physics step from the latched command and the
current state (write_ctrl), as the motors' ~1 kHz servo loop does: a torque
held for a whole 50 Hz command frame lags the true velocity in its kd term, and
FAME then oscillates and topples ~2.8 s after standing free.

Each driven motor's -kd dq term is MuJoCo's to integrate, implicitly: write_ctrl adds the
command's kd to the joint's damping for the step and leaves kp (q_cmd - q) + kd dq_cmd + tau
in ctrl. An explicit kd every 2 ms step is stable only while kd dt / I < 2, and the wrists
under golem_upper_ik's kd 12 have I near 0.01 kg m^2 at the measured armature; the motors'
own servo runs fast enough never to meet that limit. A motor whose whole torque would pass
its joint's actuatorfrcrange takes the explicit, clamped torque that step instead (implicit
damping is never clamped), and rt/lowstate's tau_est adds the implicit -kd dq back, so it
reports the torque the explicit PD would have. GOLEM_H12_IMPLICIT_KD=0 keeps every kd
explicit. The command is stable only with Euler, implicit or implicitfast, which
integrate dof_damping implicitly; robosuite's models use Euler.

rt/lowcmd silent for GOLEM_CMD_TIMEOUT (0.5 s of sim time, so a sim running
slower than real time does not trip it) turns every motor off until frames
return: the robot goes limp and falls rather than holding a mid-fall pose
against contact. The command path (validation, latch, timeout) is
unitree_common.LowCmdLatch, shared with the G1's sim. The slot layout and
header values match golem_safety's H1-2 profile
(core_ws/src/golem_safety/robots/h12.yaml).
"""
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

import numpy as np

import sim_common
from unitree_common import LowCmdLatch, LowStateWriter, domain_id

TOPIC_LOWCMD = 'rt/lowcmd'
TOPIC_LOWSTATE = 'rt/lowstate'
# Body motors, in sim_names.ROS_MOTOR_ORDER.
MOTOR_NUM = 27


class SimInterface(LowCmdLatch):
    """Drive the H1-2's body motors from rt/lowcmd and publish rt/lowstate.

    The main loop calls write_ctrl() before and after_step() after every
    mj_step, holding the sim lock. The DDS handler only validates and latches
    commands (one reference swap) and never touches MjData.
    """

    # The real H1-2's LowState_ mode_machine (recorded from the robot; the IDL default is 0).
    MODE_MACHINE = 6
    ROBOT = 'H1-2'

    @staticmethod
    def lowcmd_motor_on(mode):
        """Return whether an rt/lowcmd motor mode applies the PD: only mode 1 does."""
        return mode == 1

    def __init__(self, model, data, resolver=None):
        """Open the DDS topics on ROS_DOMAIN_ID; resolver is the model's sim_names.NameResolver."""
        if resolver is None:
            raise ValueError("SimInterface requires a NameResolver")
        self.model = model
        self.data = data
        # GOLEM_H12_IMPLICIT_KD=0: every kd explicit in ctrl, as the motors' torque
        self.implicit_kd = sim_common.env_flag("GOLEM_H12_IMPLICIT_KD", True)
        self.resolver = resolver
        self.have_imu = "imu_quat" in resolver.sensor_adr
        # the motors' joints: their damping without a command's kd (N m s/rad) and their
        # actuatorfrcrange (N m; inf where the joint has none), each per DDS slot
        joints = [int(np.nonzero(model.jnt_dofadr == a)[0][0]) for a in resolver.motor_qvel]
        self.passive_damping = model.dof_damping[resolver.motor_qvel].copy()
        self.frc_limit = np.array([model.jnt_actfrcrange[j, 1] if model.jnt_actfrclimited[j] else np.inf
                                   for j in joints])
        # N m s/rad per slot: the kd the last write_ctrl handed to MuJoCo's damping
        self.implicit_kd_now = np.zeros(MOTOR_NUM)
        # Every motor is off until the first valid rt/lowcmd frame.
        self._init_lowcmd(MOTOR_NUM, float(data.time))
        # The sim's ElasticBand, set by sim_loop for the tests that record the
        # sim from inside its process; this class never reads it.
        self.band = None

        ChannelFactoryInitialize(id=domain_id())
        self._low_state_pub = ChannelPublisher(TOPIC_LOWSTATE, LowState_)
        self._low_state_pub.Init()
        self._low_state = LowStateWriter(self._low_state_pub, self.MODE_MACHINE, MOTOR_NUM)
        if self.have_imu:
            adr = {name: a for name, (a, _dim) in resolver.sensor_adr.items()}
            self._imu = (slice(adr['imu_quat'], adr['imu_quat'] + 4),   # w, x, y, z
                         slice(adr['imu_gyro'], adr['imu_gyro'] + 3),
                         slice(adr['imu_acc'], adr['imu_acc'] + 3))
        self._lowcmd_sub = ChannelSubscriber(TOPIC_LOWCMD, LowCmd_)
        self._lowcmd_sub.Init(self._on_lowcmd, 10)

    def write_ctrl(self):
        """Write every body motor's torque for the next physics step into data.ctrl, and its kd into dof_damping."""
        d = self.data
        r = self.resolver
        q, dq = d.qpos[r.motor_qpos], d.qvel[r.motor_qvel]
        cmd = None
        if self.commanded:
            self._lowcmd_torques(q, dq, float(d.time))   # the timeout's bookkeeping and log
            cmd = None if self._lowcmd_timed_out else self._lowcmd
        d.ctrl[r.motor_ctrl] = self.motor_torques(cmd, q, dq)

    def motor_torques(self, cmd, q, dq, explicit=()):
        """Return cmd's ctrl torque (N m) per motor at q (rad), dq (rad/s), and set each motor's joint damping.

        cmd is a unitree_common.MotorCommand over every body slot, or None: every motor off.
        A motor that is on, not in explicit (slot indices) and inside its joint's torque
        limit gets kp (q_cmd - q) + kd dq_cmd + tau in ctrl and passive damping + kd on its
        joint; every other motor gets its whole PD torque (0 if off) in ctrl and its passive
        damping. Main loop only: it writes model.dof_damping.
        """
        r = self.resolver
        if cmd is None:
            tau, kd = np.zeros(MOTOR_NUM), np.zeros(MOTOR_NUM)
        else:
            tau = cmd.torques(q, dq)
            kd = np.where(cmd.on, cmd.kd, 0.0) if self.implicit_kd else np.zeros(MOTOR_NUM)
            kd[list(explicit)] = 0.0
            # SAFETY: implicit damping escapes actuatorfrcrange, so a motor at its torque
            # limit keeps the explicit, clamped PD and the robot's torque limit holds.
            kd[np.abs(tau) > self.frc_limit] = 0.0
            tau = tau + kd * dq
        self.model.dof_damping[r.motor_qvel] = self.passive_damping + kd
        self.implicit_kd_now = kd
        return tau

    def after_step(self):
        """Publish rt/lowstate of the state mj_step just produced."""
        d = self.data
        sd = d.sensordata
        self.sim_time = float(d.time)
        tick = int(round(d.time * 1000.0)) & 0xFFFFFFFF  # ms of sim time
        q, dq, tau = self.lowstate_motors()
        imu = [sd[part] for part in self._imu] if self.have_imu else [None] * 3
        self._low_state.write(tick, q, dq, tau, *imu)

    def lowstate_motors(self):
        """Return the motors' q, dq and tau_est for this step's rt/lowstate (h12_drive overrides it).

        tau_est is the <jointactuatorfrc> sensor, the torque after the joint's
        actuatorfrcrange clamp, as the real motor measures it. The unclamped
        data.actuator_force would trip golem_safety's estop limits.
        """
        d, r = self.data, self.resolver
        dq = d.qvel[r.motor_qvel]
        return d.qpos[r.motor_qpos], dq, self.reported_tau(dq)

    def reported_tau(self, dq):
        """Return tau_est (N m) per motor: the clamped actuator torque less the implicit kd dq, clamped again."""
        d, r = self.data, self.resolver
        tau = d.sensordata[r.motor_tau] - self.implicit_kd_now * dq
        return np.clip(tau, -self.frc_limit, self.frc_limit)

    def shutdown(self):
        """Close the DDS topics."""
        self._lowcmd_sub.Close()
        self._low_state_pub.Close()
