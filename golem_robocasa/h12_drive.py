"""The real H1-2's drive behaviour for the RoboCasa sim: hip-roll series elasticity and the drivers' velocity lag.

On by default (h12_robot.make_interface); GOLEM_H12_DRIVE_MODEL=0 gives the ideal motors of before.

Why: on the robot a hip roll follows its target about 0.05 at 10 Hz, 0.10-0.13 at 20 Hz (phase about -90 deg) and
0.03-0.08 at 30 Hz while walking, in sport mode and under the lmg_deploy policies alike, and the motor drivers report
the velocity of hip yaw/pitch/roll, knee and torso through a ~21 Hz 2nd-order low-pass (~12 ms late). A rigid joint
under the same PD follows 20 Hz targets 5-20x less, so a policy that damps hip roll on that lagged velocity rings at
20 Hz on the robot (lmg_deploy's Coop150k policy did, 2026-11-24) and, with ideal motors, not in the sim. The model:

  * each hip roll gets a rotor of inertia J on which the motor's PD acts, coupled to the link by a gear spring k and
    damper c; rt/lowstate reports the rotor (as the robot's encoder does), the link gets the spring torque:
        J th'' = tau_pd - k (th - q) - c (th' - q'),   tau_pd = clip(kp (q_cmd - th) + kd (dq_cmd - th') + tau, frc)
  * the latched rt/lowcmd reaches the motors delayed by a random integer number of physics steps drawn per
    episode/reset from DELAY_STEPS_RANGE ((2, 8) = 4-16 ms at 500 Hz by default; together with GOLEM's ~4 ms
    ROS/DDS/safety stack this spans the 8-20 ms closed-loop leg lag observed in the 2026-12-16 SysID bags and
    0217_paperv2_engage; override with GOLEM_H12_CMD_DELAY_MS as "ms" or "lo,hi");
  * rt/lowstate's dq of LAG_SLOTS goes through a 2nd-order Butterworth at LAG_HZ (20 Hz, confirmed at
    19.0-20.6 Hz on the 2026-12-16 SysID bags), sampled every physics step;
  * arm and wrist joints (ARM_SLOTS, slots 13-26) run on a slower ~235 Hz bus (ARM_HOLD_STEPS = 2 at 500 Hz,
    250 Hz sample-and-hold on rt/lowstate) with ARM_EXTRA_DELAY_STEPS additional command lag (+4 ms over legs/torso,
    matching the 2026-12-16 measured 8-10 ms vs 4-6 ms cmd->tau_est bus difference; disable with GOLEM_H12_ARM_BUS=0);
  * tau_est of the modelled joints is tau_pd, as the robot reports its PD's torque.

The parameters were fitted to the robot's bags (Locomanipulation_game evals/mujoco/drive20.json, robocasa plant: the
same joint classes as this MJCF) by matching the hip roll's command -> reported angle and the policy-rate target ->
reported velocity responses at 10-30 Hz: the sim's hip roll then follows 20 Hz targets 0.10 at -86 deg (the robot
0.11 at -94 deg; the rigid joint 0.004-0.03), and Coop150k rings there as on the robot (hip-roll 15-25 Hz targets 96
mrad, the robot's 78-99) while FastEnv60k does not (24, the robot's 18). Note: the 2026-12-16 hung 1-25 Hz chirps
fitted lower dynamic stiffness (k ~ 526 N m/rad, J ~ 0.131 kg m^2), whereas standing engage replays (0216_paper15dof_engage2)
show static stance sag matches k = 2000 N m/rad (0.0075 rad vs 0.035 rad at k = 526); DRIVE_K stays at 2000 pending
loaded-stance SysID.
"""
import math
import os

import numpy as np

# body slots (sim_names.ROS_MOTOR_ORDER): the left and right hip rolls
DRIVE_SLOTS = (2, 8)
# the fitted rotor (kg m^2), gear spring (N m/rad) and its damping (N m s/rad); the joints' armature then the link's own
DRIVE_J, DRIVE_K, DRIVE_C = 0.08, 2000.0, 10.0
LINK_ARMATURE = 0.01
# Inclusive range of physics steps at 500 Hz from latched rt/lowcmd to the motors, drawn uniformly per episode/reset:
# 4-16 ms (+ ~4 ms ROS/DDS/safety stack ≈ 8-20 ms total closed-loop leg lag, spanning the 4-8 ms ankle and 12-16+ ms
# knee/hip lag observed in 2026-12-16 SysID and 0217_paperv2_engage).
# Overridable via GOLEM_H12_CMD_DELAY_MS ("ms" for a fixed delay or "lo,hi" for a ms range; empty uses this range).
DELAY_STEPS_RANGE = (2, 8)
# the drivers' reported-velocity low-pass: hip yaw/pitch/roll and knee of both legs, and the torso (2026-12-16 SysID:
# 19.0-20.6 Hz, mean 19.7 Hz, 11.5 ms group delay)
LAG_SLOTS = (0, 1, 2, 3, 6, 7, 8, 9, 12)
LAG_HZ = 20.0
# arm and wrist bus (slots 13-26): 2026-12-16 SysID measured ~235 Hz encoder updates (repeat_frac ~0.53) and 8-10 ms
# cmd->tau_est delay vs 4-6 ms on slots 0-12. Modeled at 500 Hz as 2-step sample-and-hold (250 Hz) + 2 extra delay steps.
ARM_SLOTS = tuple(range(13, 27))
ARM_EXTRA_DELAY_STEPS = 2
ARM_HOLD_STEPS = 2
# rotor integration substeps per physics step (the spring never enters MuJoCo's integrator)
SUBSTEPS = 10


def _cmd_delay_range(dt: float) -> tuple[int, int]:
    """Return inclusive (min, max) leg/torso command delay in physics steps.

    Reads GOLEM_H12_CMD_DELAY_MS: empty/unset returns DELAY_STEPS_RANGE; a single value "ms" pins (s, s);
    "lo,hi" sets a random range in ms. Raises ValueError on negative, non-finite, malformed, or inverted inputs.
    """
    raw = os.environ.get("GOLEM_H12_CMD_DELAY_MS", "").strip()
    if not raw:
        return DELAY_STEPS_RANGE
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) not in (1, 2) or any(not p for p in parts):
        raise ValueError(f"GOLEM_H12_CMD_DELAY_MS must be 'ms' or 'lo,hi', got {raw!r}")
    vals = [float(p) for p in parts]
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        raise ValueError(f"GOLEM_H12_CMD_DELAY_MS values must be finite and >= 0, got {raw!r}")
    lo_ms = vals[0]
    hi_ms = vals[-1]
    if lo_ms > hi_ms:
        raise ValueError(f"GOLEM_H12_CMD_DELAY_MS min must be <= max, got {raw!r}")
    dt_ms = float(dt) * 1000.0
    return int(round(lo_ms / dt_ms)), int(round(hi_ms / dt_ms))


class VelocityLowpass:
    """A 2nd-order Butterworth per channel (lmg_deploy.livox_imu.GyroLowpass's filter, exact ZOH per dt)."""

    ZETA = 1.0 / np.sqrt(2.0)

    def __init__(self, cutoff_hz: float):
        """Set the cutoff (Hz)."""
        w = 2.0 * np.pi * float(cutoff_hz)
        self._a = np.array([[0.0, 1.0], [-w * w, -2.0 * self.ZETA * w]])
        self._b = np.array([0.0, w * w])
        self._sigma, self._wd, self._w2 = self.ZETA * w, w * np.sqrt(1.0 - self.ZETA ** 2), w * w
        self._x = None

    def reset(self):
        """Restart at the next sample."""
        self._x = None

    def __call__(self, u: np.ndarray, dt: float) -> np.ndarray:
        """Return the filtered value after sample u held over dt (s); the first sample starts the filter at rest on u."""
        u = np.asarray(u, dtype=np.float64)
        if self._x is None:
            self._x = np.stack([u, np.zeros_like(u)])
            return u.copy()
        e, c, sn = np.exp(-self._sigma * dt), np.cos(self._wd * dt), np.sin(self._wd * dt)
        k = self._sigma / self._wd
        ad = e * np.array([[c + k * sn, sn / self._wd], [-self._w2 * sn / self._wd, c - k * sn]])
        bd = np.linalg.solve(self._a, (ad - np.eye(2)) @ self._b)
        self._x = ad @ self._x + np.outer(bd, u)
        return self._x[0].copy()


class SeriesDrive:
    """The rotors of DRIVE_SLOTS."""

    def __init__(self, slots=DRIVE_SLOTS, J=DRIVE_J, k=DRIVE_K, c=DRIVE_C):
        """Set the rotors' parameters; reset() places them."""
        self.slots = np.asarray(slots, dtype=int)
        n = len(self.slots)
        self.J, self.k, self.c = np.full(n, float(J)), np.full(n, float(k)), np.full(n, float(c))
        self.th, self.thd, self.tau_pd = np.zeros(n), np.zeros(n), np.zeros(n)

    def reset(self, q: np.ndarray, dq: np.ndarray):
        """Place the rotors on the links (q, dq over every body slot), the springs unloaded."""
        self.th, self.thd = q[self.slots].astype(float).copy(), dq[self.slots].astype(float).copy()
        self.tau_pd = np.zeros(len(self.slots))

    def step(self, cmd, q: np.ndarray, dq: np.ndarray, frc: np.ndarray, dt: float) -> np.ndarray:
        """Advance the rotors over dt under cmd (a unitree_common.MotorCommand over every body slot, or None: motors
        off) with the links (q, dq) held; return the mean spring torque on the modelled links. frc is each slot's
        torque limit (N m), applied to the motor's PD."""
        s_ = self.slots
        ql, qdl, lim = q[s_], dq[s_], frc[s_]
        h = dt / SUBSTEPS
        spring = np.zeros(len(s_))
        for _ in range(SUBSTEPS):
            if cmd is None:
                self.tau_pd = np.zeros(len(s_))
            else:
                pd = cmd.kp[s_] * (cmd.q[s_] - self.th) + cmd.kd[s_] * (cmd.dq[s_] - self.thd) + cmd.tau[s_]
                self.tau_pd = np.where(cmd.on[s_], np.clip(pd, -lim, lim), 0.0)
            sp = self.k * (self.th - ql) + self.c * (self.thd - qdl)
            self.thd = self.thd + h * (self.tau_pd - sp) / self.J
            self.th = self.th + h * self.thd
            spring += sp
        return spring / SUBSTEPS


def _merge_arm_cmd(cmd_leg, cmd_arm, arm_slots, n_motors):
    """Merge leg/torso command cmd_leg with older arm command cmd_arm on arm_slots, handling None."""
    if cmd_leg is None and cmd_arm is None:
        return None
    if cmd_leg is cmd_arm:
        return cmd_leg
    if cmd_leg is None:
        on = np.zeros(n_motors, dtype=bool)
        q = np.zeros(n_motors)
        dq = np.zeros(n_motors)
        tau = np.zeros(n_motors)
        kp = np.zeros(n_motors)
        kd = np.zeros(n_motors)
        t = cmd_arm.time
    else:
        on = cmd_leg.on.copy()
        q = cmd_leg.q.copy()
        dq = cmd_leg.dq.copy()
        tau = cmd_leg.tau.copy()
        kp = cmd_leg.kp.copy()
        kd = cmd_leg.kd.copy()
        t = cmd_leg.time
    if cmd_arm is None:
        on[arm_slots] = False
        q[arm_slots] = 0.0
        dq[arm_slots] = 0.0
        tau[arm_slots] = 0.0
        kp[arm_slots] = 0.0
        kd[arm_slots] = 0.0
    else:
        on[arm_slots] = cmd_arm.on[arm_slots]
        q[arm_slots] = cmd_arm.q[arm_slots]
        dq[arm_slots] = cmd_arm.dq[arm_slots]
        tau[arm_slots] = cmd_arm.tau[arm_slots]
        kp[arm_slots] = cmd_arm.kp[arm_slots]
        kd[arm_slots] = cmd_arm.kd[arm_slots]
    cls = type(cmd_leg if cmd_leg is not None else cmd_arm)
    return cls(on, q, dq, tau, kp, kd, t)


def _interface_class():
    """Return DriveSimInterface, imported late so this module's numbers load without the Unitree SDK."""
    from collections import deque

    import sim_common
    import unitree_interface as ui

    class DriveSimInterface(ui.SimInterface):
        """SimInterface with the drive model: rt/lowcmd reaches the motors delayed by a draw from
        DELAY_STEPS_RANGE (arms ARM_EXTRA_DELAY_STEPS later when GOLEM_H12_ARM_BUS is on), the hip rolls are
        series-elastic (SeriesDrive) and rt/lowstate reports their rotors, LAG_SLOTS' dq comes through the
        drivers' low-pass, ARM_SLOTS refresh every ARM_HOLD_STEPS steps, and the hip rolls' tau_est is their
        PD's torque."""

        def __init__(self, model, data, resolver=None):
            """Set up the drive on SimInterface's model: the hip rolls' armature moves to the rotor, and their
            actuatorfrcrange is widened so the spring torque reaches the link unclamped (the PD's is clamped)."""
            super().__init__(model, data, resolver=resolver)
            r = self.resolver
            joints = [int(np.nonzero(model.jnt_qposadr == a)[0][0]) for a in r.motor_qpos]
            self.frc = np.array([model.jnt_actfrcrange[j, 1] if model.jnt_actfrclimited[j] else np.inf for j in joints])
            self.drive = SeriesDrive()
            for s in self.drive.slots:
                model.jnt_actfrcrange[joints[s]] = (-1e4, 1e4)
                model.dof_armature[r.motor_qvel[s]] = LINK_ARMATURE
            self.lag = VelocityLowpass(LAG_HZ)
            self.lag_slots = np.asarray(LAG_SLOTS, dtype=int)
            self.arm_bus = sim_common.env_flag("GOLEM_H12_ARM_BUS", True)
            self.arm_slots = np.asarray(ARM_SLOTS, dtype=int)
            self._rng = np.random.default_rng()
            self.cmd_delay_range = _cmd_delay_range(float(model.opt.timestep))
            self._reset_delay_lines()
            self._arm_step = 0
            self._arm_held = None
            self._placed = False
            dt_ms = float(model.opt.timestep) * 1000.0
            lo, hi = self.cmd_delay_range
            range_note = f" (random in {lo * dt_ms:g}-{hi * dt_ms:g} ms)" if lo < hi else ""
            arm_delay = self.cmd_delay + (ARM_EXTRA_DELAY_STEPS if self.arm_bus else 0)
            arm_note = (f", arms {ARM_HOLD_STEPS}-step hold + {arm_delay}-step ({arm_delay * dt_ms:g} ms) cmd lag"
                        if self.arm_bus else ", arm bus model off")
            print(f"[h12_drive] drive model on: hip rolls J {DRIVE_J} k {DRIVE_K} c {DRIVE_C}, rt/lowcmd "
                  f"{self.cmd_delay} steps ({self.cmd_delay * dt_ms:g} ms) late{range_note}, dq of slots "
                  f"{LAG_SLOTS} low-passed at {LAG_HZ} Hz{arm_note}")

        def _reset_delay_lines(self):
            """Draw a fresh command delay from cmd_delay_range and clear both FIFO delay lines."""
            lo, hi = self.cmd_delay_range
            self.cmd_delay = int(self._rng.integers(lo, hi + 1))
            arm_delay = self.cmd_delay + (ARM_EXTRA_DELAY_STEPS if self.arm_bus else 0)
            # the delay lines: the motors act on the oldest entry; empty slots are no command (motors off)
            self.cmds = deque([None] * self.cmd_delay, maxlen=self.cmd_delay + 1)
            self.arm_cmds = deque([None] * arm_delay, maxlen=arm_delay + 1)

        def reported(self):
            """Return what the encoders read: the links' q and dq, the rotors' on the drive's slots."""
            d, r = self.data, self.resolver
            q, dq = d.qpos[r.motor_qpos].copy(), d.qvel[r.motor_qvel].copy()
            if self._placed:
                q[self.drive.slots], dq[self.drive.slots] = self.drive.th, self.drive.thd
            return q, dq

        def write_ctrl(self):
            """Write the torques of the command cmd_delay steps old (and arm slots ARM_EXTRA_DELAY_STEPS older):
            the PD on what the encoders read, the springs' on the hip rolls (advancing their rotors)."""
            d, r = self.data, self.resolver
            if not self._placed:
                self.drive.reset(d.qpos[r.motor_qpos], d.qvel[r.motor_qvel])
                self._placed = True
            q, dq = self.reported()
            cmd = None
            if self.commanded:
                self._lowcmd_torques(q, dq, float(d.time))   # the timeout's bookkeeping and log
                cmd = None if self._lowcmd_timed_out else self._lowcmd
            self.cmds.append(cmd)
            self.arm_cmds.append(cmd)
            cmd_leg = self.cmds[0]
            cmd_eff = (_merge_arm_cmd(cmd_leg, self.arm_cmds[0], self.arm_slots, len(r.motor_ctrl))
                       if self.arm_bus else cmd_leg)
            # the hip rolls' PD acts on their rotors, substepped here, so its kd stays explicit
            tau = self.motor_torques(cmd_eff, q, dq, explicit=self.drive.slots)
            tau[self.drive.slots] = self.drive.step(cmd_leg, d.qpos[r.motor_qpos], d.qvel[r.motor_qvel], self.frc,
                                                    float(self.model.opt.timestep))
            d.ctrl[r.motor_ctrl] = tau

        def lowstate_motors(self):
            """Return what rt/lowstate reports, as the robot does: the hip rolls' rotors and PD torque, LAG_SLOTS'
            dq through the drivers' low-pass, and ARM_SLOTS held every ARM_HOLD_STEPS steps (~250 Hz).
            SimInterface.after_step, which the sim tests' recorder wraps, publishes it."""
            q, dq = self.reported()
            dq[self.lag_slots] = self.lag(dq[self.lag_slots], float(self.model.opt.timestep))
            tau = self.reported_tau(self.data.qvel[self.resolver.motor_qvel])
            tau[self.drive.slots] = self.drive.tau_pd
            if self.arm_bus and ARM_HOLD_STEPS > 1:
                if self._arm_held is None or (self._arm_step % ARM_HOLD_STEPS == 0):
                    self._arm_held = (q[self.arm_slots].copy(), dq[self.arm_slots].copy(),
                                      tau[self.arm_slots].copy())
                else:
                    q[self.arm_slots], dq[self.arm_slots], tau[self.arm_slots] = self._arm_held
                self._arm_step += 1
            return q, dq, tau

        def physics_reset(self):
            """Restamp the latch, redraw the episode command delay, and restart rotors, arm hold, and low-pass."""
            super().physics_reset()
            self._placed = False
            self._reset_delay_lines()
            self._arm_step = 0
            self._arm_held = None
            self.lag.reset()

    return DriveSimInterface


def make_interface(model, data, resolver):
    """Return the H1-2's SimInterface with the drive model."""
    return _interface_class()(model, data, resolver=resolver)
