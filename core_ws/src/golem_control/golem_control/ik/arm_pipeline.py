"""
Shared upper-body arm command pipeline on top of Pink IK.

Combines:
1. Synchronized velocity/acceleration trajectory shaping toward Pink IK's joint solution.
2. Gravity feedforward offset (tau_g / kp).
3. Leaky integral of the caller's correction step, added once the trajectory has arrived.
4. Pluggable RL residual integration hook (zero for pure IK; learned actor output for
   residual RL policies over Pink IK).
5. Joint position clipping and PD torque headroom clamping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from golem_control.inference.action_map import torque_bounds

__all__ = ['ArmPipeline', 'ArmPipelineConfig']

# rad a joint may run past its target before it brakes harder than trajectory_gentle_acc
GENTLE_PAST = 0.02


@dataclass(frozen=True)
class ArmPipelineConfig:
    """Parameters governing trajectory shaping, integral hold and residual RL."""

    dt: float
    lower: np.ndarray  # hard target lower limits (rad, upper joints)
    upper: np.ndarray  # hard target upper limits (rad, upper joints)
    ik_lower: np.ndarray  # Pink IK posture clamp lower (rad)
    ik_upper: np.ndarray  # Pink IK posture clamp upper (rad)
    kp: np.ndarray  # position gains (Nm/rad)
    kd: np.ndarray  # damping gains (Nm*s/rad)
    effort_limits: np.ndarray  # motor torque limits (Nm)
    trajectory_max_vel: float = 2.0  # rad/s
    trajectory_max_acc: float = 10.0  # rad/s^2
    # rad/s^2 for starts and arrivals; a joint that this would carry past its target brakes with up
    # to trajectory_max_acc, which also bounds this one
    trajectory_gentle_acc: float = np.inf
    arrived_tol: float = 0.01  # rad
    arrived_reach_tol: float = 0.01  # m
    integral_gain: float = 0.01
    integral_leak_s: float = 60.0
    integral_clamp: float = 0.3  # rad
    residual_scales: np.ndarray | None = None  # per-joint scale; None or 0 = pure IK
    residual_gain: float = 0.02
    residual_leak_s: float = 5.0
    residual_clamp: float = 1.0
    freeze_pos_tol: float = 0.001  # m
    freeze_rot_tol: float = 0.08726646259971647  # rad (5 deg)
    freeze_settle_s: float = 0.5  # s
    torque_headroom: float | None = 0.85
    # Nm over the gravity torque: the most a joint hold brings a joint back into its IK range with
    # (inf: no bound); None bounds no joint
    hold_return_torque: np.ndarray | None = None


class ArmPipeline:
    """Shape Pink IK targets with trajectory limits, gravity offset, integral and RL residual."""

    def __init__(self, cfg: ArmPipelineConfig):
        """Initialize pipeline state for len(cfg.kp) upper-body joints."""
        self.cfg = cfg
        self.n = int(len(cfg.kp))
        self.residual_scales = (
            np.zeros(self.n, dtype=np.float64)
            if cfg.residual_scales is None
            else np.asarray(cfg.residual_scales, dtype=np.float64)
        )
        self._settle_steps = max(1, int(round(cfg.freeze_settle_s / cfg.dt)))
        self.ik_q = np.zeros(self.n, dtype=np.float64)
        self.traj_v = np.zeros(self.n, dtype=np.float64)
        self.posture = np.zeros(self.n, dtype=np.float64)
        self.integral = np.zeros(self.n, dtype=np.float64)
        self.residual = np.zeros(self.n, dtype=np.float64)
        self.frozen = False
        self.settled_steps = 0
        # a joint hold's joints that something holds off: they come back into their range by no
        # torque of the hold's, whatever hold_return_torque says
        self.held_off = np.zeros(self.n, dtype=bool)

    def reset(self, q_measured: np.ndarray) -> None:
        """
        Reset trajectory state at measured upper-body angles and zero integral/residual.

        A joint outside its bounds starts there and is brought back by step().
        """
        self.ik_q = np.array(q_measured, dtype=np.float64)
        self.posture = self.ik_q.copy()
        self.traj_v[:] = 0.0
        self.integral[:] = 0.0
        self.residual[:] = 0.0
        self.frozen = False
        self.settled_steps = 0
        self.held_off[:] = False

    def _synchronized_step(self) -> np.ndarray:
        """
        Step all upper-body joints together toward posture within max_vel and max_acc.

        SAFETY: a new target behind an arm at speed, or right ahead of it, must not wait for the
        gentle braking: the acceleration rises as far as the joint that would run past needs it.
        """
        c = self.cfg
        delta = self.posture - self.ik_q
        dist = max(float(np.abs(delta).max()), 1e-9)
        gentle = min(c.trajectory_gentle_acc, c.trajectory_max_acc)
        room = np.maximum(delta * np.sign(self.traj_v), 0.0) + GENTLE_PAST
        need = float((self.traj_v ** 2 / (2.0 * room)).max())
        acc = min(max(gentle, need), c.trajectory_max_acc)
        # the most from which a stop at the target fits, with the way this tick still goes at it
        cap = min(c.trajectory_max_vel,
                  gentle * (float(np.sqrt(c.dt ** 2 + 2.0 * dist / gentle)) - c.dt))
        v = delta / c.dt * min(1.0, cap * c.dt / dist)
        dv = v - self.traj_v
        dv_max = max(float(np.abs(dv).max()), 1e-12)
        self.traj_v = self.traj_v + dv * min(1.0, acc * c.dt / dv_max)
        return self.ik_q + self.traj_v * c.dt

    def _hold_range(self, q_measured: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the lowest and highest angle (rad) a joint hold may order before its gravity offset.

        Only a joint measured beyond its IK range is bounded, on the side the range lies.
        """
        c = self.cfg
        low, high = np.full(self.n, -np.inf), np.full(self.n, np.inf)
        if c.hold_return_torque is not None:
            reach = np.divide(
                c.hold_return_torque, c.kp, out=np.full(self.n, np.inf), where=c.kp > 0.0
            )
            reach[self.held_off & np.isfinite(reach)] = 0.0
            # a reach that ends short of the range: from there on the range itself is the bound
            below = q_measured + reach < c.ik_lower
            above = q_measured - reach > c.ik_upper
            high[below] = (q_measured + reach)[below]
            low[above] = (q_measured - reach)[above]
        return low, high

    def step(
        self,
        seed_q: np.ndarray,
        q_measured: np.ndarray,
        dq_measured: np.ndarray,
        gravity_tau: np.ndarray,
        *,
        integral_step: np.ndarray | None = None,
        residual_action: np.ndarray | None = None,
        seed_error_m: float = 0.0,
        wrist_errors: list[tuple[float, float]] | None = None,
        arm_mode: bool = False,
        joint_hold: bool = False,
    ) -> np.ndarray:
        """
        Compute bounded upper-body joint position targets for one control tick.

        gravity_tau: gravity-holding torque (Pinocchio RNEA at zero vel/acc, Nm, upper order),
        so PD holds ik_q with position offset +gravity_tau / kp.
        integral_step: correction (rad) whose integral_gain share is added once arrived; None: 0.
        joint_hold: the arms hold still; a joint bent out of its IK range comes back with no more
        than hold_return_torque, and its trajectory waits there for the next goal.
        """
        c = self.cfg
        q_meas = np.asarray(q_measured, dtype=np.float64)
        dq_meas = np.asarray(dq_measured, dtype=np.float64)
        if residual_action is not None and not self.frozen and not joint_hold:
            action = np.asarray(residual_action, dtype=np.float64)
            if action.shape != (self.n,):
                raise ValueError(f'residual action has shape {action.shape}, expected ({self.n},)')
            leak = float(np.exp(-c.dt / c.residual_leak_s))
            self.residual = np.clip(
                leak * self.residual + c.residual_gain * action,
                -c.residual_clamp,
                c.residual_clamp,
            )

        self.posture = np.clip(np.asarray(seed_q, dtype=np.float64), c.ik_lower, c.ik_upper)
        # SAFETY: a joint pushed out of its bounds is held where it is and comes back at the joint
        # speed limit; cut to the bounds at once, its target would jump
        self.ik_q = np.clip(
            self._synchronized_step(),
            np.minimum(c.lower, self.ik_q),
            np.maximum(c.upper, self.ik_q),
        )
        if joint_hold:
            # SAFETY: what bent the joint may still be there, and the hand would press on it. The
            # trajectory waits too, so that the next goal starts at the joint without a jump
            low, high = self._hold_range(q_meas)
            waits = (self.ik_q < low) | (self.ik_q > high)
            self.ik_q = np.clip(self.ik_q, low, high)
            self.traj_v[waits] = 0.0

        arrived = bool(
            np.abs(self.ik_q - self.posture).max() < c.arrived_tol
            and seed_error_m < c.arrived_reach_tol
        )
        if not joint_hold:
            self.integral *= float(np.exp(-c.dt / c.integral_leak_s))
            if arrived and integral_step is not None:
                self.integral = self.integral + c.integral_gain * np.asarray(integral_step)
            self.integral = np.clip(self.integral, -c.integral_clamp, c.integral_clamp)

        safe_kp = np.where(c.kp > 0.0, c.kp, np.inf)
        gravity_offset = np.asarray(gravity_tau, dtype=np.float64) / safe_kp
        target = (
            self.ik_q
            + gravity_offset
            + self.integral
            + self.residual_scales * self.residual
        )
        target = np.clip(
            target, np.minimum(c.lower, self.ik_q), np.maximum(c.upper, self.ik_q)
        )
        if joint_hold:
            target = np.clip(target, low + gravity_offset, high + gravity_offset)
        if c.torque_headroom is not None:
            target = torque_bounds(
                target, q_meas, dq_meas, c.kp, c.kd, c.effort_limits, c.torque_headroom
            )

        self.frozen = self.frozen and arrived and arm_mode
        on_goal = arm_mode and wrist_errors is not None and all(
            pos_e < c.freeze_pos_tol and rot_e < c.freeze_rot_tol
            for pos_e, rot_e in wrist_errors
        )
        self.settled_steps = (
            self.settled_steps + 1 if (arrived and on_goal and not self.frozen) else 0
        )
        self.frozen = self.frozen or self.settled_steps >= self._settle_steps
        return target
