"""
Clip, follow-gate, hold and publish upper-body commands to golem_safety's input.

LowCmdHandler enforces clip limits, holds profile.held_joints at their hold targets, runs
FollowGate until golem_safety relays commands on /lowcmd, and sends a final zero-gain
shutdown command (preserving held joints when profile.shutdown_keeps_held_joints is True).
"""

import math
import threading
from typing import List, Optional

import numpy as np

from golem_control.lifecycle.follow_gate import FollowGate, relays_commands
from golem_control.lifecycle.ik_config import SAFETY_OUTPUT_TOPIC
from golem_control.lifecycle.timing import RobotClock
from golem_control.model.profile import RobotProfile
from golem_control.ros.ros_io import CommandPublisher, SafetyOutputSubscriber, StaleStateError

__all__ = ['LowCmdHandler']


class LowCmdHandler:
    """Manage clipped, follow-gated upper-body commands and safe shutdown."""

    def __init__(
        self,
        node,
        profile: RobotProfile,
        config: dict,
        robot_model,
        clock: RobotClock = None,
    ):
        """Create CommandPublisher and optional FollowGate subscriber; publish nothing yet."""
        for what, robot in (
            ('controller config', config['robot']),
            ('robot model', robot_model.profile.robot),
        ):
            if robot != profile.robot:
                raise ValueError(f'the {what} is for robot {robot}, not {profile.robot}')
        self._node = node
        self._clock = RobotClock(node) if clock is None else clock
        self._profile = profile
        self._robot_model = robot_model
        count = len(profile.body_joints)
        self._count = count
        self._upper = np.array(profile.upper_slots, dtype=np.int64)
        self._held = np.array(
            [profile.body_joints.index(joint) for joint in profile.held_joints], dtype=np.int64
        )

        limits = config['limits']
        self._q_clip_limits = np.array(limits['q_clip_limits'], dtype=np.float64)
        self._dq_clip_limits = np.array(limits['dq_clip_limits'], dtype=np.float64)
        self._tau_clip_limits = np.array(limits['tau_clip_limits'], dtype=np.float64)

        self._q = np.zeros(count, dtype=np.float32)
        self._dq = np.zeros(count, dtype=np.float32)
        self._tau = np.zeros(count, dtype=np.float32)
        self._kp = np.array(config['gains']['kp'], dtype=np.float32)
        self._kd = np.array(config['gains']['kd'], dtype=np.float32)
        self._hold = np.zeros(len(self._held))

        self._shutdown_keeps_held = profile.shutdown_keeps_held_joints
        self._follow_gate = FollowGate(
            profile.upper_slots, config['controller']['follow_tolerance']
        )
        self._check_dt = 1.0 / float(config['frequency']['check_hz'])

        self._data_lock = threading.Lock()
        self._started = False
        self._shut_down = False
        self._gate_error = None
        self._gate_stop = threading.Event()
        self._gate_thread = None
        self._safety_output_lock = threading.Lock()

        self._publisher = CommandPublisher(
            node,
            config['topics']['low_cmd'],
            config['frequency']['pub_hz'],
            profile,
            clock=self._clock,
        )
        self._safety_output = None
        if not self._follow_gate.following:
            self._safety_output = SafetyOutputSubscriber(node, clock=self._clock)

    @property
    def q_cmd(self) -> np.ndarray:
        """Return commanded body q (float32, rad)."""
        with self._data_lock:
            return self._q.copy()

    @property
    def hold(self) -> np.ndarray:
        """Return held joints' hold angles (rad, profile.held_joints order)."""
        with self._data_lock:
            return self._hold.copy()

    @property
    def following(self) -> bool:
        """Return True once golem_safety has been seen relaying commands (or gate disabled)."""
        return self._follow_gate.following

    def _clip_q(self, q, joint_ids=None):
        """Clip q to position clip limits."""
        limits = self._q_clip_limits if joint_ids is None else self._q_clip_limits[joint_ids]
        return np.clip(q, limits[:, 0], limits[:, 1])

    def _clip_dq(self, dq, joint_ids=None):
        """Clip dq to velocity clip limits."""
        limits = self._dq_clip_limits if joint_ids is None else self._dq_clip_limits[joint_ids]
        return np.clip(dq, -limits, limits)

    def _clip_tau(self, tau, joint_ids=None):
        """Clip tau to torque clip limits."""
        limits = self._tau_clip_limits if joint_ids is None else self._tau_clip_limits[joint_ids]
        return np.clip(tau, -limits, limits)

    def _values(self, label: str, values, count: int) -> np.ndarray:
        """Broadcast values to count finite float64 numbers."""
        try:
            arr = np.broadcast_to(np.asarray(values, dtype=np.float64), (count,))
        except ValueError:
            raise ValueError(
                f'the {label} command must hold {count} values, not {np.shape(values)}'
            ) from None
        if not np.all(np.isfinite(arr)):
            raise ValueError(f'the {label} command is not finite: {arr}')
        return arr

    def _check_running(self) -> None:
        """Raise RuntimeError if not started, already shut down, or follow gate failed."""
        if self._shut_down:
            raise RuntimeError('the command handler is shut down')
        if not self._started:
            raise RuntimeError('the command handler sends nothing before start()')
        if self._gate_error is not None:
            raise RuntimeError(f'the follow gate check failed: {self._gate_error!r}')

    def _measured_q(self) -> np.ndarray:
        """Return measured body q from state source; raise StaleStateError if unavailable."""
        source = self._robot_model.state_subscriber
        if source is None:
            raise StaleStateError('no measured state: the robot model has no state source')
        if not math.isfinite(source.staleness_ms):
            raise StaleStateError('no measured state: the state source has no sample yet')
        return np.asarray(source.state['q'], dtype=np.float64)

    def _push_locked(self) -> None:
        """Push upper slots of stored command to publisher (data lock held)."""
        upper = self._upper
        self._publisher.set(
            self._q[upper], self._dq[upper], self._tau[upper], self._kp[upper], self._kd[upper]
        )

    def _commit_locked(self, q, dq, tau, measured_q) -> None:
        """Apply follow gate if shut, store command, and push to publisher (data lock held)."""
        gated = measured_q is not None and not self._follow_gate.following
        if gated:
            q = self._clip_q(self._follow_gate.limit(q, measured_q))
            if not np.all(np.isfinite(q)):
                raise ValueError(
                    'the measured q is not finite, so the follow gate cannot '
                    'bound the command; the last command stands'
                )
        self._q[:] = q
        self._dq[:] = dq
        self._tau[:] = tau
        if gated:
            self._hold = self._q[self._held].astype(np.float64)
        self._push_locked()

    def start(self, q_init=None, tau=None) -> None:
        """Begin publishing q_init (default: measured q) and start follow-gate thread."""
        with self._data_lock:
            if self._shut_down or self._started:
                raise RuntimeError('the command handler starts once')
        gated = not self._follow_gate.following
        measured_q = self._measured_q() if gated or q_init is None else None
        q_init = self._values('initial q', measured_q if q_init is None else q_init, self._count)
        tau = self._values('initial tau', 0.0 if tau is None else tau, self._count)
        with self._data_lock:
            if self._shut_down or self._started:
                raise RuntimeError('the command handler starts once')
            q = self._clip_q(q_init)
            self._hold = q[self._held].astype(np.float32).astype(np.float64)
            self._commit_locked(
                q, np.zeros(self._count), self._clip_tau(tau), measured_q if gated else None
            )
            self._started = True
        if not self._follow_gate.following:
            self._gate_thread = threading.Thread(
                target=self._check_follow_gate, name='follow_gate', daemon=True
            )
            self._gate_thread.start()

    def set_joint_commands(
        self,
        q: Optional[np.ndarray] = None,
        dq: Optional[np.ndarray] = None,
        tau: Optional[np.ndarray] = None,
        joint_ids: Optional[List[int]] = None,
    ) -> None:
        """Atomically update clipped joint commands while keeping held joints at their hold."""
        self._check_running()
        if joint_ids is not None:
            joint_ids = np.asarray(joint_ids, dtype=np.int64).reshape(-1)
            held = sorted(set(joint_ids.tolist()) & set(self._held.tolist()))
            if held and q is not None:
                names = ', '.join(self._profile.body_joints[slot] for slot in held)
                raise ValueError(f'{names}: held joints move only through set_hold')
        count = self._count if joint_ids is None else len(joint_ids)
        given = {
            label: self._values(label, values, count)
            for label, values in (('q', q), ('dq', dq), ('tau', tau))
            if values is not None
        }
        measured_q = None if self.following or q is None else self._measured_q()
        with self._data_lock:
            self._check_running()
            ids = slice(None) if joint_ids is None else joint_ids
            new_q = self._q.astype(np.float64)
            new_dq = self._dq.astype(np.float64)
            new_tau = self._tau.astype(np.float64)
            if 'q' in given:
                new_q[ids] = self._clip_q(given['q'], joint_ids)
                new_q[self._held] = self._hold
            if 'dq' in given:
                new_dq[ids] = self._clip_dq(given['dq'], joint_ids)
            if 'tau' in given:
                new_tau[ids] = self._clip_tau(given['tau'], joint_ids)
            self._commit_locked(new_q, new_dq, new_tau, measured_q)

    def set_hold(self, q_held) -> None:
        """Move held joints' hold angles to clipped q_held."""
        self._check_running()
        q_held = self._values('hold', q_held, len(self._held))
        measured_q = None if self.following else self._measured_q()
        with self._data_lock:
            self._check_running()
            self._hold = self._clip_q(q_held, self._held)
            new_q = self._q.astype(np.float64)
            new_q[self._held] = self._hold
            self._commit_locked(
                new_q, self._dq.astype(np.float64), self._tau.astype(np.float64), measured_q
            )

    def _check_follow_gate(self) -> None:
        """Poll /lowcmd until golem_safety relays commands, keeping them gated meanwhile."""
        relayed = None
        clock = self._clock
        try:
            while not self._gate_stop.is_set():
                start = clock.now()
                sample = self._safety_output.latest()
                if sample is not None and sample[0] is not relayed:
                    relayed = sample[0]
                    self._open_if_relayed(relayed)
                if self._follow_gate.following:
                    break
                measured_q = self._measured_q()
                with self._data_lock:
                    if not (self._shut_down or self._follow_gate.following):
                        gated = self._clip_q(self._follow_gate.limit(self._q, measured_q))
                        if np.all(np.isfinite(gated)) and not np.array_equal(
                            gated.astype(np.float32), self._q
                        ):
                            self._q[:] = gated
                            self._push_locked()
                clock.sleep(max(0.0, self._check_dt - (clock.now() - start)), self._gate_stop)
        except Exception as error:
            self._gate_error = error
            self._node.get_logger().error(f'the follow gate check failed: {error!r}')
            return
        if self._follow_gate.following:
            self._close_safety_output()

    def _open_if_relayed(self, msg) -> None:
        """Open FollowGate if msg carries our stored command with positive kp."""
        motors = msg.motor_cmd
        count = self._count
        sample_q = np.fromiter((motors[i].q for i in range(count)), np.float64, count)
        sample_kp = np.fromiter((motors[i].kp for i in range(count)), np.float64, count)
        gate = self._follow_gate
        with self._data_lock:
            if self._shut_down or not relays_commands(
                sample_q, sample_kp, self._q, gate.joint_ids, gate.tolerance
            ):
                return
            gate.open()
        self._node.get_logger().info(
            f'golem_safety relays the commands on {SAFETY_OUTPUT_TOPIC}; the follow gate is open'
        )

    def _close_safety_output(self) -> None:
        """Close /lowcmd subscriber outside the data lock."""
        with self._safety_output_lock:
            subscriber, self._safety_output = self._safety_output, None
        if subscriber is not None:
            subscriber.shutdown()

    def shutdown(self) -> None:
        """Publish final zero-gain command (keeping G1 waist hold when configured) and stop."""
        with self._data_lock:
            if self._shut_down:
                return
            self._shut_down = True
        self._gate_stop.set()
        if self._gate_thread is not None and self._gate_thread is not threading.current_thread():
            self._gate_thread.join()
        self._close_safety_output()
        try:
            with self._data_lock:
                if self._started:
                    upper = self._upper
                    off = (
                        np.setdiff1d(upper, self._held)
                        if self._shutdown_keeps_held
                        else upper
                    )
                    self._tau[off] = 0.0
                    self._kp[off] = 0.0
                    self._kd[off] = 0.0
                    self._publisher.set(
                        self._q[upper],
                        self._dq[upper],
                        self._tau[upper],
                        self._kp[upper],
                        self._kd[upper],
                        enabled=~np.isin(upper, off),
                    )
        finally:
            self._publisher.stop()
