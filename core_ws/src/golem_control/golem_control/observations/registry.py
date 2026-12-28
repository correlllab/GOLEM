"""
Build policy network inputs from declarative observation groups and terms.

A term (registered in TERMS) turns one step's data into a 1D vector; a group concatenates
its terms into one frame and keeps its last `history` frames (oldest first, zero-filled at
reset); the network input concatenates every group's history in order. Values are computed
in float64 and stored per frame in float32.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from typing import Any

import numpy as np

from golem_control.checks import check_keys, count, flag, name, names, number, numbers, positive
from golem_control.model.profile import RobotProfile
from golem_control.sensors.imu import projected_gravity

__all__ = [
    'ENCODER_KEYS',
    'GAIT_FORMS',
    'Observation',
    'PolicyInput',
    'StepData',
    'TERMS',
    'Term',
    'TermContext',
]

ENCODER_KEYS = ('file', 'hidden', 'activation', 'latent')
GAIT_FORMS = ('sin_cos', 'left_right_sin')


@dataclass(frozen=True)
class PolicyInput:
    """Hold one step's measured state and commands for policy inference."""

    t: float  # s of the node clock (gait phase time)
    q: np.ndarray  # rad, every body slot in /lowcmd slot order
    dq: np.ndarray  # rad/s, every body slot
    quat_wxyz: np.ndarray  # IMU orientation (trimmed/calibrated), w first
    gyro: np.ndarray  # rad/s, IMU angular velocity in IMU frame
    cmd: np.ndarray  # vx (m/s), vy (m/s), yaw (rad/s)
    height: float = 0.0  # height command in policy units
    # Optional whole-body / residual manipulation context (None for pure leg policies)
    ee_targets: np.ndarray | None = None  # (arms * 7,) wrist targets in pelvis frame
    wrist_poses: np.ndarray | None = None  # (arms * 7,) measured wrist poses in pelvis frame
    wrist_errors: np.ndarray | None = None  # (arms * 6,) wrist pos + axis-angle errors
    reward_share: float = 0.5  # MARL reward-share scalar lambda


@dataclass(frozen=True)
class StepData:
    """Hold what observation terms read on one control step."""

    inp: PolicyInput
    command: np.ndarray  # processed velocity command
    height: float  # processed height command
    phase_time: float  # s since gait phase origin
    last_action: np.ndarray  # previous network output, zero after reset
    last_action_clipped: np.ndarray  # previous output clipped to action.clip_raw


@dataclass(frozen=True)
class TermContext:
    """Hold static metadata a term needs when constructed."""

    profile: RobotProfile
    observed_slots: np.ndarray  # /lowstate slots of observed_joints in network order
    defaults: np.ndarray  # float32 rad, default angle per observed joint
    action_size: int  # network output width
    share_dir: str  # package share directory relative paths resolve against


class Term:
    """Turn one step's data into values of the observation."""

    NAME = ''
    KEYS: tuple[str, ...] = ()
    size = 0

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Build the term from parsed parameters and context."""

    @classmethod
    def parse(cls, where: str, raw) -> dict[str, Any]:
        """Return checked parameters from raw (spec mapping without 'term')."""
        check_keys(where, raw, cls.KEYS)
        return cls._parse(where, raw)

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return raw's checked values; subclasses with keys override this."""
        return {}

    def __call__(self, step: StepData) -> np.ndarray:
        """Return the term's values for step."""
        raise NotImplementedError


class _Scaled(Term):
    """Base for terms parameterized by a single numeric 'scale'."""

    KEYS = ('scale',)

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return checked scale."""
        return {'scale': number(f'{where}.scale', raw['scale'])}


class AngVel(_Scaled):
    """Observe IMU angular velocity times scale (rad/s)."""

    NAME = 'ang_vel'
    size = 3

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Keep scale."""
        self._scale = params['scale']

    def __call__(self, step: StepData) -> np.ndarray:
        """Return gyro * scale."""
        return np.asarray(step.inp.gyro, dtype=np.float64) * self._scale


class ProjectedGravity(Term):
    """Observe gravity's unit direction in the IMU frame, (0, 0, -1) when level."""

    NAME = 'projected_gravity'
    size = 3

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Keep nothing: no parameters."""

    def __call__(self, step: StepData) -> np.ndarray:
        """Return unit gravity vector from normalised IMU quaternion."""
        return projected_gravity(step.inp.quat_wxyz)


class VelocityCommand(Term):
    """Observe processed velocity command times per-axis scale."""

    NAME = 'velocity_command'
    KEYS = ('scale',)
    size = 3

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return three per-axis scales."""
        return {'scale': numbers(f'{where}.scale', raw['scale'], 3)}

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Keep scales."""
        self._scale = np.array(params['scale'], dtype=np.float64)

    def __call__(self, step: StepData) -> np.ndarray:
        """Return command * scale."""
        return step.command * self._scale


class HeightCommand(_Scaled):
    """Observe processed height command times scale."""

    NAME = 'height_command'
    size = 1

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Keep scale."""
        self._scale = params['scale']

    def __call__(self, step: StepData) -> np.ndarray:
        """Return [height * scale]."""
        return np.array([step.height * self._scale])


class JointPosRel(_Scaled):
    """Observe (q - default) * scale over observed joints."""

    NAME = 'joint_pos_rel'

    def __init__(self, params: Mapping[str, Any], context: TermContext):
        """Keep scale, observed slots and defaults."""
        self._scale = params['scale']
        self._slots = context.observed_slots
        self._defaults = context.defaults.astype(np.float64)
        self.size = self._slots.size

    def __call__(self, step: StepData) -> np.ndarray:
        """Return (q - default) * scale."""
        q = np.asarray(step.inp.q, dtype=np.float64)[self._slots]
        return (q - self._defaults) * self._scale


class JointVel(_Scaled):
    """Observe dq * scale over observed joints."""

    NAME = 'joint_vel'

    def __init__(self, params: Mapping[str, Any], context: TermContext):
        """Keep scale and observed slots."""
        self._scale = params['scale']
        self._slots = context.observed_slots
        self.size = self._slots.size

    def __call__(self, step: StepData) -> np.ndarray:
        """Return dq * scale."""
        return np.asarray(step.inp.dq, dtype=np.float64)[self._slots] * self._scale


class LastAction(Term):
    """Observe the previous network output, raw or clipped to action.clip_raw."""

    NAME = 'last_action'
    KEYS = ('clipped',)

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return whether clipped action is observed."""
        return {'clipped': flag(f'{where}.clipped', raw['clipped'])}

    def __init__(self, params: Mapping[str, Any], context: TermContext):
        """Keep clipped flag and action size."""
        self._clipped = params['clipped']
        self.size = context.action_size

    def __call__(self, step: StepData) -> np.ndarray:
        """Return previous action."""
        action = step.last_action_clipped if self._clipped else step.last_action
        return np.asarray(action, dtype=np.float64)


class GaitPhase(Term):
    """
    Observe a two-channel gait clock over period (s).

    form='sin_cos' gives (sin, cos) of 2 pi phase; form='left_right_sin' gives sines of
    2 pi phase and 2 pi (phase + offset). With stand_below, outputs zeros while standing.
    """

    NAME = 'gait_phase'
    KEYS = ('period', 'form', 'offset', 'stand_below')
    size = 2

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return checked period, form, offset and stand_below."""
        form = raw['form']
        if form not in GAIT_FORMS:
            raise ValueError(
                f'{where}.form must be one of {", ".join(GAIT_FORMS)}, not {form!r}'
            )
        offset = raw['offset']
        if form == 'sin_cos':
            if offset is not None:
                raise ValueError(f'{where}.offset must be null for form sin_cos')
        else:
            offset = number(f'{where}.offset', offset)
        stand_below = raw['stand_below']
        return {
            'period': positive(f'{where}.period', raw['period']),
            'form': form,
            'offset': offset,
            'stand_below': (
                None if stand_below is None else positive(f'{where}.stand_below', stand_below)
            ),
        }

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Keep clock parameters."""
        self._period = params['period']
        self._form = params['form']
        self._offset = params['offset']
        self._stand_below = params['stand_below']

    def __call__(self, step: StepData) -> np.ndarray:
        """Return the two gait clock channels."""
        if (self._stand_below is not None
                and float(np.linalg.norm(step.command)) < self._stand_below):
            return np.zeros(2)
        phase = (step.phase_time % self._period) / self._period
        if self._form == 'sin_cos':
            return np.array([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)])
        return np.array([
            np.sin(2 * np.pi * phase),
            np.sin(2 * np.pi * ((phase + self._offset) % 1.0)),
        ])


class Latent(Term):
    """Observe an RMA EnvFactorEncoder latent of given joint positions and fixed forces."""

    NAME = 'latent'
    KEYS = ('encoder', 'joints', 'forces')

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return checked encoder mapping, joint names and forces."""
        encoder = raw['encoder']
        check_keys(f'{where}.encoder', encoder, ENCODER_KEYS)
        hidden = encoder['hidden']
        if not isinstance(hidden, list) or not hidden:
            raise ValueError(
                f'{where}.encoder.hidden must be a non-empty list of widths, not {hidden!r}'
            )
        forces = raw['forces']
        if not isinstance(forces, list):
            raise ValueError(
                f'{where}.forces must be a list of [x, y, z] forces, not {forces!r}'
            )
        return {
            'encoder': {
                'file': name(f'{where}.encoder.file', encoder['file']),
                'hidden': tuple(count(f'{where}.encoder.hidden', w) for w in hidden),
                'activation': name(f'{where}.encoder.activation', encoder['activation']),
                'latent': count(f'{where}.encoder.latent', encoder['latent']),
            },
            'joints': names(f'{where}.joints', raw['joints']),
            'forces': tuple(numbers(f'{where}.forces', force, 3) for force in forces),
        }

    def __init__(self, params: Mapping[str, Any], context: TermContext):
        """Load EnvFactorEncoder lazily; raise ValueError if missing or mismatched."""
        import torch

        from golem_control.observations.encoder import EnvFactorEncoder, EnvFactorEncoderCfg

        self._torch = torch
        encoder = params['encoder']
        self.slots = context.profile.slots(params['joints'])
        self._forces = np.array(params['forces'], dtype=np.float32).reshape(-1)
        path = os.path.join(context.share_dir, encoder['file'])
        if not os.path.isfile(path):
            raise ValueError(f'the latent encoder {path} does not exist')
        try:
            self._encoder = EnvFactorEncoder(EnvFactorEncoderCfg(
                in_dim=self.slots.size + self._forces.size,
                latent_dim=encoder['latent'],
                hidden_dims=encoder['hidden'],
                activation=encoder['activation'],
            ))
            self._encoder.load_state_dict(
                torch.load(path, map_location='cpu', weights_only=True)
            )
        except (RuntimeError, ValueError) as error:
            raise ValueError(
                f'the latent encoder {path} does not fit its spec: {error}'
            ) from None
        self._encoder.eval()
        self.size = encoder['latent']
        self.last_input = np.zeros(self.slots.size + self._forces.size, dtype=np.float32)
        self.last_latent = np.zeros(self.size, dtype=np.float32)

    def __call__(self, step: StepData) -> np.ndarray:
        """Return encoder latent (float32) of step's joint positions and fixed forces."""
        e_t = np.concatenate([
            np.asarray(step.inp.q, dtype=np.float32)[self.slots],
            self._forces,
        ])
        with self._torch.no_grad():
            z = self._encoder(self._torch.from_numpy(e_t).unsqueeze(0)).numpy().reshape(-1)
        self.last_input, self.last_latent = e_t, z
        return z


class EeTargets(Term):
    """Observe target end-effector poses (arms * 7: xyz + wxyz, pelvis frame)."""

    NAME = 'ee_targets'
    KEYS = ('arms',)

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return checked arm count."""
        return {'arms': count(f'{where}.arms', raw['arms'])}

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Set output width to 7 * arms."""
        self.size = 7 * params['arms']

    def __call__(self, step: StepData) -> np.ndarray:
        """Return flattened ee_targets from step.inp."""
        if step.inp.ee_targets is None:
            raise ValueError('ee_targets term requires PolicyInput.ee_targets')
        out = np.asarray(step.inp.ee_targets, dtype=np.float64).reshape(-1)
        if out.size != self.size:
            raise ValueError(f'ee_targets has {out.size} values, expected {self.size}')
        return out


class WristPoses(Term):
    """Observe measured wrist poses (arms * 7: xyz + wxyz, pelvis frame)."""

    NAME = 'wrist_poses'
    KEYS = ('arms',)

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return checked arm count."""
        return {'arms': count(f'{where}.arms', raw['arms'])}

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Set output width to 7 * arms."""
        self.size = 7 * params['arms']

    def __call__(self, step: StepData) -> np.ndarray:
        """Return flattened wrist_poses from step.inp."""
        if step.inp.wrist_poses is None:
            raise ValueError('wrist_poses term requires PolicyInput.wrist_poses')
        out = np.asarray(step.inp.wrist_poses, dtype=np.float64).reshape(-1)
        if out.size != self.size:
            raise ValueError(f'wrist_poses has {out.size} values, expected {self.size}')
        return out


class WristErrors(Term):
    """Observe measured wrist pose errors (arms * 6: pos m + axis-angle rad)."""

    NAME = 'wrist_errors'
    KEYS = ('arms',)

    @classmethod
    def _parse(cls, where: str, raw: dict) -> dict[str, Any]:
        """Return checked arm count."""
        return {'arms': count(f'{where}.arms', raw['arms'])}

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Set output width to 6 * arms."""
        self.size = 6 * params['arms']

    def __call__(self, step: StepData) -> np.ndarray:
        """Return flattened wrist_errors from step.inp."""
        if step.inp.wrist_errors is None:
            raise ValueError('wrist_errors term requires PolicyInput.wrist_errors')
        out = np.asarray(step.inp.wrist_errors, dtype=np.float64).reshape(-1)
        if out.size != self.size:
            raise ValueError(f'wrist_errors has {out.size} values, expected {self.size}')
        return out


class RewardShare(Term):
    """Observe the MARL reward-share scalar lambda."""

    NAME = 'reward_share'
    size = 1

    def __init__(self, params: Mapping[str, Any], context: TermContext | None):
        """Keep nothing: no parameters."""

    def __call__(self, step: StepData) -> np.ndarray:
        """Return [reward_share]."""
        return np.array([float(step.inp.reward_share)], dtype=np.float64)


# Every declarative observation term supported by golem_control
TERMS: dict[str, type[Term]] = {
    term.NAME: term for term in (
        AngVel,
        ProjectedGravity,
        VelocityCommand,
        HeightCommand,
        JointPosRel,
        JointVel,
        LastAction,
        GaitPhase,
        Latent,
        EeTargets,
        WristPoses,
        WristErrors,
        RewardShare,
    )
}


class Observation:
    """Build the network input from a spec's groups and maintain each group's history."""

    def __init__(self, groups, context: TermContext):
        """Build each group's terms; groups is a PolicySpec's groups."""
        self._groups = []
        for group in groups:
            terms = tuple(TERMS[term.term](term.params, context) for term in group.terms)
            size = sum(term.size for term in terms)
            self._groups.append((terms, np.zeros((group.history, size), dtype=np.float32)))
        self.terms: tuple[Term, ...] = tuple(
            term for terms, _ in self._groups for term in terms
        )
        self.size = sum(history.size for _, history in self._groups)
        self.slots = np.unique(np.concatenate(
            [context.observed_slots]
            + [term.slots for term in self.terms if isinstance(term, Latent)]
        ))

    def newest(self, term_name: str) -> list[slice]:
        """Return where each term called term_name lies in the newest frames."""
        found, offset = [], 0
        for terms, history in self._groups:
            start = offset + history.size - history.shape[1]
            for term in terms:
                if term.NAME == term_name:
                    found.append(slice(start, start + term.size))
                start += term.size
            offset += history.size
        return found

    def reset(self) -> None:
        """Zero every group's history."""
        for _, history in self._groups:
            history[:] = 0.0

    def build(self, step: StepData) -> np.ndarray:
        """
        Return the network input (float32) with step's frames appended to histories.

        Raises ValueError naming the term for any non-finite value, leaving history unchanged.
        """
        frames = []
        for index, (terms, _) in enumerate(self._groups):
            values = [np.asarray(term(step), dtype=np.float64).reshape(-1) for term in terms]
            for term, value in zip(terms, values):
                if not np.all(np.isfinite(value)):
                    raise ValueError(
                        f"observation term '{term.NAME}' of group {index} is "
                        f'not finite: {value.tolist()}'
                    )
            frames.append(np.concatenate(values).astype(np.float32))
        for (_, history), frame in zip(self._groups, frames):
            history[:-1] = history[1:]
            history[-1] = frame
        return np.concatenate([history.reshape(-1) for _, history in self._groups])
