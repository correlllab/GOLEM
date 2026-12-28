"""Map policy network outputs to joint position targets, gains, filtering and torque bounds."""

from __future__ import annotations

import numpy as np

__all__ = ['ActionLowpass', 'ActionMap', 'torque_bounds']


class ActionMap:
    """
    Map raw network output to joint targets: clip, scale, offset, clip.

    targets = clip(raw, +-clip_raw) * scale + default, clipped to clip_targets (float32 rad).
    """

    def __init__(self, spec, default: np.ndarray):
        """Keep ActionSpec and default angles (rad, joint order)."""
        self._scale = np.float32(spec.scale)
        self._clip_raw = None if spec.clip_raw is None else np.float32(spec.clip_raw)
        self._default = np.asarray(default, dtype=np.float32)
        self._limits = (
            None if spec.clip_targets is None
            else tuple(np.array(side, dtype=np.float32) for side in spec.clip_targets)
        )
        self.kp = np.array(spec.kp, dtype=np.float64)
        self.kd = np.array(spec.kd, dtype=np.float64)

    def clip_targets(self, targets: np.ndarray) -> np.ndarray:
        """Return targets clipped to clip_targets; unchanged without limits."""
        if self._limits is None:
            return targets
        return np.clip(targets, self._limits[0], self._limits[1])

    @property
    def prepose(self) -> np.ndarray:
        """Return the default angles clipped as targets are: the pre-pose (rad)."""
        return self.clip_targets(self._default.copy())

    def __call__(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw clipped to clip_raw, joint targets), both float32."""
        action = np.asarray(raw, dtype=np.float32)
        if self._clip_raw is not None:
            action = np.clip(action, -self._clip_raw, self._clip_raw)
        return action, self.clip_targets(action * self._scale + self._default)


class ActionLowpass:
    """One-pole low-pass filter on joint position targets before final clipping."""

    def __init__(self, cutoff_hz: float, dt: float):
        """Compute discrete alpha = 1 - exp(-2 pi cutoff_hz dt)."""
        if cutoff_hz <= 0.0 or dt <= 0.0:
            raise ValueError(f'cutoff_hz ({cutoff_hz}) and dt ({dt}) must be positive')
        self._alpha = float(1.0 - np.exp(-2.0 * np.pi * cutoff_hz * dt))
        self._y: np.ndarray | None = None

    def reset(self, value: np.ndarray) -> np.ndarray:
        """Seed the filter state at value and return a copy."""
        self._y = np.asarray(value, dtype=np.float64).copy()
        return self._y.copy()

    def __call__(self, target: np.ndarray) -> np.ndarray:
        """Filter target by one step; seeds on first call."""
        target = np.asarray(target, dtype=np.float64)
        if self._y is None:
            return self.reset(target)
        self._y = self._y + self._alpha * (target - self._y)
        return self._y.copy()


def torque_bounds(
    target: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    effort_limits: np.ndarray,
    headroom: float,
) -> np.ndarray:
    """
    Clamp target so requested PD torque kp*(target - q) - kd*dq stays within headroom*effort.

    Joints with kp <= 0 are returned unchanged.
    """
    target = np.asarray(target, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    dq = np.asarray(dq, dtype=np.float64)
    kp = np.asarray(kp, dtype=np.float64)
    kd = np.asarray(kd, dtype=np.float64)
    tau_cap = float(headroom) * np.asarray(effort_limits, dtype=np.float64)
    safe_kp = np.where(kp > 0.0, kp, 1.0)
    center = q + (kd * dq) / safe_kp
    half_band = tau_cap / safe_kp
    clamped = np.clip(target, center - half_band, center + half_band)
    return np.where(kp > 0.0, clamped, target)
