"""Phase selection and bag-integrity checks for 2026-12-16 H1-2 SysID runs."""

from collections import Counter

import numpy as np

HOLD_ARMS_SLOTS = (13, 14, 15, 16, 20, 21, 22, 23)


def align_cmd_to_state(ts: np.ndarray, tc: np.ndarray, delay_s: float = 0.0) -> np.ndarray:
    """Return index into tc of the latest /lowcmd at or before ts - delay_s."""
    return np.clip(np.searchsorted(tc, ts - delay_s, side='right') - 1, 0, len(tc) - 1)


def check_commanded_slots(
    lc_mode: np.ndarray,
    lc_kp: np.ndarray,
    lc_tau: np.ndarray,
    test_slot: int,
    allowed_extra: tuple = HOLD_ARMS_SLOTS,
) -> list:
    """Return any slot commanded outside {test_slot} U allowed_extra (empty if clean)."""
    active = (lc_mode == 1) & ((lc_kp > 0.0) | (np.abs(lc_tau) > 1e-6))
    active_slots = np.flatnonzero(active.any(axis=0))
    allowed = set(allowed_extra) | {int(test_slot)}
    return [int(s) for s in active_slots if int(s) not in allowed]


def select_test_phase(
    t: np.ndarray,
    lc_mode: np.ndarray,
    lc_kp: np.ndarray,
    lc_kd: np.ndarray,
    lc_q: np.ndarray,
    test_slot: int,
    hold_slots: tuple = HOLD_ARMS_SLOTS,
    guard_s: float = 0.05,
) -> tuple:
    """
    Select the test-phase mask on /lowcmd samples using the most common positive (kp, kd).

    Under hold_arms, arm-hold setup and return move the other held slots (often at kp=60,
    which exceeds arm step kp=40 or equals arm sweep kp=60). Samples where other held slots
    are moving or ramping gains are excluded before selecting the modal positive (kp, kd),
    and the longest contiguous test block is trimmed by guard_s at both ends.

    Returns (mask, kp_test, kd_test).
    """
    n = len(t)
    kp = lc_kp[:, test_slot]
    kd = lc_kd[:, test_slot]
    mode = lc_mode[:, test_slot]

    other_held = [s for s in hold_slots if s != test_slot]
    other_active = any((lc_kp[:, s] > 0.0).any() for s in other_held)
    stationary_other = np.ones(n, dtype=bool)
    if other_active and n > 1:
        dq_other = np.max(np.abs(np.diff(lc_q[:, other_held], axis=0)), axis=1)
        dkp_other = np.max(np.abs(np.diff(lc_kp[:, other_held], axis=0)), axis=1)
        moving_other = (dq_other > 1e-5) | (dkp_other > 1e-3)
        stationary_other[1:] &= ~moving_other
        stationary_other[:-1] &= ~moving_other
        # Require other held slots to be at their held gain (> 0) when hold_arms is used.
        other_kp_min = np.min(lc_kp[:, other_held], axis=1)
        stationary_other &= other_kp_min > 0.0

    # Candidate samples: test slot enabled with positive kp, not ramping, other held stationary.
    dkp = np.zeros(n, dtype=np.float64)
    if n > 1:
        dkp[1:] = np.abs(np.diff(kp))
        dkp[:-1] = np.maximum(dkp[:-1], np.abs(np.diff(kp)))
    cand = (mode == 1) & (kp > 0.0) & (dkp < 1e-3) & stationary_other
    if not cand.any():
        # Fall back to stationary_other relaxed if no samples pass (e.g. truncated bag).
        cand = (mode == 1) & (kp > 0.0) & (dkp < 1e-3)
    if not cand.any():
        return np.zeros(n, dtype=bool), 0.0, 0.0

    pairs = list(zip(np.round(kp[cand], 2).tolist(), np.round(kd[cand], 3).tolist()))
    (kp_test, kd_test), _ = Counter(pairs).most_common(1)[0]

    tol_kp = max(1e-2, 1e-3 * kp_test)
    tol_kd = max(1e-2, 1e-3 * max(kd_test, 1.0))
    match = (
        (mode == 1)
        & (np.abs(kp - kp_test) <= tol_kp)
        & (np.abs(kd - kd_test) <= tol_kd)
        & stationary_other
    )
    if not match.any():
        match = (
            (mode == 1)
            & (np.abs(kp - kp_test) <= tol_kp)
            & (np.abs(kd - kd_test) <= tol_kd)
        )

    # Keep the longest contiguous run of match (excludes isolated pre/post fragments).
    edges = np.flatnonzero(np.diff(np.concatenate([[0], match.astype(np.int8), [0]])))
    starts, stops = edges[::2], edges[1::2]
    best = int(np.argmax(stops - starts))
    s0, s1 = int(starts[best]), int(stops[best])

    mask = np.zeros(n, dtype=bool)
    t_lo = t[s0] + guard_s
    t_hi = t[s1 - 1] - guard_s
    if t_hi > t_lo:
        mask[s0:s1] = (t[s0:s1] >= t_lo) & (t[s0:s1] <= t_hi)
    else:
        mask[s0:s1] = True
    return mask, float(kp_test), float(kd_test)


def split_step_segments(
    ts: np.ndarray,
    q_cmd: np.ndarray,
    phase_mask: np.ndarray,
    min_jump: float = 0.01,
    min_len: int = 50,
) -> list:
    """
    Split a step-test phase into individual step-hold index arrays on /lowstate samples.

    Excludes pre-step move-to-center and post-step return ramps by detecting discrete
    target jumps (> min_jump) and stopping each segment before the next jump or any
    smooth return ramp.
    """
    idx_phase = np.flatnonzero(phase_mask)
    if len(idx_phase) < min_len:
        return []
    p_start, p_end = int(idx_phase[0]), int(idx_phase[-1]) + 1
    dq = np.abs(np.diff(q_cmd))
    jumps = [
        int(i) + 1
        for i in np.flatnonzero(dq > min_jump)
        if p_start <= int(i) + 1 < p_end
    ]
    if not jumps:
        return []

    if len(jumps) >= 2:
        med_hold = float(np.median(np.diff(ts[jumps])))
    else:
        med_hold = float(ts[p_end - 1] - ts[jumps[0]])

    segments = []
    for k, s in enumerate(jumps):
        e_lim = jumps[k + 1] if k + 1 < len(jumps) else p_end
        # Cap at median hold duration to exclude post-step smooth return ramps.
        t_cap = ts[s] + med_hold * 0.99
        e_time = int(np.searchsorted(ts, t_cap, side='right'))
        e = min(e_lim, e_time, p_end)
        # Also stop early if q_cmd begins ramping away from its step target.
        target = q_cmd[s]
        drift = np.flatnonzero(np.abs(q_cmd[s:e] - target) > 1e-3)
        if len(drift) > 0:
            e = s + int(drift[0])
        if e - s >= min_len:
            segments.append(np.arange(s, e, dtype=np.int64))
    return segments


def select_sweep_legs(
    ts: np.ndarray,
    q_cmd: np.ndarray,
    phase_mask: np.ndarray,
    nominal_speed: float,
    speed_tol: float = 0.20,
    trim_s: float = 0.15,
) -> np.ndarray:
    """
    Return mask of /lowstate samples on steady constant-speed triangle-wave sweep legs.

    Uses q_cmd's velocity to exclude move-to-center ramps, reversals, and return ramps.
    """
    n = len(ts)
    out = np.zeros(n, dtype=bool)
    if n < 20 or nominal_speed <= 0.0:
        return out
    dt = np.maximum(np.diff(ts), 1e-4)
    # 5-sample smoothed commanded velocity to tolerate 1-sample /lowcmd jitter.
    dq_cmd = np.gradient(q_cmd, ts)
    k = 11
    dq_cmd_s = np.convolve(dq_cmd, np.ones(k) / k, mode='same')
    near_speed = (
        phase_mask
        & (np.abs(np.abs(dq_cmd_s) - nominal_speed) <= speed_tol * nominal_speed)
    )
    # Trim trim_s from the ends of each contiguous constant-speed leg (excludes turnaround).
    edges = np.flatnonzero(np.diff(np.concatenate([[0], near_speed.astype(np.int8), [0]])))
    for s, e in zip(edges[::2], edges[1::2]):
        if ts[e - 1] - ts[s] > 2.0 * trim_s + 0.1:
            t_lo, t_hi = ts[s] + trim_s, ts[e - 1] - trim_s
            out[s:e] = (ts[s:e] >= t_lo) & (ts[s:e] <= t_hi)
    # Require that both positive and negative velocity legs exist.
    if not (out & (dq_cmd_s > 0)).any() or not (out & (dq_cmd_s < 0)).any():
        return np.zeros(n, dtype=bool)
    _ = dt
    return out
