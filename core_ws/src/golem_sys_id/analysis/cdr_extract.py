"""Fast rosbag2 sqlite3 CDR extractor for Unitree H1-2 /lowstate and /lowcmd."""

import glob
import hashlib
import os
import sqlite3
import subprocess

import numpy as np

BODY_SLOTS = 27
LOWSTATE_BYTES = 2092
LOWCMD_BYTES = 1004


def bag_db_files(bag_dir: str) -> list:
    """Return sorted .db3 paths inside a rosbag2 bag directory."""
    dbs = sorted(glob.glob(os.path.join(bag_dir, '*.db3')))
    if not dbs:
        raise FileNotFoundError(f'No .db3 files found in {bag_dir}')
    return dbs


def bag_hash(bag_dir: str) -> str:
    """Return the Git LFS oid if tracked, else the SHA-256 of the bag's .db3 file(s)."""
    dbs = bag_db_files(bag_dir)
    if len(dbs) == 1:
        # Fast path: check git lfs pointer via git show HEAD:<relpath> if in a git repo,
        # falling back to streaming SHA-256 of the actual .db3 bytes.
        try:
            root = subprocess.check_output(
                ['git', 'rev-parse', '--show-toplevel'],
                cwd=bag_dir, stderr=subprocess.DEVNULL, text=True,
            ).strip()
            rel = os.path.relpath(dbs[0], root)
            ptr = subprocess.check_output(
                ['git', 'show', f'HEAD:{rel}'],
                cwd=root, stderr=subprocess.DEVNULL, text=True,
            )
            for line in ptr.splitlines():
                if line.startswith('oid sha256:'):
                    return line.split(':', 1)[1].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    h = hashlib.sha256()
    for path in dbs:
        with open(path, 'rb') as stream:
            while True:
                chunk = stream.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


def _parse_lowstate(rows: list) -> dict:
    """Decode /lowstate CDR rows (timestamp_ns, bytes) into extract.py-compatible arrays."""
    n = len(rows)
    if n == 0:
        return {
            'ls_t': np.zeros(0, dtype=np.int64),
            'ls_tick': np.zeros(0, dtype=np.int64),
            'ls_mode_pr': np.zeros(0, dtype=np.uint8),
            'ls_mode_machine': np.zeros(0, dtype=np.uint8),
            'ls_q': np.zeros((0, BODY_SLOTS), dtype=np.float64),
            'ls_dq': np.zeros((0, BODY_SLOTS), dtype=np.float64),
            'ls_tau': np.zeros((0, BODY_SLOTS), dtype=np.float64),
            'ls_mode': np.zeros((0, BODY_SLOTS), dtype=np.int64),
            'ls_temp': np.zeros((0, BODY_SLOTS), dtype=np.int16),
            'ls_quat': np.zeros((0, 4), dtype=np.float32),
            'ls_gyro': np.zeros((0, 3), dtype=np.float32),
            'ls_acc': np.zeros((0, 3), dtype=np.float32),
            'ls_rpy': np.zeros((0, 3), dtype=np.float32),
        }
    t = np.empty(n, dtype=np.int64)
    buf = bytearray(n * LOWSTATE_BYTES)
    for i, (stamp, data) in enumerate(rows):
        if len(data) != LOWSTATE_BYTES:
            raise ValueError(
                f'Unexpected /lowstate CDR length {len(data)} (expected {LOWSTATE_BYTES})'
            )
        t[i] = stamp
        buf[i * LOWSTATE_BYTES:(i + 1) * LOWSTATE_BYTES] = data
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n, LOWSTATE_BYTES)
    # 4-byte CDR encapsulation header at raw[:, 0:4]; payload starts at byte 4.
    mode_pr = raw[:, 12].copy()
    mode_machine = raw[:, 13].copy()
    tick = np.frombuffer(raw[:, 16:20].copy(), dtype='<u4').astype(np.int64)
    quat = np.frombuffer(raw[:, 20:36].copy(), dtype='<f4').reshape(n, 4)
    gyro = np.frombuffer(raw[:, 36:48].copy(), dtype='<f4').reshape(n, 3)
    acc = np.frombuffer(raw[:, 48:60].copy(), dtype='<f4').reshape(n, 3)
    rpy = np.frombuffer(raw[:, 60:72].copy(), dtype='<f4').reshape(n, 3)

    q = np.empty((n, BODY_SLOTS), dtype=np.float64)
    dq = np.empty((n, BODY_SLOTS), dtype=np.float64)
    tau = np.empty((n, BODY_SLOTS), dtype=np.float64)
    mode = np.empty((n, BODY_SLOTS), dtype=np.int64)
    temp = np.empty((n, BODY_SLOTS), dtype=np.int16)
    for k in range(BODY_SLOTS):
        # MotorState[0] starts at payload 70 (raw 74), 1-byte pad to q at raw 76;
        # MotorState[k >= 1] starts 4-byte aligned at raw 128 + (k - 1) * 56, q at +4.
        m_off = 74 if k == 0 else 128 + (k - 1) * 56
        q_off = 76 if k == 0 else m_off + 4
        mode[:, k] = raw[:, m_off]
        vals = np.frombuffer(raw[:, q_off:q_off + 16].copy(), dtype='<f4').reshape(n, 4)
        q[:, k] = vals[:, 0]
        dq[:, k] = vals[:, 1]
        tau[:, k] = vals[:, 3]
        temp[:, k] = np.frombuffer(raw[:, q_off + 16:q_off + 18].copy(), dtype='<i2')

    return {
        'ls_t': t,
        'ls_tick': tick,
        'ls_mode_pr': mode_pr,
        'ls_mode_machine': mode_machine,
        'ls_q': q,
        'ls_dq': dq,
        'ls_tau': tau,
        'ls_mode': mode,
        'ls_temp': temp,
        'ls_quat': quat,
        'ls_gyro': gyro,
        'ls_acc': acc,
        'ls_rpy': rpy,
    }


def _parse_lowcmd(rows: list) -> dict:
    """Decode /lowcmd CDR rows (timestamp_ns, bytes) into extract.py-compatible arrays."""
    n = len(rows)
    if n == 0:
        return {
            'lc_t': np.zeros(0, dtype=np.int64),
            'lc_mode_pr': np.zeros(0, dtype=np.uint8),
            'lc_mode_machine': np.zeros(0, dtype=np.uint8),
            'lc_q': np.zeros((0, BODY_SLOTS), dtype=np.float64),
            'lc_dq': np.zeros((0, BODY_SLOTS), dtype=np.float64),
            'lc_tau': np.zeros((0, BODY_SLOTS), dtype=np.float64),
            'lc_kp': np.zeros((0, BODY_SLOTS), dtype=np.float64),
            'lc_kd': np.zeros((0, BODY_SLOTS), dtype=np.float64),
            'lc_mode': np.zeros((0, BODY_SLOTS), dtype=np.int64),
        }
    t = np.empty(n, dtype=np.int64)
    buf = bytearray(n * LOWCMD_BYTES)
    for i, (stamp, data) in enumerate(rows):
        if len(data) != LOWCMD_BYTES:
            raise ValueError(
                f'Unexpected /lowcmd CDR length {len(data)} (expected {LOWCMD_BYTES})'
            )
        t[i] = stamp
        buf[i * LOWCMD_BYTES:(i + 1) * LOWCMD_BYTES] = data
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n, LOWCMD_BYTES)
    mode_pr = raw[:, 4].copy()
    mode_machine = raw[:, 5].copy()
    q = np.empty((n, BODY_SLOTS), dtype=np.float64)
    dq = np.empty((n, BODY_SLOTS), dtype=np.float64)
    tau = np.empty((n, BODY_SLOTS), dtype=np.float64)
    kp = np.empty((n, BODY_SLOTS), dtype=np.float64)
    kd = np.empty((n, BODY_SLOTS), dtype=np.float64)
    mode = np.empty((n, BODY_SLOTS), dtype=np.int64)
    for k in range(BODY_SLOTS):
        # MotorCmd[0] starts at payload 2 (raw 6), 1-byte pad to q at raw 8;
        # MotorCmd[k >= 1] starts 4-byte aligned at raw 32 + (k - 1) * 28, q at +4.
        m_off = 6 if k == 0 else 32 + (k - 1) * 28
        q_off = 8 if k == 0 else m_off + 4
        mode[:, k] = raw[:, m_off]
        vals = np.frombuffer(raw[:, q_off:q_off + 20].copy(), dtype='<f4').reshape(n, 5)
        q[:, k] = vals[:, 0]
        dq[:, k] = vals[:, 1]
        tau[:, k] = vals[:, 2]
        kp[:, k] = vals[:, 3]
        kd[:, k] = vals[:, 4]

    return {
        'lc_t': t,
        'lc_mode_pr': mode_pr,
        'lc_mode_machine': mode_machine,
        'lc_q': q,
        'lc_dq': dq,
        'lc_tau': tau,
        'lc_kp': kp,
        'lc_kd': kd,
        'lc_mode': mode,
    }


def extract_bag(bag_dir: str) -> dict:
    """Read /lowstate and /lowcmd from a rosbag2 sqlite3 directory into numpy arrays."""
    ls_rows = []
    lc_rows = []
    for db_path in bag_db_files(bag_dir):
        conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        try:
            topics = {
                name: tid
                for tid, name in conn.execute('SELECT id, name FROM topics').fetchall()
            }
            if '/lowstate' in topics:
                ls_rows.extend(
                    conn.execute(
                        'SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp',
                        (topics['/lowstate'],),
                    ).fetchall()
                )
            if '/lowcmd' in topics:
                lc_rows.extend(
                    conn.execute(
                        'SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp',
                        (topics['/lowcmd'],),
                    ).fetchall()
                )
        finally:
            conn.close()
    ls_rows.sort(key=lambda r: r[0])
    lc_rows.sort(key=lambda r: r[0])
    out = _parse_lowstate(ls_rows)
    out.update(_parse_lowcmd(lc_rows))
    return out


def extract_bag_cached(bag_dir: str, cache_dir: str) -> tuple:
    """Extract bag_dir once into cache_dir/<name>.npz and return (npz_path, sha256)."""
    os.makedirs(cache_dir, exist_ok=True)
    name = os.path.basename(bag_dir.rstrip('/'))
    oid = bag_hash(bag_dir)
    npz_path = os.path.join(cache_dir, f'{name}.npz')
    meta_path = os.path.join(cache_dir, f'{name}.sha256')
    if os.path.exists(npz_path) and os.path.exists(meta_path):
        with open(meta_path) as stream:
            if stream.read().strip() == oid:
                return npz_path, oid
    arrays = extract_bag(bag_dir)
    tmp_path = npz_path + f'.tmp.{os.getpid()}.npz'
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, npz_path)
    with open(meta_path, 'w') as stream:
        stream.write(oid + '\n')
    return npz_path, oid
