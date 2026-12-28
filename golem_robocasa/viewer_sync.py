"""Run the passive MuJoCo viewer in a process of its own (viewer_window.py), for both RoboCasa sims.

With NVIDIA's driver no EGL context can be made current in a process while a window's GLX
context is, on any thread: the lidar and the cameras, which render through EGL, would deliver
nothing beside a viewer in the sim's own process.

The two processes talk over a pipe. The sim sends (model, camera, sim_rate, display state) once,
then display states, each only after the last was shown, so a slow window skips states instead
of holding up the sim. The window sends (kind, value): 'ready', 'key' with a GLFW key code, and
'shown' with the mouse's xfrc_applied. A thread of the sim serves the pipe; the physics loop
only takes the mouse force.
"""
import collections
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from multiprocessing import Pipe
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

import sim_common

# Hz, wall. The most display states sent a second.
VIEWER_HZ = 60.0
# s, wall. The real-time factor shown is the sim time advanced over this window of wall time.
RTF_WINDOW_S = 1.0
# s, wall. How long the window may take to open.
OPEN_S = 60.0
# s, wall. The mouse force ends when the window has not answered for this long.
SILENT_S = 0.5
# s, wall. How long the window's process may take to exit before it is killed.
EXIT_S = 5.0
WINDOW = Path(__file__).with_name('viewer_window.py')
# What the viewer draws and the sim changes: the state, and the colours and sizes that
# RoboCasa's tasks and fixtures (burners, water, sauces) write into the model.
DATA_FIELDS = ('qpos', 'qvel', 'act', 'mocap_pos', 'mocap_quat')
MODEL_FIELDS = ('geom_rgba', 'mat_rgba', 'site_rgba', 'site_size')


class RtfMeter:
    """Measure the real-time factor, sim seconds per wall second, over RTF_WINDOW_S of wall time."""

    def __init__(self, window=RTF_WINDOW_S):
        """Start empty; window is in seconds of wall time."""
        self._window = window
        self._samples = collections.deque()

    def add(self, wall, sim):
        """Record sim time `sim` (s) seen at wall time `wall` (s).

        A sim time that went back (MuJoCo reset the scene) restarts the window.
        """
        if self._samples and sim < self._samples[-1][1]:
            self._samples.clear()
        self._samples.append((wall, sim))
        while len(self._samples) > 2 and wall - self._samples[1][0] >= self._window:
            self._samples.popleft()

    def rtf(self):
        """Return the real-time factor over the window, or None before two samples span wall time."""
        if len(self._samples) < 2:
            return None
        (w0, s0), (w1, s1) = self._samples[0], self._samples[-1]
        return (s1 - s0) / (w1 - w0) if w1 > w0 else None


def rtf_text(rtf, sim_time, target=None):
    """Return the viewer's (label, value) text columns: the real-time factor, its target and sim time."""
    value = '-' if rtf is None else f'{rtf:.2f}'
    if target is not None:
        value += ' (target max)' if math.isinf(target) else f' (target {target:g})'
    return 'real-time factor\nsim time', f'{value}\n{sim_time:.1f} s'


def display_state(model, data, band=None, body=-1):
    """Return a copy of what the viewer draws; the caller holds the physics lock.

    band, the ElasticBand on body or None, is included as its two end points while enabled.
    """
    return {
        'time': float(data.time),
        'data': {name: np.array(getattr(data, name)) for name in DATA_FIELDS},
        'model': {name: np.array(getattr(model, name)) for name in MODEL_FIELDS},
        'band': ((np.array(band.point), np.array(band.hook_point(data, body)))
                 if band is not None and band.enabled else None),
    }


def _camera_on(data, body, tag):
    """Return the opening free camera on body as MjvCamera fields, or None without a body."""
    if body < 0:
        return None
    try:
        view = SimpleNamespace(cam=mujoco.MjvCamera())
        sim_common.frame_viewer_on_robot(view, data, body)
        return {'lookat': np.array(view.cam.lookat), 'distance': view.cam.distance,
                'azimuth': view.cam.azimuth, 'elevation': view.cam.elevation}
    except Exception as e:
        print(f"[{tag}] viewer camera framing skipped: {e}")
        return None


def open_viewer(model, data, lock, band, body, tag, sim_rate=None, key_callbacks=()):
    """Open the viewer's window, framed on body, and return its Viewer; close() it when done.

    lock is the lock the physics loop holds around every write of data. band, the sim's
    ElasticBand or None, is drawn while enabled and toggled by SPACE. Each of key_callbacks also
    gets every key the viewer passes on. Failures are logged under [tag]. sim_rate, the target
    real-time factor (sim_common.sim_rate_from_env), is shown beside the measured one. Raises
    RuntimeError when the window does not open.
    """
    callbacks = ((band.key_callback,) if band is not None else ()) + tuple(key_callbacks)
    return Viewer(model, data, lock, band, body, tag, sim_rate, callbacks)


class Viewer:
    """Feed the viewer's process with display states and take its keys and mouse force."""

    def __init__(self, model, data, lock, band, body, tag, sim_rate, key_callbacks):
        """Start the process, wait for its window and start the thread (open_viewer's arguments)."""
        self._model = model
        self._data = data
        self._lock = lock
        self._band = band
        self._body = body
        self._tag = tag
        self._key_callbacks = key_callbacks
        # The last mouse force and the wall time it came, replaced as one.
        self._mouse = (np.zeros_like(data.xfrc_applied), 0.0)
        self._colours = {}   # the model fields last sent
        self._stop = threading.Event()
        self._conn, theirs = Pipe()
        # Its own session: Ctrl-C reaches the sim alone, which then closes the window. Without
        # MUJOCO_GL, which chooses the sim's offscreen renderer.
        env = {name: value for name, value in os.environ.items() if name != 'MUJOCO_GL'}
        self._process = subprocess.Popen(
            [sys.executable, str(WINDOW), str(theirs.fileno())], pass_fds=[theirs.fileno()],
            stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        theirs.close()
        try:
            with lock:
                state = display_state(model, data, band, body)
                camera = _camera_on(data, body, tag)
            self._conn.send((model, camera, sim_rate, state))
            if not self._conn.poll(OPEN_S):
                raise RuntimeError(f"no window after {OPEN_S:g} s")
            while self._conn.recv()[0] != 'ready':
                pass
        except (EOFError, OSError, RuntimeError) as e:
            self._end()
            raise RuntimeError("the MuJoCo viewer did not open (its error is above; --headless "
                               f"runs without it): {e!r}") from e
        self._thread = threading.Thread(target=self._run, daemon=True, name="viewer_sync")
        self._thread.start()

    def is_running(self):
        """Return whether the window is open."""
        return self._thread.is_alive()

    def apply_perturbation(self):
        """Copy the viewer's mouse force into data.xfrc_applied; the caller holds the lock.

        SAFETY: the force ends after SILENT_S, so a window that hangs during a drag does not go
        on pushing the robot.
        """
        force, when = self._mouse
        self._data.xfrc_applied[:] = force if time.perf_counter() - when < SILENT_S else 0.0

    def close(self):
        """Close the window and wait for its process to end."""
        self._stop.set()
        self._thread.join(EXIT_S)
        if self._thread.is_alive():   # stuck in a send to a window that hangs
            self._process.kill()
            self._thread.join()

    def _run(self):
        """Serve the pipe until close() or the window's end, then end the process and say why."""
        try:
            self._serve()
        except (EOFError, ConnectionError):
            pass   # the window was closed or its process died: the exit code tells
        except Exception:
            print(f"[{self._tag}] the viewer's thread failed:\n" + traceback.format_exc(), flush=True)
        finally:
            code = self._end()
            if code:
                print(f"[{self._tag}] *** WARNING: the viewer's process failed (exit code {code}) ***",
                      flush=True)

    def _serve(self):
        """Send the newest state at most at VIEWER_HZ, once the last was shown; take what comes back."""
        shown, sent = True, 0.0
        while not self._stop.is_set():
            now = time.perf_counter()
            if shown and now - sent >= 1.0 / VIEWER_HZ:
                with self._lock:
                    state = display_state(self._model, self._data, self._band, self._body)
                state['model'] = self._changed(state['model'])
                self._conn.send(state)
                shown, sent = False, now
            if not self._conn.poll(max(0.0, sent + 1.0 / VIEWER_HZ - now) if shown else 0.05):
                continue
            kind, value = self._conn.recv()
            if kind == 'shown':
                shown = True
                self._mouse = (value, time.perf_counter())
            elif kind == 'key':
                for callback in self._key_callbacks:
                    callback(value)

    def _changed(self, fields):
        """Return those of the model fields that differ from what was last sent."""
        new = {name: value for name, value in fields.items()
               if not np.array_equal(value, self._colours.get(name))}
        self._colours.update(new)
        return new

    def _end(self):
        """Close the pipe, which ends the process, kill it if it hangs, and return its exit code."""
        self._conn.close()
        try:
            return self._process.wait(EXIT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()
            return self._process.wait()
