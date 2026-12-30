"""Show the sim in MuJoCo's passive viewer, in a process of its own that viewer_sync starts.

Usage: viewer_window.py FD, the number of an inherited multiprocessing pipe end (viewer_sync
describes what goes over it). Exits when the window is closed or the sim closes the pipe.
"""
import os
import sys
import threading
import time
from multiprocessing.connection import Connection

import mujoco
import numpy as np

from mujoco_env import draw_band
from viewer_sync import RtfMeter, rtf_text

# s, wall. How long the viewer's own thread may take to end after close().
CLOSE_S = 3.0
# s, wall. How often the shown real-time factor is refreshed, so the digits can be read.
RTF_TEXT_PERIOD_S = 0.25


def load_state(model, data, state):
    """Write a viewer_sync.display_state into this process's model and data, and compute the poses."""
    data.time = state['time']
    for owner, fields in ((data, state['data']), (model, state['model'])):
        for name, value in fields.items():
            getattr(owner, name)[:] = value
    mujoco.mj_forward(model, data)


class Window:
    """Draw display states in a passive viewer handle and read the mouse force back."""

    def __init__(self, model, data, handle, sim_rate=None):
        """Draw on handle, launched with model and data; sim_rate is the target real-time factor."""
        self._model = model
        self._data = data
        self._handle = handle
        self._sim_rate = sim_rate
        self._rtf = RtfMeter()
        self._next_text = 0.0

    def show(self, state):
        """Draw one display state with the band and the real-time factor; return the mouse's xfrc_applied."""
        data, handle = self._data, self._handle
        load_state(self._model, data, state)
        now = time.perf_counter()
        self._rtf.add(now, data.time)
        if now >= self._next_text:
            self._next_text = now + RTF_TEXT_PERIOD_S
            label, value = rtf_text(self._rtf.rtf(), data.time, self._sim_rate)
            handle.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, label, value))
        if state['band'] is None:
            handle.user_scn.ngeom = 0
        else:
            draw_band(handle, *state['band'])
        # Zeroed so that after sync() it holds only the mouse perturbation.
        data.xfrc_applied[:] = 0.0
        handle.sync()
        return np.array(data.xfrc_applied)


def main(fd):
    """Open the window on the model the pipe fd delivers, then draw its states until either side ends."""
    import glfw
    import mujoco.viewer

    conn = Connection(fd)
    # launch_passive would wait for ever for a window that cannot open.
    if not glfw.init():
        raise RuntimeError(f"no window on DISPLAY={os.environ.get('DISPLAY', '')!r}")
    sending = threading.Lock()   # keys come on the viewer's own thread

    def send(kind, value=None):
        """Send one message to the sim."""
        with sending:
            conn.send((kind, value))

    def on_key(key):
        """Pass a key to the sim, unless it has just ended."""
        try:
            send('key', key)
        except OSError:
            pass

    model, camera, sim_rate, state = conn.recv()
    data = mujoco.MjData(model)
    load_state(model, data, state)
    handle = mujoco.viewer.launch_passive(model, data, key_callback=on_key)
    with handle.lock():
        handle.opt.geomgroup[0] = 0   # hide collision geoms
        if camera is not None:
            handle.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            for name, value in camera.items():
                setattr(handle.cam, name, value)
    window = Window(model, data, handle, sim_rate)
    send('ready')
    try:
        while handle.is_running():
            if conn.poll(0.1):
                send('shown', window.show(conn.recv()))
    except (EOFError, ConnectionError):
        pass   # the sim has ended
    finally:
        handle.close()
        # The viewer's thread still frees its window: an interpreter that exits under it crashes.
        end = time.monotonic() + CLOSE_S
        for thread in threading.enumerate():
            if thread is not threading.current_thread():
                thread.join(max(0.0, end - time.monotonic()))


if __name__ == "__main__":
    main(int(sys.argv[1]))
    # Skips GLFW's and MuJoCo's exit handlers, which crash on a window that is gone.
    sys.stdout.flush()
    os._exit(0)
