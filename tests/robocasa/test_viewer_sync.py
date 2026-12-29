"""Check the viewer's two halves (viewer_sync.py, viewer_window.py) with fakes, without a display."""
import contextlib
import io
import math
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import mujoco
import mujoco.viewer
import numpy as np

import viewer_sync
import viewer_window
from mujoco_env import ElasticBand

# A free body and a hinged link.
XML = """
<mujoco>
  <worldbody>
    <body name="box" pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
    <body name="arm" pos="1 0 1"><joint name="hinge" axis="0 1 0"/>
      <geom type="capsule" size=".02" fromto="0 0 0 .3 0 0" mass="1"/></body>
  </worldbody>
</mujoco>
"""


class FakeScene:
    """Stand in for the viewer's user scene."""

    ngeom = 5


class FakeHandle:
    """Stand in for a passive viewer handle: counts syncs, optionally writes a mouse force."""

    def __init__(self, perturb=None):
        """Run until close(); perturb (n_bodies x 6) is written into the viewer's data on sync."""
        self.running = True
        self.syncs = 0
        self.viewer_data = None
        self.perturb = perturb
        self.user_scn = FakeScene()
        self.texts = None

    def set_texts(self, texts):
        """Keep the last text the thread set."""
        self.texts = texts

    def is_running(self):
        """Return whether the viewer window is open."""
        return self.running

    def sync(self):
        """Count the sync and apply the mouse force to the viewer's data."""
        self.syncs += 1
        if self.perturb is not None:
            self.viewer_data.xfrc_applied[:] = self.perturb

    def close(self):
        """Close the fake window."""
        self.running = False


# A window's process without a window: answers as viewer_window.py does. The last argument it
# gets from the test is what it does after 'ready'.
FAKE_WINDOW = """
import os, sys, time
from multiprocessing.connection import Connection
sys.path.insert(0, {sim!r})
import numpy as np
conn = Connection(int(sys.argv[1]))
model, camera, sim_rate, state = conn.recv()
force = np.zeros((model.nbody, 6)); force[1, :3] = (1.0, -2.0, 3.0)
def shown():
    global state
    state = conn.recv(); conn.send(('shown', force))
conn.send(('ready', None))
{act}
"""
SERVE = """
try:
    while True: shown()
except EOFError:
    pass
"""


def wait_for(condition, timeout=20.0):
    """Return whether condition() became true within timeout (s)."""
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


class ViewerTests(unittest.TestCase):
    """Check the sim's half against a process that stands in for the window."""

    def setUp(self):
        """Build the model and the simulation's data, moved off its start."""
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        self.lock = threading.Lock()
        self.log = io.StringIO()

    def open(self, act=SERVE, **kwargs):
        """Return a Viewer whose window's process runs act once it is ready."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        script = Path(folder.name) / 'window.py'
        script.write_text(FAKE_WINDOW.format(sim=os.path.dirname(viewer_sync.__file__), act=act))
        with mock.patch.object(viewer_sync, 'WINDOW', script):
            viewer = viewer_sync.open_viewer(self.model, self.data, self.lock, None, 1, 'test', **kwargs)
        self.addCleanup(viewer.close)
        return viewer

    def force(self, viewer):
        """Apply the perturbation as the physics loop does and return it."""
        with self.lock:
            viewer.apply_perturbation()
            return self.data.xfrc_applied.copy()

    def test_the_sims_process_opens_no_window(self):
        """The viewer, whose GLX context would stop the lidar's EGL, is a process of its own."""
        with mock.patch('mujoco.viewer.launch_passive') as launch:
            viewer = self.open()
        launch.assert_not_called()
        self.assertTrue(viewer.is_running())

    def test_the_mouse_force_reaches_the_simulation(self):
        """The force the window answers with is in xfrc_applied."""
        viewer = self.open()
        self.assertTrue(wait_for(lambda: np.any(self.force(viewer))))
        np.testing.assert_array_equal(self.data.xfrc_applied[1], (1.0, -2.0, 3.0, 0.0, 0.0, 0.0))

    def test_a_window_that_hangs_neither_blocks_the_sim_nor_keeps_pushing(self):
        """SAFETY: without answers the force ends, the lock stays free, and close() ends the process."""
        viewer = self.open('shown(); time.sleep(600)')
        self.assertTrue(wait_for(lambda: np.any(self.force(viewer))))
        self.assertTrue(wait_for(lambda: not np.any(self.force(viewer))))
        self.assertTrue(viewer.is_running())
        with mock.patch.object(viewer_sync, 'EXIT_S', 0.2), contextlib.redirect_stdout(self.log):
            viewer.close()
        self.assertIsNotNone(viewer._process.poll())

    def test_keys_reach_every_callback(self):
        """A key pressed in the window (SPACE, ENTER) reaches the band's and the estop's callbacks."""
        first, second = [], []
        self.open("conn.send(('key', 32)); conn.send(('key', 257))" + SERVE,
                  key_callbacks=(first.append, second.append))
        self.assertTrue(wait_for(lambda: second == [32, 257]))
        self.assertEqual(first, second)

    def test_a_closed_window_ends_the_viewer_quietly(self):
        """is_running() turns False, which ends the sim, and nothing is logged."""
        with contextlib.redirect_stdout(self.log):
            viewer = self.open('shown()')
            self.assertTrue(wait_for(lambda: not viewer.is_running()))
        self.assertEqual((viewer._process.poll(), self.log.getvalue()), (0, ''))

    def test_a_crashed_window_says_so(self):
        """A process that dies leaves no process, ends the viewer and is named in the log."""
        with contextlib.redirect_stdout(self.log):
            viewer = self.open('os.abort()')
            self.assertTrue(wait_for(lambda: not viewer.is_running()))
        self.assertEqual(viewer._process.poll(), -6)
        self.assertIn("*** WARNING: the viewer's process failed (exit code -6)", self.log.getvalue())

    def test_no_display_raises(self):
        """The real window without a display fails at once, with an error that names --headless."""
        with mock.patch.dict(os.environ, {'DISPLAY': ''}):
            with self.assertRaisesRegex(RuntimeError, '--headless'):
                viewer_sync.open_viewer(self.model, self.data, self.lock, None, 1, 'test')

    def test_states_hold_the_lock_and_only_changed_colours_are_sent_again(self):
        """No state is taken while the physics holds the lock; a burner's new colour is sent."""
        viewer = self.open()
        viewer.close()
        fields = viewer_sync.display_state(self.model, self.data)['model']
        self.assertEqual(viewer._changed(fields), {})
        self.model.geom_rgba[0] = (1.0, 0.0, 0.0, 1.0)
        fields = viewer_sync.display_state(self.model, self.data)['model']
        self.assertEqual(list(viewer._changed(fields)), ['geom_rgba'])
        with self.lock:
            viewer = None
            thread = threading.Thread(target=lambda: self.open())
            thread.start()
            time.sleep(0.3)
            self.assertTrue(thread.is_alive())
        thread.join(20.0)
        self.assertFalse(thread.is_alive())


class WindowTests(unittest.TestCase):
    """Check what the window's process draws, against a fake viewer handle."""

    def setUp(self):
        """Build the sim's side, moved off its start, and a window on its own model and data."""
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        self.drawn_model = mujoco.MjModel.from_xml_string(XML)
        self.drawn = mujoco.MjData(self.drawn_model)

    def show(self, band=None, **handle):
        """Show the sim's state in a fake handle; return the handle and the mouse force."""
        self.handle = FakeHandle(**handle)
        self.handle.viewer_data = self.drawn
        window = viewer_window.Window(self.drawn_model, self.drawn, self.handle, sim_rate=1.0)
        return window.show(viewer_sync.display_state(self.model, self.data, band, 1))

    def test_the_state_and_the_runtime_colours_are_drawn(self):
        """Poses, time and a colour changed at run time are those of the sim."""
        self.model.geom_rgba[0] = (1.0, 0.0, 0.0, 1.0)
        self.show()
        mujoco.mj_forward(self.model, self.data)
        np.testing.assert_allclose(self.drawn.geom_xpos, self.data.geom_xpos)
        np.testing.assert_array_equal(self.drawn_model.geom_rgba, self.model.geom_rgba)
        self.assertEqual((self.drawn.time, self.handle.syncs), (self.data.time, 1))

    def test_the_mouse_force_is_what_sync_wrote(self):
        """The force returned is the one the viewer wrote during sync()."""
        force = np.zeros((self.model.nbody, 6))
        force[1, :3] = (1.0, -2.0, 3.0)
        np.testing.assert_array_equal(self.show(perturb=force), force)

    def test_the_band_is_drawn_while_enabled(self):
        """An enabled band goes with its end points; a released one clears the overlay."""
        band = ElasticBand(np.array([0.0, 0.0, 3.0]))
        band.enabled = True
        state = viewer_sync.display_state(self.model, self.data, band, 1)
        np.testing.assert_array_equal(state['band'][0], (0.0, 0.0, 3.0))
        np.testing.assert_array_equal(state['band'][1], self.data.xpos[1])
        band.enabled = False
        self.show(band)
        self.assertEqual(self.handle.user_scn.ngeom, 0)

    def test_the_real_time_factor_is_shown(self):
        """The window's top-left text holds the factor and its target."""
        self.show()
        _, grid, label, value = self.handle.texts
        self.assertEqual(grid, mujoco.mjtGridPos.mjGRID_TOPLEFT)
        self.assertTrue(label.startswith('real-time factor'))
        self.assertIn('(target 1)', value)


class RtfMeterTests(unittest.TestCase):
    """Check the real-time factor the viewer shows."""

    def test_the_factor_is_sim_time_over_wall_time_in_the_window(self):
        """Sim time advancing half as fast as wall time reads 0.5; older samples drop out."""
        meter = viewer_sync.RtfMeter(window=1.0)
        self.assertIsNone(meter.rtf())
        for k in range(30):
            meter.add(0.1 * k, 0.05 * k)
        self.assertAlmostEqual(meter.rtf(), 0.5)
        for k in range(30, 50):
            meter.add(0.1 * k, 1.45 + 0.2 * (k - 29))
        self.assertAlmostEqual(meter.rtf(), 2.0)

    def test_a_sim_time_that_goes_back_restarts_the_window(self):
        """After MuJoCo resets the time, the factor waits for two new samples."""
        meter = viewer_sync.RtfMeter()
        meter.add(0.0, 5.0)
        meter.add(0.5, 5.5)
        meter.add(0.6, 0.0)
        self.assertIsNone(meter.rtf())
        meter.add(1.1, 0.25)
        self.assertAlmostEqual(meter.rtf(), 0.5)

    def test_the_text_names_the_target(self):
        """The value column holds the factor, the target (max for inf) and the sim time."""
        self.assertEqual(viewer_sync.rtf_text(0.973, 12.34, 1.0),
                         ('real-time factor\nsim time', '0.97 (target 1)\n12.3 s'))
        self.assertEqual(viewer_sync.rtf_text(None, 0.0, math.inf)[1], '- (target max)\n0.0 s')
        self.assertEqual(viewer_sync.rtf_text(2.5, 1.0)[1], '2.50\n1.0 s')


if __name__ == "__main__":
    unittest.main()
