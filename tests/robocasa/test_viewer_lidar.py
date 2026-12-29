"""Cast the MID-360 beside the real viewer window; needs a display and the GPU."""
import os
import threading
import time
import unittest

import mujoco
import numpy as np

import mid360
import viewer_sync

# A free ball over a floor with a wall 1.9 m ahead of the origin.
XML = """
<mujoco><worldbody><light pos="0 0 4"/><geom type="plane" size="5 5 .1"/>
  <body name="b" pos="0 0 1"><freejoint/><geom size=".1"/></body>
  <geom type="box" pos="2 0 1" size=".1 2 2"/></worldbody></mujoco>
"""


@unittest.skipUnless(os.environ.get('DISPLAY') and os.environ.get('MUJOCO_GL') == 'egl',
                     'needs a display and EGL: GOLEM_DISPLAY=gui')
class ViewerLidarTests(unittest.TestCase):
    """Check that the window and the lidar's EGL rendering work side by side."""

    def test_the_lidar_casts_while_the_window_is_open(self):
        """Every cast beside the open window returns the ranges; NVIDIA's GLX would fail them all."""
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        caster = mid360.GpuCaster(model, 1, np.ones(6, dtype=np.uint8))
        self.addCleanup(caster.close)
        opened = viewer_sync.open_viewer(model, data, threading.Lock(), None, 1, 'test')
        self.addCleanup(lambda: opened.close())
        ranges, errors = [], []
        for _ in range(50):
            try:
                ranges.append(caster.cast(np.array([0.0, 0.0, 1.0]), np.eye(3),
                                          np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]), data))
            except Exception as error:
                errors.append(repr(error))
            time.sleep(0.02)
        self.assertEqual((len(ranges), errors[:1]), (50, []))
        np.testing.assert_allclose(ranges, np.tile([1.9, 1.0], (50, 1)), atol=1e-3)
        self.assertTrue(opened.is_running())
        opened.close()
        self.assertEqual(opened._process.poll(), 0)


if __name__ == "__main__":
    unittest.main()
