"""Test stack_harness.py's pure parts on the host (numpy only): stance maths, classification, records, sequences.

    python3 -m unittest discover -s tests/blocks
"""
import json
import math
import os
import unittest

import numpy as np

import projection as P
import stack_harness as H


def pelvis(x, y, yaw):
    """Return a world <- pelvis transform at (x, y) m, yawed yaw rad, 1 m up."""
    return P.pose_to_matrix([x, y, 1.0, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


NOMINAL = {"edge_distance": 0.22, "y": 0.0, "yaw": 0.0}
TOL = {"edge_distance": 0.04, "y": 0.04, "yaw": 0.08}


class TestStance(unittest.TestCase):
    """The stance from a pelvis pose and the step goal that corrects it."""

    def test_stance_of(self):
        """A pelvis at x = -0.02 facing +x stands 0.22 m back from the edge at x = 0.20."""
        st = H.stance_of(pelvis(-0.02, 0.05, 0.1))
        self.assertAlmostEqual(st["edge_distance"], 0.22)
        self.assertAlmostEqual(st["y"], 0.05)
        self.assertAlmostEqual(st["yaw"], 0.1)

    def test_ok(self):
        """Within every tolerance is ok; outside one is not."""
        self.assertTrue(H.stance_ok(H.stance_of(pelvis(-0.03, 0.03, 0.05)), NOMINAL, TOL))
        self.assertFalse(H.stance_ok(H.stance_of(pelvis(-0.10, 0.0, 0.0)), NOMINAL, TOL))
        self.assertFalse(H.stance_ok(H.stance_of(pelvis(-0.02, 0.0, 0.2)), NOMINAL, TOL))

    def test_step_straight(self):
        """A robot too far back and to the left steps forward and right."""
        dx, dy, dyaw = H.stance_step(H.stance_of(pelvis(-0.30, 0.10, 0.0)), NOMINAL)
        self.assertAlmostEqual(dx, 0.28)
        self.assertAlmostEqual(dy, -0.10)
        self.assertAlmostEqual(dyaw, 0.0)

    def test_step_yawed(self):
        """A robot yawed +90 deg gets the world correction rotated into its base frame, and the turn back."""
        dx, dy, dyaw = H.stance_step(H.stance_of(pelvis(-0.30, 0.10, math.pi / 2)), NOMINAL)
        # world: +0.28 in x, -0.10 in y; base x is world +y, base y is world -x
        self.assertAlmostEqual(dx, -0.10)
        self.assertAlmostEqual(dy, -0.28)
        self.assertAlmostEqual(dyaw, -math.pi / 2)

    def test_step_lands_on_nominal(self):
        """Applying the step goal (translation in the start frame, then the turn) reaches the nominal stance."""
        for x, y, yaw in ((-0.3, 0.1, 0.3), (0.0, -0.2, -0.5), (-0.1, 0.0, 2.9)):
            T0 = pelvis(x, y, yaw)
            dx, dy, dyaw = H.stance_step(H.stance_of(T0), NOMINAL)
            c, s = math.cos(yaw), math.sin(yaw)
            T1 = pelvis(x + c * dx - s * dy, y + s * dx + c * dy, yaw + dyaw)
            self.assertTrue(H.stance_ok(H.stance_of(T1), NOMINAL, {k: 1e-9 for k in TOL}))
            self.assertAlmostEqual(H.step_residual(T0, T1, dx, dy, dyaw)[0], 0.0)

    def test_yaw_wraps(self):
        """A yaw near +-pi gives the short turn."""
        _, _, dyaw = H.stance_step(H.stance_of(pelvis(0, 0, math.pi - 0.1)), {**NOMINAL, "yaw": -math.pi + 0.1})
        self.assertAlmostEqual(dyaw, 0.2)


class TestClassify(unittest.TestCase):
    """Failure classes."""

    def test_stance_class(self):
        """A stance not reached is 'stance', ahead of every step class but a fall."""
        rec = {"stance_failed": True, "steps": [{"skill": "grasp", "not_run": True, "success": False}]}
        self.assertEqual(H.classify_run(rec), "stance")
        self.assertEqual(H.classify_run({**rec, "robot_fell": True}), "robot_fell")

    def test_step_not_done(self):
        """A step skill short of its target by ground truth is 'stance', even when it reported success."""
        rec = {"steps": [{"skill": "step", "success": True, "done": False}]}
        self.assertEqual(H.classify_run(rec), "stance")

    def test_step_done_despite_stalled(self):
        """A STALLED step within tolerance by ground truth lets classification go on to the next step."""
        rec = {"steps": [{"skill": "step", "success": False, "done": True, "outcome": "STALLED"},
                         {"skill": "grasp", "success": False, "message": "no mask for 'red block'"}]}
        self.assertEqual(H.classify_run(rec), "detect")

    def test_messages(self):
        """golem_skills' messages map to their classes."""
        self.assertEqual(H.message_class("no mask for 'red block'"), "detect")
        self.assertEqual(H.message_class("the gripper closed on nothing (2.0 mm)"), "empty_grip")
        self.assertEqual(H.message_class("arm halted during the place: x"), "halt")


class TestRecords(unittest.TestCase):
    """Records and sequences."""

    def test_json_safe(self):
        """A record with numpy scalars and arrays serialises through to_json."""
        rec = {"a": np.bool_(True), "b": np.float64(1.5), "c": np.arange(3), "d": [np.int64(2)]}
        self.assertEqual(json.loads(json.dumps(rec, default=H.to_json)), {"a": True, "b": 1.5, "c": [0, 1, 2], "d": [2]})

    def test_report_with_stances(self):
        """A summary with a stance phase reports its line and statistics."""
        st = {"nominal": NOMINAL, "tol": TOL, "before": H.stance_of(pelvis(-0.2, 0.05, 0.1)),
              "after": H.stance_of(pelvis(-0.02, 0.0, 0.0)), "steps": [{"outcome": "STALLED"}],
              "reached": True, "message": "", "sim_s": 12.0}
        rec = {"sequence": "s", "run": 0, "passed": False, "failure": "detect", "steps": [], "stances": [st],
               "head_view": None}
        text = H.report_text({**H.summarise([rec]), "visual_servo": False, "stance_phase": True})
        self.assertIn("edge 0.400->0.220 m", text)
        self.assertIn("1 stance phases, 100% reached", text)
        json.dumps(H.summarise([rec]), default=H.to_json)

    def test_sequences(self):
        """The default group is the five no-step sequences; every sequence has a stance and a tower."""
        seqs = H.load_sequences()
        default = H.select(seqs, "all", "default")
        self.assertEqual(len(default), 5)
        self.assertEqual(len(H.select(seqs, "all", "all")), len(seqs))
        self.assertTrue(all("stance" in s and "stance_tol" in s and s["tower"] for s in seqs))
        self.assertTrue(any(s["group"] == "handover" for s in seqs))
        with self.assertRaises(KeyError):
            H.select(seqs, "nope", "default")


if __name__ == "__main__":
    unittest.main()
