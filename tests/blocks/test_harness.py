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


BAND = {"edge_min": 0.15, "edge_max": 0.25, "y": 0.0, "y_tol": 0.05, "yaw": 0.0, "yaw_tol": 0.10}


class TestStance(unittest.TestCase):
    """The stance from a pelvis pose, the band and the next correction."""

    def test_stance_of(self):
        """A pelvis at x = -0.02 facing +x stands 0.22 m back from the edge at x = 0.20."""
        st = H.stance_of(pelvis(-0.02, 0.05, 0.1))
        self.assertAlmostEqual(st["edge_distance"], 0.22)
        self.assertAlmostEqual(st["y"], 0.05)
        self.assertAlmostEqual(st["yaw"], 0.1)

    def test_band(self):
        """Inside the band is ok; past either edge limit, the y or the yaw tolerance is not."""
        self.assertTrue(H.stance_ok(H.stance_of(pelvis(0.0, 0.04, 0.09)), BAND))
        for x, y, yaw in ((-0.10, 0, 0), (0.10, 0, 0), (0, 0.08, 0), (0, 0, 0.2)):
            self.assertFalse(H.stance_ok(H.stance_of(pelvis(x, y, yaw)), BAND))

    def test_ok(self):
        """A stance inside the band needs no step."""
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.0, 0.0, 0.0)), BAND)[0], "ok")

    def test_far_approach(self):
        """A robot far back approaches with one forward goal past the band's near limit, capped."""
        kind, (dx, dy, dyaw) = H.stance_action(H.stance_of(pelvis(-0.42, 0.0, 0.0)), BAND)
        self.assertEqual(kind, "edge")
        self.assertAlmostEqual(dx, 0.62 - 0.20)
        self.assertEqual((dy, dyaw), (0.0, 0.0))
        _, (dx, _, _) = H.stance_action(H.stance_of(pelvis(-2.0, 0.0, 0.0)), BAND)
        self.assertEqual(dx, H.APPROACH_MAX)

    def test_just_beyond_aims_middle(self):
        """A robot just beyond the band steps to its middle, not past it."""
        kind, (dx, _, _) = H.stance_action(H.stance_of(pelvis(-0.06, 0.0, 0.0)), BAND)
        self.assertEqual(kind, "edge")
        self.assertAlmostEqual(dx, 0.26 - 0.20)

    def test_too_close_backs_to_middle(self):
        """A robot too close steps back to just inside the band's near limit."""
        kind, (dx, _, _) = H.stance_action(H.stance_of(pelvis(0.10, 0.0, 0.0)), BAND)
        self.assertEqual(kind, "edge")
        self.assertAlmostEqual(dx, 0.10 - (0.15 + H.BACK_INSIDE))

    def test_big_yaw_first(self):
        """A large yaw error is turned out before any translation."""
        kind, (dx, dy, dyaw) = H.stance_action(H.stance_of(pelvis(-0.5, 0.2, -0.4)), BAND)
        self.assertEqual(kind, "yaw")
        self.assertAlmostEqual(dyaw, 0.4)
        self.assertEqual((dx, dy), (0.0, 0.0))

    def test_skip_axis(self):
        """An axis the skill had no room for counts as inside: the next correction is another axis."""
        st = H.stance_of(pelvis(-0.07, 0.10, 0.0))  # edge 0.27, y off by 0.10
        self.assertEqual(H.stance_action(st, BAND)[0], "edge")
        self.assertEqual(H.stance_action(st, BAND, {"edge_distance"})[0], "y")

    def test_marginal(self):
        """Just beyond the far limit (or y) is marginal; nearer than the near limit, or far off, is not."""
        band = {**BAND, "edge_min": 0.17, "edge_max": 0.27}
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(-0.085, 0.0, 0.0)), band))  # edge 0.285
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(0.035, 0.0, 0.0)), band))  # edge 0.165
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(-0.02, 0.06, 0.0)), band))  # y 0.06
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(0.045, 0.0, 0.0)), band))  # edge 0.155
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(-0.10, 0.0, 0.0)), band))  # edge 0.30
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(-0.02, 0.0, 0.3)), band))  # yaw

    def test_restance_rule(self):
        """A grasp or place restores a stance out of band or yawed past RESTANCE_YAW_TOL; a locate never does."""
        band = {**BAND, "edge_min": 0.28, "edge_max": 0.34}
        ok = H.stance_of(pelvis(0.20 - 0.31, 0.0, 0.05))
        self.assertFalse(H.needs_restance(ok, band, "grasp"))
        yawed = H.stance_of(pelvis(0.20 - 0.31, 0.0, -0.147))  # -8.4 deg: right_only's orange grasp
        self.assertTrue(H.needs_restance(yawed, band, "grasp"))
        self.assertTrue(H.needs_restance(yawed, band, "place"))
        self.assertFalse(H.needs_restance(yawed, band, "locate"))
        far = H.stance_of(pelvis(0.20 - 0.40, 0.0, 0.0))
        self.assertTrue(H.needs_restance(far, band, "place"))
        self.assertEqual(H.restance_band(band)["yaw_tol"], H.RESTANCE_YAW_TOL)

    def test_lost_in_restance(self):
        """A block lost during a restance step is lost_in_carry."""
        self.assertEqual(H.classify_run({"lost_in_step": "block_red", "steps": []}), "lost_in_carry")

    def test_deadlock_near(self):
        """0.277 m (just under the 0.28 floor): the step to 0.31 is inside the skill's tolerance,
        so the goal aims at the band's far side (0.34 m), which the skill will make."""
        band = {**BAND, "edge_min": 0.28, "edge_max": 0.34}
        kind, (dx, _, _) = H.stance_action(H.stance_of(pelvis(0.20 - 0.277, 0.0, 0.0)), band)
        self.assertEqual(kind, "edge")
        self.assertAlmostEqual(dx, 0.277 - 0.34)
        self.assertGreaterEqual(abs(dx), H.STEP_MIN_MOVE)

    def test_deadlock_far(self):
        """0.343 m (just over the 0.34 top): forward to the middle is too short, so to the near side (0.28 m)."""
        band = {**BAND, "edge_min": 0.28, "edge_max": 0.34}
        kind, (dx, _, _) = H.stance_action(H.stance_of(pelvis(0.20 - 0.343, 0.0, 0.0)), band)
        self.assertEqual(kind, "edge")
        self.assertAlmostEqual(dx, 0.343 - 0.28)

    def test_reapproach(self):
        """When no in-band target is a long enough move, or the skill already said 'inside the
        tolerance', the edge axis backs off REAPPROACH_BACK instead of repeating the request."""
        narrow = {**BAND, "edge_min": 0.28, "edge_max": 0.30}
        kind, (dx, _, _) = H.stance_action(H.stance_of(pelvis(0.20 - 0.31, 0.0, 0.0)), narrow)
        self.assertEqual(kind, "reapproach")
        self.assertAlmostEqual(dx, -H.REAPPROACH_BACK)
        band = {**BAND, "edge_min": 0.28, "edge_max": 0.34}
        kind, _ = H.stance_action(H.stance_of(pelvis(0.20 - 0.277, 0.0, 0.0)), band, enlarge={"edge_distance"})
        self.assertEqual(kind, "reapproach")

    def test_yaw_before_distance(self):
        """A yaw past RESTANCE_YAW_TOL is turned out before a distance correction, even inside the band's yaw_tol."""
        band = {**BAND, "yaw_tol": 0.15}
        kind, (_, _, dyaw) = H.stance_action(H.stance_of(pelvis(-0.5, 0.0, 0.12)), band)
        self.assertEqual(kind, "yaw")
        self.assertAlmostEqual(dyaw, -0.12)
        self.assertEqual(H.stance_action(H.stance_of(pelvis(-0.5, 0.0, 0.05)), band)[0], "edge")
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.0, 0.0, 0.12)), band)[0], "ok")  # all in band

    def test_no_turn_near_table(self):
        """A yaw correction due nearer the edge than TURN_MIN_EDGE backs off to TURN_EDGE first, straight back."""
        band = {**BAND, "edge_min": 0.28, "edge_max": 0.34}
        kind, (dx, dy, dyaw) = H.stance_action(H.stance_of(pelvis(0.20 - 0.18, 0.0, 0.3)), band)
        self.assertEqual(kind, "back_to_turn")
        # world -x by 0.22 m, seen from a robot turned 0.3 rad
        self.assertAlmostEqual(math.hypot(dx, dy), H.TURN_EDGE - 0.18)
        self.assertLess(math.cos(0.3) * dx - math.sin(0.3) * dy, 0.0)
        self.assertEqual(dyaw, 0.0)
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.40, 0.0, 0.3)), band)[0], "yaw")

    def test_halved_after_crossings(self):
        """Two crossings of the band from opposite sides halve the next edge correction."""
        band = {**BAND, "edge_min": 0.28, "edge_max": 0.34}
        self.assertEqual(H.crossings([0.25, 0.37, 0.24], band), 2)
        self.assertEqual(H.crossings([0.40, 0.37, 0.36], band), 0)
        st = H.stance_of(pelvis(0.20 - 0.45, 0.0, 0.0))
        full = H.stance_action(st, band)[1][0]
        half = H.stance_action(st, band, scale=0.5)[1][0]
        self.assertAlmostEqual(half, full / 2)

    def test_step_outcomes(self):
        """OVERSHOT (8) has its name; an unknown code is kept as the code, not an error."""
        self.assertEqual(H.STEP_OUTCOMES[8], "OVERSHOT")
        self.assertEqual(H.STEP_OUTCOMES.get(9, str(9)), "9")

    def test_side_step_yawed(self):
        """A side-step toward the band's y, for a robot yawed within tolerance, is rotated into its base frame."""
        yaw = 0.08
        kind, (dx, dy, dyaw) = H.stance_action(H.stance_of(pelvis(0.0, -0.10, yaw)), {**BAND, "y": 0.10})
        self.assertEqual(kind, "y")
        self.assertAlmostEqual(dx, math.sin(yaw) * 0.20)
        self.assertAlmostEqual(dy, math.cos(yaw) * 0.20)
        # applied from that pose the step lands at world y = 0.10
        T0 = pelvis(0.0, -0.10, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        self.assertAlmostEqual(-0.10 + s * dx + c * dy, 0.10)
        self.assertAlmostEqual(c * dx - s * dy, 0.0)
        self.assertEqual(H.step_residual(T0, pelvis(c * dx - s * dy, -0.10 + s * dx + c * dy, yaw), dx, dy, dyaw)[1], 0.0)

    def test_yaw_wraps(self):
        """A yaw near +-pi gives the short turn."""
        _, (_, _, dyaw) = H.stance_action(H.stance_of(pelvis(-0.15, 0, math.pi - 0.1)), {**BAND, "yaw": -math.pi + 0.1})
        self.assertAlmostEqual(dyaw, 0.2)


def cube_at(x, y, z):
    """Return a world <- cube transform, axis-aligned, centre at (x, y, z)."""
    return P.pose_to_matrix([x, y, z, 1.0, 0.0, 0.0, 0.0])


class TestTableHeight(unittest.TestCase):
    """Scoring that holds at any table height (0.75 and 0.85 m)."""

    def scene(self, top):
        """Return the six blocks resting at their start spots on a table whose top is at `top` (m)."""
        return {b: cube_at(*H.start_xy(b), top + H.BLOCK_SIDE / 2) for b in H.BLOCK_START_XY}

    def test_table_top(self):
        """The measured top is the blocks' resting height less half a side, at either height."""
        for top in (0.75, 0.85):
            self.assertAlmostEqual(H.table_top(self.scene(top)), top)

    def test_not_resting(self):
        """A block lifted off the table makes the top unmeasurable."""
        cubes = self.scene(0.85)
        cubes["block_red"] = cube_at(*H.start_xy("block_red"), 0.95)
        self.assertIsNone(H.table_top(cubes))

    def test_left_table_and_tower(self):
        """'Left the table' and a 3-block tower check follow the measured top at 0.75 and 0.85 m."""
        for top in (0.75, 0.85):
            rest = H.table_top(self.scene(top)) + H.BLOCK_SIDE / 2
            self.assertFalse(H.left_table(rest + 0.01, rest))
            self.assertTrue(H.left_table(rest + 0.05, rest))
            x, y = H.start_xy("block_blue")
            final = {"block_blue": cube_at(x, y, rest), "block_purple": cube_at(x + 0.005, y, rest + 0.05),
                     "block_orange": cube_at(x, y - 0.004, rest + 0.10)}
            tail = [(0.0, final), (1.0, final)]
            ok, notes = H.tower_check(final, tail, ["block_blue", "block_purple", "block_orange"])
            self.assertTrue(ok, notes)
            final["block_orange"] = cube_at(x, y, rest + 0.13)
            self.assertFalse(H.tower_check(final, tail, ["block_blue", "block_purple", "block_orange"])[0])

    def test_band_per_task(self):
        """Each task gets its own edge band; y and yaw stay the sequence's; an unknown task is refused."""
        b85 = H.load_sequences(task="Blocks")[0]["stance"]
        b75 = H.load_sequences(task="Blocks75")[0]["stance"]
        self.assertEqual((b85["edge_min"], b85["edge_max"]), (0.28, 0.34))
        self.assertEqual((b75["edge_min"], b75["edge_max"]), (0.17, 0.27))
        self.assertEqual(b85["y"], b75["y"])
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.35, 0.0, 0.0)), b85))
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.275, 0.0, 0.0)), b85))
        with self.assertRaises(KeyError):
            H.load_sequences(task="Blocks99")
        over = H.load_sequences(task="Blocks", band=(0.37, 0.40))[0]["stance"]
        self.assertEqual((over["edge_min"], over["edge_max"], over["marginal_max"]), (0.37, 0.40, 0.40))

    def test_approach_planned_to_middle(self):
        """After the step back, one forward goal is planned to end in the band's middle."""
        b85 = H.load_sequences(task="Blocks")[0]["stance"]
        kind, (dx, _, _) = H.stance_action(H.stance_of(pelvis(0.20 - 0.62, 0.0, 0.0)), b85)
        self.assertEqual(kind, "edge")
        self.assertAlmostEqual(dx, 0.62 - 0.31)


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

    def test_place_abort_is_not_lost_in_carry(self):
        """A place that aborts on detection before the arm moves is 'detect', not 'lost_in_carry'."""
        rec = {"steps": [{"skill": "grasp", "success": True, "lifted": True},
                         {"skill": "place", "success": False, "dropped_before": False, "carried_at_start": True,
                          "message": "place target: the left and right hand camera(s) did not find 'red block' "
                                     "from look left: no box"}]}
        self.assertEqual(H.classify_run(rec), "detect")

    def test_reach_out_of_reach(self):
        """A release pose out of reach is 'out_of_reach', its direction kept."""
        msg = ("no release pose above 'red block' is reachable for the left hand (2 the IK does not reach, 0 the "
               "arm stopped short of); target top at pelvis (0.52, 0.20, -0.20) m: likely too far ahead (x > 0.45 m), "
               "step closer")
        rec = {"steps": [{"skill": "grasp", "success": True, "lifted": True},
                         {"skill": "place", "success": False, "message": msg}]}
        self.assertEqual(H.classify_run(rec), "out_of_reach")
        self.assertEqual(H.reach_direction(msg), "too far ahead")
        self.assertIsNone(H.reach_direction("released the left hand"))

    def test_grasp_staging_failure(self):
        """A grasp that failed on a staging move is skill_error, not empty_grip."""
        rec = {"steps": [{"skill": "grasp", "success": False, "lifted": False,
                          "message": "move to the right staging posture failed"}]}
        self.assertEqual(H.classify_run(rec), "skill_error")
        rec["steps"][0]["message"] = "grasp of 'x' with top_down candidate c failed: the gripper closed on nothing (0.0 mm)"
        self.assertEqual(H.classify_run(rec), "empty_grip")

    def test_locates_skipped(self):
        """A failed locate does not classify the run; the grasp after it does."""
        rec = {"steps": [{"skill": "locate", "success": False, "message": "x"},
                         {"skill": "grasp", "success": True, "lifted": False}]}
        self.assertEqual(H.classify_run(rec), "empty_grip")

    def test_released_arm(self):
        """The place's message names the hand it opened."""
        self.assertEqual(H.released_arm("released the right hand on 'blue block' (found by the fresh memory)"), "right")
        self.assertIsNone(H.released_arm("place target: no box"))

    def test_found_by(self):
        """found_by reads the camera or the memory from grasp and place messages."""
        self.assertEqual(H.found_by("grasped 'red block' (found by the left hand camera) with top_down"),
                         "left hand camera")
        self.assertEqual(H.found_by("released the right hand on 'blue block' (found by the fresh memory; set down)"),
                         "fresh memory")
        self.assertIsNone(H.found_by("no mask"))

    def test_messages(self):
        """golem_skills' messages map to their classes."""
        self.assertEqual(H.message_class("no mask for 'red block'"), "detect")
        self.assertEqual(H.message_class("the gripper closed on nothing (2.0 mm)"), "empty_grip")
        self.assertEqual(H.message_class("arm halted during the place: x"), "halt")


class TestReachStep(unittest.TestCase):
    """The skills' reach step request and the one retry it earns."""

    def test_parse(self):
        """'step dx=+0.03 dy=+0.00' parses to metres; anything else is None."""
        msg = "no reachable grasp for 'orange block' ...; step dx=+0.03 dy=-0.02 and retry"
        self.assertEqual(H.reach_step(msg), (0.03, -0.02))
        self.assertIsNone(H.reach_step("no reachable grasp for 'orange block'"))
        self.assertIsNone(H.reach_step(None))

    def test_retry_rule(self):
        """Retry a failed grasp or place that asked for a step, at most twice; never a success or an empty hand."""
        fail = {"skill": "grasp", "success": False}
        self.assertTrue(H.retry_for_reach(fail, (0.03, 0.0), True))
        self.assertFalse(H.retry_for_reach({**fail, "success": True}, (0.03, 0.0), True))
        self.assertTrue(H.retry_for_reach({**fail, "reach_retries": [{}]}, (0.03, 0.0), True))
        self.assertFalse(H.retry_for_reach({**fail, "reach_retries": [{}, {}]}, (0.03, 0.0), True))
        self.assertFalse(H.retry_for_reach(fail, None, True))
        self.assertFalse(H.retry_for_reach({"skill": "place", "success": False}, (0.0, 0.02), False))
        self.assertFalse(H.retry_for_reach({"skill": "locate", "success": False}, (0.0, 0.02), True))

    def test_unsteady_outcome(self):
        """SkillStep's UNSTEADY outcome (7) has its name."""
        self.assertEqual(H.STEP_OUTCOMES[7], "UNSTEADY")

    def test_scale_reach(self):
        """A reach step shorter than REACH_STEP_MIN is scaled up along its direction; a longer one is kept."""
        dx, dy = H.scale_reach((0.04, 0.0))
        self.assertAlmostEqual(dx, H.REACH_STEP_MIN)
        self.assertEqual(dy, 0.0)
        dx, dy = H.scale_reach((0.03, -0.03))
        self.assertAlmostEqual(math.hypot(dx, dy), H.REACH_STEP_MIN)
        self.assertAlmostEqual(dx, -dy)
        self.assertEqual(H.scale_reach((0.08, 0.02)), (0.08, 0.02))

    def test_counted(self):
        """Runs are counted by the reach steps they needed, their passes too."""
        recs = [{"sequence": "s", "run": 0, "passed": True, "steps": [], "reach_steps": 2},
                {"sequence": "s", "run": 1, "passed": False, "failure": "detect", "steps": []}]
        self.assertEqual(H.summarise(recs)["reach_steps"], {"0": {"runs": 1, "passed": 0}, "2": {"runs": 1, "passed": 1}})


class TestReleaseSampling(unittest.TestCase):
    """The release is measured at the open, not mid-fall."""

    def test_three_samples(self):
        """The gripper starts to open at 117.3 s: the release is the 117.3 sample (gap +24.4 mm),
        not the later 12.7 mm (mid-fall) or -0.2 mm (landed)."""
        grip = [(117.1, 47.0), (117.2, 47.0), (117.3, 47.1), (117.4, 52.0), (117.5, 70.0)]
        t = H.open_start(grip)
        self.assertEqual(t, 117.3)
        gaps = [(117.3, 0.0244), (117.5, 0.0127), (117.7, -0.0002)]
        self.assertEqual(H.sample_at_or_before(gaps, t)[1], 0.0244)
        self.assertIsNone(H.open_start([(1.0, 47.0), (1.1, 47.2)]))


class TestSupported(unittest.TestCase):
    """A block is supported only at a resting height."""

    def test_supported(self):
        """On the table or one or two blocks up is supported; hanging 21 cm up in the hand is not."""
        rest = 0.875
        self.assertTrue(H.supported(0.875, rest))
        self.assertTrue(H.supported(0.9755, rest))  # on two blocks
        self.assertFalse(H.supported(1.081, rest))  # back_row b0: still in the hand
        self.assertFalse(H.supported(0.9, rest, ))


class TestRecords(unittest.TestCase):
    """Records and sequences."""

    def test_json_safe(self):
        """A record with numpy scalars and arrays serialises through to_json."""
        rec = {"a": np.bool_(True), "b": np.float64(1.5), "c": np.arange(3), "d": [np.int64(2)]}
        self.assertEqual(json.loads(json.dumps(rec, default=H.to_json)), {"a": True, "b": 1.5, "c": [0, 1, 2], "d": [2]})

    def test_report_with_stances(self):
        """A summary with a stance phase reports its line and statistics."""
        st = {"band": BAND, "before": H.stance_of(pelvis(-0.2, 0.05, 0.1)),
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
        self.assertTrue(all({"edge_min", "edge_max", "y", "y_tol", "yaw_tol"} <= set(s["stance"]) and s["tower"]
                            for s in seqs))
        self.assertTrue(any(s["group"] == "handover" for s in seqs))
        for q in default:
            self.assertEqual((q["stance"]["edge_min"], q["stance"]["edge_max"]), (0.28, 0.34))
            self.assertTrue(all(x["arm"] == "" for x in q["steps"] if x["skill"] == "place"))
        arms = {(q["name"], x["target_object"]): x["arm"] for q in default for x in q["steps"] if x["skill"] == "grasp"}
        self.assertEqual(arms[("left_only", "green block")], "left")  # middle block onto the left column
        self.assertEqual(arms[("right_only", "orange block")], "right")
        self.assertEqual(arms[("left_only", "yellow block")], "")
        left = next(s for s in seqs if s["name"] == "left_only")
        self.assertEqual([x["skill"] for x in left["steps"][:3]], ["locate"] * 3)
        self.assertEqual({x["target_object"] for x in left["steps"][:3]}, {"red block", "yellow block", "green block"})
        with self.assertRaises(KeyError):
            H.select(seqs, "nope", "default")


if __name__ == "__main__":
    unittest.main()
