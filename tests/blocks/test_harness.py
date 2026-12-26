"""Test stack_harness.py's pure parts on the host (numpy only): stance maths, classification, records, sequences.

    python3 -m unittest discover -s tests/blocks
"""
import json
import math
import os
import unittest
import unittest.mock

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

    def test_marginal(self):
        """Just beyond the far limit (or y) is marginal; nearer than the near limit, or far off, is not."""
        band = {**BAND, "edge_min": 0.17, "edge_max": 0.27}
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(-0.085, 0.0, 0.0)), band))  # edge 0.285
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(0.035, 0.0, 0.0)), band))  # edge 0.165
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(-0.02, 0.06, 0.0)), band))  # y 0.06
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(0.045, 0.0, 0.0)), band))  # edge 0.155
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(-0.10, 0.0, 0.0)), band))  # edge 0.30
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(-0.02, 0.0, 0.3)), band))  # yaw

    def test_marginal_yaw(self):
        """Edge and y in band with a yaw up to 0.17 rad is marginal (runs, flagged); beyond it is not."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.30, 0.02, 0.13)), band))
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.30, 0.02, 0.18)), band))
        self.assertFalse(H.stance_ok(H.stance_of(pelvis(0.20 - 0.30, 0.02, 0.13)), band))  # still squared once

    def test_restance_rule(self):
        """A grasp or place gets a restance only for the edge distance out of band; yaw and y are only recorded."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        yawed = H.stance_of(pelvis(0.20 - 0.30, 0.0, -0.2))
        self.assertFalse(H.needs_restance(yawed, band, "grasp"))
        self.assertTrue(H.stance_drift(yawed, band))
        far = H.stance_of(pelvis(0.20 - 0.40, 0.0, 0.0))
        self.assertTrue(H.needs_restance(far, band, "place"))
        self.assertFalse(H.needs_restance(far, band, "locate"))
        self.assertFalse(H.stance_drift(H.stance_of(pelvis(0.20 - 0.30, 0.11, 0.16)), band))
        self.assertTrue(H.stance_drift(H.stance_of(pelvis(0.20 - 0.30, 0.13, 0.0)), band))

    def test_restance_edge_only(self):
        """The restance planner moves only along the edge distance, at most twice; never turns or side-steps."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        st = H.stance_of(pelvis(0.20 - 0.40, 0.2, 0.3))
        kind, (dx, dy, dyaw) = H.stance_action(st, band, {}, edge_only=True)
        self.assertEqual(kind, "edge")
        self.assertEqual(dyaw, 0.0)
        self.assertEqual(H.stance_action(st, band, {"edge": 2}, edge_only=True)[0], "stop")
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.30, 0.2, 0.3)), band, {}, edge_only=True)[0], "ok")

    def test_second_edge_move(self):
        """A first edge move that ended outside the band earns one more; a third is not sent."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        st = H.stance_of(pelvis(0.20 - 0.17, 0.0, 0.0))  # 11 cm past the aim, below the band
        self.assertEqual(H.stance_action(st, band, {"edge": 1})[0], "edge")
        self.assertEqual(H.stance_action(st, band, {"edge": 2})[0], "stop")

    def test_lost_in_restance(self):
        """A block lost during a restance step is lost_in_carry."""
        self.assertEqual(H.classify_run({"lost_in_step": "block_red", "steps": []}), "lost_in_carry")

    def test_step_outcomes(self):
        """OVERSHOT (8) has its name; an unknown code is kept as the code, not an error."""
        self.assertEqual(H.STEP_OUTCOMES[8], "OVERSHOT")
        self.assertEqual(H.STEP_OUTCOMES.get(9, str(9)), "9")

    def test_order(self):
        """Fewest corrections, cheapest order: one turn, one move to the aim point, then side-steps; then stop."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        st = H.stance_of(pelvis(0.20 - 0.50, 0.15, 0.2))
        kind, (_, _, dyaw) = H.stance_action(st, band)
        self.assertEqual(kind, "yaw")
        self.assertAlmostEqual(dyaw, -0.2)
        done = {"yaw": True}
        kind, (dx, _, _) = H.stance_action(H.stance_of(pelvis(0.20 - 0.50, 0.15, 0.0)), band, done)
        self.assertEqual(kind, "edge")
        self.assertAlmostEqual(dx, 0.50 - 0.28)
        done["edge"] = 2
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.50, 0.15, 0.0)), band, done)[0], "y")
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.50, 0.15, 0.0)), band, {**done, "y": 2})[0],
                         "stop")
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.50, 0.15, 0.0)), band,
                                         {**done, "y": 1, "y_blocked": True})[0], "stop")

    def test_coarse_band(self):
        """--coarse-stance widens y_tol to 0.08 m and yaw_tol to 0.15 rad, never narrows them."""
        band = H.coarse_band(BAND)
        self.assertEqual((band["y_tol"], band["yaw_tol"]), (0.08, 0.15))
        self.assertEqual(band["edge_min"], BAND["edge_min"])
        wide = H.coarse_band({**BAND, "y_tol": 0.12, "yaw_tol": 0.2})
        self.assertEqual((wide["y_tol"], wide["yaw_tol"]), (0.12, 0.2))

    def test_coarse_order(self):
        """--coarse-stance: a turn beyond yaw_tol, one edge move, never a side-step; then stop."""
        band = H.coarse_band(H.load_sequences(task="Blocks")[0]["stance"])
        far = H.stance_of(pelvis(0.20 - 0.50, 0.15, 0.16))
        kind, (_, _, dyaw) = H.stance_action(far, band, {}, coarse=True)
        self.assertEqual(kind, "yaw")
        self.assertAlmostEqual(dyaw, -0.16)
        self.assertEqual(H.stance_action(far, band, {})[0], "edge")  # 0.16 rad is inside MARGINAL_YAW
        square = H.stance_of(pelvis(0.20 - 0.50, 0.15, 0.0))
        self.assertEqual(H.stance_action(square, band, {"yaw": True}, coarse=True)[0], "edge")
        self.assertEqual(H.stance_action(square, band, {"yaw": True, "edge": 1}, coarse=True)[0], "stop")
        side = H.stance_of(pelvis(0.20 - 0.28, 0.15, 0.0))
        self.assertEqual(H.stance_action(side, band, {}, coarse=True)[0], "stop")
        self.assertEqual(H.stance_action(side, band, {})[0], "y")

    def test_inside_tolerances(self):
        """Inside the 0.23-0.34 m band, y within 0.08 m and yaw within 0.10 rad: no step."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.25, 0.07, 0.09)), band)[0], "ok")
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.25, 0.09, 0.0)), band)[0], "y")

    def test_back_to_turn(self):
        """A turn due nearer the edge than 0.30 m backs straight off to 0.40 m first, then turns."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        st = H.stance_of(pelvis(0.20 - 0.25, 0.0, 0.2))
        kind, (dx, dy, _) = H.stance_action(st, band)
        self.assertEqual(kind, "back_to_turn")
        self.assertAlmostEqual(math.hypot(dx, dy), H.TURN_EDGE - 0.25)
        self.assertEqual(H.stance_action(st, band, {"back": True})[0], "yaw")

    def test_edge_to_aim(self):
        """A move forward or back aims at 0.28 m; one too short to make aims at the far side or is skipped."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        self.assertAlmostEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.40, 0.0, 0.0)), band)[1][0], 0.12)
        self.assertAlmostEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.20, 0.0, 0.0)), band)[1][0], -0.08)
        narrow = {**band, "edge_min": 0.28, "edge_max": 0.30, "aim": 0.29}
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.31, 0.0, 0.0)), narrow)[0], "stop")
        self.assertEqual(H.stance_action(H.stance_of(pelvis(-2.0, 0.0, 0.0)), band)[1][0], H.APPROACH_MAX)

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

    def test_wrong_table_for_task(self):
        """A 75 cm table is a valid Blocks75 run and an invalid Blocks comparison."""
        H.check_table_height("Blocks75", H.table_top(self.scene(0.75)))
        H.check_table_height("Blocks", H.table_top(self.scene(0.849)))
        with self.assertRaisesRegex(ValueError, "measured 0.750 m"):
            H.check_table_height("Blocks", H.table_top(self.scene(0.75)))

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

    def test_soft_upper_edge(self):
        """At 0.85 m a stance up to 0.40 m from the edge (y and yaw fine) runs flagged; beyond, it fails."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.39, 0.0, 0.0)), band))
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.41, 0.0, 0.0)), band))
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.225, 0.0, 0.0)), band))

    def test_band_per_task(self):
        """Each task gets its own edge band; y and yaw stay the sequence's; an unknown task is refused."""
        b85 = H.load_sequences(task="Blocks")[0]["stance"]
        b75 = H.load_sequences(task="Blocks75")[0]["stance"]
        self.assertEqual((b85["edge_min"], b85["edge_max"], b85["aim"]), (0.23, 0.34, 0.28))
        self.assertEqual((b85["y_tol"], b85["yaw_tol"]), (0.08, 0.10))
        self.assertEqual((b75["edge_min"], b75["edge_max"]), (0.17, 0.27))
        self.assertEqual(b85["y"], b75["y"])
        self.assertTrue(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.35, 0.0, 0.0)), b85))
        self.assertFalse(H.stance_marginal(H.stance_of(pelvis(0.20 - 0.225, 0.0, 0.0)), b85))
        with self.assertRaises(KeyError):
            H.load_sequences(task="Blocks99")
        self.assertEqual(H.load_sequences(task="Blocks99", band=(0.2, 0.3))[0]["stance"]["edge_max"], 0.3)
        for task in ("Blocks80", "Blocks90"):
            self.assertEqual(H.load_sequences(task=task)[0]["stance"]["edge_min"], b85["edge_min"])
        over = H.load_sequences(task="Blocks", band=(0.37, 0.40))[0]["stance"]
        self.assertEqual((over["edge_min"], over["edge_max"], over["marginal_max"]), (0.37, 0.40, 0.40))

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
        """'step dx=+0.03 dy=+0.00' parses to metres, with the turn in rad when it names one; anything else is None."""
        msg = "no reachable grasp for 'orange block' ...; step dx=+0.03 dy=-0.02 and retry"
        self.assertEqual(H.reach_step(msg), (0.03, -0.02, 0.0))
        self.assertEqual(H.reach_step("...; after step dx=+0.00 dy=+0.00 dyaw=-0.30 an approach is reachable; ..."),
                         (0.0, 0.0, -0.30))
        self.assertIsNone(H.reach_step("no reachable grasp for 'orange block'"))
        self.assertIsNone(H.reach_step(None))

    def test_retry_rule(self):
        """Retry a failed grasp or place that asked for a step, at most MAX_REACH_RETRIES times, and not after a step that did
        not move; never a success or an empty hand."""
        fail = {"skill": "grasp", "success": False}
        self.assertTrue(H.retry_for_reach(fail, (0.03, 0.0), True))
        self.assertFalse(H.retry_for_reach({**fail, "success": True}, (0.03, 0.0), True))
        self.assertTrue(H.retry_for_reach({**fail, "reach_retries": [{}]}, (0.03, 0.0), True))
        self.assertTrue(H.retry_for_reach({**fail, "reach_retries": [{}] * (H.MAX_REACH_RETRIES - 1)}, (0.03, 0.0), True))
        self.assertFalse(H.retry_for_reach({**fail, "reach_retries": [{}] * H.MAX_REACH_RETRIES}, (0.03, 0.0), True))
        self.assertFalse(H.retry_for_reach(fail, None, True))
        self.assertFalse(H.retry_for_reach({**fail, "reach_stopped": True}, (0.06, 0.0), True))
        self.assertFalse(H.retry_for_reach({"skill": "place", "success": False}, (0.0, 0.02), False))
        self.assertFalse(H.retry_for_reach({"skill": "locate", "success": False}, (0.0, 0.02), True))

    def test_did_not_move(self):
        """A step under half done did not move the robot: a turn in place by its turn, any other by its distance."""
        self.assertFalse(H.did_not_move((0.18, 0.08, 0.0), 0.12, 0.0))
        self.assertTrue(H.did_not_move((0.18, 0.08, 0.0), 0.05, 0.3))
        self.assertFalse(H.did_not_move((0.0, 0.0, -0.30), 0.0, -0.25))
        self.assertTrue(H.did_not_move((0.0, 0.0, -0.30), 0.10, -0.05))
        self.assertTrue(H.did_not_move((0.0, 0.0, -0.30), 0.0, 0.30))
        self.assertTrue(H.did_not_move((0.0, 0.0, 0.0), 0.01, 0.01))

    def test_turn_is_sent(self):
        """A refusal that asks for a turn sends that turn once and retries; a turn that is not made ends the retries."""
        def pelvis(yaw):
            T = np.eye(4)
            T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
            return T

        for reached, sent in ((-0.28, ["step", "grasp"]), (-0.02, ["step"])):
            h, calls, pose = H.Harness.__new__(H.Harness), [], [pelvis(0.0)]
            h.latest = lambda pose=pose: (0.0, pose[0], {})

            def run_step(step, state, ref, calls=calls, pose=pose, reached=reached):
                calls.append(step)
                if step["skill"] == "step":
                    pose[0] = pelvis(reached)
                    return {"skill": "step", "outcome": "REACHED", "message": "reached", "done": True}
                return {"skill": "grasp", "success": True, "message": "ok"}

            h.run_step = run_step
            first = {"skill": "grasp", "success": False, "message": "after step dx=+0.00 dy=+0.00 dyaw=-0.30 an approach"}
            out = h.step_and_retry({"skill": "grasp"}, first, H.reach_step(first["message"]), {"placed": []}, {}, None)
            self.assertEqual([c["skill"] for c in calls], sent)
            self.assertEqual((calls[0]["dx"], calls[0]["dy"], calls[0]["dyaw"]), (0.0, 0.0, -0.30))
            self.assertEqual(bool(out.get("reach_stopped")), len(sent) == 1)
            self.assertAlmostEqual(out["reach_retries"][0]["turned_gt"], reached)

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
        self.assertFalse(H.supported(0.9, rest))


class TestGather(unittest.TestCase):
    """One-run bringups are summarised together."""

    def test_gather(self):
        """gather reads <out>/*/blocks/runs/*.json and each bringup's launch.log, names each run by its bringup, and
        writes the report."""
        import argparse
        import tempfile
        with tempfile.TemporaryDirectory() as out:
            for name, passed in (("left_only-1", True), ("left_only-2", False)):
                d = os.path.join(out, name, "blocks", "runs")
                os.makedirs(d)
                with open(os.path.join(d, "left_only-0.json"), "w") as f:
                    json.dump({"sequence": "left_only", "run": 0, "passed": passed, "failure": None if passed else
                               "stance", "steps": []}, f)
            tick = "[WARN] [1.5] [marl_deploy_node]: control ticks, {}: {} of 100 policy steps lost (1.0 %), a tick takes 4 ms\n"
            with open(os.path.join(out, "left_only-1", "launch.log"), "w") as f:
                f.write(tick.format("last 1.0 s", 3) + tick.format("first 30 s", 3) + tick.format("last 1.0 s", 19))
            args = argparse.Namespace(out=out, task="Blocks", visual_servo=False, no_stance=False)
            with open(os.devnull, "w") as null:
                import contextlib
                with contextlib.redirect_stdout(null):
                    rc = H.gather(args)
            self.assertEqual(rc, 1)  # 1 of 2 is under the 80% gate
            with open(os.path.join(out, "blocks", "summary.json")) as f:
                summary = json.load(f)
            self.assertEqual((summary["runs"], summary["passed"]), (2, 1))
            self.assertEqual({r["run"]: r["lost_steps"] for r in summary["run_list"]},
                             {"left_only#left_only-1": {"total": 22, "worst": 19}, "left_only#left_only-2": None})
            with open(os.path.join(out, "blocks", "report.md")) as f:
                report = f.read()
            self.assertIn("| left_only#left_only-1 | 22 | 19 |", report)
            self.assertIn("| left_only#left_only-2 | not recorded | |", report)

    def test_lost_steps(self):
        """The summary after an engage counts no step twice; a log without counts says nothing, one without losses 0."""
        first = "control ticks, first 30 s: 5 of 3000 policy steps lost (0.2 %), a tick takes 4.0 ms (median), 9 ms at worst"
        self.assertEqual(H.lost_steps(first), {"total": 0, "worst": 0})
        self.assertIsNone(H.lost_steps("[INFO] [1.0] [safety_node]: engaged"))


def simulate_arms(seq):
    """Return {(step index, block): arm} the arm rule picks over a sequence, blocks moved as placed."""
    y = {b: H.BLOCK_START_XY[b][1] for b in H.BLOCK_START_XY}
    out, held = {}, None
    for k, x in enumerate(seq["steps"]):
        if x["skill"] == "grasp":
            held = H.target_body(x["target_object"])
            arm = x.get("arm")
            if not arm:
                place = next((p for p in seq["steps"][k + 1:] if p["skill"] == "place"), None)
                arm = H.grasp_arm(y[held], y[H.target_body(place["place_target"])])
            out[(k, held)] = arm
        elif x["skill"] == "place" and held:
            y[held] = y[H.target_body(x["place_target"])]
    return out


class TestArmSide(unittest.TestCase):
    """The arm-side side-step: which way, how far, when not."""

    def test_middle_target_right_arm(self):
        """A middle target for the right arm: the robot moves left so it ends 0.14 m to the right."""
        self.assertAlmostEqual(H.arm_side_shift(0.0, "right"), 0.14)
        self.assertAlmostEqual(H.arm_side_shift(0.0, "left"), -0.14)
        self.assertAlmostEqual(H.arm_side_shift(0.0, "right", max_step=0.10), 0.10)  # --side-step-max

    def test_already_on_side(self):
        """A target 0.10 m or more to the arm's side needs no step."""
        self.assertIsNone(H.arm_side_shift(-0.12, "right"))
        self.assertIsNone(H.arm_side_shift(0.20, "left"))

    def test_other_side_capped(self):
        """A target on the other side is moved at most 0.15 m per step by default."""
        self.assertAlmostEqual(H.arm_side_shift(0.10, "right"), 0.15)
        self.assertEqual(H.ARM_SIDE_STEPS, 2)

    def test_back_after_side_step(self):
        """A side-step that left the edge under 0.26 m earns a step back to 0.33 m; at 0.26 m or more, none."""
        self.assertAlmostEqual(H.arm_side_back(0.24), 0.24 - 0.33)
        self.assertIsNone(H.arm_side_back(0.27))

    def test_split_goal(self):
        """A goal that turns and translates becomes a turn, then the translation in the turned frame."""
        self.assertEqual(H.split_goal(0.1, 0.0, 0.0), [(0.1, 0.0, 0.0)])
        self.assertEqual(H.split_goal(0.0, 0.0, 0.2), [(0.0, 0.0, 0.2)])
        parts = H.split_goal(-0.188, 0.121, 0.235)
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0], (0.0, 0.0, 0.235))
        self.assertEqual(parts[1][2], 0.0)
        self.assertAlmostEqual(math.hypot(*parts[1][:2]), math.hypot(-0.188, 0.121))

    def test_stance_goals_single_kind(self):
        """Every goal the stance planner builds turns or translates, never both."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        for x, y, yaw in ((0.20 - 0.50, 0.15, 0.3), (0.20 - 0.25, 0.0, 0.3), (0.20 - 0.40, 0.2, 0.0)):
            kind, (dx, dy, dyaw) = H.stance_action(H.stance_of(pelvis(x, y, yaw)), band)
            self.assertFalse(dyaw != 0.0 and (dx != 0.0 or dy != 0.0), kind)

    def test_too_short(self):
        """A step shorter than the step skill makes is not sent."""
        self.assertIsNone(H.arm_side_shift(-0.095, "right"))  # would be 0.045 m

    def test_far_row(self):
        """A far-row target from 0.34 m gets a forward move to 0.28 m; from 0.30 m or nearer, none."""
        self.assertAlmostEqual(H.far_row_move(0.34), 0.06)
        self.assertIsNone(H.far_row_move(0.30))
        self.assertAlmostEqual(H.far_row_move(0.31), 0.08)  # 0.03 is too short: aims 5 cm nearer

    def test_the_walk_after_a_turn_ends_where_it_was_to_end_before_it(self):
        """A turn that carries the pelvis 0.09 m ahead and 0.05 m aside changes the walk, not its end."""
        sent, at = [], [pelvis(0.0, -0.40, -0.38)]

        class Caller:
            """Stand in for the harness: turn as told, but carried along, and record what is sent."""

            approach_max = 0.7

            def latest(self):
                """Return the newest sample."""
                return 0.0, at[-1], {}

            def run_step(self, step, state, ref):
                """Record the goal; a turn also moves the pelvis."""
                sent.append((step["dx"], step["dy"], step["dyaw"]))
                at.append(pelvis(0.09, -0.35, -0.02))
                return {"outcome": "REACHED"}
        goal = {"skill": "step", "dx": 0.44, "dy": 0.23, "dyaw": 0.38}
        H.Harness.run_step(Caller(), goal, {}, (None, None))
        self.assertEqual(sent[0], (0.0, 0.0, 0.38))
        self.assertEqual(sent[1][2], 0.0)
        end = at[1] @ np.array([*sent[1][:2], 0.0, 1.0])
        wanted = at[0] @ np.array([0.44, 0.23, 0.0, 1.0])
        np.testing.assert_allclose(end[:2], wanted[:2], atol=1e-9)

    def test_the_walk_after_a_turn_is_cut_to_the_longest(self):
        """A turn that carries the base back leaves more than one walk may be: only so far is walked."""
        dx, dy = H.rest_of_goal(0.5, 0.0, (0.0, 0.0, 0.0), (-0.1, 0.0, 0.0), 0.5)
        self.assertAlmostEqual(math.hypot(dx, dy), 0.5)
        self.assertAlmostEqual(H.rest_of_goal(0.8, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.5)[0], 0.8)


class TestWanderAndYaw(unittest.TestCase):
    """Yaw squaring only beyond 0.17 rad; a base move that went astray stops further base moves."""

    def test_no_small_turn(self):
        """A yaw of 0.13 rad with edge and y in band gets no turn: the phase stops and the run proceeds flagged."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        st = H.stance_of(pelvis(0.20 - 0.30, 0.0, -0.13))
        self.assertEqual(H.stance_action(st, band)[0], "stop")
        self.assertTrue(H.stance_marginal(st, band))
        self.assertEqual(H.stance_action(H.stance_of(pelvis(0.20 - 0.35, 0.0, -0.2)), band)[0], "yaw")

    def test_wandered(self):
        """More than twice the request, or out of band with yaw beyond 0.17 rad, marks the base wandered."""
        import types
        band = H.load_sequences(task="Blocks")[0]["stance"]
        ok = H.stance_of(pelvis(0.20 - 0.30, 0.0, 0.0))
        h = types.SimpleNamespace(base_wandered=False)
        with open(os.devnull, "w") as null:
            import contextlib
            with contextlib.redirect_stdout(null):
                H.Harness.check_wandered(h, 0.10, 0.15, ok, band)
                self.assertFalse(h.base_wandered)
                H.Harness.check_wandered(h, 0.10, 0.21, ok, band)
                self.assertTrue(h.base_wandered)
                h.base_wandered = False
                H.Harness.check_wandered(h, 0.10, 0.10, H.stance_of(pelvis(0.20 - 0.17, 0.41, -0.21)), band)
                self.assertTrue(h.base_wandered)

    def test_wander_yaw_is_from_the_intended_heading(self):
        """A yaw the harness's own arm-side turns asked for is not wander; drift off that heading is."""
        import types
        band = H.load_sequences(task="Blocks")[0]["stance"]
        h = types.SimpleNamespace(base_wandered=False, turned=-0.55)
        with open(os.devnull, "w") as null:
            import contextlib
            with contextlib.redirect_stdout(null):
                H.Harness.check_wandered(h, 0.10, 0.10, H.stance_of(pelvis(0.20 - 0.17, 0.41, -0.56)), band)
                self.assertFalse(h.base_wandered)
                h.turned = 0.0
                H.Harness.check_wandered(h, 0.10, 0.10, H.stance_of(pelvis(0.20 - 0.17, 0.41, -0.56)), band)
                self.assertTrue(h.base_wandered)


class TestOffsets(unittest.TestCase):
    """Release and tower offsets keep their direction."""

    def test_offset_vectors(self):
        """The offset is given in the world and in the target block's own frame (here turned 90 deg)."""
        target = P.pose_to_matrix([0.3, 0.0, 0.875, math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])
        block = P.pose_to_matrix([0.32, 0.0, 0.925, 1, 0, 0, 0])
        v = H.offset_vectors(block, target)
        self.assertTrue(np.allclose(v["offset_world"], [0.02, 0.0, 0.05]))
        self.assertTrue(np.allclose(v["offset_target"], [0.0, -0.02, 0.05]))

    def test_tower_notes(self):
        """Each tower level records its offset from the block below and from the base."""
        base = P.pose_to_matrix([0.3, 0.0, 0.875, 1, 0, 0, 0])
        mid = P.pose_to_matrix([0.31, 0.0, 0.925, 1, 0, 0, 0])
        top = P.pose_to_matrix([0.31, 0.01, 0.975, 1, 0, 0, 0])
        final = {"a": base, "b": mid, "c": top}
        _, notes = H.tower_check(final, [(0, final)], ["a", "b", "c"])
        self.assertTrue(np.allclose(notes[1]["from_below"]["offset_world"], [0.0, 0.01, 0.05]))
        self.assertTrue(np.allclose(notes[1]["from_base"]["offset_world"], [0.01, 0.01, 0.10]))


class TestEdgeSeenBackoff(unittest.TestCase):
    """A forward step refused until the map has seen the table's edge is answered by stepping back first."""

    def test_rule(self):
        """The step skill's refusal text on a forward move triggers it; other refusals and backward moves do not."""
        msg = ("no room: forward 0.07 m cut to 0.00 m (the head camera sees a support 0.42 m ahead, inside its "
               "blind range, and the map has not seen its edge from 0.55 m or more: step back that far first)")
        self.assertTrue(H.needs_edge_backoff("REFUSED", msg, 0.07))
        self.assertFalse(H.needs_edge_backoff("REFUSED", msg, -0.07))
        self.assertFalse(H.needs_edge_backoff("REFUSED", "no room: forward 0.07 m cut to 0.00 m (an obstacle 0.20 m "
                                              "ahead of the pelvis, clearance 0.17 m)", 0.07))
        self.assertFalse(H.needs_edge_backoff("REACHED", msg, 0.07))
        self.assertGreaterEqual(H.EDGE_SEEN_BACK, 0.55)


class TestArmRule(unittest.TestCase):
    """The grasping arm for a middle-column block follows where its place target stands then."""

    def test_rule(self):
        """Middle block onto a side column: that side; anything else: the skill chooses."""
        self.assertEqual(H.grasp_arm(0.0, -0.2), "right")
        self.assertEqual(H.grasp_arm(0.0, 0.2), "left")
        self.assertEqual(H.grasp_arm(0.0, 0.0), "")
        self.assertEqual(H.grasp_arm(0.2, 0.0), "")

    def test_side_tower(self):
        """side_tower's orange goes onto green, which stands on blue in the right column by then: right."""
        seq = next(q for q in H.load_sequences() if q["name"] == "side_tower")
        arms = simulate_arms(seq)
        self.assertEqual(arms[(3, "block_green")], "right")
        self.assertEqual(arms[(5, "block_orange")], "right")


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
            self.assertEqual((q["stance"]["edge_min"], q["stance"]["edge_max"]), (0.23, 0.34))
            self.assertTrue(all(x["arm"] == "" for x in q["steps"] if x["skill"] == "place"))
        self.assertTrue(all(x["arm"] == "" for q in default for x in q["steps"] if x["skill"] == "grasp"))
        left = next(s for s in seqs if s["name"] == "left_only")
        self.assertEqual([x["skill"] for x in left["steps"][:3]], ["locate"] * 3)
        self.assertEqual({x["target_object"] for x in left["steps"][:3]}, {"red block", "yellow block", "green block"})
        with self.assertRaises(KeyError):
            H.select(seqs, "nope", "default")


if __name__ == "__main__":
    unittest.main()


class TestNextBatchArms(unittest.TestCase):
    """The yaw cap, the far-row place aim and the near-row base keep today's behaviour by default."""

    def test_capped_turn(self):
        """A turn is cut to end within the cap of the band's yaw, dropped when too small, untouched with no cap."""
        self.assertEqual(H.capped_turn(-0.30, -0.25, 0.0, 0.0), -0.30)
        self.assertAlmostEqual(H.capped_turn(-0.30, 0.0, 0.0, 0.30), -0.30)
        self.assertIsNone(H.capped_turn(-0.30, -0.25, 0.0, 0.30))
        self.assertAlmostEqual(H.capped_turn(0.30, -0.25, 0.0, 0.30), 0.30)

    def test_far_row_move_default_and_aim(self):
        """With its defaults far_row_move aims at FAR_ROW_AIM; a 0.23 m aim moves the stance nearer."""
        self.assertIsNone(H.far_row_move(H.FAR_ROW_EDGE))
        self.assertAlmostEqual(H.far_row_move(0.38), 0.38 - H.FAR_ROW_AIM)
        self.assertAlmostEqual(H.far_row_move(0.30, 0.23, 0.23 + H.STEP_MIN_MOVE), 0.30 - 0.23)

    def test_near_row_base(self):
        """A far-row base is swapped for the first near-row block; a near-row base stays."""
        order = ["block_orange", "block_purple", "block_green", "block_red"]
        self.assertEqual(H.near_row_base(order), ["block_green", "block_purple", "block_orange", "block_red"])
        self.assertEqual(H.near_row_base(["block_red", "block_orange"]), ["block_red", "block_orange"])


class LongApproachTest(unittest.TestCase):
    """An approach longer than one step may be goes in several walks."""

    def _harness(self, edge, longest, short=()):
        """Return a Harness stub `edge` m from the table whose n-th step ends short[n] m short."""
        h = object.__new__(H.Harness)
        h.at, h.sent = edge, []
        h.approach_max, h.coarse_stance, h.stance_retries = longest, False, 0
        h.backed_off, h.base_wandered = True, False
        h.latest = lambda: (0.0, pelvis(0.20 - h.at, 0.0, 0.0))
        h.check_wandered = lambda *a: None

        def run_step(step, *_):
            """Walk the step, or refuse one over the cap as golem_skills does."""
            h.sent.append(round(step["dx"], 3))
            if step["dx"] > longest:
                return {"outcome": "REFUSED", "message": "too long for one step", "pelvis_disp": 0.0}
            moved = step["dx"] - dict(enumerate(short, 1)).get(len(h.sent), 0.0)
            h.at -= moved
            return {"outcome": "REACHED", "message": "reached", "pelvis_disp": moved}

        h.run_step = run_step
        return h

    def test_a_long_approach_takes_two_walks_and_keeps_its_second_try(self):
        """0.85 m from the edge under the 0.5 m cap: the cut walk is not one of the two tries."""
        band = H.load_sequences(task="Blocks")[0]["stance"]
        h = self._harness(0.85, 0.5)
        self.assertTrue(h.reach_stance(band, backoff=False)["reached"])
        self.assertEqual(h.sent, [0.5, 0.07])
        h = self._harness(0.95, 0.5, short=(0.0, 0.1))
        self.assertTrue(h.reach_stance(band, backoff=False)["reached"])
        self.assertEqual(h.sent, [0.5, 0.17, 0.1])

    def test_one_walk_where_the_cap_allows_it(self):
        """Under the whole-body policy's 0.7 m the same approach is one walk."""
        h = self._harness(0.85, 0.7)
        self.assertTrue(h.reach_stance(H.load_sequences(task="Blocks")[0]["stance"], backoff=False)["reached"])
        self.assertEqual(h.sent, [0.57])


class StanceRetryGateTest(unittest.TestCase):
    """The stance retry starts only on steady legs."""

    def test_legs_steady_needs_the_whole_window_above_the_margin(self):
        """Steady means every sample of the last RETRY_STEADY_S at least RETRY_MIN_MARGIN."""
        ok = [(t / 10, 0.20) for t in range(0, 21)]
        self.assertTrue(H.legs_steady(ok, 2.0))
        dip = ok[:15] + [(1.5, 0.12)] + ok[16:]
        self.assertFalse(H.legs_steady(dip, 2.0))
        self.assertFalse(H.legs_steady([(1.8, 0.2), (2.0, 0.2)], 2.0))  # too short to say

    def _harness(self, margins_after):
        """Return a Harness stub whose legs read `margins_after(t, recovered)` rad at sim t."""
        h = object.__new__(H.Harness)
        h.leg_limits = {"left_ankle_roll_joint": (-0.262, 0.262)}
        h.leg_margins, h.t, h.sent, h.recovered = [], 10.0, [], False

        def wait_sim(seconds):
            """Advance sim time, sampling the legs."""
            h.t += seconds
            h.leg_margins.append((h.t, margins_after(h.t, h.recovered)))
            return True

        def send(kind, dx, dy, dyaw):
            """Record the step; the recovery walk restores the legs."""
            h.sent.append((kind, dx))
            h.recovered = True
            return {"outcome": "REACHED", "message": "reached"}

        h.wait_sim = wait_sim
        return h, send

    def test_steady_legs_retry_at_once(self):
        """Legs already steady: the retry goes ahead with no recovery walk."""
        h, send = self._harness(lambda t, r: 0.2)
        self.assertEqual(h.retry_legs_ok(send), (True, None))
        self.assertEqual(h.sent, [])

    def test_marginal_legs_walk_back_once_then_retry(self):
        """Legs marginal until the recovery walk: one walk back, then the retry."""
        h, send = self._harness(lambda t, r: 0.2 if r else 0.13)
        self.assertEqual(h.retry_legs_ok(send), (True, None))
        self.assertEqual(h.sent, [("recover", H.RETRY_RECOVER_DX)])

    def test_legs_that_stay_marginal_skip_the_retry(self):
        """Legs still marginal after the recovery walk: no retry, and the reason says why."""
        h, send = self._harness(lambda t, r: 0.13)
        ok, why = h.retry_legs_ok(send)
        self.assertFalse(ok)
        self.assertIn("not steady", why)
        self.assertEqual(len(h.sent), 1)

    def test_a_stalled_or_blocked_approach_out_of_the_band_is_retried(self):
        """A forward approach ending STALLED or BLOCKED out of the band starts a retry."""
        for outcome in ("STALLED", "BLOCKED"):
            self.assertTrue(H.retry_due("edge", 0.68, outcome, False, False, False), outcome)

    def test_a_wandered_approach_is_retried_whatever_its_outcome(self):
        """A forward approach that marked the base wandered starts a retry even when REACHED."""
        self.assertTrue(H.retry_due("edge", 0.68, "REACHED", True, False, False))

    def test_no_retry_in_the_band_on_a_runaway_or_off_a_forward_approach(self):
        """In the band, a walk over twice its request, a back move or a turn starts no retry."""
        self.assertFalse(H.retry_due("edge", 0.68, "STALLED", False, False, True))
        self.assertFalse(H.retry_due("edge", 0.68, "STALLED", False, True, False))
        self.assertFalse(H.retry_due("edge", -0.2, "STALLED", False, False, False))
        self.assertFalse(H.retry_due("yaw", 0.0, "STALLED", True, False, False))
        for outcome in ("REACHED", "OVERSHOT", "UNSTEADY", "TIMEOUT"):
            self.assertFalse(H.retry_due("edge", 0.68, outcome, False, False, False), outcome)

    def test_without_leg_limits_the_retry_is_not_gated(self):
        """No golem_safety profile: the gate lets the retry through untouched."""
        h, send = self._harness(lambda t, r: 0.0)
        h.leg_limits = {}
        self.assertEqual(h.retry_legs_ok(send), (True, None))


def stand(y, edge=0.28):
    """Return the Blocks task's stance band moved to a stand at y (m), `edge` m from the edge."""
    band = next(s for s in H.load_sequences() if s["name"] == "left_only")["stance"]
    return H.stand_band(band, -edge, y, 0.0)


def walked(stance, goal):
    """Return the stance after a step goal (dx, dy, dyaw: base frame) that lands where it was asked to."""
    c, s = math.cos(stance["yaw"]), math.sin(stance["yaw"])
    dx, dy, dyaw = goal
    return {"edge_distance": stance["edge_distance"] - (c * dx - s * dy), "y": stance["y"] + s * dx + c * dy,
            "yaw": stance["yaw"] + dyaw}


class TestStandAction(unittest.TestCase):
    """The walks to a --stand carry stand."""

    def way(self, stance, band):
        """Return the (kind, goal) list until the stand is reached or given up, and the last stance; landings exact."""
        done, out = {}, []
        for _ in range(H.MAX_STANCE_STEPS + 1):
            kind, goal = H.stand_action(stance, band, done)
            if kind in ("ok", "stop"):
                return out, kind, stance
            out.append((kind, goal))
            stance, done = walked(stance, goal), H.stand_done(done, kind)
        self.fail(f"no end after {len(out)} goals")

    def test_every_stand_from_every_stand(self):
        """Each stand is reached from each other one in one walk in, with no goal long enough for Nav2."""
        ys = (-0.35, -0.15, -0.05, 0.05, 0.15, 0.35)
        for a in ys:
            for b in ys:
                for yaw in (-0.3, 0.0, 0.3):
                    out, end, last = self.way({"edge_distance": 0.28, "y": a, "yaw": yaw}, stand(b))
                    kinds = [k for k, _ in out]
                    self.assertIn(end, ("ok", "stop"))
                    if out:
                        self.assertEqual(end, "ok", (a, b, yaw))
                        self.assertAlmostEqual(last["edge_distance"], 0.28)
                        self.assertAlmostEqual(last["y"], b)
                        self.assertAlmostEqual(last["yaw"], 0.0)
                        self.assertEqual(kinds.count("stand_approach"), 1)
                    self.assertEqual("stand_side" in kinds, abs(b - a) > H.STAND_SIDE_MIN + 1e-9, (a, b, yaw))
                    self.assertLessEqual(max([math.hypot(*g[:2]) for _, g in out], default=0.0), 0.6 + 1e-9)

    def test_nothing_turns_or_goes_sideways_at_the_table(self):
        """From nearer than STAND_FAR the first move is straight back, unturned, whatever is wrong."""
        for edge in (0.15, 0.28, 0.45, 0.59, 0.71):
            for yaw in (-0.4, 0.4):
                start = {"edge_distance": edge, "y": 0.3, "yaw": yaw}
                kind, goal = H.stand_action(start, stand(-0.35), {})
                self.assertEqual((kind, goal[2]), ("stand_back", 0.0))
                after = walked(start, goal)
                self.assertAlmostEqual(after["y"], 0.3)
                self.assertGreater(after["edge_distance"], edge)
        far = {"edge_distance": 0.74, "y": 0.0, "yaw": 0.2}
        self.assertEqual(H.stand_action(far, stand(0.05), {})[0], "stand_approach")
        # a walk back that did not get clear: no goal at all, rather than a turn there
        self.assertEqual(H.stand_action({**far, "edge_distance": 0.35}, stand(0.35), {"stand_back": True})[0], "stop")

    def test_the_walk_in_turns_the_yaw_out(self):
        """The walk in carries the sideways way and the turn, in the base frame."""
        start = {"edge_distance": 0.70, "y": 0.10, "yaw": 0.3}
        kind, goal = H.stand_action(start, stand(-0.05), {"stand_back": True})
        self.assertEqual(kind, "stand_approach")
        self.assertAlmostEqual(goal[2], -0.3)
        last = walked(start, goal)
        self.assertAlmostEqual(last["y"], -0.05)
        self.assertAlmostEqual(last["edge_distance"], 0.28)

    def test_a_marginal_stance_is_kept(self):
        """Another walk in lands no better than a marginal stance, so none is sent."""
        self.assertEqual(H.stand_action({"edge_distance": 0.28, "y": 0.145, "yaw": 0.2}, stand(0.05), {})[0], "stop")
        self.assertEqual(H.stand_action({"edge_distance": 0.28, "y": 0.05, "yaw": 0.05}, stand(0.05), {})[0], "ok")
        self.assertEqual(H.stand_action({"edge_distance": 0.28, "y": 0.05, "yaw": 0.31}, stand(0.05), {})[0], "stand_back")

    def test_two_walks_in_at_most(self):
        """A walk in that lands outside starts over once: back, in, and no third one."""
        done, miss = {}, {"edge_distance": 0.28, "y": 0.20, "yaw": 0.0}
        kinds = []
        while (kind := H.stand_action(miss if len(kinds) % 2 == 0 else {**miss, "edge_distance": 0.7}, stand(0.0), done)[0]) != "stop":
            kinds.append(kind)
            done = H.stand_done(done, kind)
        self.assertEqual(kinds, ["stand_back", "stand_approach"] * 2)

    def test_the_stand_must_fit_the_task(self):
        """A stand outside the task's edge limits is refused: the table is of another height."""
        with self.assertRaises(ValueError):
            H.stand_band({**stand(0.0), "edge_min": 0.17, "edge_max": 0.27}, -0.28, 0.0, 0.0)
        band = stand(0.35)
        self.assertEqual((band["aim"], band["y"], band["y_tol"], band["edge_max"]), (0.28, 0.35, 0.08, 0.34))


class TestPicks(unittest.TestCase):
    """Which steps share one stand."""

    def steps(self, name):
        """Return a sequence's steps."""
        return next(s for s in H.load_sequences() if s["name"] == name)["steps"]

    def test_next_pick(self):
        """A pick opens at the start and after a place, over its locates; one with its arm named has none."""
        steps = H.locates_with_picks(self.steps("left_only"))
        self.assertEqual([x["skill"] for x in steps], ["locate", "locate", "grasp", "place", "locate", "grasp", "place"])
        self.assertEqual([H.next_pick(steps, k) for k in range(7)], [(2, 3), None, None, None, (5, 6), None, None])
        named = [dict(x, arm="left") if x["skill"] == "grasp" else x for x in steps]
        self.assertEqual([H.next_pick(named, k) for k in (0, 4)], [None, None])
        self.assertIsNone(H.next_pick(steps[:3], 0))  # a grasp with no place

    def test_locates_move_to_their_pick(self):
        """Every locate stays, once, and comes before the first pick that uses its block."""
        for seq in H.load_sequences():
            steps = H.locates_with_picks(seq["steps"])
            self.assertEqual(sorted(map(str, steps)), sorted(map(str, seq["steps"])), seq["name"])
            rest = [x for x in seq["steps"] if x["skill"] != "locate"]
            self.assertEqual([x for x in steps if x["skill"] != "locate"], rest, seq["name"])
            for i, x in enumerate(steps):
                if x["skill"] == "locate":
                    self.assertFalse([y for y in steps[:i] if x["target_object"] in (y.get("place_target"), y.get("target_object"))
                                      and y["skill"] != "locate"], seq["name"])

    def test_a_way_sideways_keeps_the_distance_of_the_walk_in(self):
        """A way sideways also goes back to STAND_BACK_TO, never nearer, so the walk in stays over 0.45 m."""
        for edge in (0.73, 0.78, 0.80, 0.90):
            for yaw in (-0.3, 0.0, 0.3):
                start = {"edge_distance": edge, "y": 0.35, "yaw": yaw}
                kind, goal = H.stand_action(start, stand(-0.05), {"stand_back": True})
                self.assertEqual(kind, "stand_side")
                after = walked(start, goal)
                self.assertAlmostEqual(after["edge_distance"], max(edge, H.STAND_BACK_TO))
                kind, goal = H.stand_action(after, stand(-0.05), {"stand_back": True, "stand_side": True})
                self.assertEqual(kind, "stand_approach")
                self.assertGreater(math.hypot(*goal[:2]), 0.45)

    def test_a_turned_stand_is_kept_and_a_near_one_is_not(self):
        """A stand turned by up to STAND_YAW_TOL is reached; one nearer than the band is not, even square to the table."""
        for yaw in (-0.29, 0.29):
            self.assertEqual(H.stand_action({"edge_distance": 0.28, "y": 0.05, "yaw": yaw}, stand(0.05), {})[0], "ok")
        self.assertEqual(H.stand_action({"edge_distance": stand(0.05)["marginal_min"] - 0.001, "y": 0.05, "yaw": 0.0}, stand(0.05), {})[0], "stand_back")

    def test_the_walk_in_is_as_long_as_the_measured_ones(self):
        """After a walk back that ends 5 cm short, the walk in is still over 0.45 m and within one goal."""
        for edge in (0.28, 0.40, 0.70):
            start = {"edge_distance": edge, "y": 0.25, "yaw": 0.0}
            back = walked(start, H.stand_action(start, stand(0.05), {})[1])
            goal = H.stand_action({**back, "edge_distance": back["edge_distance"] - 0.05}, stand(0.05), {"stand_back": True})[1]
            self.assertGreater(goal[0], 0.45)
            self.assertLessEqual(goal[0], H.STAND_WALK_MAX)

    def test_no_walk_is_longer_than_the_step_skill_takes(self):
        """Under a 0.5 m cap every goal keeps to it, and the stand is still reached."""
        at, done = {"edge_distance": 0.28, "y": 0.50, "yaw": 0.1}, {}
        for _ in range(8):
            kind, goal = H.stand_action(at, stand(-0.10), done, longest=0.5)
            if kind in ("ok", "stop"):
                break
            self.assertLessEqual(math.hypot(*goal[:2]), 0.5 + 1e-9)
            at, done = walked(at, goal), H.stand_done(done, kind)
        self.assertEqual(kind, "ok")


class TestStandRun(unittest.TestCase):
    """A whole sequence on a stand-in world: walks land where asked, a placed block stays on its target."""

    def harness(self, rule, start=(0.55, -0.02, 0.05), miss=0.0):
        """Return a Harness on that world, its goals recorded in h.sent as (step, the stance it was sent at).

        `start`: the stance (edge distance, y, yaw); `miss`: m to the left every walk toward the table lands off.
        """
        sys_path = os.path.join(H.HERE, "..", "..", "core_ws", "src", "golem_skills")
        if sys_path not in H.sys.path:
            H.sys.path.insert(0, sys_path)
        h = object.__new__(H.Harness)
        cubes = {b: P.pose_to_matrix([*H.start_xy(b), 0.875, 1.0, 0.0, 0.0, 0.0]) for b in H.BLOCK_START_XY}
        h.gt, h.sent = [(0.0, pelvis(H.TABLE_NEAR_X - start[0], *start[1:]), cubes)], []
        h.stand, h.arm_side, h.coarse_stance, h.opening_backoff = rule, True, False, True
        h.backed_off, h.stance_retries, h.yaw_cap, h.far_row_place_aim = False, 0, 0.0, None
        h.runs_started, h.visual_servo, h.task, h.rest_z, h.side_step_max = 0, False, "Blocks", 0.875, 0.15
        h.approach_max = 0.7
        h.reset = lambda log, place_robot=False: log.update(table_top=0.85)
        h.lookup = lambda *a: None
        h.camera_view = lambda cam: None
        h.wait_sim = lambda s: h.gt.append((h.gt[-1][0] + s, *h.gt[-1][1:])) or True

        def run_step(step, state, ref):
            """Carry a goal out on the world and record it."""
            t, T, blocks = h.gt[-1]
            st, blocks = H.stance_of(T), dict(blocks)
            h.sent.append((dict(step), st))
            rec = {"skill": step["skill"], "step": step, "success": True, "message": "", "outcome": "REACHED", "pelvis_disp": 0.0}
            if step["skill"] == "step":
                new = walked(st, (step["dx"], step["dy"], step["dyaw"]))
                new["y"] += miss if step["dx"] > 0.05 else 0.0
                T = pelvis(H.TABLE_NEAR_X - new["edge_distance"], new["y"], new["yaw"])
                rec["pelvis_disp"] = math.hypot(step["dx"], step["dy"])
            elif step["skill"] == "grasp":
                state["held"], state["arm"] = H.target_body(step["target_object"]), step.get("arm")
            elif step["skill"] == "place":
                on = blocks[H.target_body(step["place_target"])].copy()
                on[2, 3] += H.BLOCK_SIDE
                blocks[state["held"]] = on
                state["held"] = None
            h.gt.append((t + 1.0, T, blocks))
            return rec

        h.run_step = run_step
        return h

    def run_quietly(self, h, name):
        """Run a sequence by name with its printing swallowed; return its record."""
        import contextlib
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
            return h.run_sequence(next(s for s in H.load_sequences() if s["name"] == name), 0)

    def test_one_stand_and_arm_for_a_grasp_and_its_place(self):
        """Every pick is made squarely from its stand with the rule's arm; the target is on that arm's side."""
        for name in ("left_only", "right_only", "both_onto_middle", "side_tower", "back_row"):
            h = self.harness("carry")
            rec = self.run_quietly(h, name)
            self.assertTrue(rec["passed"], (name, rec.get("failure"), rec.get("error")))
            self.assertEqual((rec["stand"], len(rec["stands"])), ("carry", 2))
            self.assertNotIn("arm_side_steps", rec)
            skills = [(x, st) for x, st in h.sent if x["skill"] in ("grasp", "place")]
            for (g, at_grasp), (p, at_place), choice in zip(skills[::2], skills[1::2], rec["stands"]):
                self.assertEqual(at_grasp, at_place, name)
                self.assertEqual((g["arm"], g["target_object"], p["place_target"]),
                                 (choice["arm"], choice["object"], choice["target"]))
                side = 1.0 if g["arm"] == "left" else -1.0
                self.assertAlmostEqual(side * (choice["object_xy"][1] - choice["y"]), 0.15)
                self.assertGreater(side * (choice["target_xy"][1] - at_place["y"]), 0.05)
                self.assertLess(abs(at_grasp["yaw"]), H.MARGINAL_YAW)
            for step, st in h.sent:  # nothing but a straight way back is walked at the table
                if step["skill"] == "step" and st["edge_distance"] < H.TURN_EDGE:
                    self.assertEqual(step["dyaw"], 0.0, name)
                    self.assertLess(walked(st, (step["dx"], step["dy"], 0.0))["edge_distance"] * -1, -st["edge_distance"])

    def test_a_target_too_far_to_the_side_is_refused_before_any_walk(self):
        """The rule has no stand for it: the run stops with the reason instead of walking somewhere."""
        h = self.harness("carry")
        seq = dict(next(s for s in H.load_sequences() if s["name"] == "left_only"))
        seq["steps"] = [{"skill": "grasp", "target_object": "red block"}, {"skill": "place", "place_target": "purple block"}]
        with self.assertRaisesRegex(ValueError, "0.40 m to the side"):
            h.pick_stand(seq, (0, 1))
        self.assertEqual(h.sent, [])

    def test_a_walk_in_that_lands_off_is_not_turned_for(self):
        """A marginal landing, its target nearer the middle than the old turns allow, is worked from as it is."""
        for miss in (0.09, -0.09):
            h = self.harness("carry", miss=miss)
            rec = self.run_quietly(h, "side_tower")
            self.assertTrue(rec["stance_marginal"])
            self.assertNotIn("arm_side_steps", rec)
            self.assertEqual(len([x for x, _ in h.sent if x["skill"] in ("grasp", "place")]), 4)
            self.assertFalse([x for x, st in h.sent if x["skill"] == "step" and x["dyaw"] and st["edge_distance"] < H.TURN_EDGE])

    def test_a_turned_start_is_walked_back_and_squared(self):
        """A robot turned far at the table is not taken for one that went astray: it walks back and squares."""
        h = self.harness("carry", start=(0.45, 0.10, 0.35))
        rec = self.run_quietly(h, "back_row")
        self.assertFalse(rec["base_wandered"])
        self.assertTrue(rec["passed"])

    def test_every_block_is_looked_for_from_its_stand(self):
        """A block is located from the stand it is picked from, not from the first one."""
        h = self.harness("carry")
        rec = self.run_quietly(h, "both_onto_middle")
        at = {x["target_object"]: st["y"] for x, st in h.sent if x["skill"] == "locate"}
        self.assertEqual(len(at), 3)
        for choice in rec["stands"]:
            self.assertAlmostEqual(at[choice["object"]], choice["y"])

    def test_every_walk_to_a_stand_keeps_to_the_step_skills_cap(self):
        """Under --approach-max 0.5 no goal of a whole run is longer, so none is refused for it."""
        h = self.harness("carry")
        h.approach_max = 0.5
        self.assertTrue(self.run_quietly(h, "both_onto_middle")["passed"])
        walks = [math.hypot(x["dx"], x["dy"]) for x, _ in h.sent if x["skill"] == "step"]
        self.assertLessEqual(max(walks), 0.5 + 1e-9)

    def test_a_turned_landing_within_a_stands_yaw_is_not_astray(self):
        """0.25 rad off outside the band ends a run's walks on the sequence's stance, not on a stand's."""
        base = next(s for s in H.load_sequences() if s["name"] == "left_only")["stance"]
        at = {"edge_distance": 0.45, "y": 0.0, "yaw": 0.25}
        for band, kind, astray in ((base, "edge", True), (H.stand_band(base, -0.28, 0.0, 0.0), "stand_approach", False)):
            h = self.harness("carry")
            h.base_wandered = False
            with unittest.mock.patch("builtins.print"):
                h.check_wandered(0.4, 0.4, at, band, kind)
            self.assertEqual(h.base_wandered, astray)

    def test_the_default_still_turns_at_the_table(self):
        """Without the switch the sequence's order, its one stance and the arm-side turns are as they were."""
        h = self.harness("turns")
        rec = self.run_quietly(h, "right_only")
        self.assertEqual((rec["stand"], rec["stands"]), ("turns", []))
        self.assertTrue(rec["arm_side_steps"])
        self.assertEqual([x["skill"] for x, _ in h.sent if x["skill"] != "step"],
                         ["locate"] * 3 + ["grasp", "place"] * 2)

    def test_a_stand_never_reached_ends_the_run_as_stance(self):
        """Walks that go nowhere end the run before its grasp, as a stance failure."""
        h = self.harness("carry")
        real = h.run_step
        h.run_step = lambda step, state, ref: {**real({**step, "dx": 0.0, "dy": 0.0, "dyaw": 0.0}, state, ref),
                                               "outcome": "STALLED"} if step["skill"] == "step" else real(step, state, ref)
        rec = self.run_quietly(h, "right_only")
        self.assertEqual((rec["stance_failed"], rec["failure"]), (True, "stance"))
        self.assertFalse([x for x, _ in h.sent if x["skill"] == "grasp"])
