"""Test projection.py's cube projection, name mapping, prompt parsing and Gemini replies (host, numpy only).

    python3 -m unittest discover -s tests/blocks -p 'test_projection.py'

The camera is the world frame (identity camera-from-world): +z forward, +y down.
"""
import ast
import json
import os
import re
import unittest

import numpy as np

import projection as P

HERE = os.path.dirname(os.path.abspath(__file__))
PERCEPTION_UTILS = os.path.join(HERE, "..", "..", "core_ws", "src", "golem_skills", "golem_skills",
                                "perception_utils.py")
SIDE = 0.05  # m, blocks_env.BLOCK_SIDE
CAM = P.Camera(500.0, 500.0, 320.0, 180.0, 640, 360)
EYE = np.eye(4)


def cube(x, y, z):
    """Return the 4x4 pose of an axis-aligned cube centred at (x, y, z)."""
    return P.pose_to_matrix([x, y, z, 1.0, 0.0, 0.0, 0.0])


def load_gemini_boxes():
    """Return golem_skills' gemini_boxes, compiled alone from its source with json and re, or None."""
    try:
        with open(PERCEPTION_UTILS) as f:
            tree = ast.parse(f.read())
    except OSError:
        return None
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("extract_json", "gemini_boxes")]
    if len(wanted) != 2:
        return None
    scope = {"json": json, "re": re}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), PERCEPTION_UTILS, "exec"), scope)
    return scope["gemini_boxes"]


class TestProjection(unittest.TestCase):
    """The visible mask and box of a cube."""

    def test_front_cube_box(self):
        """A cube 1 m ahead projects to the box its front face spans."""
        mask, box = P.visible_mask(CAM, EYE, {"a": cube(0, 0, 1.0)}, "a", SIDE)
        half_px = 500.0 * 0.025 / 0.975  # px, the front face's half width
        lo, hi = int(np.ceil(320 - half_px)), int(np.floor(320 + half_px)) + 1
        self.assertEqual(box, [lo, int(np.ceil(180 - half_px)), hi, int(np.floor(180 + half_px)) + 1])
        self.assertEqual(int(mask.sum()), (hi - lo) * (box[3] - box[1]))

    def test_partly_occluded(self):
        """A cube behind another keeps only the pixels the front one does not cover."""
        cubes = {"front": cube(0, 0, 1.0), "back": cube(0.03, 0, 1.5)}
        alone, _ = P.visible_mask(CAM, EYE, {"back": cubes["back"]}, "back", SIDE)
        mask, box = P.visible_mask(CAM, EYE, cubes, "back", SIDE)
        front, _ = P.visible_mask(CAM, EYE, cubes, "front", SIDE)
        self.assertGreater(int(mask.sum()), 0)
        self.assertLess(int(mask.sum()), int(alone.sum()))
        self.assertFalse(np.any(mask & front))
        self.assertTrue(np.all(alone & ~front == mask))

    def test_fully_occluded(self):
        """A cube wholly behind a nearer one is hidden."""
        cubes = {"front": cube(0, 0, 1.0), "back": cube(0, 0, 1.5)}
        self.assertEqual(P.visible_mask(CAM, EYE, cubes, "back", SIDE), (None, None))

    def test_stacked(self):
        """A cube stacked on another (up is -y) has its own pixels and none of the one below."""
        cubes = {"below": cube(0, 0, 1.0), "above": cube(0, -SIDE, 1.0)}
        above, abox = P.visible_mask(CAM, EYE, cubes, "above", SIDE)
        below, bbox = P.visible_mask(CAM, EYE, cubes, "below", SIDE)
        self.assertFalse(np.any(above & below))
        self.assertLessEqual(abox[3], bbox[1] + 1)
        alone, _ = P.visible_mask(CAM, EYE, {"below": cubes["below"]}, "below", SIDE)
        self.assertTrue(np.array_equal(alone, below))

    def test_behind_and_off_image(self):
        """A cube behind the camera or off the image gives nothing."""
        self.assertEqual(P.visible_mask(CAM, EYE, {"a": cube(0, 0, -1.0)}, "a", SIDE), (None, None))
        self.assertEqual(P.visible_mask(CAM, EYE, {"a": cube(5.0, 0, 1.0)}, "a", SIDE), (None, None))

    def test_rotated_camera(self):
        """A camera-from-world transform moves the cube in the image as expected."""
        T_world_cam = P.pose_to_matrix([0.1, 0, 0, 1, 0, 0, 0])  # camera 0.1 m to +x
        _, box = P.visible_mask(CAM, P.invert(T_world_cam), {"a": cube(0, 0, 1.0)}, "a", SIDE)
        centre = (box[0] + box[2] - 1) / 2.0
        self.assertAlmostEqual(centre, 320 - 500 * 0.1 / 1.0, delta=1.5)

    def test_straddling_image_plane(self):
        """A cube partly behind the camera shows the pixels whose rays hit its front part, nothing else."""
        mask, box = P.visible_mask(CAM, EYE, {"a": cube(0.0, 0.03, 0.01)}, "a", SIDE)
        self.assertIsNotNone(mask)
        # The rays that hit it point down (+y) at the part 0.005-0.055 m below and in front.
        rays = CAM.rays(0, 0, CAM.width, CAM.height)
        self.assertFalse(mask[0, :].any())  # the top row looks up, above the cube
        self.assertTrue(mask[-1, 320])
        self.assertTrue(np.array_equal(mask, np.isfinite(P.ray_box_depth(rays, cube(0.0, 0.03, 0.01), SIDE / 2))))

    def test_camera_inside_cube(self):
        """A camera inside a cube sees it on every pixel."""
        mask, box = P.visible_mask(CAM, EYE, {"a": cube(0, 0, 0.01)}, "a", SIDE)
        self.assertTrue(mask.all())
        self.assertEqual(box, [0, 0, 640, 360])

    def test_very_close(self):
        """A cube 2 cm ahead fills the image, and a cube behind it is hidden."""
        cubes = {"near": cube(0, 0, 0.05), "far": cube(0, 0, 0.3)}
        near, _ = P.visible_mask(CAM, EYE, cubes, "near", SIDE)
        self.assertGreater(near.mean(), 0.5)
        self.assertEqual(P.visible_mask(CAM, EYE, cubes, "far", SIDE), (None, None))

    def test_fully_in_image(self):
        """A cube in front and inside the image is fully in it; one past the edge or behind is not."""
        self.assertTrue(P.fully_in_image(CAM, EYE, cube(0, 0, 1.0), SIDE))
        self.assertFalse(P.fully_in_image(CAM, EYE, cube(0.64, 0, 1.0), SIDE))
        self.assertFalse(P.fully_in_image(CAM, EYE, cube(0, 0, 0.01), SIDE))
        self.assertEqual(P.centre_pixel(CAM, EYE, cube(0, 0, 1.0)), (320.0, 180.0))
        self.assertIsNone(P.centre_pixel(CAM, EYE, cube(0, 0, -1.0)))

    def test_pose_round_trip(self):
        """pose_to_matrix and matrix_to_pose invert each other."""
        q = np.array([0.9, 0.1, -0.3, 0.2])
        q /= np.linalg.norm(q)
        pose = [0.1, 0.2, 0.3] + list(q)
        self.assertTrue(np.allclose(P.matrix_to_pose(P.pose_to_matrix(pose)), pose))


class TestSelfCheckVerdict(unittest.TestCase):
    """The start-up frame check's verdict."""

    def test_occluded_cube_passes(self):
        """One cube behind the grippers (its mask on no cube's colour) does not fail the check."""
        f = {"block_red": (0.13, 0.0), "block_green": (0.89, 0.0), "block_blue": (0.85, 0.0)}
        passed, matched, occluded, misplaced = P.self_check_verdict(f)
        self.assertTrue(passed)
        self.assertEqual(occluded, ["block_red"])

    def test_wrong_convention_fails(self):
        """Masks off every cube's colour fail; a mask on another cube's colour fails."""
        self.assertFalse(P.self_check_verdict({"block_red": (0.0, 0.0), "block_green": (0.1, 0.0)})[0])
        f = {"block_red": (0.9, 0.0), "block_green": (0.9, 0.0), "block_blue": (0.0, 0.7)}
        passed, _, _, misplaced = P.self_check_verdict(f)
        self.assertFalse(passed)
        self.assertEqual(misplaced, ["block_blue"])

    def test_all_but_one_occluded(self):
        """The hands hiding two of three cubes at start-up still pass on the one that matches."""
        f = {"block_yellow": (0.04, 0.0), "block_orange": (1.0, 0.0), "block_purple": (0.32, 0.01)}
        passed, matched, occluded, _ = P.self_check_verdict(f)
        self.assertTrue(passed)
        self.assertEqual(occluded, ["block_purple", "block_yellow"])

    def test_one_in_view(self):
        """With one cube in view, its match suffices."""
        self.assertTrue(P.self_check_verdict({"block_red": (0.8, 0.0)})[0])
        self.assertFalse(P.self_check_verdict({"block_red": (0.1, 0.0)})[0])


class TestColourGate(unittest.TestCase):
    """The colour gate on rendered sim images (testdata/, crops of the stand-in's overlays)."""

    def load(self, name):
        """Return testdata/<name> as an RGB uint8 array, or skip without PIL."""
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("PIL is needed to read the test images")
        return np.asarray(Image.open(os.path.join(HERE, "testdata", name)).convert("RGB"))

    def test_lit_top_face(self):
        """A purple top face lit from above (saturation about 0.5) passes; the fingers and table do not."""
        img = self.load("hand_lit_purple.png")  # a right-hand image: the block's top at rows 125-160
        gate = P.colour_gate(img, (0.55, 0.15, 0.70))
        self.assertGreater(gate[125:160, 35:65].mean(), 0.8)
        self.assertEqual(gate[:, 100:].sum(), 0)  # the black finger
        self.assertEqual(gate[200:, 40:100].sum(), 0)  # the table and the finger's dark edge

    def test_table_stays_out(self):
        """The table's tan passes no block's gate, the orange cube's included; orange and yellow cubes pass."""
        img = self.load("head_table_orange.png")  # a head image: table, yellow, orange, part of red
        table = img[0:40]
        for rgb in ((0.85, 0.10, 0.10), (0.10, 0.65, 0.20), (0.10, 0.25, 0.85), (0.95, 0.85, 0.10),
                    (0.95, 0.50, 0.05), (0.55, 0.15, 0.70)):
            self.assertEqual(P.colour_gate(table, rgb).sum(), 0, rgb)
        self.assertGreater(P.colour_gate(img, (0.95, 0.50, 0.05))[70:100, 235:260].mean(), 0.8)
        self.assertGreater(P.colour_gate(img, (0.95, 0.85, 0.10))[65:95, 125:148].mean(), 0.8)


class TestImageMoment(unittest.TestCase):
    """Each request is projected at its image's own moment."""

    def test_sample_at_the_stamp(self):
        """With the camera moved since the image, the sample at the image's stamp is used, not the latest."""
        samples = [(10.0 + 0.01 * i, P.pose_to_matrix([0.0, 0.0, 0.001 * i, 1, 0, 0, 0])) for i in range(500)]
        s = P.sample_near(samples, 11.0, 0.1)
        self.assertAlmostEqual(s[0], 11.0)
        self.assertNotEqual(s[0], samples[-1][0])
        self.assertIsNone(P.sample_near(samples, 20.0, 0.1))  # outside the buffer: refused
        self.assertIsNone(P.sample_near([], 11.0, 0.1))

    def test_moved_camera_changes_the_mask(self):
        """A camera 12 cm farther along the ray (the hand having climbed) sees the cube smaller: the mask must
        come from the image's moment, not the request's."""
        then = P.pose_to_matrix([0, 0, 0, 1, 0, 0, 0])
        now = P.pose_to_matrix([0, 0, -0.12, 1, 0, 0, 0])  # camera backed off 12 cm along its axis
        cube = {"a": P.pose_to_matrix([0, 0, 0.3, 1, 0, 0, 0])}
        m_then, _ = P.visible_mask(CAM, P.invert(then), cube, "a", SIDE)
        m_now, _ = P.visible_mask(CAM, P.invert(now), cube, "a", SIDE)
        self.assertGreater(m_then.sum(), 1.5 * m_now.sum())


class TestNames(unittest.TestCase):
    """Object names and prompts."""

    def test_bodies_for(self):
        """Colour names map to one body, generic names to all, the rest to None."""
        self.assertEqual(P.bodies_for("red block"), ["block_red"])
        self.assertEqual(P.bodies_for("the red cube"), ["block_red"])
        self.assertEqual(P.bodies_for("block_red"), ["block_red"])
        self.assertEqual(P.bodies_for("Purple Block"), ["block_purple"])
        self.assertEqual(P.bodies_for("block"), list(P.BODIES))
        self.assertIsNone(P.bodies_for("mug"))
        self.assertIsNone(P.bodies_for("red block on the green block"))

    def test_parse_prompt(self):
        """Both golem_skills locate prompts give their kind and object."""
        single = "Locate the red block so a segmentation model can be prompted with a bounding box. ..."
        multi = "Locate EVERY visible green block so a segmentation model can be prompted with ..."
        self.assertEqual(P.parse_prompt(single), ("single", "red block"))
        self.assertEqual(P.parse_prompt(multi), ("multi", "green block"))
        servo = "A robot gripper is about to pick up the blue block in this hand-camera image. Return ..."
        self.assertEqual(P.parse_prompt(servo), ("servo", "blue block"))
        self.assertIsNone(P.parse_prompt("Describe the scene"))


class TestGeminiReply(unittest.TestCase):
    """Gemini replies: box_2d is [y1, x1, y2, x2] in 0-1000, y first."""

    def boxes_back(self, text, w, h):
        """Read a reply with golem_skills' gemini_boxes when it compiles alone, else with a copy of it."""
        real = load_gemini_boxes()
        if real is not None:
            return real(text, w, h)
        out = []
        data = json.loads(text)
        for e in ([data] if isinstance(data, dict) and data else data or []):
            y1, x1, y2, x2 = e["box_2d"]
            out.append([x1 / 1000 * w, y1 / 1000 * h, x2 / 1000 * w, y2 / 1000 * h])
        return out

    def test_round_trip(self):
        """A pixel box survives encoding to a reply and gemini_boxes' decoding within a pixel."""
        box = [100, 50, 140, 90]
        back = self.boxes_back(P.gemini_reply([box], 640, 360, "red block"), 640, 360)
        self.assertEqual(len(back), 1)
        self.assertTrue(np.allclose(back[0], box, atol=0.7))

    def test_servo_reply(self):
        """The servo reply is one bare object that gemini_boxes reads as one box, and {} reads as none."""
        box = [100, 50, 140, 90]
        back = self.boxes_back(P.servo_reply(box, 424, 240), 424, 240)
        self.assertEqual(len(back), 1)
        self.assertTrue(np.allclose(back[0], box, atol=0.7))
        self.assertEqual(P.servo_reply(None, 424, 240), "{}")
        if load_gemini_boxes() is not None:
            self.assertEqual(load_gemini_boxes()("{}", 424, 240), [])

    def test_empty(self):
        """No boxes encode to [] and decode to none."""
        self.assertEqual(P.gemini_reply([], 640, 360, "x"), "[]")
        self.assertEqual(self.boxes_back("[]", 640, 360), [])

    def test_real_gemini_boxes_found(self):
        """golem_skills' gemini_boxes compiles from its source here, so the round trip tests the real reader."""
        if not os.path.exists(PERCEPTION_UTILS):
            self.skipTest("golem_skills not checked out")
        self.assertIsNotNone(load_gemini_boxes())


class TestPointing(unittest.TestCase):
    """Ground-truth pointing helpers for standin_perception's /gemini_point."""

    def test_is_table_spot_prompt(self):
        """Table-spot prompts are separated from block targets."""
        self.assertTrue(P.is_table_spot_prompt("an empty spot in the middle of the table"))
        self.assertTrue(P.is_table_spot_prompt("center of the table"))
        self.assertFalse(P.is_table_spot_prompt("blue block"))
        self.assertFalse(P.is_table_spot_prompt("red cube"))

    def test_top_face_pixel_projects_above_centre(self):
        """top_face_pixel projects the cube's +z/2 face, not its centre."""
        # Camera at world (0, 0, 1.5) looking straight down (-z world = +z cam, +x world = +x cam, -y world = +y cam)
        T_cam_world = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ])
        cube = P.pose_to_matrix([0.2, 0.0, 0.875, 1, 0, 0, 0])
        c = P.centre_pixel(CAM, T_cam_world, cube)
        top = P.top_face_pixel(CAM, T_cam_world, cube, SIDE)
        self.assertIsNotNone(top)
        # Top face is closer to the camera so its x offset from cx is slightly larger
        self.assertGreater(top[0], c[0])

    def test_empty_table_spots_avoids_blocks(self):
        """empty_table_spots returns visible table points clear of every resting block."""
        T_cam_world = np.array([
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.35],
            [0.0, 0.0, -1.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ])
        cubes = {
            "block_green": P.pose_to_matrix([0.27, 0.0, 0.875, 1, 0, 0, 0]),
            "block_orange": P.pose_to_matrix([0.37, 0.0, 0.875, 1, 0, 0, 0]),
        }
        spots = P.empty_table_spots(
            CAM, T_cam_world, cubes, 0.20, 0.85, SIDE, "an empty spot in the middle of the table")
        self.assertGreaterEqual(len(spots), 1)
        for u, v, lbl in spots:
            self.assertIn("table spot", lbl)
            self.assertGreaterEqual(u, 6.0)
            self.assertLessEqual(u, CAM.width - 7.0)
            self.assertGreaterEqual(v, 6.0)
            self.assertLessEqual(v, CAM.height - 7.0)


if __name__ == "__main__":
    unittest.main()
