"""Project the Blocks task's cubes into a pinhole camera, for the stand-in perception servers.

numpy only, so it imports on the host (test_projection.py) and in the ros container
(standin_perception.py). Frames: a pose is [x, y, z, qw, qx, qy, qz] (m, world), as
/sim/ground_truth publishes it; the camera frame is the optical convention (+z forward,
+x right, +y down), and pixel (u, v) is column u, row v, its centre at integer (u, v),
so a point projects to u = fx x / z + cx.

A cube's visible pixels are those whose ray through the pixel centre hits that cube
before any other cube (an exact ray/box slab test per pixel, nearest hit wins). Only
the cubes occlude: the robot's arm and gripper are dropped by standin_perception's
colour gate on the real image.
"""
import json
import re

import numpy as np

# The Blocks task's cube colours, in blocks_env.BLOCKS order; body "block_<colour>".
COLOURS = ("red", "green", "blue", "yellow", "orange", "purple")
BODIES = tuple(f"block_{c}" for c in COLOURS)
# Words that name a block without a colour: such a name matches all six.
GENERIC_WORDS = ("block", "blocks", "cube", "cubes")

# The prompts golem_skills sends to gemini_query: base.GEMINI_GRASP_PROMPT (one box),
# skills/grasp_detection.GEMINI_MULTI_GRASP_PROMPT (a box per instance) and
# skills/grasp_servo.GEMINI_SERVO_PROMPT (one box as a bare object, {} when not visible,
# on a hand-camera image); group 1 is {obj}.
SINGLE_PROMPT = re.compile(r"^Locate the (.+?) so a segmentation model", re.S)
MULTI_PROMPT = re.compile(r"^Locate EVERY visible (.+?) so a segmentation", re.S)
SERVO_PROMPT = re.compile(r"^A robot gripper is about to pick up the (.+?) in this hand-camera image", re.S)

# m, a ray nearer than this to the camera does not count as a hit.
NEAR = 1e-3


def quat_to_matrix(qw, qx, qy, qz):
    """Return the 3x3 rotation of a (w, x, y, z) quaternion, normalised first."""
    q = np.array([qw, qx, qy, qz], dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def pose_to_matrix(pose):
    """Return the 4x4 transform of a pose [x, y, z, qw, qx, qy, qz] (parent <- body)."""
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(*pose[3:7])
    T[:3, 3] = pose[:3]
    return T


def matrix_to_pose(T):
    """Return the pose [x, y, z, qw, qx, qy, qz] of a 4x4 rigid transform."""
    R = T[:3, :3]
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0
    y = np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0
    z = np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    return [float(v) for v in T[:3, 3]] + [float(w), float(x), float(y), float(z)]


def invert(T):
    """Return the inverse of a 4x4 rigid transform."""
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def tilt_deg(T):
    """Return the angle (deg) between a body's +z axis and the world's +z."""
    return float(np.degrees(np.arccos(np.clip(T[2, 2], -1.0, 1.0))))


def tilt_from_up_deg(T):
    """Return how far (deg) a cube is from resting on any face: its axis nearest world z vs world z."""
    return float(np.degrees(np.arccos(np.clip(np.max(np.abs(T[2, :3])), -1.0, 1.0))))


def yaw(T):
    """Return the yaw (rad) of a transform's x axis in the world's xy plane."""
    return float(np.arctan2(T[1, 0], T[0, 0]))


class Camera:
    """A pinhole camera: intrinsics in px and the image size."""

    def __init__(self, fx, fy, cx, cy, width, height):
        """Keep the intrinsics (px) and the image's width and height (px)."""
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.width, self.height = int(width), int(height)

    def rays(self, x0, y0, x1, y1):
        """Return the (h, w, 3) camera-frame ray directions (z = 1) of pixels [x0, x1) x [y0, y1)."""
        u, v = np.meshgrid(np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float))
        return np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u)], axis=-1)


def _cube_corners(half):
    """Return a cube's 8 corners (8, 4) in its own frame, homogeneous."""
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * half
    return np.hstack([s, np.ones((8, 1))])


def _region(cam, T_cam_cube, half):
    """Return the pixel region (x0, y0, x1, y1) that can hold the cube, or None when it cannot be seen.

    A cube wholly behind the camera, or projecting wholly off the image, gives None; one that
    straddles the image plane gives the whole image (the slab test still decides per pixel).
    """
    p = (T_cam_cube @ _cube_corners(half).T).T[:, :3]
    if np.all(p[:, 2] <= NEAR):
        return None
    if np.any(p[:, 2] <= NEAR):
        return 0, 0, cam.width, cam.height
    u = cam.fx * p[:, 0] / p[:, 2] + cam.cx
    v = cam.fy * p[:, 1] / p[:, 2] + cam.cy
    x0, x1 = int(np.floor(u.min())), int(np.ceil(u.max())) + 1
    y0, y1 = int(np.floor(v.min())), int(np.ceil(v.max())) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, cam.width), min(y1, cam.height)
    if x0 >= x1 or y0 >= y1:
        return None
    return x0, y0, x1, y1


def ray_box_depth(rays, T_cam_cube, half):
    """Return each ray's entry distance into the cube (ray parameter, z depth for z = 1 rays), inf on a miss.

    rays: (..., 3) directions from the camera origin, camera frame. Exact slab test in the
    cube's frame; a camera inside the cube counts its exit as the hit.
    """
    T = invert(T_cam_cube)  # cube <- camera
    o = T[:3, 3]
    d = rays @ T[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (-half - o) * inv
        t2 = (half - o) * inv
    # A ray parallel to a slab: inside it (any t) or outside (never).
    parallel = d == 0.0
    inside = np.abs(o) <= half
    lo = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
    hi = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
    t_in, t_out = lo.max(axis=-1), hi.min(axis=-1)
    t = np.where(t_in > NEAR, t_in, t_out)
    hit = (t_out >= t_in) & (t > NEAR)
    return np.where(hit, t, np.inf)


def visible_mask(cam, T_cam_world, cubes, name, side):
    """Return (mask, box) of cube `name`'s visible pixels; (None, None) when none are visible.

    cubes: {body: 4x4 world <- cube}; side: the cubes' side (m). mask is a bool (height,
    width) array; box is pixel [x1, y1, x2, y2], x2 and y2 one past the last visible pixel.
    Every cube in `cubes` occludes.
    """
    half = side / 2.0
    T_cam = {n: T_cam_world @ T for n, T in cubes.items()}
    region = _region(cam, T_cam[name], half)
    if region is None:
        return None, None
    x0, y0, x1, y1 = region
    rays = cam.rays(x0, y0, x1, y1)
    own = ray_box_depth(rays, T_cam[name], half)
    nearest_other = np.full(own.shape, np.inf)
    for n, T in T_cam.items():
        if n != name:
            nearest_other = np.minimum(nearest_other, ray_box_depth(rays, T, half))
    sub = np.isfinite(own) & (own < nearest_other)
    if not sub.any():
        return None, None
    mask = np.zeros((cam.height, cam.width), dtype=bool)
    mask[y0:y1, x0:x1] = sub
    return mask, mask_box(mask)


def mask_box(mask):
    """Return the pixel box [x1, y1, x2, y2] of a bool mask's true pixels (x2, y2 exclusive), or None."""
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    if not rows.any():
        return None
    y = np.flatnonzero(rows)
    x = np.flatnonzero(cols)
    return [int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1]


def bodies_for(name, bodies=BODIES):
    """Return the cube bodies an object name means: one, all (a generic name) or None (no match).

    "red block", "the red cube" and "block_red" mean ["block_red"]; "block" or "cubes"
    means every body; a name with two colours, or with neither a colour nor a block
    word, means None.
    """
    text = (name or "").strip().lower()
    if text in bodies:
        return [text]
    words = re.findall(r"[a-z]+", text.replace("_", " "))
    colours = [c for c in COLOURS if c in words and f"block_{c}" in bodies]
    if len(set(colours)) == 1:
        return [f"block_{colours[0]}"]
    if colours:
        return None
    if any(w in GENERIC_WORDS for w in words):
        return list(bodies)
    return None


def parse_prompt(prompt):
    """Return ("single" | "multi" | "servo", object name) for a golem_skills locate prompt, or None."""
    for kind, pattern in (("multi", MULTI_PROMPT), ("single", SINGLE_PROMPT), ("servo", SERVO_PROMPT)):
        m = pattern.match((prompt or "").strip())
        if m:
            return kind, m.group(1).strip()
    return None


def box_2d(box, width, height):
    """Return pixel box [x1, y1, x2, y2] as Gemini's box_2d [y1, x1, y2, x2], integers 0-1000."""
    def norm(v, size):
        """Return pixel coordinate v as an integer 0-1000 of size."""
        return int(np.clip(round(v / size * 1000.0), 0, 1000))
    x1, y1, x2, y2 = box
    return [norm(y1, height), norm(x1, width), norm(y2, height), norm(x2, width)]


def servo_reply(box, width, height):
    """Return the servo prompt's reply: one bare {"box_2d": ...} object, "{}" for no box."""
    return json.dumps({} if box is None else {"box_2d": box_2d(box, width, height)})


def gemini_reply(boxes, width, height, label):
    """Return the Gemini reply text for pixel boxes [x1, y1, x2, y2]: box_2d [y1, x1, y2, x2] in 0-1000.

    The convention perception_utils.gemini_boxes reads: y first, normalised to 0-1000 of
    the image's height (y) and width (x), integers. No boxes give "[]".
    """
    return json.dumps([{"box_2d": box_2d(b, width, height), "label": label, "score": 0.99} for b in boxes])


def fully_in_image(cam, T_cam_world, T_world_cube, side):
    """Return whether all 8 corners of a cube are in front of the camera and inside its image."""
    p = (T_cam_world @ T_world_cube @ _cube_corners(side / 2.0).T).T[:, :3]
    if np.any(p[:, 2] <= NEAR):
        return False
    u = cam.fx * p[:, 0] / p[:, 2] + cam.cx
    v = cam.fy * p[:, 1] / p[:, 2] + cam.cy
    return bool(np.all((u >= -0.5) & (u <= cam.width - 0.5) & (v >= -0.5) & (v <= cam.height - 0.5)))


def centre_pixel(cam, T_cam_world, T_world_cube):
    """Return a cube centre's pixel (u, v), or None when it is behind the camera."""
    c = (T_cam_world @ T_world_cube)[:3, 3]
    if c[2] <= NEAR:
        return None
    return float(cam.fx * c[0] / c[2] + cam.cx), float(cam.fy * c[1] / c[2] + cam.cy)


def world_pixel(cam, T_cam_world, point_world):
    """Return a world 3-D point's pixel (u, v), or None when it is behind the camera."""
    p = np.asarray(point_world, dtype=float)
    c = T_cam_world[:3, :3] @ p + T_cam_world[:3, 3]
    if c[2] <= NEAR:
        return None
    return float(cam.fx * c[0] / c[2] + cam.cx), float(cam.fy * c[1] / c[2] + cam.cy)


def top_face_pixel(cam, T_cam_world, T_world_cube, side):
    """Return a cube's top-face centre pixel (u, v), or None when outside the image."""
    top = T_world_cube[:3, 3] + np.array([0.0, 0.0, side / 2.0])
    px = world_pixel(cam, T_cam_world, top)
    if px is None:
        return None
    u, v = px
    if not (0.0 <= u < cam.width and 0.0 <= v < cam.height):
        return None
    return u, v


TABLE_SPOT_WORDS = ("table", "empty", "spot", "surface", "space", "area", "middle", "center", "centre")


def is_table_spot_prompt(prompt):
    """Return whether a pointing prompt asks for an open table spot rather than a block."""
    words = set(re.findall(r"[a-z]+", (prompt or "").lower()))
    return bool(words & set(TABLE_SPOT_WORDS))


def empty_table_spots(cam, T_cam_world, cubes, table_near_x, table_z, side, prompt="",
                      clearance=0.085, max_spots=3, edge_margin_px=4):
    """Return up to `max_spots` clear table-top spots [(u, v, label)] visible in `cam`.

    Samples a grid over the reachable front/middle table top, drops any spot within
    `clearance` m (horizontal) of any resting block or outside `cam` (with
    `edge_margin_px` border), and ranks by closeness to the region implied by `prompt`.
    """
    words = set(re.findall(r"[a-z]+", (prompt or "").lower()))
    if "left" in words and "right" not in words and not (words & {"middle", "center", "centre"}):
        goal_xy = np.array([table_near_x + 0.10, 0.14])
    elif "right" in words and "left" not in words and not (words & {"middle", "center", "centre"}):
        goal_xy = np.array([table_near_x + 0.10, -0.14])
    else:
        goal_xy = np.array([table_near_x + 0.10, 0.0])

    # Blocks resting on or near the table obstruct spots; a block held high does not.
    obstacles = [T[:2, 3] for T in cubes.values() if T[2, 3] < table_z + 0.15]
    xs = np.arange(table_near_x + 0.06, table_near_x + 0.145, 0.01)
    ys = np.arange(-0.22, 0.225, 0.01)
    cands = []
    for x in xs:
        for y in ys:
            xy = np.array([x, y])
            if any(np.linalg.norm(xy - obs) < clearance for obs in obstacles):
                continue
            px = world_pixel(cam, T_cam_world, (x, y, table_z))
            if px is None:
                continue
            u, v = px
            if not (edge_margin_px <= u <= cam.width - 1 - edge_margin_px
                    and edge_margin_px <= v <= cam.height - 1 - edge_margin_px):
                continue
            dist = float(np.linalg.norm(xy - goal_xy))
            cands.append((dist, x, y, u, v))
    cands.sort(key=lambda item: item[0])
    chosen = []
    chosen_xy = []
    for _, x, y, u, v in cands:
        xy = np.array([x, y])
        if any(np.linalg.norm(xy - prev) < 0.06 for prev in chosen_xy):
            continue
        chosen_xy.append(xy)
        chosen.append((u, v, f"table spot ({x:.2f}, {y:+.2f})"))
        if len(chosen) >= max_spots:
            break
    return chosen


def self_check_verdict(fractions, own_min=0.5, other_max=0.3, need=2):
    """Judge a frame-convention check: return (passed, matched, occluded, misplaced) block lists.

    fractions: {block: (own, other)}, for each block in view, the fractions of its projected
    pixels in its own colour and in the most frequent other block colour. A block matches
    with own >= own_min; it is misplaced when other >= other_max (its mask sits on another
    block: a wrong convention or TF); otherwise it is occluded (by the robot's grey or
    black gripper or arm, or anything without a block's colour). The check passes with no
    misplaced block and at least min(need, blocks not occluded) matches, and at least one
    match: a wrong convention puts no mask on its own colour, while the hands at start-up
    may hide all but one block (and the arms do not move before the check passes).
    """
    matched = sorted(b for b, (own, _) in fractions.items() if own >= own_min)
    misplaced = sorted(b for b, (own, other) in fractions.items() if own < own_min and other >= other_max)
    occluded = sorted(set(fractions) - set(matched) - set(misplaced))
    passed = not misplaced and len(matched) >= max(1, min(need, len(fractions) - len(occluded)))
    return passed, matched, occluded, misplaced


# The table top's colour, blocks_env.TABLE_RGBA: its hue (about 32 deg, the orange cube's) at
# saturation about 0.45 under the sim's light.
TABLE_RGB = (0.72, 0.56, 0.38)


def rgb_to_hsv(rgb):
    """Return (hue deg 0-360, saturation 0-1, value 0-1) arrays of an (..., 3) RGB array in 0-1."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = np.max(rgb, axis=-1), np.min(rgb, axis=-1)
    d = mx - mn
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(mx > 0, d / mx, 0.0)
        h = np.where(mx == r, (g - b) / d % 6.0, np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0))
    h = np.where(d > 0, h * 60.0, 0.0)
    return h, s, mx


def hue_distance(a, b):
    """Return the angular distance (deg) between hues a and b."""
    return np.abs((np.asarray(a) - b + 180.0) % 360.0 - 180.0)


def colour_gate(rgb_u8, block_rgb, hue_tol=15.0, sat_floor=0.3, near_table_floor=0.6, min_value=0.15):
    """Return the bool image of pixels in a block's colour: its hue within hue_tol and saturated enough.

    A lit face seen from above loses saturation (a purple top face reads about 0.5), so the
    floor is sat_floor; but a block whose hue band takes in the table's hue (the orange one)
    keeps near_table_floor, which the table (about 0.45) stays under. The robot's grey and
    black parts have no saturation and fail either floor; near-black pixels (value under
    min_value), whose hue and saturation are noise, fail too.
    """
    h, s, v = rgb_to_hsv(np.asarray(rgb_u8, float) / 255.0)
    block_hue = rgb_to_hsv(np.asarray(block_rgb, float))[0]
    table_hue = rgb_to_hsv(np.asarray(TABLE_RGB, float))[0]
    floor = near_table_floor if hue_distance(block_hue, table_hue) <= hue_tol else sat_floor
    return (hue_distance(h, block_hue) <= hue_tol) & (s >= floor) & (v >= min_value)


def sample_near(samples, t, max_skew):
    """Return the (t, ...) sample nearest time t, or None when none is within max_skew (s).

    The stand-in projects each request with the ground truth of the request image's own
    stamp (a detector sees only the image), never the latest sample.
    """
    if not samples:
        return None
    best = min(samples, key=lambda x: abs(x[0] - t))
    return best if abs(best[0] - t) <= max_skew else None
