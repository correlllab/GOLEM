#!/usr/bin/env python3
"""
Write config/arm_guard_spheres.yaml: spheres over the H1-2's forearms and grippers, and over what they may touch.

    python3 scripts/cover_links.py <CL_Assets>/mujoco_assets/h1_2_magpie.xml config/arm_guard_spheres.yaml

Run it on a host with mujoco, numpy and scipy when those meshes change. The spheres of a link hold its whole surface:
each is centred inside the mesh, or on it, with its distance to the surface plus REACH_M as radius, and the one that
covers the most of what is left is taken next. It prints how far the spheres reach outside each mesh.
"""

import os
import sys

import mujoco
import numpy as np
from scipy.spatial import cKDTree

REACH_M = 0.020       # m a sphere may reach past the surface: less takes many more spheres
SAMPLE_M = 0.003      # m between the surface's samples
GRID_M = 0.008        # m between the candidate centres
TORSO_GRID_M = 0.012  # m, the same for the torso, the largest mesh
UNCOVERED = 0.0005    # share of the samples of the forearms and the lower body that may stay outside every sphere
FOREARMS = [f"{side}_{part}_link" for side in ("left", "right")
            for part in ("elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
LOWER_BODY = ["pelvis"] + [f"{side}_hip_{axis}_link" for side in ("left", "right") for axis in ("yaw", "pitch", "roll")]
# the torso with the head on it, and the upper arms, for the other arm's forearm: no sample may stay outside
UPPER_BODY = ["torso_link"] + [f"{side}_shoulder_{axis}_link" for side in ("left", "right")
                               for axis in ("pitch", "roll", "yaw")]
CRANKS = (-0.04, 0.5, 1.0, 1.5)   # rad, the gripper from open to closed: a parallelogram, its fingers keep their heading
HEADER = """\
# The spheres the arm guard (arm_guard.py) checks the forearms and grippers with, against the torso with the head, the
# other arm, the pelvis, the hips and the thighs: per URDF link, [x, y, z, radius] in m, link frame. Made by
# scripts/cover_links.py from the meshes, the gripper from open to closed. They hold the whole surface and overestimate:
# on 306 recorded poses within 0.15 m of the lower body the real gap was 16 to 36 mm wider than theirs, which
# arm_guard.LOWER_MARGIN_M takes into account.
"""


def sample_mesh(model, geom: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Return points spread over a mesh geom's surface and their outward normals, geom frame."""
    mesh = model.geom_dataid[geom]
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]]
    a, b, c = (vertices[corner] for corner in model.mesh_face[model.mesh_faceadr[mesh]:][:model.mesh_facenum[mesh]].T)
    normals = np.cross(b - a, c - a)
    areas = np.linalg.norm(normals, axis=1) / 2
    face = rng.choice(len(areas), int(areas.sum() / SAMPLE_M ** 2) + 1, p=areas / areas.sum())
    u = rng.random((len(face), 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    points = a[face] + u[:, :1] * (b - a)[face] + u[:, 1:] * (c - a)[face]
    return points, normals[face] / (2 * areas[face, None] + 1e-12)


def owner(model, body: int) -> str:
    """Return the covered link a body belongs to: itself, or the wrist a gripper part hangs from; '' for none."""
    while body > 0:
        name = model.body(body).name
        if name in FOREARMS + LOWER_BODY + UPPER_BODY:
            return name
        body = model.body_parentid[body]
    return ""


def link_surface(model, data, link: str, rng) -> tuple[np.ndarray, np.ndarray, int]:
    """Return a link's surface points and normals in its frame, and how many gripper poses they join."""
    base, points, normals = model.body(link).id, [], []
    cranks = CRANKS if "wrist_yaw" in link else (0.0,)
    for crank in cranks:
        data.qpos[:] = model.qpos0
        for joint in range(model.njnt):
            name = model.joint(joint).name
            if "hinge_" in name:
                sign = (1 if "left_hinge" in name else -1) * (-1 if name.endswith("2") else 1)
                data.qpos[model.jnt_qposadr[joint]] = sign * crank
        mujoco.mj_kinematics(model, data)
        turn, origin, seen = data.xmat[base].reshape(3, 3), data.xpos[base], set()
        for geom in range(model.ngeom):
            body, key = model.geom_bodyid[geom], (model.geom_bodyid[geom], model.geom_dataid[geom])
            # a finger or gripper part belongs to its wrist; every other body only to itself
            own = model.body(body).name == link or ("wrist_yaw" in link and owner(model, body) == link)
            # the model's collision hulls reach past the meshes they stand for
            hull = model.geom(geom).name.startswith("col_")
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or not own or hull or key in seen:
                continue
            seen.add(key)
            p, n = sample_mesh(model, geom, rng)
            rotation = data.geom_xmat[geom].reshape(3, 3)
            points.append((p @ rotation.T + data.geom_xpos[geom] - origin) @ turn)
            normals.append(n @ rotation.T @ turn)
    if not points:
        raise ValueError(f"{link} has no mesh that is not a collision shape")
    return np.vstack(points), np.vstack(normals), len(cranks)


def inside(grid: np.ndarray, points: np.ndarray, normals: np.ndarray, poses: int) -> np.ndarray:
    """Return which grid points a surface encloses, by its winding number: it holds for a mesh with holes too."""
    winding = np.empty(len(grid))
    for start in range(0, len(grid), 400):
        ray = points[None] - grid[start:start + 400, None]
        distance = np.maximum((ray ** 2).sum(-1), 1e-6) ** 1.5
        winding[start:start + 400] = ((ray * normals[None]).sum(-1) / distance).sum(1) * SAMPLE_M ** 2 / (4 * np.pi)
    return winding / poses > 0.5


def cover(points: np.ndarray, normals: np.ndarray, poses: int, rng, grid_m: float, uncovered: float) -> np.ndarray:
    """Return the spheres (n, 4; x y z r) that hold the surface's points, but for the share uncovered of them.

    grid_m: m between the candidate centres.
    """
    tree = cKDTree(points)
    axes = [np.arange(low, high + grid_m, grid_m) for low, high in zip(points.min(0), points.max(0))]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    grid = grid[inside(grid, points, normals, poses)]
    on = points[rng.choice(len(points), min(3000, len(points)), replace=False)]
    centres = np.vstack([grid, on])
    radii = np.concatenate([tree.query(grid)[0] if len(grid) else np.empty(0), np.zeros(len(on))]) + REACH_M
    held = [np.array(rows, dtype=int) for rows in tree.query_ball_point(centres, radii - 1e-6)]
    left, spheres = np.ones(len(points), bool), []
    while left.mean() > uncovered:
        best = int(np.argmax([left[rows].sum() for rows in held]))
        if not left[held[best]].any():
            break
        spheres.append([*centres[best], radii[best]])
        left[held[best]] = False
    return np.array(spheres)


def main() -> None:
    """Cover every link and write the file."""
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model = mujoco.MjModel.from_xml_path(os.path.abspath(sys.argv[1]))
    data, rng, lines = mujoco.MjData(model), np.random.default_rng(0), [HEADER.rstrip("\n")]
    for link in FOREARMS + LOWER_BODY + UPPER_BODY:
        points, normals, poses = link_surface(model, data, link, rng)
        spheres = cover(points, normals, poses, rng, TORSO_GRID_M if link == "torso_link" else GRID_M,
                        0.0 if link in UPPER_BODY else UNCOVERED)
        directions = rng.normal(size=(200, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        shells = (spheres[:, None, :3] + spheres[:, None, 3:] * directions[None]).reshape(-1, 3)
        reach = cKDTree(points).query(shells)[0].max()
        print(f"{link}: {len(spheres)} spheres, at most {1e3 * reach:.0f} mm from the surface")
        lines += [f"{link}:"] + ["  - [" + ", ".join(f"{value:.4f}" for value in sphere) + "]" for sphere in spheres]
    with open(sys.argv[2], "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
