"""Test what the looks' consumers make of a pitched hand camera's view of a cube."""

import math

import numpy as np
import pytest

from golem_skills.grasp_synthesis.common import top_footprint
from golem_skills.look_aim import aimed_poses, sweep_steps
from golem_skills.perception_utils import quat_to_rot
from golem_skills.robots import H12
from golem_skills.skills.grasp import held_object_bottom
from golem_skills.skills.place import top_face_centre

K = [230.918, 0.0, 127.5, 0.0, 230.918, 127.5, 0.0, 0.0, 1.0]
SIZE = (256, 256)
T_PINCH_CAM = np.eye(4)
T_PINCH_CAM[:3, :3] = quat_to_rot(0.7071068, 0.0, 0.7071068, 0.0)
T_PINCH_CAM[:3, 3] = (-0.103, 0.0, -0.004)
CAMS = {arm: (T_PINCH_CAM, K, SIZE) for arm in ('left', 'right')}
HALF = 0.025
# the finger links hide u below this and above FAR_U (px)
NEAR_U, FAR_U = 130, 220


def view(pose, centre, support_z, turn_deg=0.0):
    """
    Return (object cloud, scene cloud) a hand camera at pinch `pose` sees of a cube on a table.

    Ray-cast through every pixel the fingers leave visible: a ray hits the cube
    (`centre`, half side HALF, turned `turn_deg` about the vertical) or the table at
    `support_z`. Pelvis frame, m; the depth noise is left out.
    """
    R = quat_to_rot(*pose[3:])
    R_cam = R @ T_PINCH_CAM[:3, :3]
    cam = np.asarray(pose[:3]) + R @ T_PINCH_CAM[:3, 3]
    t = math.radians(turn_deg)
    Rb = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    obj, scene = [], []
    for u in range(NEAR_U, FAR_U):
        for v in range(SIZE[1]):
            d = R_cam @ np.array([(u - K[2]) / K[0], (v - K[5]) / K[4], 1.0])
            o, dl = Rb.T @ (cam - centre), Rb.T @ d
            lo, hi = 0.0, np.inf
            for i in range(3):
                a, b = (-HALF - o[i]) / dl[i], (HALF - o[i]) / dl[i]
                lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
            if lo <= hi:
                p = cam + lo * d
                obj.append(p)
                scene.append(p)
            elif d[2] < 0:
                scene.append(cam + d * (support_z - cam[2]) / d[2])
    return np.array(obj), np.array(scene)


def poses_at(centre, support_z):
    """Return the sweep's and the aimed look's poses that frame the cube at `centre` whole."""
    from golem_skills.look_aim import cube_box
    out = [p for step in sweep_steps(H12.look_sweep_designs, support_z, HALF, CAMS)
           for p in step.values()
           if cube_box(centre, HALF, p, T_PINCH_CAM, K, SIZE, 0.16)[1]]
    return out + [p for _, p, _ in aimed_poses(centre, HALF, H12.look_aim_ladder, CAMS, 0.16)]


@pytest.mark.parametrize('turn', [0.0, 20.0, -35.0])
def test_a_pitched_view_gives_the_top_face_footprint_and_bottom(turn):
    """
    From every pitched look pose, the top-face centre, footprint and bottom come out right.

    A pitched camera sees the top face and the side faces toward it; those lie within
    the top face's footprint, so place.top_face_centre lands within 8 mm of the true
    centre, the footprint's sides within 6 mm of 5 cm, and the bottom on the table.
    """
    support_z = -0.132
    centre = np.array([0.45, -0.18, support_z + HALF])
    poses = poses_at(centre, support_z)
    assert len(poses) >= 2
    for pose in poses:
        obj, scene = view(pose, centre, support_z, turn)
        assert len(obj) > 300
        top = top_face_centre(obj)
        assert np.hypot(*(top[:2] - centre[:2])) < 0.008
        assert top[2] == pytest.approx(centre[2] + HALF, abs=0.004)
        fp, why = top_footprint(obj)
        assert why is None
        assert sorted((fp.size_u, fp.size_v)) == pytest.approx([0.05, 0.05], abs=0.006)
        bottom = held_object_bottom(obj, scene)
        assert bottom is not None and bottom[2] == pytest.approx(support_z, abs=0.003)
