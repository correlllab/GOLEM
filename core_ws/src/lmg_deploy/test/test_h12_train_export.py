"""The shipped policy (policies/h12) when it is an h12_train export (Locomanipulation_game's
scripts/export_for_evals.py --lmg-deploy-dir): MarlController on it reproduces the training-side actions.

Such an export's legs.pt and arms.pt each hold both of the run's actors and their 10-frame proprio history; the
arms' action is the torso's, then the 14 arm joints' (export.yaml torso_action_scale), and arm_ik passes it through,
so every target is default + scale * action. test/data/supermimic_rollout.npz is one episode's first steps of a
noise-free rollout in the training sim: the torso IMU quaternion and gyro, the encoders, both commands (the arms'
as tool frames: position, then the first two rotation columns row-major) and the training-side actions.
"""
import os

import numpy as np
import pytest
import yaml

from lmg_deploy.controller import NUM_JOINTS, MarlController, Mode, RobotState
from lmg_deploy.kinematics import ArmKinematics
from lmg_deploy.networks import load_network
from lmg_deploy.rotations import quat_unique
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY = os.path.join(HERE, "..", "policies", "h12")
URDF = os.environ.get(
    "H12_URDF", os.path.join(HERE, "..", "..", "..", "..", "CL_Assets", "ros_assets", "h1_2_magpie.urdf"))


def _config() -> dict:
    """Return the policy's deploy config as the node builds it: h12.yaml, then export.yaml over it."""
    with open(os.path.join(POLICY, "h12.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(POLICY, "export.yaml")) as f:
        cfg.update(yaml.safe_load(f))
    return cfg


@pytest.fixture(scope="module")
def controller() -> MarlController:
    """Return a controller on the shipped policy; skipped when it is not an h12_train export or has no URDF."""
    cfg = _config()
    if (cfg.get("source") or {}).get("trainer") != "h12_train":
        pytest.skip("policies/h12 is not an h12_train export")
    if not os.path.isfile(URDF):
        pytest.skip(f"no URDF at {URDF} (set H12_URDF)")
    names = cfg["joint_names"]
    kin = ArmKinematics(URDF, joint_names=names, ee_frames=cfg["arms"]["ee_frames"],
                        arm_joint_names=[names[13:20], names[20:]], extra_frames=[cfg["slam_frame"], "imu_link"])
    nets = [load_network(os.path.join(POLICY, cfg[a]["policy"]), cfg[a]["num_obs"], cfg[a]["num_actions"])
            for a in ("legs", "arms")]
    return MarlController(cfg, kin, *nets)


def _wrist_poses(tool: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Return (2, 7) wrist poses (xyz, wxyz) for an arms' tool-frame command (18)."""
    out = []
    for t in tool.reshape(2, 9):
        cols = t[3:].reshape(3, 2)
        rot = np.column_stack([cols[:, 0], cols[:, 1], np.cross(cols[:, 0], cols[:, 1])])
        x, y, z, w = Rotation.from_matrix(rot).as_quat()
        out.append(np.concatenate([t[:3] - rot @ offset, quat_unique(np.array([w, x, y, z]))]))
    return np.stack(out)


def test_targets_match_the_training_side_reference(controller):
    """Replaying the recorded readings and commands gives default + scale * the reference's actions, torso included."""
    rec = dict(np.load(os.path.join(HERE, "data", "supermimic_rollout.npz")))
    cfg = controller.cfg
    offset = np.array(cfg["source"]["tool_frame_offset_m"])
    scale = np.concatenate([cfg["leg_action_scales"], [cfg["torso_action_scale"]], cfg["arm_residual_scales"]])
    controller.reset(None)
    controller.mode = Mode.ARM
    for t in range(rec["actions"].shape[0]):
        controller.set_velocity_command(rec["vel_cmd"][t])
        controller.believed = _wrist_poses(rec["ee_cmd"][t], offset)
        state = RobotState(q=rec["q"][t], dq=rec["dq"][t], quat=rec["imu_quat"][t], gyro=rec["gyro"][t], acc=np.zeros(3))
        cmd = controller.step(state)
        expected = np.clip(controller.default + scale * rec["actions"][t], controller.lower, controller.upper)
        assert np.allclose(cmd.q, expected, atol=2e-4), (t, np.abs(cmd.q - expected).max())
    assert cmd.q[12] != controller.default[12]   # the torso is driven


def test_the_arms_action_is_the_torso_then_the_arm_joints(controller):
    """The arms' actor returns 15 actions, and what the arms observe as their last action is as wide."""
    assert controller.torso_scale is not None
    assert controller.arms_last.shape == (15,)
