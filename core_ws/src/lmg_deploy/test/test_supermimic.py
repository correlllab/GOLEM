"""Unit tests of supermimic.SuperMimicController on the shipped policy (policies/h12), without ROS.

test/data/supermimic_rollout.npz is one episode's first steps from the deploy_parity.npz that h12_train's
scripts/export.py wrote with that policy (a noise-free rollout in the training sim): the torso IMU quaternion and
gyro, the encoders, both commands and the training-side actions.
"""
import os

import numpy as np
import pytest
import yaml

from lmg_deploy.controller import NUM_JOINTS, RobotState
from lmg_deploy.kinematics import ArmKinematics
from lmg_deploy.supermimic import EE_FRAMES, SuperMimicController, quat_to_matrix, tool_command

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
def controller() -> SuperMimicController:
    """Return a controller on the shipped policy; skipped when it is not a SuperMimic export or has no URDF."""
    cfg = _config()
    if cfg.get("controller") != "supermimic":
        pytest.skip("policies/h12 is not a SuperMimic export")
    if not os.path.isfile(URDF):
        pytest.skip(f"no URDF at {URDF} (set H12_URDF)")
    names = cfg["joint_names"]
    kin = ArmKinematics(URDF, joint_names=names, ee_frames=EE_FRAMES,
                        arm_joint_names=[names[13:20], names[20:]], extra_frames=[cfg["imu_frame"]])
    return SuperMimicController(cfg, kin, POLICY)


def _state(rec: dict, t: int) -> RobotState:
    """Return the recording's state at step t."""
    return RobotState(q=rec["q"][t], dq=rec["dq"][t], quat=rec["imu_quat"][t], gyro=rec["gyro"][t], acc=np.zeros(3))


def test_actions_match_the_training_side_reference(controller):
    """Replaying the recorded readings and commands gives the reference's actions and targets."""
    rec = dict(np.load(os.path.join(HERE, "data", "supermimic_rollout.npz")))
    controller.reset(None)
    worst = 0.0
    for t in range(rec["actions"].shape[0]):
        controller.cmd_vel = rec["vel_cmd"][t]
        controller.arm_command = lambda t=t: rec["ee_cmd"][t]
        cmd = controller.step(_state(rec, t))
        worst = max(worst, float(np.abs(controller.last_action - rec["actions"][t]).max()))
        expected = np.clip(controller.default + controller.scale * rec["actions"][t], controller.lower, controller.upper)
        assert np.allclose(cmd.q, expected, atol=1e-4)
    del controller.arm_command
    assert worst < 1e-4, worst


def test_history_starts_as_copies_of_the_first_frame(controller):
    """After a reset the history is history_length copies of the first frame, whose last action is zero."""
    rec = dict(np.load(os.path.join(HERE, "data", "supermimic_rollout.npz")))
    controller.reset(None)
    controller.step(_state(rec, 0))
    assert controller.history.shape == (controller.history_length, 87)
    assert np.allclose(controller.history, controller.history[0])
    assert np.allclose(controller.history[0, -NUM_JOINTS:], 0.0)
    controller.step(_state(rec, 1))
    assert not np.allclose(controller.history[-1, -NUM_JOINTS:], 0.0)   # the new frame carries the last action


def test_targets_stay_inside_the_target_limits(controller):
    """A state far from the default pose still gives targets inside export.yaml's target_limits."""
    controller.reset(None)
    state = RobotState(q=controller.default + 1.0, dq=np.full(NUM_JOINTS, 5.0), quat=np.array([0.7, 0.7, 0.1, 0.1]),
                       gyro=np.full(3, 4.0), acc=np.zeros(3))
    cmd = controller.step(state)
    assert np.all(cmd.q >= controller.lower) and np.all(cmd.q <= controller.upper)
    assert np.allclose(cmd.kp, controller.kp) and np.allclose(cmd.kd, controller.kd)


def test_velocity_command_is_clipped_to_the_trained_ranges(controller):
    """set_velocity_command clips each term to export.yaml's trained range."""
    controller.set_velocity_command(np.array([9.0, -9.0, 9.0]))
    assert np.allclose(controller.cmd_vel, [controller.cmd_high[0], controller.cmd_low[1], controller.cmd_high[2]])
    controller.set_velocity_command(np.zeros(3))


def test_tool_command_moves_the_wrist_by_the_offset_and_takes_two_rotation_columns():
    """The tool position is the wrist's plus the offset in the wrist frame; the rotation is its first two columns."""
    quat = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])   # a quarter turn about z
    poses = np.array([[0.3, 0.2, 0.1, 1.0, 0.0, 0.0, 0.0], [0.3, -0.2, 0.1, *quat]])
    cmd = tool_command(poses, np.array([0.2, 0.0, 0.0])).reshape(2, 9)
    assert np.allclose(cmd[0], [0.5, 0.2, 0.1, 1, 0, 0, 1, 0, 0])
    assert np.allclose(cmd[1, :3], [0.3, 0.0, 0.1])               # the offset turned onto +y
    assert np.allclose(cmd[1, 3:], quat_to_matrix(quat)[:, :2].reshape(-1))


def test_rest_command_is_the_tool_frames_at_the_default_pose_and_end_arm_goal_returns_to_it(controller):
    """The arms' rest command is the tool frames at the default joint pose; a goal replaces it until end_arm_goal."""
    rest = controller.arm_command()
    controller.kin.update(controller.default)
    for arm in range(2):
        pos, quat = controller.kin.wrist_pose(arm)
        assert np.allclose(rest.reshape(2, 9)[arm, :3], pos + quat_to_matrix(quat) @ controller.offset, atol=1e-9)
    goal = controller.rest_pose.copy()
    goal[:, 0] += 0.05
    controller.request_arm_goal(goal)
    assert np.allclose(controller.arm_command().reshape(2, 9)[:, 0], rest.reshape(2, 9)[:, 0] + 0.05)
    controller.end_arm_goal()
    assert np.allclose(controller.arm_command(), rest)
