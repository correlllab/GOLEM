"""Test the ROS-free core: rotations, kinematics, observation layout, actions, arm goals and arm_ik.

Run on a host with pinocchio + torch (e.g. the env_isaaclab conda env):
    python -m pytest test/test_controller.py
The Isaac Lab parity tests also need ISAACLAB_MATH, the path to
IsaacLab/source/isaaclab/isaaclab/utils/math.py; they are skipped without it.

The controller runs on the shipped H1-2 policy's deploy config (shipped_policy.py) with stand-in actors.
"""

import importlib.util
import os

import numpy as np
import pytest
import yaml

from lmg_deploy import rotations as R
from lmg_deploy.controller import (
    ARMS_OBS_TERMS, HOLD_TORQUE, LEGS_OBS_TERMS, MarlController, Mode, RobotState, STOPPED_SHORT, TORSO_DEFAULTS,
    _relative)
from lmg_deploy.imu_calibration import FEET
from lmg_deploy.kinematics import ArmKinematics
from shipped_policy import POLICY_DIR, URDF, ZERO_CALIBRATION, shipped_cfg

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(0)
# The shipped policy's observation layout (export.yaml legs_obs_terms / arms_obs_terms), as slices
LEGS = {"gyro": slice(0, 3), "gravity": slice(3, 6), "cmd": slice(6, 9), "ee_targets": slice(9, 23),
        "q": slice(23, 50), "dq": slice(50, 77), "phase": slice(77, 79), "phase_cos": slice(79, 81),
        "actions": slice(81, 93), "reward_share": slice(93, 94)}
ARMS = {"gyro": slice(0, 3), "gravity": slice(3, 6), "cmd": slice(6, 9), "ee_targets": slice(9, 23),
        "q": slice(23, 50), "dq": slice(50, 77), "actions": slice(77, 92), "wrist_poses": slice(92, 106),
        "wrist_errors": slice(106, 118), "reward_share": slice(118, 119)}


def _cfg():
    """Return the shipped policy's deploy config."""
    return shipped_cfg()


def _kin(cfg):
    """Return the H1-2 kinematics for cfg's joints and wrists, with the torso IMU's and the feet's frames."""
    names = cfg["joint_names"]
    return ArmKinematics(URDF, names, cfg["arms"]["ee_frames"], [names[13:20], names[20:]],
                         extra_frames=["imu_link", *FEET])


def _random_quat():
    """Return a random unit quaternion."""
    q = RNG.normal(size=4)
    return q / np.linalg.norm(q)


def _state(cfg, q=None):
    """Return a still, upright robot state at q (default: the config's default pose)."""
    q = np.array(cfg["default_joint_pos"], dtype=np.float64) if q is None else q
    return RobotState(q=q, dq=np.zeros(27), quat=np.array([1.0, 0, 0, 0]), gyro=np.zeros(3))


class ZeroNetwork:
    """Stand in for an actor that always outputs zeros."""

    def __init__(self, num_outputs: int):
        """Output num_outputs zeros."""
        self._out = np.zeros(num_outputs)

    def reset(self) -> None:
        """Do nothing: the stand-in has no state."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Return zeros."""
        return self._out.copy()


class ConstNetwork:
    """Stand in for an actor with a constant output, recording its inputs."""

    def __init__(self, out):
        """Output `out` on every call."""
        self.out = np.asarray(out, dtype=np.float64)
        self.inputs = []

    def __call__(self, x):
        """Record x and return the constant output."""
        self.inputs.append(x.copy())
        return self.out.copy()


# -- rotations -----------------------------------------------------------------




def test_matrix_roundtrip():
    """quat_from_matrix inverts the rotation matrix of a quaternion, and quat_apply agrees with it."""
    for _ in range(50):
        q = R.quat_unique(_random_quat())
        w, x, y, z = q
        m = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])
        np.testing.assert_allclose(R.quat_from_matrix(m), q, atol=1e-9)
        v = RNG.normal(size=3)
        np.testing.assert_allclose(R.quat_apply(q, v), m @ v, atol=1e-9)


def test_rotvec_roundtrip():
    """axis_angle_from_quat inverts quat_from_rotvec, and a zero rotation vector is the identity."""
    for _ in range(50):
        v = RNG.normal(size=3) * 0.5
        np.testing.assert_allclose(R.axis_angle_from_quat(R.quat_from_rotvec(v)), v, atol=1e-9)
    np.testing.assert_allclose(R.quat_from_rotvec(np.zeros(3)), [1, 0, 0, 0])


def _isaaclab_math():
    """Import Isaac Lab's math module from ISAACLAB_MATH, or skip the test."""
    path = os.environ.get("ISAACLAB_MATH")
    if not path:
        pytest.skip("ISAACLAB_MATH not set")
    spec = importlib.util.spec_from_file_location("isaaclab_math", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matches_isaaclab():
    """The rotation helpers match Isaac Lab's functions of the same name."""
    import torch

    m = _isaaclab_math()
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64).unsqueeze(0)  # noqa: E731
    for _ in range(50):
        qa, qb = _random_quat(), _random_quat()
        pa, pb = RNG.normal(size=3), RNG.normal(size=3)
        pos, quat = m.subtract_frame_transforms(t(pa), t(qa), t(pb), t(qb))
        mine = R.subtract_frame_transforms(pa, qa, pb, qb)
        np.testing.assert_allclose(mine[0], pos[0].numpy(), atol=1e-9)
        np.testing.assert_allclose(mine[1], quat[0].numpy(), atol=1e-9)
        perr, rerr = m.compute_pose_error(t(pa), t(qa), t(pb), t(qb), rot_error_type="axis_angle")
        mine = R.compute_pose_error(pa, qa, pb, qb)
        np.testing.assert_allclose(mine[0], perr[0].numpy(), atol=1e-9)
        np.testing.assert_allclose(mine[1], rerr[0].numpy(), atol=1e-9)
        g = m.quat_apply_inverse(t(qa), t([0.0, 0.0, -1.0]))
        np.testing.assert_allclose(R.projected_gravity(qa), g[0].numpy(), atol=1e-9)
        v = RNG.normal(size=3) * 0.3
        qv = m.quat_from_angle_axis(torch.tensor([np.linalg.norm(v)]), t(v))
        np.testing.assert_allclose(R.quat_from_rotvec(v), qv[0].numpy(), atol=1e-9)


# -- kinematics -------------------------------------------------------------------


def test_jacobian_matches_finite_differences():
    """The wrist Jacobian's linear rows are the COM point's (as PhysX reports them), its angular rows the link's, over
    the torso and the arm's own joints."""
    cfg = _cfg()
    kin = _kin(cfg)
    q = np.array(cfg["default_joint_pos"]) + RNG.uniform(-0.3, 0.3, size=27)
    kin.update(q)

    def com(arm):
        """Return the wrist link's COM in the pelvis frame."""
        pos, quat = kin.wrist_pose(arm)
        return pos + R.quat_apply(quat, kin._jac_points[arm])

    for arm in range(2):
        assert np.linalg.norm(kin._jac_points[arm]) > 0.02    # the URDF inertial origin was read
        jac = kin.upper_jacobian(arm)
        pos0, quat0 = kin.wrist_pose(arm)
        com0 = com(arm)
        eps = 1e-6
        for k in [0, *kin.upper_arm_cols[arm]]:
            col = kin.upper_cols[k]
            dq = q.copy()
            dq[col] += eps
            kin.update(dq)
            pos1, quat1 = kin.wrist_pose(arm)
            np.testing.assert_allclose((com(arm) - com0) / eps, jac[:3, k], atol=1e-4)
            dtheta = R.axis_angle_from_quat(R.quat_mul(quat1, R.quat_conjugate(quat0))) / eps
            np.testing.assert_allclose(dtheta, jac[3:, k], atol=1e-4)
        kin.update(q)


def test_upper_jacobian_covers_the_torso_and_its_own_arm():
    """Each wrist's upper-body Jacobian runs over [torso, left 7, right 7], the policy's joints 12-26, with zeros for the
    other arm's columns and non-zero ones for the torso's."""
    cfg = _cfg()
    kin = _kin(cfg)
    names = cfg["joint_names"]
    assert [names[c] for c in kin.upper_cols] == names[12:]
    kin.update(np.array(cfg["default_joint_pos"]) + RNG.uniform(-0.3, 0.3, size=27))
    for arm in range(2):
        jac = kin.upper_jacobian(arm)
        assert jac.shape == (6, 15)
        np.testing.assert_array_equal(jac[:, kin.upper_arm_cols[1 - arm]], 0.0)
        assert np.linalg.norm(jac[:, 0]) > 0.1


def _upper_bounds(cfg, kin):
    """Return 27-wide solve bounds: the upper body inside its hard limits less 0.1 rad, the rest unbounded."""
    low, high = np.full(27, -np.inf), np.full(27, np.inf)
    cols = kin.upper_cols
    low[cols], high[cols] = kin.joint_limits[cols, 0] + 0.1, kin.joint_limits[cols, 1] - 0.1
    return low, high


def test_solve_upper_reaches_both_wrists_and_holds_the_other_joints():
    """solve_upper puts both wrists on goals the upper body reaches, inside its bounds, and leaves the legs as q0's."""
    cfg = _cfg()
    kin = _kin(cfg)
    low, high = _upper_bounds(cfg, kin)
    default = np.array(cfg["default_joint_pos"])
    for _ in range(5):
        q_goal = default.copy()
        q_goal[kin.upper_cols] += RNG.uniform(-0.4, 0.4, size=15)
        q_goal = np.clip(q_goal, low, high)
        kin.update(q_goal)
        goals = np.stack([np.concatenate(kin.wrist_pose(arm)) for arm in range(2)])
        q0 = default + RNG.uniform(-0.05, 0.05, size=27)
        q = kin.solve_upper(goals, q0, low, high, iters=60, damping=0.05, rot_weight=0.5)
        others = np.setdiff1d(np.arange(27), kin.upper_cols)
        np.testing.assert_array_equal(q[others], q0[others])
        assert np.all(q >= low) and np.all(q <= high)
        kin.update(q)
        for arm in range(2):
            pos, quat = kin.wrist_pose(arm)
            pos_err, rot_err = R.compute_pose_error(pos, quat, goals[arm, :3], goals[arm, 3:])
            assert np.linalg.norm(pos_err) < 2e-3 and np.linalg.norm(rot_err) < 2e-2


def test_solve_upper_pulls_the_torso_toward_zero_where_the_arms_absorb_it():
    """Started at goals the arms reach with the torso turned, the solve keeps the wrists there and brings the torso
    back toward 0, the arms taking up its motion (here from 0.3 to about 0.13 rad, where the arms' wrist joints can no
    longer cancel more of it); without the pull the torso stays turned."""
    cfg = _cfg()
    kin = _kin(cfg)
    low, high = _upper_bounds(cfg, kin)
    q0 = np.array(cfg["default_joint_pos"])
    q0[kin.upper_cols] = [0.3, -0.2, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0, -0.2, -0.3, 0.0, 1.0, 0.0, 0.0, 0.0]
    kin.update(q0)
    goals = np.stack([np.concatenate(kin.wrist_pose(arm)) for arm in range(2)])
    pulled = kin.solve_upper(goals, q0, low, high, iters=60, damping=0.05, rot_weight=0.5)
    held = kin.solve_upper(goals, q0, low, high, iters=60, damping=0.05, rot_weight=0.5, torso_center_gain=0.0)
    torso = kin.upper_cols[0]
    assert abs(pulled[torso]) < 0.15 and abs(held[torso] - 0.3) < 1e-6
    kin.update(pulled)
    for arm in range(2):
        pos, _ = kin.wrist_pose(arm)
        assert np.linalg.norm(pos - goals[arm, :3]) < 5e-3


# -- controller --------------------------------------------------------------------


def _controller(legs=None, arms=None, **overrides):
    """Return a controller on the shipped config with the overrides, and the config; zero actors by default.

    The leg target low-pass is off unless an override sets leg_action_lowpass_hz, so a step's leg targets are that
    step's own; the low-pass tests set it.
    """
    cfg = _cfg()
    cfg.pop("leg_action_lowpass_hz", None)
    cfg.update(overrides)
    return MarlController(cfg, _kin(cfg), legs or ZeroNetwork(12), arms or ZeroNetwork(15),
                          imu_calibration=ZERO_CALIBRATION), cfg


def test_observation_sizes_and_layout():
    """The legs see 94 inputs and the arms 119, each actor's terms in the export's order, its lambda last."""
    legs, arms = ConstNetwork(np.zeros(12)), ConstNetwork(np.zeros(15))
    ctrl, cfg = _controller(legs=legs, arms=arms)
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.set_velocity_command(np.array([0.5, 0.0, 0.0]))
    ctrl.step(state)
    lo, ao = legs.inputs[-1], arms.inputs[-1]
    assert lo.shape == (94,) and ao.shape == (119,)
    np.testing.assert_allclose(lo[LEGS["gravity"]], [0, 0, -1])                   # projected gravity
    np.testing.assert_allclose(lo[LEGS["cmd"]], ctrl.observed_command())         # the low-passed command
    assert lo[LEGS["cmd"]][0] > 0.0
    np.testing.assert_allclose(lo[LEGS["q"]], 0.0)                               # q - default at default
    np.testing.assert_allclose(lo[LEGS["q"]], ao[ARMS["q"]])
    np.testing.assert_allclose(lo[LEGS["phase"]], [0.0, 0.0], atol=1e-12)      # standing: phase 0
    rest = ctrl.rest_pose
    ee = ao[ARMS["ee_targets"]]
    np.testing.assert_allclose(ee[0:3], rest[0, :3])                             # left target position
    np.testing.assert_allclose(ee[3:7], R.wxyz_to_xyzw(rest[0, 3:]))             # xyzw
    np.testing.assert_allclose(lo[LEGS["ee_targets"]], ee)
    np.testing.assert_allclose([lo[LEGS["reward_share"]][0], ao[ARMS["reward_share"]][0]], [0.5, 0.5])
    ctrl.kin.update(state.q)
    fk = [np.concatenate(ctrl.kin.wrist_pose(arm)) for arm in range(2)]
    np.testing.assert_allclose(ao[ARMS["wrist_poses"]].reshape(2, 7)[:, :3], [p[:3] for p in fk], atol=1e-9)


def test_gait_phase_zero_when_standing():
    """With no velocity command both legs' gait phase is 0: sin 0, cos 1."""
    legs = ConstNetwork(np.zeros(12))
    ctrl, cfg = _controller(legs=legs)
    ctrl.reset(_state(cfg))
    ctrl.step(_state(cfg))
    np.testing.assert_allclose(legs.inputs[-1][77:81], [0.0, 0.0, 1.0, 1.0], atol=1e-12)


def test_gait_phase_cos():
    """gait_phase_cos: each leg's phase cos after its sin, the legs half a period apart, by the step count."""
    legs, arms = ConstNetwork(np.zeros(12)), ConstNetwork(np.zeros(15))
    ctrl, cfg = _controller(legs=legs, arms=arms)
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.set_velocity_command(np.array([0.5, 0.0, 0.0]))
    half = int(round(0.5 * cfg["gait_period"] / cfg["control_dt"]))
    for _ in range(half + 1):                                   # the last step sees t = half a period
        ctrl.step(state)
    assert np.linalg.norm(ctrl.observed_command()) > cfg["zero_cmd_eps"]
    phase = 2.0 * np.pi * np.array([0.5, 0.0])
    np.testing.assert_allclose(legs.inputs[-1][77:81], np.concatenate([np.sin(phase), np.cos(phase)]), atol=1e-9)


def test_gait_phase_moves_on_by_the_periods_of_each_step():
    """The phase is the step count's, bit for bit, at 1 period a step; it follows the periods given, not the first
    step's; standing it stays 0."""
    legs = ConstNetwork(np.zeros(12))
    ctrl, cfg = _controller(legs=legs, arms=ConstNetwork(np.zeros(15)))
    state = _state(cfg)

    def phases(all_periods, speed):
        """Return the gait phase observed at each step of an episode."""
        ctrl.reset(state)
        ctrl.set_velocity_command(np.array([speed, 0.0, 0.0]))
        ctrl.cmd_filtered = np.array([speed, 0.0, 0.0])
        first = len(legs.inputs)
        for periods in all_periods:
            ctrl.step(state, periods)
        return np.array([np.ravel(obs)[77:81] for obs in legs.inputs[first:]])

    def expected(clock):
        """Return the observed phase at a gait clock (periods)."""
        p = (clock * cfg["control_dt"] % cfg["gait_period"]) / cfg["gait_period"]
        angle = 2.0 * np.pi * np.array([p, (p + 0.5) % 1.0])
        return np.concatenate([np.sin(angle), np.cos(angle)])

    on_time = np.array([expected(n) for n in range(300)])
    assert np.array_equal(phases([1.0] * 300, 0.5), on_time.astype(phases([1.0], 0.5).dtype))
    late = [3.0, 1.2, 1.2, 3.0, 1.0]
    np.testing.assert_allclose(phases(late, 0.5), [expected(c) for c in (0.0, 1.2, 2.4, 5.4, 6.4)], atol=1e-6)
    np.testing.assert_allclose(phases(late, 0.0), [[0.0, 0.0, 1.0, 1.0]] * 5, atol=1e-12)


def test_legs_action_mapping_and_last_action():
    """Leg actions are clipped, scaled, bounded by position and torque, and observed as applied."""
    action = np.full(12, 20.0)                  # beyond the clip
    legs = ConstNetwork(action)
    ctrl, cfg = _controller(legs=legs)
    state = _state(cfg)
    ctrl.reset(state)
    np.testing.assert_allclose(ctrl.legs_last, 0.0)
    cmd = ctrl.step(state)
    default = np.array(cfg["default_joint_pos"])
    scales = np.array(cfg["leg_action_scales"])
    # The position bound, then the torque bound: at rest kp (target - q) <= headroom x effort.
    torque_upper = default[:12] + cfg["torque_headroom"] * np.array(cfg["effort_limits"][:12]) / np.array(cfg["kp"][:12])
    expected = np.minimum(np.minimum(default[:12] + 10.0 * scales, ctrl.upper[:12]), torque_upper)
    np.testing.assert_allclose(cmd.q[:12], expected)
    np.testing.assert_allclose(ctrl.legs_last, (expected - default[:12]) / scales)
    assert cmd.q[12] == 0.0


def test_position_bounds_inside_hard_limits_and_target_limits():
    """Targets stay target_margin (negative: inside) from the URDF limits, narrowed to target_limits where it names a
    joint; with the shipped export every joint's bounds lie within its target_limits."""
    ctrl, cfg = _controller()
    assert set(cfg["target_limits"]) == set(cfg["joint_names"])
    shipped = np.array([cfg["target_limits"][name] for name in cfg["joint_names"]])
    assert np.all(ctrl.lower >= shipped[:, 0]) and np.all(ctrl.upper <= shipped[:, 1])
    ctrl, cfg = _controller(target_margin=-0.001, target_limits={"left_hip_yaw_joint": [-0.1, 0.05],
                                                                 "left_elbow_joint": [-0.2, 0.3]})
    hard = _kin(cfg).joint_limits
    np.testing.assert_allclose(ctrl.upper[1], hard[1, 1] - 0.001)
    np.testing.assert_allclose(ctrl.lower[1], hard[1, 0] + 0.001)
    np.testing.assert_allclose([ctrl.lower[0], ctrl.upper[0]], [-0.1, 0.05])
    elbow = cfg["joint_names"].index("left_elbow_joint")
    np.testing.assert_allclose([ctrl.lower[elbow], ctrl.upper[elbow]], [-0.2, 0.3])
    legs = ConstNetwork(np.full(12, 1.0))       # hip yaw 0.2 rad, past the 0.05 limit
    ctrl, cfg = _controller(legs=legs, target_limits={"left_hip_yaw_joint": [-0.1, 0.05]})
    state = _state(cfg)
    ctrl.reset(state)
    assert ctrl.step(state).q[0] == pytest.approx(0.05)


def test_arm_range_widens_only_the_named_ends():
    """arm_range moves the solver's and the posture's end of a named joint to its margin inside the target bounds, and
    nothing else: not the bounds, not the other end, not another joint; without it the ranges are the export's."""
    plain, cfg = _controller(arm_range=None)
    empty, _ = _controller(arm_range={})
    wide, _ = _controller(arm_range={"left_elbow_joint": [0.02, None], "right_wrist_yaw_joint": [0.03, 0.04]})
    i, j = (cfg["joint_names"].index(name) for name in ("left_elbow_joint", "right_wrist_yaw_joint"))
    ranges = ("solve_low", "solve_high", "ik_lower", "ik_upper", "lower", "upper")
    for name in ranges:
        np.testing.assert_array_equal(getattr(empty, name), getattr(plain, name))
    want = {name: getattr(plain, name).copy() for name in ranges}
    want["solve_low"][i] = want["ik_lower"][i - 12] = plain.lower[i] + 0.02
    want["solve_low"][j] = want["ik_lower"][j - 12] = plain.lower[j] + 0.03
    want["solve_high"][j] = want["ik_upper"][j - 12] = plain.upper[j] - 0.04
    for name in ranges:
        np.testing.assert_allclose(getattr(wide, name), want[name], err_msg=name)
    assert wide.ik_lower[i - 12] < plain.ik_lower[i - 12] and wide.solve_low[i] < plain.solve_low[i]
    # over limit_margin, but further than the solve goes now: the solution gains, although the cut moves in
    between, _ = _controller(arm_range={"left_elbow_joint": [0.07, None]})
    assert between.solve_low[i] == between.ik_lower[i - 12] == pytest.approx(plain.lower[i] + 0.07)
    assert plain.ik_lower[i - 12] < between.solve_low[i] < plain.solve_low[i]


@pytest.mark.parametrize("arm_range", [{"left_shoulder_roll_joint": [0.0, None]}, {"left_knee_joint": [0.0, None]},
                                       {"elbow": [0.0, None]}, {"left_elbow_joint": [-0.01, None]},
                                       {"left_elbow_joint": [0.12, None]}, {"left_elbow_joint": [float("nan"), None]},
                                       {"left_wrist_yaw_joint": [None, 0.06]},
                                       {"left_elbow_joint": 0.02}, {"left_elbow_joint": [0.02]}])
def test_arm_range_refuses_what_it_may_not_change(arm_range):
    """A joint other than an elbow or wrist, a margin past the target bounds, one that leaves a solution less room than
    today, and a malformed entry are refused when the node starts."""
    with pytest.raises(ValueError, match="arm_range"):
        _controller(arm_range=arm_range)


def test_arm_range_solutions_use_the_wider_end():
    """A goal at an elbow angle between the export's range and arm_range's is solved to there only with arm_range, and
    no posture leaves the range."""
    name, margin = "left_elbow_joint", 0.02
    plain, cfg = _controller(arm_range=None)
    wide, _ = _controller(arm_range={name: [margin, None]})
    i = cfg["joint_names"].index(name)
    q = plain.default.copy()
    q[i] = plain.lower[i] + margin + 0.005
    assert q[i] < plain.solve_low[i] and q[i] < plain.ik_lower[i - 12]
    best = {}
    for key, ctrl in (("plain", plain), ("wide", wide)):
        poses = ctrl.kin.wrist_poses_at(q)
        ctrl.believed[:] = poses
        solution = np.clip(ctrl._solve(q, int(ctrl.arm_ik["solve"]["draw_iters"])), ctrl.ik_lower, ctrl.ik_upper)
        assert np.all(solution >= ctrl.ik_lower - 1e-9) and np.all(solution <= ctrl.ik_upper + 1e-9)
        reached = ctrl.default.copy()
        reached[12:] = solution
        err = float(max(np.linalg.norm(ctrl.kin.wrist_positions(reached)[a] - poses[a, :3]) for a in (0, 1)))
        best[key] = (solution, err)
    np.testing.assert_allclose(best["wide"][0][i - 12], q[i], atol=0.01)
    assert best["wide"][1] < 2e-3 < best["plain"][1]


def test_the_shipped_arm_range_moves_only_the_wrist_rolls():
    """The shipped policy's solutions go further than its export's at the wrist rolls alone, and never past today's cut
    for pitch and yaw, nor nearer than 0.05 rad to any target bound."""
    shipped, cfg = _controller()
    plain, _ = _controller(arm_range=None)
    names = cfg["joint_names"][12:]

    def usable(ctrl):
        """Return the range (low, high) a solution can end in."""
        return np.maximum(ctrl.solve_low[12:], ctrl.ik_lower), np.minimum(ctrl.solve_high[12:], ctrl.ik_upper)
    (low, high), (low0, high0) = usable(shipped), usable(plain)
    further = {name for name, a, b, c, d in zip(names, low, low0, high0, high) if a < b - 1e-6 or d > c + 1e-6}
    assert further == {"left_wrist_roll_joint", "right_wrist_roll_joint"}
    assert np.all(low - shipped.lower[12:] >= 0.05 - 1e-9) and np.all(shipped.upper[12:] - high >= 0.05 - 1e-9)


def test_example_config_builds_a_controller():
    """config/example.yaml with config/example.export.yaml over it is a config the controller accepts, its actors'
    inputs the example's num_obs."""
    cfg = {}
    for name in ("example.yaml", "example.export.yaml"):
        with open(os.path.join(HERE, "..", "config", name)) as f:
            cfg.update(yaml.safe_load(f))
    cfg["arm_goal_sampler"]["pool"] = _cfg()["arm_goal_sampler"]["pool"]
    legs, arms = ConstNetwork(np.zeros(12)), ConstNetwork(np.zeros(15))
    ctrl = MarlController(cfg, _kin(cfg), legs, arms, imu_calibration=ZERO_CALIBRATION)
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.step(state)
    assert legs.inputs[-1].shape == (cfg["legs"]["num_obs"],) and arms.inputs[-1].shape == (cfg["arms"]["num_obs"],)


def test_target_limits_must_name_policy_joints():
    """A target_limits entry for an unknown joint is refused."""
    with pytest.raises(ValueError):
        _controller(target_limits={"not_a_joint": [-1.0, 1.0]})


def test_a_settle_at_the_mode_switch_is_refused():
    """settle_to_arm_s or settle_to_nav_s other than 0 is refused: the controller switches modes at once."""
    for key in ("settle_to_arm_s", "settle_to_nav_s"):
        with pytest.raises(ValueError, match=key):
            _controller(**{key: 0.5})


@pytest.mark.parametrize("overrides", [
    {"arm_goals": False},                                    # a run that never trained an arm goal
    {"arm_seed_table": "arm_seed_table.npz"},                # the seed table's posture, set once per goal
    {"arm_goal_frame": "pelvis"},                            # the goal frame of runs before the stance frame
    {"arm_goal_keeps_walking": True},
    {"legs_obs_terms": None},                                # every observation term
    {"arms_obs_terms": None},
    {"rest_pose": None},
    {"arm_ik": None},                                        # mdp.IKResidualArmAction's arms
    {"arm_goal_sampler": None},                              # no stance frame or goal pool
    {"reward_share": None},                                  # no lambda ranges
])
def test_older_export_formats_are_refused(overrides):
    """An export of a format the shipped policy does not use is refused at start, naming the key."""
    key = next(iter(overrides))
    with pytest.raises(ValueError, match=key):
        _controller(**overrides)


@pytest.mark.parametrize("key", ["trajectory_max_vel", "trajectory_max_acc", "arrived_tol", "arrived_reach_tol",
                                 "integral", "residual_integrate", "freeze", "solve"])
def test_older_arm_ik_variants_are_refused(key):
    """An arm_ik block without one of the shipped format's terms is refused at start, naming the key."""
    cfg = _cfg()
    with pytest.raises(ValueError, match=f"arm_ik.*{key}"):
        _controller(arm_ik={**cfg["arm_ik"], key: None})


@pytest.mark.parametrize("key", ["draw_iters", "step_iters", "damping", "rot_weight", "low", "high"])
def test_an_arm_solve_without_its_settings_is_refused(key):
    """arm_ik.solve without one of the joint solve's settings is refused at start, naming the key."""
    cfg = _cfg()
    with pytest.raises(ValueError, match=f"arm_ik.solve without {key}"):
        _controller(arm_ik={**cfg["arm_ik"], "solve": {**cfg["arm_ik"]["solve"], key: None}})


@pytest.mark.parametrize("use_torso", [False, None])
def test_arms_with_the_torso_held_are_refused(use_torso):
    """An export whose arms drive 14 joints with the torso held (arm_ik.solve.use_torso false or absent) is refused
    at start, naming the key: this controller's arms drive the torso too."""
    cfg = _cfg()
    with pytest.raises(ValueError, match="use_torso"):
        _controller(arm_ik={**cfg["arm_ik"], "solve": {**cfg["arm_ik"]["solve"], "use_torso": use_torso}})


def test_torso_settings_absent_from_the_export_are_trainings_defaults():
    """An export without the solve's torso_weight / torso_center_gain or the integral's torso_weight runs on
    training's defaults (controller.TORSO_DEFAULTS)."""
    cfg = _cfg()
    solve = {k: v for k, v in cfg["arm_ik"]["solve"].items() if k not in ("torso_weight", "torso_center_gain")}
    integral = {**cfg["arm_ik"]["integral"], "torso_weight": None}
    ctrl, _ = _controller(arm_ik={**cfg["arm_ik"], "solve": solve, "integral": integral})
    assert ctrl.solve_torso_weight == TORSO_DEFAULTS["solve_torso_weight"] == 0.1
    assert ctrl.solve_torso_center_gain == TORSO_DEFAULTS["solve_torso_center_gain"] == 0.3
    assert ctrl.joint_weight[0] == TORSO_DEFAULTS["integral_torso_weight"] == 0.1


def test_the_exports_torso_settings_reach_the_solve_and_the_integral(monkeypatch):
    """The export's arm_ik.solve.torso_weight / torso_center_gain go to every upper-body solve, and
    arm_ik.integral.torso_weight weights the integral's torso column."""
    cfg = _cfg()
    solve = {**cfg["arm_ik"]["solve"], "torso_weight": 0.05, "torso_center_gain": 1.0}
    integral = {**cfg["arm_ik"]["integral"], "torso_weight": 0.07}
    ctrl, cfg = _controller(arm_ik={**cfg["arm_ik"], "solve": solve, "integral": integral})
    assert ctrl.joint_weight[0] == 0.07
    seen = []
    real = ctrl.kin.solve_upper
    monkeypatch.setattr(ctrl.kin, "solve_upper",
                        lambda *a, **kw: seen.append((kw["torso_weight"], kw["torso_center_gain"])) or real(*a, **kw))
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.request_arm_goal(ctrl.believed.copy(), arms=[0])
    ctrl.step(state)
    assert seen and set(seen) == {(0.05, 1.0)}


@pytest.mark.parametrize("terms", [["base_lin_acc", "base_ang_vel"], ["arm_goal", "joint_pos"]])
def test_older_observation_terms_are_refused(terms):
    """The accelerometer and the arm-goal flag, which no shipped actor observes, are not terms this controller
    builds: a list naming them is refused."""
    with pytest.raises(ValueError, match="obs terms"):
        _controller(legs_obs_terms=terms)


def test_arm_goal_replaces_the_command_and_walking_goes_on():
    """An arm goal (pelvis frame) takes over the arm command at once and stays put while the pelvis does not move over
    the ground; the operator's command stays live through it."""
    ctrl, cfg = _controller()
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.set_velocity_command(np.array([0.3, 0.0, 0.2]))
    goal = ctrl.rest_pose.copy()
    goal[:, :3] += [0.05, 0.0, 0.1]
    ctrl.request_arm_goal(goal)
    assert ctrl.mode == Mode.ARM
    for _ in range(20):
        ctrl.step(state)
    np.testing.assert_allclose(ctrl.believed, goal, atol=1e-12)
    np.testing.assert_allclose(ctrl.velocity_command(), [0.3, 0.0, 0.2])
    assert np.linalg.norm(ctrl.observed_command()) > 0.0


def _solution_errors(ctrl):
    """Return each wrist's position error (m) at the controller's joint solution, to its command."""
    q = ctrl.default.copy()
    q[12:] = ctrl.seed_q
    return np.linalg.norm(ctrl.kin.wrist_positions(q) - ctrl.believed[:, :3], axis=1)


def test_a_one_arm_goal_leaves_the_other_arms_command():
    """A goal on one arm moves that arm's command only; the other keeps its command, from navigation (the rest pose)
    or from an earlier goal, and its row of poses is not read. The upper body's solution, shared through the torso,
    puts both wrists on their commands."""
    ctrl, cfg = _controller()
    state = _state(cfg)
    ctrl.reset(state)
    goal = ctrl.rest_pose.copy()
    goal[:, :3] += [0.08, 0.0, 0.12]
    goal[1] = np.nan                                              # not read
    ctrl.request_arm_goal(goal, arms=[0])
    assert ctrl.mode == Mode.ARM
    np.testing.assert_allclose(ctrl.believed[0], goal[0], atol=1e-12)
    np.testing.assert_array_equal(ctrl.believed[1], ctrl.rest_pose[1])
    assert np.abs(ctrl.seed_q[1:8] - ctrl.default[13:20]).max() > 0.05
    assert np.all(_solution_errors(ctrl) < 2e-3)
    right = ctrl.rest_pose.copy()
    right[1, :3] += [0.08, 0.0, 0.12]
    ctrl.request_arm_goal(right, arms=[1])
    np.testing.assert_allclose(ctrl.believed[0], goal[0], atol=1e-12)
    np.testing.assert_allclose(ctrl.believed[1], right[1], atol=1e-12)
    assert np.all(_solution_errors(ctrl) < 2e-3)


def test_a_goal_on_both_arms_is_solved_together():
    """A goal on both arms is one coupled solve of the torso and both arms: both wrists of the solution reach their
    goals, and the per-step solve then closes what the draw left."""
    ctrl, cfg = _controller()
    goal = ctrl.rest_pose.copy()
    goal[0, :3] += [0.08, 0.0, 0.12]
    goal[1, :3] += [0.05, -0.02, 0.10]
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.request_arm_goal(goal)
    assert np.all(_solution_errors(ctrl) < 2e-3)
    for _ in range(30):
        ctrl.step(state)
    assert np.all(_solution_errors(ctrl) < 1e-4) and ctrl.seed_error < 1e-4


def test_the_pool_lookup_finds_the_brute_force_nearest_row():
    """_nearest_pool_row's tree lookup returns the row of least squared position distance plus
    rot_weight^2 x 8 (1 - |q . q_row|), as a scan of every row does, for goals near pool rows and for random goals,
    whichever sign the goal's quaternion has."""
    ctrl, _ = _controller()
    w2 = float(ctrl.arm_ik["solve"]["rot_weight"]) ** 2
    rng = np.random.default_rng(7)
    for arm in range(2):
        poses, joints = ctrl.pool[arm]
        for k in range(100):
            if k % 2:
                goal = poses[rng.integers(len(poses))].copy()
                goal[:3] += rng.normal(0.0, 0.03, 3)
                goal[3:] += rng.normal(0.0, 0.1, 4)
            else:
                goal = np.concatenate([rng.uniform(-0.3, 0.6, 3), rng.normal(0.0, 1.0, 4)])
            goal[3:] /= np.linalg.norm(goal[3:])
            goal[3:] *= -1.0 if k % 4 >= 2 else 1.0
            ctrl.goal_v[arm] = goal
            d = ((poses[:, :3] - goal[:3]) ** 2).sum(axis=1) + w2 * 8.0 * (1.0 - np.abs(poses[:, 3:] @ goal[3:]))
            assert np.array_equal(ctrl._nearest_pool_row(arm), joints[int(np.argmin(d))])


def _warm_goal_case(draw_from_last):
    """Return a controller (arm_ik.solve.draw_from_last as given) whose last solution is a fixed draw inside the solve's
    range (torso 0.46 rad) that the goal pool's rows solve badly, after a goal on both arms at that solution's own
    wrist poses, and that last solution."""
    cfg = _cfg()
    ctrl, cfg = _controller(arm_ik={**cfg["arm_ik"], "solve": {**cfg["arm_ik"]["solve"],
                                                               "draw_from_last": draw_from_last}})
    state = _state(cfg)
    ctrl.reset(state)
    lo, hi = ctrl.solve_low[12:], ctrl.solve_high[12:]
    rng = np.random.default_rng(0)
    for _ in range(3):
        last = lo + (hi - lo) * rng.uniform(0.2, 0.8, 15)
    ctrl.seed_q = last.copy()
    q = np.array(cfg["default_joint_pos"], dtype=np.float64)
    q[12:] = last
    ctrl.kin.update(q)
    goal = np.stack([np.concatenate(ctrl.kin.wrist_pose(arm)) for arm in range(2)])
    ctrl.request_arm_goal(goal)
    return ctrl, last


def test_draw_from_last_reaches_a_goal_the_pool_start_misses():
    """With arm_ik.solve.draw_from_last a goal at the last solution's own wrists is reached (kinematics.upper_cost
    under 1e-3), where the pool start alone stays over 0.1 off."""
    pool_only, _ = _warm_goal_case(False)
    both, last = _warm_goal_case(True)
    rot_weight = float(both.arm_ik["solve"]["rot_weight"])
    assert pool_only._upper_cost(pool_only.seed_q, rot_weight) > 0.1
    assert both._upper_cost(both.seed_q, rot_weight) < 1e-3
    assert abs(both.seed_q[0] - last[0]) < abs(pool_only.seed_q[0] - last[0])


@pytest.mark.parametrize("draw_from_last, costs, kept", [
    (True, [0.3, 0.2, 0.1], 2),    # the default angles' solution is best
    (True, [0.3, 0.1, 0.1], 1),    # a tie between the last and the default: the earlier start, the last
    (True, [0.1, 0.1, 0.1], 0),    # a three-way tie: the pool's
    (False, [0.3, 0.2, 0.1], 0),   # draw_from_last off: the pool start alone
])
def test_a_goal_keeps_the_least_cost_of_the_pool_last_and_default_starts(draw_from_last, costs, kept):
    """With arm_ik.solve.draw_from_last a goal is solved from three starts in order, the pool's rows, the last
    solution and the default angles, each for draw_iters, and the least-cost solution is kept, the earlier start on a
    tie; without it, from the pool's rows alone."""
    cfg = _cfg()
    ctrl, cfg = _controller(arm_ik={**cfg["arm_ik"], "solve": {**cfg["arm_ik"]["solve"],
                                                               "draw_from_last": draw_from_last}})
    ctrl.reset(_state(cfg))
    last = ctrl.default[12:] + 0.05
    ctrl.seed_q = last.copy()
    calls = []

    def solve(start, iters):
        calls.append((start.copy(), iters))
        return np.full(15, float(len(calls) - 1))   # solution i from start i

    ctrl._solve = solve
    ctrl._upper_cost = lambda upper, rot_weight: costs[int(upper[0])]
    ctrl.request_arm_goal(ctrl.rest_pose.copy())
    assert len(calls) == (3 if draw_from_last else 1)
    assert all(iters == int(cfg["arm_ik"]["solve"]["draw_iters"]) for _, iters in calls)
    if draw_from_last:
        np.testing.assert_array_equal(calls[1][0][12:], last)
        np.testing.assert_array_equal(calls[2][0], ctrl.default)
    np.testing.assert_array_equal(ctrl.seed_q, float(kept))


def test_an_export_with_the_samplers_pair_torso_tol_is_accepted():
    """arm_goal_sampler.pair_torso_tol (training's pairing of rows by torso angle) is accepted and not read: the deploy
    picks each arm's nearest row on its own."""
    cfg = _cfg()
    _controller(arm_goal_sampler={**cfg["arm_goal_sampler"], "pair_torso_tol": 0.2})


def test_upper_cost_is_the_wrist_errors_plus_a_torso_term():
    """kinematics.upper_cost: 0 wrist error at a solution's own wrists, leaving 1e-3 x |torso|; a 1 cm shift of one
    wrist goal adds 0.01."""
    ctrl, cfg = _controller()
    q = np.array(cfg["default_joint_pos"], dtype=np.float64)
    q[12] = 0.4
    ctrl.kin.update(q)
    goal = np.stack([np.concatenate(ctrl.kin.wrist_pose(arm)) for arm in range(2)])
    assert ctrl.kin.upper_cost(goal, q, 0.5) == pytest.approx(4e-4, abs=1e-9)
    goal[1, 0] += 0.01
    assert ctrl.kin.upper_cost(goal, q, 0.5) == pytest.approx(0.0104, abs=1e-9)


def test_hold_joints_keeps_the_whole_upper_body_where_it_is():
    """SAFETY: with the torso turned and one arm on its way, every upper-body target stays at the measured joints: the
    torso does not turn back, and no elbow swings around its hand. The wrists' commands are the held hands'."""
    ctrl, cfg = _controller(torque_headroom=None)
    ctrl.reset(_state(cfg))
    goal = ctrl.rest_pose.copy()
    goal[:, :3] += [0.08, 0.0, 0.12]
    ctrl.request_arm_goal(goal, [0])
    q = np.array(cfg["default_joint_pos"], dtype=np.float64)
    q[12] = 0.4
    q[13:20] += np.array([-0.3, 0.2, 0.1, 0.4, 0.0, -0.1, 0.05])
    ctrl.hold_joints(q)
    for _ in range(300):
        ctrl.step(_state(cfg, q))
        np.testing.assert_array_equal(ctrl.ik_q, q[12:])
    ctrl.kin.update(q)
    for arm in range(2):
        np.testing.assert_allclose(ctrl.believed[arm], np.concatenate(ctrl.kin.wrist_pose(arm)), atol=1e-9)


def _arrived(before, now, off):
    """Return (controller, config, measured q) with both arms' trajectories arrived at a goal whose start and present
    integral are before and now (rad), and the left hand off by about off (m) at its shoulder's pitch."""
    ctrl, cfg = _controller()
    ctrl.reset(_state(cfg))
    ctrl.integral[:] = before
    ctrl.request_arm_goal(ctrl.rest_pose)
    ctrl.integral[:] = now
    q = np.concatenate([ctrl.default[:12], ctrl.ik_q])
    ctrl.kin.update(q)
    start = ctrl.kin.wrist_pose(0)[0]
    while np.linalg.norm(ctrl.kin.wrist_pose(0)[0] - start) < off:
        q[13] += 0.001
        ctrl.kin.update(q)
    return ctrl, cfg, q


@pytest.mark.parametrize("before, now, held", [
    (0.0, 0.3, 0.0),         # wound up during the goal
    (0.02, 0.3, 0.02),       # wound up with a load in the hand since before
    (0.02, 0.0, 0.0),
    (0.02, -0.3, 0.0),       # pushed the other way
    (-0.02, -0.3, -0.02),
    (0.3, 0.3, None),        # wound up already when the goal began: the bound
])
def test_a_hand_held_off_its_goal_lets_go(before, now, held):
    """SAFETY: an arm that has arrived with its hand over STOPPED_SHORT off keeps the smaller integral of the goal's start
    and now, at most HOLD_TORQUE; the other arm, in place, keeps its own."""
    ctrl, cfg, q = _arrived(before, now, 2 * STOPPED_SHORT)
    ctrl.hold_joints(q)
    ctrl.step(_state(cfg, q))
    bound = HOLD_TORQUE[1:8] / ctrl.kp[13:20]
    np.testing.assert_allclose(ctrl.integral[1:8], bound if held is None else np.clip(held, -bound, bound), atol=1e-12)
    np.testing.assert_array_equal(ctrl.integral[8:], now)


@pytest.mark.parametrize("off, moving", [(0.0, False), (0.5 * STOPPED_SHORT, False), (4 * STOPPED_SHORT, True)])
def test_a_hand_in_place_or_on_its_way_keeps_its_load(off, moving):
    """A hold must not drop what the hand carries: in place, or lagging behind a trajectory that still moves."""
    ctrl, cfg, q = _arrived(0.0, 0.2, off)
    ctrl.traj_v[1:8] = 0.5 * moving
    ctrl.hold_joints(q)
    ctrl.step(_state(cfg, q))
    np.testing.assert_array_equal(ctrl.integral, 0.2)


def test_canceling_one_arm_leaves_the_other_ones_command():
    """The arm without a goal keeps its commanded joints: at the measured ones a loaded hand would sink a little with
    every cancel. Moved along by a path, it stops at its measured joints too."""
    ctrl, cfg, q = _arrived(0.0, 0.1, 0.0)
    commanded, sagged = ctrl.ik_q.copy(), q.copy()
    sagged[12:] += 0.02
    for _ in range(3):
        ctrl.hold_joints(sagged, [0])
    np.testing.assert_array_equal(ctrl.ik_q[:8], sagged[12:20])
    np.testing.assert_array_equal(ctrl.ik_q[8:], commanded[8:])
    ctrl.traj_v[8:] = 0.5
    ctrl.hold_joints(sagged, [0])
    np.testing.assert_array_equal(ctrl.ik_q, sagged[12:])


# -- action terms ------------------------------------------------------------------------


def test_targets_inside_the_safety_clip():
    """Saturated actions keep every leg, torso and arm target inside the URDF limits by the margin."""
    ctrl, cfg = _controller(legs=ConstNetwork(np.full(12, 10.0)), arms=ConstNetwork(np.full(15, 10.0)))
    state = _state(cfg)
    ctrl.reset(state)
    for _ in range(20):
        cmd = ctrl.step(state)
    limits = ctrl.kin.joint_limits
    assert np.all(cmd.q <= limits[:, 1] - 0.001 + 1e-12)
    assert np.all(cmd.q >= limits[:, 0] + 0.001 - 1e-12)


def test_torque_headroom_bounds_the_pd_demand():
    """Every target's PD torque at the measured state is within torque_headroom x effort_limits."""
    ctrl, cfg = _controller(legs=ConstNetwork(np.full(12, 10.0)), arms=ConstNetwork(np.full(15, -10.0)))
    state = _state(cfg)
    state.dq = RNG.normal(scale=2.0, size=27)
    ctrl.reset(state)
    cmd = ctrl.step(state)
    joints = np.arange(27)
    demand = ctrl.kp[joints] * (cmd.q[joints] - state.q[joints]) - ctrl.kd[joints] * state.dq[joints]
    assert np.all(np.abs(demand) <= cfg["torque_headroom"] * ctrl.effort_limits[joints] + 1e-9)


# -- recurrent actors ----------------------------------------------------------------------

def test_recurrent_network_carries_and_resets_its_state(tmp_path):
    """load_network wraps an LSTM export, which carries its state between calls until reset()."""
    torch = pytest.importorskip("torch")
    from lmg_deploy.networks import RecurrentTorchScriptNetwork, load_network

    class Counter(torch.nn.Module):
        """Output the number of steps since the last reset."""

        hidden_size: int
        num_layers: int

        def __init__(self):
            """Set the recurrent attributes load_network looks for."""
            super().__init__()
            self.hidden_size, self.num_layers = 3, 1

        def forward(self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
            """Count one step in h and output it."""
            h = h + 1.0
            return obs[:, :2] * 0.0 + h[0, :, :1], h, c

    path = str(tmp_path / "counter.pt")
    torch.jit.script(Counter()).save(path)
    net = load_network(path, 5, 2)
    assert isinstance(net, RecurrentTorchScriptNetwork)
    x = np.zeros(5)
    assert [net(x)[0] for _ in range(3)] == [1.0, 2.0, 3.0]
    net.reset()
    assert net(x)[0] == 1.0


def test_controller_reset_resets_recurrent_actors():
    """Resetting the controller resets both actors."""
    class Resettable(ZeroNetwork):
        """Count resets."""

        resets = 0

        def reset(self):
            """Count one reset."""
            self.resets += 1

    legs, arms = Resettable(12), Resettable(15)
    ctrl, cfg = _controller(legs=legs, arms=arms)
    before = legs.resets, arms.resets
    ctrl.reset(_state(cfg))
    assert (legs.resets, arms.resets) == (before[0] + 1, before[1] + 1)


def test_networks_warm_up_at_load_and_start_from_a_zero_state():
    """load_network runs the actor a few times at load (TorchScript's slow first calls), then zeroes a recurrent
    state: the wrapper's first steps equal the bare module's from a zero state, call for call."""
    torch = pytest.importorskip("torch")
    from lmg_deploy import networks
    cfg = _cfg()
    rng = np.random.default_rng(3)
    for agent in ("legs", "arms"):
        n_obs, n_act = cfg[agent]["num_obs"], cfg[agent]["num_actions"]
        path = os.path.join(POLICY_DIR, cfg[agent]["policy"])
        net = networks.load_network(path, n_obs, n_act)
        cold = torch.jit.load(path, map_location="cpu")
        cold.eval()
        recurrent = isinstance(net, networks.RecurrentTorchScriptNetwork)
        if recurrent:
            assert not net._h.any() and not net._c.any()   # warmed, then reset
            h = c = torch.zeros(net.state_shape)
        for _ in range(4):
            x = rng.normal(size=n_obs)
            with torch.inference_mode():
                xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
                ref = (cold(xt, h, c) if recurrent else (cold(xt),))
            if recurrent:
                h, c = ref[1], ref[2]
            np.testing.assert_allclose(net(x), ref[0].squeeze(0).numpy(), rtol=0.0, atol=1e-6)


def test_warmed_controller_steps_as_a_cold_one(monkeypatch):
    """The shipped policy's first steps after an engage reset are the same with the warm-up as without it."""
    pytest.importorskip("torch")
    from lmg_deploy import networks
    from lmg_deploy.imu_calibration import FEET, IMU_FRAME
    cfg = _cfg()
    names = cfg["joint_names"]

    def build(warmup_calls):
        monkeypatch.setattr(networks, "WARMUP_CALLS", warmup_calls)
        kin = ArmKinematics(URDF, names, cfg["arms"]["ee_frames"], [names[13:20], names[20:]],
                            extra_frames=[IMU_FRAME, *FEET])   # as marl_deploy_node builds them
        nets = [networks.load_network(os.path.join(POLICY_DIR, cfg[a]["policy"]), cfg[a]["num_obs"],
                                      cfg[a]["num_actions"]) for a in ("legs", "arms")]
        return MarlController(cfg, kin, *nets, imu_calibration={"roll_deg": 0.1, "pitch_deg": -2.2})

    rng = np.random.default_rng(4)
    states = [RobotState(q=np.array(cfg["default_joint_pos"]) + rng.normal(0, 0.03, 27), dq=rng.normal(0, 0.1, 27),
                         quat=np.array([0.9998, 0.005, -0.019, 0.0]), gyro=rng.normal(0, 0.02, 3))
              for _ in range(5)]
    held = np.array(cfg["default_joint_pos"]) + 0.01
    outs = []
    for warmup_calls in (0, networks.WARMUP_CALLS):
        ctrl = build(warmup_calls)
        ctrl.reset(states[0], held_target=held)   # the engage
        outs.append([ctrl.step(s).q for s in states])
    np.testing.assert_allclose(outs[1], outs[0], rtol=0.0, atol=1e-6)


def test_per_joint_action_scales():
    """Per-joint scales map each action to its target and back to the observed action; a wrong count raises."""
    scales = np.linspace(0.1, 0.3, 12)
    residual = np.linspace(0.05, 0.4, 15)
    legs = ConstNetwork(np.ones(12))
    ctrl, cfg = _controller(legs=legs, arms=ConstNetwork(np.ones(15)), leg_action_scales=scales.tolist(),
                            arm_residual_scales=residual.tolist(), torque_headroom=None, target_limits=None,
                            target_margin=1.0)
    state = _state(cfg)
    ctrl.reset(state)
    cmd = ctrl.step(state)
    np.testing.assert_allclose(cmd.q[:12], np.array(cfg["default_joint_pos"][:12]) + scales)
    np.testing.assert_allclose(ctrl.legs_last, np.ones(12))              # observed back in action units
    with pytest.raises(ValueError):
        _controller(leg_action_scales=[0.25] * 11)


def test_engage_blend_moves_the_legs_from_the_held_target_to_the_policys():
    """With engage_blend_s and a held target, the legs' targets go linearly from it to the policy's, observed as sent."""
    legs = ConstNetwork(np.ones(12))
    ctrl, cfg = _controller(legs=legs, engage_blend_s=0.1, torque_headroom=None, target_limits=None, target_margin=1.0)
    default = np.array(cfg["default_joint_pos"])
    scales = np.array(cfg["leg_action_scales"])
    held = default.copy()
    held[:12] -= 0.2                                   # rad: a sagged hold
    policy = default[:12] + scales                     # the constant action 1
    state = _state(cfg)
    ctrl.reset(state, held_target=held)
    steps = int(round(0.1 / cfg["control_dt"]))
    for k in range(steps + 2):
        cmd = ctrl.step(state)
        w = min(1.0, (k + 1) / steps)
        np.testing.assert_allclose(cmd.q[:12], held[:12] + w * (policy - held[:12]))
        np.testing.assert_allclose(ctrl.legs_last, (cmd.q[:12] - default[:12]) / scales)


def test_no_engage_blend_without_a_held_target_or_engage_blend_s():
    """A reset without a held target (the band's restart), or a policy without engage_blend_s, sends its targets at once."""
    default_cfg = _cfg()
    policy = np.array(default_cfg["default_joint_pos"][:12]) + np.array(default_cfg["leg_action_scales"])
    held = np.array(default_cfg["default_joint_pos"]) - 0.2
    for blend, held_target in ((0.1, None), (None, held)):
        ctrl, cfg = _controller(legs=ConstNetwork(np.ones(12)), engage_blend_s=blend, torque_headroom=None,
                                target_limits=None, target_margin=1.0)
        state = _state(cfg)
        ctrl.reset(state, held_target=held_target)
        np.testing.assert_allclose(ctrl.step(state).q[:12], policy)


def test_leg_action_lowpass_filters_the_legs_targets_from_the_held_target():
    """With leg_action_lowpass_hz the legs' targets are one-pole low-passed from the held target, observed as sent."""
    ctrl, cfg = _controller(legs=ConstNetwork(np.ones(12)), leg_action_lowpass_hz=8.0, torque_headroom=None,
                            target_limits=None, target_margin=1.0)
    default = np.array(cfg["default_joint_pos"])
    scales = np.array(cfg["leg_action_scales"])
    held = default.copy()
    held[:12] -= 0.2
    policy = default[:12] + scales                     # the constant action 1
    alpha = 1.0 - np.exp(-2.0 * np.pi * 8.0 * cfg["control_dt"])
    state = _state(cfg)
    ctrl.reset(state, held_target=held)
    y = held[:12].copy()
    for _ in range(5):
        cmd = ctrl.step(state)
        y = y + alpha * (policy - y)
        np.testing.assert_allclose(cmd.q[:12], y)
        np.testing.assert_allclose(ctrl.legs_last, (cmd.q[:12] - default[:12]) / scales)
    # without a held target (a restart) it starts at the measured legs
    ctrl.reset(state)
    np.testing.assert_allclose(ctrl.step(state).q[:12], state.q[:12] + alpha * (policy - state.q[:12]))


def test_leg_action_lowpass_is_bounded_after_filtering():
    """The bounds apply to the filtered target, and the filter's state stays the unbounded one."""
    ctrl, cfg = _controller(legs=ConstNetwork(np.full(12, 10.0)), leg_action_lowpass_hz=8.0, torque_headroom=None)
    state = _state(cfg)
    ctrl.reset(state)
    for _ in range(50):
        cmd = ctrl.step(state)
        assert np.all(cmd.q[:12] <= ctrl.upper[:12] + 1e-12) and np.all(cmd.q[:12] >= ctrl.lower[:12] - 1e-12)
    np.testing.assert_allclose(ctrl.legs_lowpass,
                               np.array(cfg["default_joint_pos"][:12]) + 10.0 * np.array(cfg["leg_action_scales"]),
                               atol=1e-6)


def test_no_leg_action_lowpass_without_the_key():
    """A policy without leg_action_lowpass_hz sends its targets at once."""
    ctrl, cfg = _controller(legs=ConstNetwork(np.ones(12)), torque_headroom=None, target_limits=None, target_margin=1.0)
    state = _state(cfg)
    ctrl.reset(state, held_target=np.array(cfg["default_joint_pos"]) - 0.2)
    np.testing.assert_allclose(ctrl.step(state).q[:12],
                               np.array(cfg["default_joint_pos"][:12]) + np.array(cfg["leg_action_scales"]))


def test_command_filter_low_passes_the_observed_command():
    """With command_filter_tau the policies see the command low-passed, live through an arm goal, zero after a reset."""
    legs = ConstNetwork(np.zeros(12))
    ctrl, cfg = _controller(legs=legs)
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.set_velocity_command(np.array([0.5, 0.0, 0.0]))
    alpha = 1.0 - np.exp(-ctrl.dt / cfg["command_filter_tau"])
    ctrl.step(state)
    np.testing.assert_allclose(legs.inputs[-1][LEGS["cmd"]], [0.5 * alpha, 0, 0])
    ctrl.step(state)
    np.testing.assert_allclose(legs.inputs[-1][LEGS["cmd"]], [0.5 * (1 - (1 - alpha) ** 2), 0, 0])
    ctrl.request_arm_goal(ctrl.rest_pose)
    ctrl.step(state)
    np.testing.assert_allclose(legs.inputs[-1][LEGS["cmd"]], [0.5 * (1 - (1 - alpha) ** 3), 0, 0])
    ctrl.reset(state)
    np.testing.assert_allclose(ctrl.observed_command(), 0.0)             # from zero after a reset


def test_obs_terms_must_be_known_and_in_order():
    """An export's observation term lists must be terms the controller builds, in its order; any may be left out."""
    _controller(legs_obs_terms=LEGS_OBS_TERMS, arms_obs_terms=ARMS_OBS_TERMS)
    legs, arms = _cfg()["legs_obs_terms"], _cfg()["arms_obs_terms"]
    _controller(legs_obs_terms=legs[1:], arms_obs_terms=arms[2:])
    with pytest.raises(ValueError):    # unknown
        _controller(legs_obs_terms=legs[:-1] + ["height_scan", "actions"], arms_obs_terms=arms)
    with pytest.raises(ValueError):    # out of order
        _controller(legs_obs_terms=legs, arms_obs_terms=[arms[1], arms[0]] + arms[2:])


def test_obs_left_out_terms_are_cut_from_the_full_vector():
    """Trimmed term lists build each agent's vector with the left-out terms' slices removed, the rest in order."""
    full, cfg = _controller()
    legs, arms = cfg["legs_obs_terms"], cfg["arms_obs_terms"]
    trimmed, _ = _controller(legs_obs_terms=[t for t in legs if t not in ("base_ang_vel", "gait_phase")],
                             arms_obs_terms=[t for t in arms if t not in ("ee_targets", "wrist_poses")])
    state = _state(cfg)
    for ctrl in (full, trimmed):
        ctrl.reset(state)
        ctrl.set_velocity_command(np.array([0.3, 0.0, 0.1]))
        ctrl.step(state)
    a, b = full.last_obs["legs"], trimmed.last_obs["legs"]
    np.testing.assert_allclose(b, np.concatenate([a[3:77], a[79:]]))
    a, b = full.last_obs["arms"], trimmed.last_obs["arms"]
    np.testing.assert_allclose(b, np.concatenate([a[0:9], a[23:92], a[106:]]))


# -- arm_ik: mdp.IKPostureArmAction ----------------------------------------------------------


def _ik_controller(arms_net=None, arm_ik=None, gravity=False, pool=None, **overrides):
    """Return a controller on the shipped config, its arm_ik updated by arm_ik.

    Unless arm_ik sets them, the integral adds nothing (gain 0) and the residual never latches (settle_s 1e9), so a
    test sees the terms it turns on; gravity False stands the gravity offset at 0. pool: a goal pool file for
    arm_goal_sampler.pool.
    """
    cfg = _cfg()
    cfg.update(overrides)
    base = cfg["arm_ik"]
    cfg["arm_ik"] = {**base, "integral": {**base["integral"], "gain": 0.0},
                     "freeze": {**base["freeze"], "settle_s": 1e9}, **(arm_ik or {})}
    if pool is not None:
        cfg["arm_goal_sampler"] = {**cfg["arm_goal_sampler"], "pool": pool}
    ctrl = MarlController(cfg, _kin(cfg), ZeroNetwork(12), arms_net or ZeroNetwork(15),
                          imu_calibration=ZERO_CALIBRATION)
    if not gravity:
        ctrl._gravity_offset = lambda state, upper_q: np.zeros(15)
    return ctrl, cfg


def _no_solve(cfg, **solve):
    """Return cfg's arm_ik with no joint solve iterations (the solution stays where it starts), updated by solve."""
    return {"solve": {**cfg["arm_ik"]["solve"], "draw_iters": 0, "step_iters": 0, **solve}}


def _arm_q(cfg, offsets):
    """Return the default pose with the upper body (torso, left 7, right 7) moved by offsets (15,)."""
    q = np.array(cfg["default_joint_pos"], dtype=np.float64)
    q[12:] += offsets
    return q


def _wrist_goal(ctrl, upper_q):
    """Return both wrists' poses (2, 7) at the default pose with the upper body at upper_q (15,)."""
    q = ctrl.default.copy()
    q[12:] = upper_q
    ctrl.kin.update(q)
    return np.stack([np.concatenate(ctrl.kin.wrist_pose(arm)) for arm in range(2)])


def _pool(ctrl, cfg, upper_rows, path):
    """Write a goal pool whose rows are the wrist poses at the given upper-body angles (15,: torso, left 7, right 7),
    in the stance frame at the default pose, each arm's joints [torso, its 7] (export_marl.py's arm_goal_pool.npz
    keys; the masks and drops the controller does not read are left out)."""
    stance = ctrl.stance_frame(_state(cfg))
    rows = {}
    for arm in range(2):
        poses = []
        for upper in upper_rows:
            pose = _wrist_goal(ctrl, upper)[arm]
            poses.append(_relative(stance, pose))
        rows[f"poses_{arm}"] = np.array(poses, dtype=np.float32)
        rows[f"joints_{arm}"] = np.array([np.r_[u[0], u[1 + 7 * arm:8 + 7 * arm]] for u in upper_rows],
                                         dtype=np.float32)
    np.savez(path, **rows)
    return str(path)


POOL_ROWS = [np.zeros(15),
             np.r_[0.0, [-0.5, 0.3, 0.0, 0.8, 0.0, 0.0, 0.0], [-0.5, -0.3, 0.0, 0.8, 0.0, 0.0, 0.0]],
             np.r_[0.15, [-1.0, 0.5, 0.3, 1.2, 0.2, 0.1, 0.0], [-1.0, -0.5, -0.3, 1.2, -0.2, 0.1, 0.0]]]


def test_arm_ik_reset_starts_the_trajectory_at_the_measured_arms():
    """reset(state): the target's trajectory starts at the measured upper body, at rest, with no residual or
    integral."""
    ctrl, cfg = _ik_controller(arms_net=ConstNetwork(np.full(15, 0.5)))
    state = _state(cfg, _arm_q(cfg, np.linspace(-0.2, 0.2, 15)))
    ctrl.reset(state)
    for _ in range(5):
        ctrl.step(state)
    assert np.abs(ctrl.residual).max() > 0 and np.abs(ctrl.traj_v).max() > 0
    moved = _state(cfg, _arm_q(cfg, np.linspace(0.1, -0.1, 15)))
    ctrl.reset(moved)
    np.testing.assert_allclose(ctrl.ik_q, moved.q[12:])
    for value in (ctrl.traj_v, ctrl.integral, ctrl.residual, ctrl.arms_last):
        np.testing.assert_allclose(value, 0.0)
    assert not ctrl.frozen and ctrl.residual.shape == (15,) and not ctrl.goal_arm.any()
    np.testing.assert_allclose(ctrl.seed_q, ctrl.default[12:])


def test_arm_ik_trajectory_is_synchronized_and_rate_limited():
    """The target moves from its own last value (not the measured angles) to the posture, the torso's and both arms'
    15 joints along one straight line, within trajectory_max_vel and trajectory_max_acc, and stops there."""
    ctrl, cfg = _ik_controller(torque_headroom=None)
    vmax, amax = cfg["arm_ik"]["trajectory_max_vel"], cfg["arm_ik"]["trajectory_max_acc"]
    offsets = np.r_[0.2, [0.3, 0.1, -0.2, 0.25, 0.0, -0.1, 0.05] * 2]
    start = _state(cfg, _arm_q(cfg, offsets))
    ctrl.reset(start)
    held = _state(cfg, _arm_q(cfg, 0.5 * offsets))   # the measured arms never move: the target ignores them
    dt, prev_v = ctrl.dt, np.zeros(15)
    line = -offsets / np.linalg.norm(offsets)
    for _ in range(200):
        before = ctrl.ik_q.copy()
        cmd = ctrl.step(held)
        v = (ctrl.ik_q - before) / dt
        np.testing.assert_allclose(v, ctrl.traj_v, atol=1e-9)
        assert np.abs(v).max() <= vmax + 1e-9
        assert np.abs(v - prev_v).max() <= amax * dt + 1e-9
        # synchronized: the velocity is along the line from the start to the posture
        np.testing.assert_allclose(v - (v @ line) * line, 0.0, atol=1e-9)
        np.testing.assert_allclose(cmd.q[12:], ctrl.ik_q)   # no residual, no gravity offset, no integral
        prev_v = v
    np.testing.assert_allclose(ctrl.ik_q, ctrl.default[12:], atol=1e-9)
    assert np.abs(ctrl.traj_v).max() < 1e-9


def test_arm_ik_residual_integrates_with_leak_and_clamp():
    """residual_integrate: r <- clip(exp(-dt / leak_s) r + gain a, +-clamp), added times the residual scale."""
    a = np.linspace(-3.0, 3.0, 15)
    ctrl, cfg = _ik_controller(arms_net=ConstNetwork(a), torque_headroom=None)
    ri = cfg["arm_ik"]["residual_integrate"]
    state = _state(cfg)
    ctrl.reset(state)
    leak, r = np.exp(-ctrl.dt / ri["leak_s"]), np.zeros(15)
    for _ in range(10):
        cmd = ctrl.step(state)
        r = np.clip(leak * r + ri["gain"] * a, -ri["clamp"], ri["clamp"])
        np.testing.assert_allclose(ctrl.residual, r, atol=1e-12)
        np.testing.assert_allclose(ctrl.arms_last, r, atol=1e-12)
        np.testing.assert_allclose(cmd.q[12:], np.clip(ctrl.ik_q + ctrl.arms_scale * r, ctrl.lower[12:], ctrl.upper[12:]))
    for _ in range(400):
        ctrl.step(state)
    assert np.abs(ctrl.residual).max() <= ri["clamp"] + 1e-12 and np.isclose(np.abs(ctrl.residual).max(), ri["clamp"])


def test_a_goals_solution_starts_at_the_pools_nearest_row(tmp_path):
    """A goal's joint solution starts at the goal pool's rows nearest it (stance frame): with no solve iterations it is
    those rows' angles, the torso their mean; each goal picks its own rows."""
    ctrl, cfg = _ik_controller()
    ctrl, cfg = _ik_controller(arm_ik=_no_solve(cfg), pool=_pool(ctrl, cfg, POOL_ROWS, tmp_path / "pool.npz"))
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.request_arm_goal(_wrist_goal(ctrl, POOL_ROWS[1] + 0.02))
    np.testing.assert_allclose(ctrl.seed_q, POOL_ROWS[1], atol=1e-6)
    ctrl.request_arm_goal(_wrist_goal(ctrl, POOL_ROWS[2]))
    np.testing.assert_allclose(ctrl.seed_q, POOL_ROWS[2], atol=1e-6)


def test_a_goals_solution_is_solved_for_it_and_followed_every_step():
    """The joint solution is draw_iters coupled damped-least-squares iterations toward the goal when it is set (the
    shipped pool's nearest rows first), then step_iters every step from the last; seed_error is its wrist error."""
    ctrl, cfg = _ik_controller()
    state = _state(cfg)
    ctrl.reset(state)
    target_q = np.array([0.1, -0.4, 0.25, 0.1, 0.7, 0.1, 0.05, -0.1, -0.4, -0.25, -0.1, 0.7, -0.1, 0.05, 0.1])
    goal = _wrist_goal(ctrl, target_q)
    ctrl.request_arm_goal(goal)
    drawn = ctrl.seed_q.copy()
    solve = cfg["arm_ik"]["solve"]
    full = ctrl.default.copy()
    full[12:] = drawn
    expected = ctrl.kin.solve_upper(goal, full, ctrl.solve_low, ctrl.solve_high, iters=solve["step_iters"],
                                    damping=solve["damping"], rot_weight=solve["rot_weight"])[12:]
    ctrl.step(state)
    np.testing.assert_allclose(ctrl.believed, goal, atol=1e-12)    # the pelvis has not moved over the ground
    np.testing.assert_allclose(ctrl.seed_q, expected, atol=1e-12)
    wrists = ctrl.kin.wrist_positions(np.r_[ctrl.default[:12], ctrl.seed_q])
    assert ctrl.seed_error == pytest.approx(np.linalg.norm(wrists - goal[:, :3], axis=1).max())
    for _ in range(20):
        ctrl.step(state)
    assert ctrl.seed_error < 1e-3
    solved = _wrist_goal(ctrl, ctrl.seed_q)
    np.testing.assert_allclose(solved[:, :3], goal[:, :3], atol=1e-3)


def test_a_goal_holds_its_height_over_the_ground_as_the_pelvis_lowers():
    """A goal is kept in the stance frame: when the legs lower the pelvis, the goal rises in the pelvis frame by the
    pelvis's drop over the soles; a goal-less arm's rest pose stays on the pelvis."""
    ctrl, cfg = _ik_controller()
    stand = _state(cfg)
    ctrl.reset(stand)
    goal = ctrl.rest_pose.copy()
    goal[0, :3] += [0.1, 0.0, -0.1]
    ctrl.request_arm_goal(goal, arms=[0])
    ctrl.step(stand)
    np.testing.assert_allclose(ctrl.believed[0], goal[0], atol=1e-12)
    q = ctrl.default.copy()
    for leg in (0, 6):                                   # both legs bent: hip pitch, knee, ankle pitch
        q[leg + 1] -= 0.4
        q[leg + 3] += 0.8
        q[leg + 4] -= 0.4
    crouch = _state(cfg, q)
    drop = ctrl.stance_frame(crouch)[0][2] - ctrl.stance_frame(stand)[0][2]
    assert drop > 0.05
    ctrl.step(crouch)
    np.testing.assert_allclose(ctrl.believed[0, :3], goal[0, :3] + [0.0, 0.0, drop], atol=1e-9)
    np.testing.assert_allclose(ctrl.believed[0, 3:], goal[0, 3:], atol=1e-12)
    np.testing.assert_array_equal(ctrl.believed[1], ctrl.rest_pose[1])


def _tilted(cfg, rotvec):
    """Return the default-pose state with the IMU at the attitude R_z(rz) R_y(ry) R_x(rx) for rotvec (rx, ry, rz; rad,
    world frame), and the IMU's up in the pelvis frame."""
    level = _state(cfg)
    tilt = np.array([1.0, 0.0, 0.0, 0.0])
    for axis in (2, 1, 0):
        tilt = R.quat_mul(tilt, R.quat_from_rotvec(np.eye(3)[axis] * rotvec[axis]))
    ctrl, _ = _ik_controller()
    ctrl.kin.update(level.q)
    _, q_pelvis_imu = ctrl.kin.frame_pose("imu_link")
    up = -R.quat_apply(q_pelvis_imu, R.projected_gravity(tilt))
    return RobotState(q=level.q, dq=level.dq, quat=tilt, gyro=level.gyro), up / np.linalg.norm(up)


def test_the_stance_frame_is_upright_on_the_pelvis_heading():
    """The stance frame's origin is along the IMU's up in the pelvis frame, its z axis is that up and its x axis the
    pelvis's x axis laid level (training's yaw_quat of the root), whatever the pelvis's roll and pitch."""
    ctrl, cfg = _ik_controller()
    for rotvec in ([0.0, 0.3, 0.0], [0.2, 0.0, 0.0], [0.15, -0.25, 0.7]):
        tilted, up = _tilted(cfg, rotvec)
        origin, quat = ctrl.stance_frame(tilted)
        np.testing.assert_allclose(np.cross(origin, up), 0.0, atol=1e-12)
        np.testing.assert_allclose(R.quat_apply(quat, np.array([0.0, 0.0, 1.0])), up, atol=1e-9)
        level_x = np.array([1.0, 0.0, 0.0]) - up[0] * up
        np.testing.assert_allclose(R.quat_apply(quat, np.array([1.0, 0.0, 0.0])), level_x / np.linalg.norm(level_x),
                                   atol=1e-9)


def test_a_goal_keeps_its_world_orientation_as_the_pelvis_tilts():
    """A goal set with the pelvis level holds its orientation in the world when the pelvis then pitches and rolls on
    its heading: in the pelvis frame it turns by the inverse of the tilt."""
    ctrl, cfg = _ik_controller()
    level = _state(cfg)
    ctrl.reset(level)
    goal = ctrl.rest_pose.copy()
    goal[0, :3] += [0.1, 0.0, -0.1]
    ctrl.request_arm_goal(goal, arms=[0])
    ctrl.step(level)
    ctrl.kin.update(level.q)
    _, q_pelvis_imu = ctrl.kin.frame_pose("imu_link")

    def in_world(state):
        q_world_pelvis = R.quat_mul(ctrl.corrected_state(state).quat, R.quat_conjugate(q_pelvis_imu))
        return R.quat_unique(R.quat_mul(q_world_pelvis, ctrl.believed[0, 3:]))

    before = in_world(level)
    tilted, _ = _tilted(cfg, [0.15, -0.25, 0.0])
    ctrl.step(tilted)
    assert np.abs(ctrl.believed[0, 3:] - goal[0, 3:]).max() > 0.05
    np.testing.assert_allclose(in_world(tilted), before, atol=1e-9)


def test_an_unreachable_goal_never_arrives():
    """arrived needs the joint solution's wrists within arrived_reach_tol of the goal: with a goal out of reach the
    integral only leaks and the residual never latches, however long the trajectory has stood at the posture."""
    integral = {**_cfg()["arm_ik"]["integral"], "gain": 0.01}
    freeze = {**_cfg()["arm_ik"]["freeze"], "settle_s": 0.02, "pos_tol": 10.0, "rot_tol": 10.0}
    # no solve iterations: the solution stays at the pool's nearest row, so the trajectory comes to rest on it
    ctrl, cfg = _ik_controller(arm_ik={"integral": integral, "freeze": freeze, **_no_solve(_cfg())},
                               torque_headroom=None)
    state = _state(cfg)
    ctrl.reset(state)
    goal = ctrl.rest_pose.copy()
    goal[:, :3] += [1.5, 0.0, 0.0]                         # 1.5 m further forward: out of reach
    ctrl.request_arm_goal(goal)
    for _ in range(300):
        ctrl.step(state)
    assert ctrl.seed_error > 0.5
    assert np.abs(ctrl.ik_q - ctrl.posture).max() < cfg["arm_ik"]["arrived_tol"]
    assert not ctrl.frozen
    np.testing.assert_allclose(ctrl.integral, 0.0)


def test_gravity_torques_match_the_potential_energy():
    """kinematics.gravity_torques is minus the gradient of the potential energy, for any gravity direction."""
    import pinocchio as pin

    cfg = _cfg()
    kin = _kin(cfg)
    model = pin.buildModelFromUrdf(URDF)
    data = model.createData()
    q = np.array(cfg["default_joint_pos"], dtype=np.float64)
    q[13:] = RNG.uniform(-0.5, 0.5, 14)
    g = RNG.normal(size=3)
    g *= 9.81 / np.linalg.norm(g)
    model.gravity.linear = g
    tau = kin.gravity_torques(q, g)

    def energy(qp):
        q_pin = pin.neutral(model)
        q_pin[kin._q_idx] = qp
        return pin.computePotentialEnergy(model, data, q_pin)

    for j in range(13, 27):
        dq = np.zeros(27)
        dq[j] = 1e-6
        np.testing.assert_allclose(tau[j], -(energy(q + dq) - energy(q - dq)) / 2e-6, atol=1e-5)


def test_arm_ik_gravity_offset_uses_the_pelvis_frame_gravity():
    """The target carries minus the upper body's gravity torques at the target over kp (the torso's carrying the
    torso and both arms), with gravity in the pelvis frame from the IMU's attitude carried through the IMU frame's
    pose (a tilted pelvis, a turned torso)."""
    ctrl, cfg = _ik_controller(gravity=True, torque_headroom=None)
    q = _arm_q(cfg, np.zeros(15))
    q[12] = 0.3                                                  # the torso turned: the IMU frame with it
    q_wp = R.quat_mul(R.quat_from_rotvec(np.array([0.2, 0.0, 0.0])), R.quat_from_rotvec(np.array([0.0, -0.3, 0.1])))
    ctrl.kin.update(q)
    _, q_pi = ctrl.kin.frame_pose("imu_link")
    state = RobotState(q=q, dq=np.zeros(27), quat=R.quat_mul(q_wp, q_pi), gyro=np.zeros(3))
    ctrl.reset(state)
    cmd = ctrl.step(state)
    g_b = R.quat_apply_inverse(q_wp, np.array([0.0, 0.0, -9.81]))
    np.testing.assert_allclose(ctrl.gravity_b(state), g_b, atol=1e-9)
    held = ctrl.default.copy()
    held[12:] = ctrl.ik_q
    assert held[12] > 0.25                       # one step from the measured torso toward the posture: still turned
    tau = ctrl.kin.gravity_torques(held, g_b)[12:]
    np.testing.assert_allclose(cmd.q[12:], np.clip(ctrl.ik_q - tau / ctrl.kp[12:], ctrl.lower[12:], ctrl.upper[12:]))
    assert np.abs(tau[1:]).max() > 0.5 and abs(tau[0]) > 0.5     # the arms' weight shows, and on the tilted torso


def test_arm_ik_integral_adds_the_weighted_dls_step_once_arrived(tmp_path):
    """integral: leaks, and once arrived (the target at the posture, the solution's wrists on the goal) adds gain x
    the coupled DLS step (integral.damping) over the torso and both arms on both measured wrists' errors, the rows
    rot_weight-weighted and the torso's column torso_weight-weighted; clamped."""
    integral = {**_cfg()["arm_ik"]["integral"], "gain": 0.01, "leak_s": 60.0, "clamp": 0.3}
    ctrl, cfg = _ik_controller()
    pool = _pool(ctrl, cfg, POOL_ROWS, tmp_path / "pool.npz")   # the goal's nearest row: the default angles
    ctrl, cfg = _ik_controller(arm_ik={"integral": integral, **_no_solve(cfg)}, torque_headroom=None, pool=pool)
    rot_weight, damping, torso_weight = integral["rot_weight"], integral["damping"], integral["torso_weight"]
    state = _state(cfg)
    ctrl.reset(state)
    goal = ctrl.rest_pose.copy()
    goal[:, 2] -= 0.005                                     # within arrived_reach_tol of the default angles' wrists
    ctrl.request_arm_goal(goal)
    ctrl.step(state)
    w = np.tile([1, 1, 1, rot_weight, rot_weight, rot_weight], 2)
    jac = np.vstack([ctrl.kin.upper_jacobian(arm) for arm in range(2)]) * w[:, None]
    jac_q = jac * np.r_[torso_weight, np.ones(14)][None, :]
    err = np.concatenate([np.concatenate(R.compute_pose_error(*ctrl.kin.wrist_pose(arm), goal[arm, :3], goal[arm, 3:]))
                          for arm in range(2)]) * w
    expected = 0.01 * jac_q.T @ np.linalg.solve(jac_q @ jac.T + damping ** 2 * np.eye(12), err)
    assert abs(expected[0]) > 0.0                                # the torso takes a share
    np.testing.assert_allclose(ctrl.integral, expected, atol=1e-12)
    cmd = ctrl.step(state)
    np.testing.assert_allclose(ctrl.integral, np.clip(expected * np.exp(-ctrl.dt / 60.0) + expected, -0.3, 0.3),
                               atol=1e-12)
    np.testing.assert_allclose(cmd.q[12:], np.clip(ctrl.ik_q + ctrl.integral, ctrl.lower[12:], ctrl.upper[12:]))
    # not arrived (the target still moving): the integral only leaks
    ctrl.reset(_state(cfg, _arm_q(cfg, np.full(15, 0.1))))
    ctrl.integral[:] = 0.2
    ctrl.step(state)
    np.testing.assert_allclose(ctrl.integral, 0.2 * np.exp(-ctrl.dt / 60.0))


def test_arm_ik_freeze_latches_the_residual_on_the_goal_and_releases_it(tmp_path):
    """freeze: once arrived with both wrists on the command for settle_s the residual is held whatever the action;
    a new goal that moves the posture releases it."""
    arms = ConstNetwork(np.full(15, 0.5))
    freeze = {"pos_tol": 0.001, "rot_tol": 0.0873, "settle_s": 0.05}
    ctrl, cfg = _ik_controller()
    pool = _pool(ctrl, cfg, POOL_ROWS, tmp_path / "pool.npz")   # the goal's nearest row: the default angles
    ctrl, cfg = _ik_controller(arms_net=arms, arm_ik={"freeze": freeze, **_no_solve(cfg)}, torque_headroom=None,
                               pool=pool)
    state = _state(cfg)
    ctrl.reset(state)
    for _ in range(3):
        ctrl.step(state)
    assert not ctrl.frozen                                        # navigation: never frozen
    ctrl.kin.update(state.q)
    on_wrists = np.stack([np.concatenate(ctrl.kin.wrist_pose(arm)) for arm in range(2)])
    ctrl.request_arm_goal(on_wrists)                              # the wrists are on it at the default pose
    for _ in range(4):
        ctrl.step(state)
    assert not ctrl.frozen
    ctrl.step(state)                                              # the fifth step on the goal: 0.05 s
    assert ctrl.frozen
    held = ctrl.residual.copy()
    arms.out = np.full(15, -1.0)
    for _ in range(5):
        ctrl.step(state)
    np.testing.assert_allclose(ctrl.residual, held)
    ctrl.request_arm_goal(_wrist_goal(ctrl, POOL_ROWS[1]))
    ctrl.step(state)
    assert not ctrl.frozen
    ctrl.step(state)
    assert np.all(ctrl.residual < held)


@pytest.mark.parametrize("frames", [list(FEET), ["imu_link", FEET[0]]])
def test_the_arm_controller_needs_the_imu_and_feet_frames(frames):
    """The gravity offset needs the IMU frame and the stance frame the feet, among the kinematics' frames."""
    cfg = _cfg()
    names = cfg["joint_names"]
    kin = ArmKinematics(URDF, names, cfg["arms"]["ee_frames"], [names[13:20], names[20:]], extra_frames=frames)
    with pytest.raises(ValueError, match="extra frames"):
        MarlController(cfg, kin, ZeroNetwork(12), ZeroNetwork(15), imu_calibration=ZERO_CALIBRATION)


def test_reward_share_is_observed_and_kept_inside_the_trained_range():
    """Each actor observes its own lambda, 0.5 by default; set_reward_share clips into the export's range."""
    legs, arms = ConstNetwork(np.zeros(12)), ConstNetwork(np.zeros(15))
    ctrl, cfg = _controller(legs=legs, arms=arms, reward_share={"legs": [0.0, 0.3], "arms": [0.2, 1.0]})
    np.testing.assert_allclose([ctrl.reward_share["legs"], ctrl.reward_share["arms"]], [0.3, 0.5])
    ctrl.set_reward_share(0.1, 1.5)
    state = _state(cfg)
    ctrl.reset(state)
    ctrl.step(state)
    assert legs.inputs[-1][LEGS["reward_share"]][0] == pytest.approx(0.1)
    assert arms.inputs[-1][ARMS["reward_share"]][0] == pytest.approx(1.0)
