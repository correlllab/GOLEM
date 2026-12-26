"""Test that the annotated example configs carry exactly the keys of the configs they document.

    python -m pytest test/test_example_configs.py
"""

import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..")
# The policies the package ships, one per robot (policies/<robot>/<robot>.yaml; policies/README.md).
SHIPPED_POLICIES = ("h12",)
# The deploy config's keys export_marl.py does not write: a policy that needs them gets them added by hand.
HAND_KEYS = {"grasp_frame_target", "grasp_frame_target.tolerance_m", "grasp_frame_target.tolerance_rad",
             "grasp_frame_target.settle_s", "grasp_frame_target.default_timeout_s",
             "arm_guard", "arm_guard.margin_m", "arm_guard.react_s", "arm_guard.brake_mps2", "arm_guard.settle_s",
             "arm_range"}
# export.yaml's keys export_marl.py writes only for a run that trained with them, and the note added by hand.
MOVE_KEYS = {"distance", "distance.pos_cap", "distance.yaw_cap", "correct", "odometry", "odometry.faults",
             *(f"correct.{key}" for key in ("inside", "outside", "most_s", "pace_s", "top")),
             *(f"odometry.{key}" for key in ("every", "delay_steps", "noise", "offset", "offset_s", "blind")),
             *(f"odometry.faults.{key}" for key in ("every", "delay_steps", "share", "kinds", "jump", "speed", "lost_s",
                                                    "lost_speed", "lost_step", "window_s", "window_speed"))}
LAW_KEYS = {f"target.law.{key}" for key in ("gain", "slowest", "near", "tries", "final", "reopen")}
OPTIONAL_EXPORT_KEYS = {"leg_action_lowpass_hz", "source.note", "target_odometry", *(f"target_odometry.{key}" for key in MOVE_KEYS),
                        "target", "target.aim", "target.law", *LAW_KEYS}


def _load(*path):
    """Return the YAML file at PKG/path."""
    with open(os.path.join(PKG, *path)) as f:
        return yaml.safe_load(f)


# the per-joint maps of the configs: their joint names are values, not keys
PER_JOINT = {"arm_range", "prepose_ranges", "target_limits", "joint_limits.stops", "joint_limits.estop_inset", "joint_limits.target_inset"}


def _keys(cfg, prefix=""):
    """Return cfg's dotted key paths; the joint names of PER_JOINT's maps are values, not keys."""
    out = set()
    for key, value in cfg.items():
        out.add(prefix + key)
        if isinstance(value, dict) and prefix + key not in PER_JOINT:
            out |= _keys(value, prefix + key + ".")
    return out


def test_example_has_every_deploy_config_key():
    """example.yaml has exactly the shipped deploy configs' keys, plus the ones a policy may add by hand."""
    shipped = set()
    for name in SHIPPED_POLICIES:
        shipped |= _keys(_load("policies", name, f"{name}.yaml"))
    assert _keys(_load("config", "example.yaml")) == shipped | HAND_KEYS


def test_example_export_has_the_exports_keys():
    """example.export.yaml has exactly the shipped export.yaml files' keys, plus the ones only some runs export."""
    shipped = set()
    for name in SHIPPED_POLICIES:
        shipped |= _keys(_load("policies", name, "export.yaml"))
    assert _keys(_load("config", "example.export.yaml")) == shipped | OPTIONAL_EXPORT_KEYS
