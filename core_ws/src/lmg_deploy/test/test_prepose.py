"""Test which joints count as in place at the pre-pose, and the ranges the shipped policy brings (ROS-free)."""

import os

import numpy as np
import pytest
import yaml

from lmg_deploy.prepose import PREPOSE_TOL, PreposeGate

NAMES = ["left_ankle_pitch_joint", "left_knee_joint", "torso_joint"]
DEFAULT = np.array([-0.4, 0.8, 0.0])
RANGES = {"left_ankle_pitch_joint": [-0.3, 0.15], "left_knee_joint": [-0.1, 0.2], "torso_joint": [-0.05, 0.05]}
POLICY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "policies", "h12")
# events.prepose joint_ranges in params/env.yaml of the run in RUN
RUN = "PPO-2026-12-21_0347_PaperV3_100Hz"
TRAINED = {"ankle_pitch": (-0.3, 0.15), "ankle_roll": (-0.1, 0.1), "knee": (-0.1, 0.2), "hip": (-0.1, 0.1),
           "torso": (-0.05, 0.05), "shoulder": (-0.15, 0.15), "elbow": (-0.15, 0.15), "wrist": (-0.15, 0.15)}


def _load(name):
    """Return a YAML file of the shipped policy."""
    with open(os.path.join(POLICY, name)) as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("off, ranges, in_place", [
    ([0.0, 0.0, 0.0], RANGES, True),
    ([-0.29, 0.19, 0.0], RANGES, True),       # an ankle and a knee under load, as the policy trained
    ([-0.31, 0.0, 0.0], RANGES, False),
    ([0.16, 0.0, 0.0], RANGES, False),        # the range is not the same both ways
    ([0.0, -0.14, 0.14], RANGES, True),       # a narrower trained range never tightens PREPOSE_TOL
    ([0.0, 0.0, 0.16], RANGES, False),
    ([-0.2, 0.0, 0.0], None, False),          # a policy without ranges: PREPOSE_TOL for every joint
    ([-0.14, 0.14, -0.14], None, True)])
def test_a_joint_is_in_place_within_what_the_policy_trained_from(off, ranges, in_place):
    """SAFETY: every joint has to be within its range, or PREPOSE_TOL where that is wider; one outside is named."""
    gate = PreposeGate(NAMES, DEFAULT, ranges, 1)
    assert gate.update(DEFAULT + off) is in_place
    worst = NAMES[int(np.argmax(np.abs(off)))]
    assert gate.off() == "" if in_place else gate.off().startswith(worst)


def test_settled_takes_ticks_in_a_row():
    """One tick out of place starts the count over."""
    gate = PreposeGate(NAMES, DEFAULT, RANGES, 3)
    away = DEFAULT + [0.0, 0.5, 0.0]
    assert [gate.update(q) for q in (DEFAULT, DEFAULT, away, DEFAULT, DEFAULT, DEFAULT)] == [False] * 5 + [True]


def test_the_joints_out_of_place_come_the_worst_first():
    """The text gives each joint's error and range."""
    gate = PreposeGate(NAMES, DEFAULT, RANGES, 1)
    gate.update(DEFAULT + [-0.35, 0.0, 0.5])
    assert gate.off() == ("torso_joint +0.500 rad off the pre-pose (from -0.15 to +0.15 is in place), "
                          "left_ankle_pitch_joint -0.350 rad off the pre-pose (from -0.30 to +0.15 is in place)")


@pytest.mark.parametrize("ranges", [{"left_ankel_joint": [-0.3, 0.1]}, {"torso_joint": [0.1, 0.2]},
                                    {"torso_joint": [0.1, -0.1]}, {"torso_joint": [float("nan"), 0.1]}])
def test_a_wrong_range_is_refused(ranges):
    """SAFETY: a misspelt joint or a range without 0 stops the node's start instead of being ignored."""
    with pytest.raises(ValueError, match="prepose_ranges"):
        PreposeGate(NAMES, DEFAULT, ranges, 1)


def test_the_shipped_ranges_are_the_ones_the_shipped_run_trained_from():
    """SAFETY: the deploy config's ranges are its own run's, for every joint; another run brings its own."""
    config = _load("h12.yaml")
    assert RUN in _load("export.yaml")["source"]["checkpoint"], "a new policy: give prepose_ranges and TRAINED its values"
    ranges = config["prepose_ranges"]
    assert list(ranges) == config["joint_names"]
    for joint, given in ranges.items():
        (trained,) = [value for part, value in TRAINED.items() if part in joint]
        assert tuple(given) == trained, joint
    assert PREPOSE_TOL == 0.15
