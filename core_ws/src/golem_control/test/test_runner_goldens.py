"""Replay the golden traces in test/golden/ through golem_control's PolicyRunner."""

import os

from ament_index_python.packages import get_package_share_directory
from golem_control.controllers.lower_policy import PolicyRunner
from golem_control.lifecycle.policy_spec import load_policy_spec
from golem_control.lifecycle.run_config import load_run_config
from golem_control.model.profile import load_profile
from golem_control.observations.registry import Latent, PolicyInput
import numpy as np
import pytest

GOLDEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'golden')
ATOL = 1e-6
LOOP_ATOL = 1e-5
GRAVITY_ATOL = 1e-7
ROUNDING_ATOL = 1e-8
POLICIES = ['walk', 'almi', 'fame', 'homie']
ROBOT = {'walk': 'h12', 'almi': 'h12', 'fame': 'h12', 'homie': 'g1'}


def _runner(name: str) -> PolicyRunner:
    """Return a fresh runner of policy name on its robot's sim run config."""
    if name == 'homie':
        pytest.importorskip('onnxruntime', reason='HOMIE runs on onnxruntime')
    robot = ROBOT[name]
    return PolicyRunner(
        load_profile(robot),
        load_run_config(robot, 'sim'),
        load_policy_spec(robot, name),
        get_package_share_directory('golem_control'),
    )


def _golden(name: str):
    """Return policy name's golden trace."""
    return np.load(os.path.join(GOLDEN_DIR, f'{name}.npz'))


def _recorded_targets(name: str, golden) -> np.ndarray:
    """Return golden targets clipped to the current spec's clip_targets."""
    limits = load_policy_spec(ROBOT[name], name).action.clip_targets
    if limits is None:
        return golden['targets']
    lower, upper = (np.asarray(side, dtype=golden['targets'].dtype) for side in limits)
    return np.clip(golden['targets'], lower, upper)


def _input(golden, i: int) -> PolicyInput:
    """Return the golden trace's PolicyInput at step i."""
    return PolicyInput(
        t=float(golden['t'][i]),
        q=golden['q'][i],
        dq=golden['dq'][i],
        quat_wxyz=golden['quat_wxyz'][i],
        gyro=golden['gyro'][i],
        cmd=golden['cmd'][i],
        height=float(golden['height'][i]),
    )


def _close(actual, expected, what: str, atol: float = ATOL) -> None:
    """Assert actual equals expected within atol."""
    actual = np.asarray(actual)
    assert actual.shape == expected.shape, what
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg=what)


@pytest.mark.parametrize('name', POLICIES)
def test_runner_matches_golden(name: str, torch_threads) -> None:
    """Verify PolicyRunner reproduces every golden step's input, output, targets and gains."""
    golden = _golden(name)
    runner = _runner(name)
    assert runner.name == name
    latent = [term for term in runner.observation.terms if isinstance(term, Latent)]

    net_input, net_output, targets, onsets, commands, heights = [], [], [], [], [], []
    enc_input, z = [], []
    for i in range(golden['t'].size):
        if golden['reset'][i]:
            runner.reset(golden['cmd'][i])
        legs = runner.step(_input(golden, i))
        net_input.append(runner.last_input)
        net_output.append(runner.last_output)
        targets.append(legs.q)
        onsets.append(runner.onset)
        commands.append(runner.command)
        heights.append(runner.height)
        _close(legs.kp, golden['kp'], f'kp at step {i}')
        _close(legs.kd, golden['kd'], f'kd at step {i}')
        for term in latent:
            enc_input.append(term.last_input)
            z.append(term.last_latent)

    _close(np.stack(net_input), golden['net_input'], 'net_input', LOOP_ATOL)
    _close(np.stack(net_output), golden['net_output'], 'net_output', LOOP_ATOL)
    _close(np.stack(targets), _recorded_targets(name, golden), 'targets')
    if name == 'almi':
        np.testing.assert_array_equal(np.array(onsets), golden['onset'])
        _close(np.stack(commands), golden['cmd_policy'], 'cmd_policy')
    else:
        assert not any(onsets)
    if name == 'homie':
        _close(np.stack(commands), golden['cmd_policy'], 'cmd_policy')
        _close(np.array(heights), golden['height_policy'], 'height_policy')
    if name == 'fame':
        assert len(latent) == 1
        _close(np.stack(enc_input), golden['enc_input'], 'enc_input')
        _close(np.stack(z), golden['z'], 'z')
    else:
        assert not latent
    if runner.spec.runtime.kind == 'torchscript':
        import torch

        assert torch.get_num_threads() == runner.spec.runtime.threads == 1


@pytest.mark.parametrize('name', POLICIES)
def test_first_step_differs_by_gravity_and_rounding(name: str, torch_threads) -> None:
    """First step agrees within gravity normalisation (< 1e-7) and float64 rounding (< 1e-8)."""
    golden = _golden(name)
    runner = _runner(name)
    runner.reset(golden['cmd'][0])
    runner.step(_input(golden, 0))
    gravity = np.zeros(runner.observation.size, dtype=bool)
    for where in runner.observation.newest('projected_gravity'):
        gravity[where] = True
    assert gravity.sum() == 3
    _close(runner.last_input[gravity], golden['net_input'][0][gravity], 'gravity', GRAVITY_ATOL)
    _close(runner.last_input[~gravity], golden['net_input'][0][~gravity], 'rest', ROUNDING_ATOL)
    _close(runner.last_output, golden['net_output'][0], 'net_output')
