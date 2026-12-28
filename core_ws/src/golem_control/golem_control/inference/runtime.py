"""
Run policy networks on TorchScript, explicit-LSTM TorchScript, or ONNX Runtime.

Each backend imports its ML library lazily inside its constructor, never at module import
time, so lightweight callers (golem_ompl, golem_skills, onboard PCs without onnxruntime)
pay zero ML import cost.
"""

from __future__ import annotations

import os

import numpy as np

__all__ = [
    'OnnxRuntime',
    'RecurrentTorchScriptRuntime',
    'TorchScriptRuntime',
    'WARMUP_CALLS',
    'load_runtime',
]

# Forward passes used when warming up TorchScript's profiling/optimizing executor
WARMUP_CALLS = 3


def _last_line(error: Exception) -> str:
    """Return the last non-empty line of error's message."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return lines[-1] if lines else type(error).__name__


class TorchScriptRuntime:
    """Run a TorchScript network (MLP or internal-buffer LSTM like ALMI) on CPU."""

    def __init__(self, path: str, reset: str | None, threads: int):
        """Load the TorchScript module at path and cap process thread pools."""
        import torch

        self._torch = torch
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self._module = torch.jit.load(path, map_location='cpu')
        self._module.eval()
        self._path = path
        self._reset = None
        if reset is not None:
            if not hasattr(self._module, reset):
                raise ValueError(f"the network {path} has no reset method '{reset}'")
            self._reset = getattr(self._module, reset)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Return the network's output for x."""
        tensor = self._torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        with self._torch.no_grad():
            return self._module(tensor.unsqueeze(0)).numpy().reshape(-1)

    def reset(self) -> None:
        """Call the network's reset method, if configured."""
        if self._reset is not None:
            self._reset()

    def _probe(self, size: int) -> np.ndarray:
        """Run once on zeros and restore internal buffers afterwards."""
        saved = [(buf, buf.clone()) for _, buf in self._module.named_buffers()]
        try:
            return self(np.zeros(size, dtype=np.float32))
        finally:
            with self._torch.no_grad():
                for buf, value in saved:
                    buf.copy_(value)

    def check(self, input_size: int, output_size: int) -> None:
        """Raise ValueError unless the network accepts input_size and returns output_size."""
        try:
            out = self._probe(input_size)
        except Exception as error:
            raise ValueError(
                f'the spec gives {input_size} inputs, which the network '
                f'{self._path} refuses: {_last_line(error)}'
            ) from None
        if out.size != output_size:
            raise ValueError(
                f'the network {self._path} returns {out.size} values, '
                f'not expected {output_size}'
            )

    def warm_up(self, input_size: int) -> None:
        """Warm up the TorchScript executor on zeros and restore state."""
        self._probe(input_size)


class RecurrentTorchScriptRuntime:
    """Run an explicit-state LSTM TorchScript actor forward(obs, h, c) -> (action, h, c)."""

    def __init__(self, path: str, threads: int = 1):
        """Load the recurrent TorchScript actor at path and initialize zero hidden state."""
        import torch

        self._torch = torch
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self._module = torch.jit.load(path, map_location='cpu')
        self._module.eval()
        self._path = path
        self.state_shape = (int(self._module.num_layers), 1, int(self._module.hidden_size))
        self.reset()

    def reset(self) -> None:
        """Zero LSTM hidden and cell states."""
        self._h = self._torch.zeros(self.state_shape)
        self._c = self._torch.zeros(self.state_shape)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Return the action for observation x and advance hidden state."""
        tensor = self._torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
        with self._torch.inference_mode():
            out, self._h, self._c = self._module(tensor, self._h, self._c)
        return out.squeeze(0).numpy().astype(np.float32)

    def check(self, input_size: int, output_size: int) -> None:
        """Raise ValueError unless input_size zeros yield output_size values."""
        saved_h, saved_c = self._h.clone(), self._c.clone()
        try:
            out = self(np.zeros(input_size, dtype=np.float32))
        except Exception as error:
            raise ValueError(
                f'the spec gives {input_size} inputs, which the network '
                f'{self._path} refuses: {_last_line(error)}'
            ) from None
        finally:
            self._h, self._c = saved_h, saved_c
        if out.size != output_size:
            raise ValueError(
                f'the network {self._path} returns {out.size} values, '
                f'not expected {output_size}'
            )

    def warm_up(self, input_size: int) -> None:
        """Run WARMUP_CALLS forward passes on zeros then reset hidden state."""
        zeros = np.zeros(input_size, dtype=np.float32)
        for _ in range(WARMUP_CALLS):
            self(zeros)
        self.reset()


class OnnxRuntime:
    """Run an ONNX network on CPU with sequential execution and spinning disabled."""

    def __init__(self, path: str, threads: int):
        """Open a single-threaded non-spinning CPU InferenceSession on path."""
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self._session = ort.InferenceSession(
            path, sess_options=options, providers=['CPUExecutionProvider']
        )
        self._path = path
        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f'the network {path} takes {len(inputs)} inputs, not one vector')
        self._input = inputs[0]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Return the network's output for x."""
        feed = np.asarray(x, dtype=np.float32)[None, :]
        return np.asarray(self._session.run(None, {self._input.name: feed})[0][0])

    def reset(self) -> None:
        """Do nothing: ONNX models here are stateless."""

    def check(self, input_size: int, output_size: int) -> None:
        """Raise ValueError unless the ONNX graph declares input_size and output_size."""
        declared = self._input.shape[-1]
        if declared != input_size:
            raise ValueError(
                f'the spec gives {input_size} inputs, the network {self._path} takes {declared}'
            )
        outputs = self._session.get_outputs()[0].shape[-1]
        if outputs != output_size:
            raise ValueError(
                f'the network {self._path} returns {outputs} values, '
                f'not expected {output_size}'
            )

    def warm_up(self, input_size: int) -> None:
        """Run once on zeros: onnxruntime's first call allocates session buffers."""
        self(np.zeros(input_size, dtype=np.float32))


def load_runtime(
    spec, share_dir: str, input_size: int, output_size: int
) -> TorchScriptRuntime | RecurrentTorchScriptRuntime | OnnxRuntime:
    """
    Build, validate, and optionally warm up the runtime specified by spec.

    spec.file is resolved relative to share_dir.
    """
    path = os.path.join(share_dir, spec.file)
    if not os.path.isfile(path):
        raise ValueError(f'the network {path} does not exist')
    runtime: TorchScriptRuntime | RecurrentTorchScriptRuntime | OnnxRuntime
    if spec.kind == 'torchscript':
        runtime = TorchScriptRuntime(path, spec.reset, spec.threads)
    elif spec.kind == 'recurrent_torchscript':
        runtime = RecurrentTorchScriptRuntime(path, spec.threads)
    else:
        runtime = OnnxRuntime(path, spec.threads)
    runtime.check(input_size, output_size)
    if spec.warmup:
        runtime.warm_up(input_size)
        runtime.reset()
    return runtime
