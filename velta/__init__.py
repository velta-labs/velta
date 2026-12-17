"""Batch-one inference that runs the same in NumPy, on native CPUs, CUDA and Metal.

Compile with compile(), save with Program.save(), and load a path or bytes
with load(). Use load_file() for an explicit read-only file mapping. The
optional native runtime (libvelta) runs on the CPU, and on NVIDIA GPUs (CUDA)
or Apple GPUs (Metal) through device plugins. LeRobot policies export with
velta.lerobot.export() and run with velta.lerobot.VeltaPolicy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING, get_args, overload

from . import _core
from ._core import Program as Program
from ._core import load as load
from ._core import load_file as load_file
from ._execution import Backend as Backend
from ._execution import Device as Device
from ._execution import Mode as Mode
from ._flight import FlightRecorder as FlightRecorder
from ._flight import audit as audit
from ._flight import replay as replay
from ._layers import Arithmetic as Arithmetic

__all__ = [
    "Arithmetic",
    "Backend",
    "Device",
    "FlightRecorder",
    "Mode",
    "Program",
    "audit",
    "compile",
    "load",
    "load_file",
    "replay",
]

if TYPE_CHECKING:
    import tinygrad
    import torch


# Match lists first. With PyTorch absent, mypy treats its types as Any.
@overload
def compile(
    model: list,
    example_inputs: tuple[tinygrad.Tensor],
    *,
    arithmetic: Arithmetic = "float32",
    calibration: Iterable[tuple[tinygrad.Tensor, ...]] | None = None,
) -> Program[tinygrad.Tensor]: ...


@overload
def compile(
    model: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    *,
    arithmetic: Arithmetic = "float32",
    calibration: Iterable[tuple[torch.Tensor, ...]] | None = None,
) -> Program[torch.Tensor]: ...


@overload
def compile(
    model: Callable[..., tinygrad.Tensor | tuple[tinygrad.Tensor, ...]],
    example_inputs: tuple[tinygrad.Tensor, ...],
    *,
    arithmetic: Arithmetic = "float32",
    calibration: Iterable[tuple[tinygrad.Tensor, ...]] | None = None,
) -> Program[tinygrad.Tensor]: ...


def compile(
    model, example_inputs, *, arithmetic: Arithmetic = "float32", calibration=None
) -> Program:
    """Freeze one static graph from a PyTorch module or a tinygrad callable.

    PyTorch modules are traced with torch.fx. A tinygrad model is any
    callable on tensors, or a layer list for Tensor.sequential.

    Pass a tuple of batch-one CPU tensors. Use float32 for data and
    int32 for indices (PyTorch also accepts int64). The program takes tensors of the
    same shapes and returns a tensor or a flat tuple in the same framework.
    Linear, LayerNorm and RMSNorm act on the last axis. Conv2d supports
    groups and zero padding on NCHW images. A following BatchNorm2d folds
    into Conv2d in evaluation mode. Flatten keeps the batch axis.
    In-place ReLU, ReLU6, SiLU and Mish require an unshared intermediate.
    Dropout is skipped in evaluation mode and rejected during training.
    Choose "bf16-int8" or "bf16-int4" for BF16 activations and quantized weights.
    Supply calibration tuples matching example_inputs for GPTQ projection
    weights in either mode. Without them weights round to nearest.
    """
    if arithmetic not in get_args(Arithmetic):
        raise ValueError(
            "Expected arithmetic to be 'float32', 'bf16-int8' or 'bf16-int4'"
        )
    if calibration is not None and arithmetic == "float32":
        raise ValueError("calibration requires bf16-int8 or bf16-int4 arithmetic")
    if not isinstance(example_inputs, tuple) or not example_inputs:
        raise ValueError("Expected example_inputs to be a nonempty tuple")
    x = example_inputs[0]
    # A layer list or a tinygrad input selects tinygrad without importing it.
    tinygrad_input = type(x).__module__.partition(".")[0] == "tinygrad"
    framework = "tinygrad" if type(model) is list or tinygrad_input else "torch"
    if type(model) is list and len(example_inputs) != 1:
        raise ValueError("A layer list requires example_inputs to be a tuple (x,)")
    if find_spec(framework) is None:
        raise ModuleNotFoundError(
            "Use torch.nn.Module for PyTorch or a layer list for tinygrad. "
            f"The {framework} package is missing. Install it with "
            f"pip install -e '.[{framework}]' "
            "from a source checkout.",
            name=framework,
        )
    frontend = import_module(f"._{framework}", __name__)
    specs = tuple(frontend.spec(t) for t in example_inputs)
    layers, output = frontend.capture(model, specs)
    program = _core.build(
        layers, specs, arithmetic, frontend.read, frontend.write, output=output
    )
    if calibration is None:
        return program
    from . import _gptq

    return _gptq.calibrate(program, layers, example_inputs, calibration)
