"""Layer descriptions shared by the model readers, compiler and CPU."""

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np


class QInt8(NamedTuple):
    codes: np.ndarray
    scale: np.ndarray

    @property
    def shape(self):
        return self.codes.shape

    @property
    def dtype(self) -> np.dtype:
        return self.codes.dtype

    @property
    def nbytes(self):
        return self.codes.nbytes + self.scale.nbytes


Q4_GROUP = 64


class QInt4(NamedTuple):
    codes: np.ndarray
    scale: np.ndarray
    shape: tuple[int, int]
    group_size: int = Q4_GROUP

    @property
    def dtype(self) -> np.dtype:
        return self.codes.dtype

    @property
    def nbytes(self):
        return self.codes.nbytes + self.scale.nbytes


Value = np.ndarray | QInt8 | QInt4


class Projection(NamedTuple):
    """Weights keep the output channel first. Storage order can vary."""

    weight: Value
    bias: np.ndarray | None
    stride: tuple[int, int] | None = None
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)
    groups: int = 1


class Pool(NamedTuple):
    kernel: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)


class Norm(NamedTuple):
    kind: Literal["layernorm", "rmsnorm"]
    eps: float
    weight: np.ndarray | None
    bias: np.ndarray | None
    # Keep the declared width even without affine parameters.
    features: int | None = None


class Param(NamedTuple):
    value: Value


class Reshape(NamedTuple):
    shape: tuple[int, ...]


class Permute(NamedTuple):
    axes: tuple[int, ...]


class Slice(NamedTuple):
    axis: int
    item: int | slice


class Concat(NamedTuple):
    axis: int


class Update(NamedTuple):
    axis: int


class Attention(NamedTuple):
    scale: float | None = None
    causal: bool = False
    gqa: bool = False


class Input(NamedTuple):
    dtype: str
    shape: tuple[int, ...]

    def width(self, float_bytes):
        return float_bytes if self.dtype == "float32" else np.dtype(self.dtype).itemsize


def valid_input(dtype, shape):
    if dtype == "bool":
        return 1 <= len(shape) <= 4 and (len(shape) < 4 or shape[0] == 1)
    if dtype == "float32" and len(shape) == 3 and shape[1] == 1:
        return True  # Sequence-first (T, 1, E).
    if dtype == "int32" and len(shape) == 1:
        return True
    return dtype in ("float32", "int32") and len(shape) >= 2 and shape[0] == 1


Arithmetic = Literal["float32", "bf16-int8", "bf16-int4"]
Elementwise = Literal[
    "relu", "relu6", "silu", "mish", "tanh", "gelu", "gelu_tanh", "add", "mul", "neg"
]
Operation = (
    Elementwise
    | Literal["global_avg", "gather", "le"]
    | Pool
    | Projection
    | Norm
    | Param
    | Reshape
    | Permute
    | Slice
    | Concat
    | Update
    | Attention
)
Layer = tuple[str, Operation, tuple[int, ...]]


def kind(op: Operation) -> str:
    if isinstance(op, str):
        return "compare" if op == "le" else op
    if isinstance(op, Projection):
        return "linear" if op.stride is None else "conv2d"
    if isinstance(op, Norm):
        return op.kind
    return {
        Pool: "max_pool2d",
        Param: "param",
        Reshape: "reshape",
        Permute: "permute",
        Slice: "slice",
        Concat: "concat",
        Attention: "attention",
        Update: "update",
    }[type(op)]


def is_view(op: Operation, round_inputs: tuple[int, ...] = ()) -> bool:
    """A reshape shares storage unless it must narrow a returned fp32 value."""
    return isinstance(op, Reshape) and not round_inputs


@dataclass(frozen=True, eq=False, slots=True)
class Step:
    """One use of an operation, with its shapes fixed at compile time."""

    path: str
    inputs: tuple[int, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    output_shape: tuple[int, ...]
    op: Operation
    activation_bytes: int
    parameter_bytes: int
    fp32_output: bool
    round_inputs: tuple[int, ...]

    @property
    def input_shape(self) -> tuple[int, ...]:
        return self.input_shapes[0]

    @property
    def view(self) -> bool:
        return is_view(self.op, self.round_inputs)

    @property
    def matrix(self) -> tuple[int, int, int] | None:
        """M rows or patches, K inputs per row and N output channels."""
        if not isinstance(self.op, Projection):
            return None
        weight, stride = self.op.weight, self.op.stride
        grid = self.output_shape[:-1] if stride is None else self.output_shape[2:]
        return math.prod(grid), math.prod(weight.shape[1:]), weight.shape[0]

    @property
    def scores(self) -> int:
        return math.prod(self.input_shape[1:3]) * self.input_shapes[1][2]

    @property
    def macs(self) -> int:
        if isinstance(self.op, Attention):
            return self.scores * (self.input_shape[-1] + self.output_shape[-1])
        matrix = self.matrix
        return 0 if matrix is None else math.prod(matrix)
