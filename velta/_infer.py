"""Operation contracts shared by graph capture, loading and planning."""

import math
from typing import get_args

import numpy as np

from . import _ir as ops
from ._ir import Elementwise, Input, Operation


def _check_array_shape(shape: tuple[int, ...], name: str) -> None:
    if len(shape) > 8:
        # The C runtime stores at most eight axes per tensor.
        raise ValueError(f"Invalid {name} shape {shape}: Velta supports at most 8 axes")
    # A zero-stride view checks NumPy's rank and size limits without a buffer.
    try:
        np.broadcast_to(np.float32(0), shape)
    except ValueError as exc:
        raise ValueError(f"Invalid {name} shape {shape}") from exc


def _image(name, shape):
    if len(shape) != 4 or 0 in shape:
        raise ValueError(f"{name} expects a nonempty NCHW image, got {shape}")
    return shape[1:]


def _windows(name, shape, kernel, stride, padding):
    channels, height, width = _image(name, shape)
    h, w = kernel
    sh, sw = stride
    height += padding[0] + padding[1]
    width += padding[2] + padding[3]
    _check_array_shape((1, channels, height, width), f"{name} padded image")
    if height < h or width < w:
        raise ValueError(f"{name} kernel {(h, w)} exceeds image {shape}")
    return (height - h) // sh + 1, (width - w) // sw + 1


def _plan_projection(
    path: str,
    op: ops.Projection,
    shape: tuple[int, ...],
) -> tuple[int, ...]:
    weight, bias, stride, padding, groups = op
    kind = "Linear" if stride is None else "Conv2d"
    name = f"layer {path} ({kind})"
    if len(weight.shape) != (2 if stride is None else 4):
        raise ValueError(f"{name} has invalid weight shape {weight.shape}")
    outputs, inputs = weight.shape[:2]
    if stride is None:
        features = shape[-1]
        result = (*shape[:-1], outputs)
    else:
        grid = _windows(name, shape, weight.shape[2:], stride, padding)
        if outputs == 0:
            raise ValueError(f"{name} needs at least one output channel")
        features = shape[1]
        if outputs % groups:
            raise ValueError(f"{name} output channels must be divisible by groups")
        inputs *= groups
        result = (1, outputs, *grid)
    if inputs != features:
        raise ValueError(f"{name} expects {inputs} features, got {features}")
    _check_array_shape(result, f"{name} output")
    if bias is not None and bias.shape != (outputs,):
        raise ValueError(f"Expected {name} bias shape {(outputs,)}, got {bias.shape}")
    return result


def _plan_norm(path: str, op: ops.Norm, features: int) -> ops.Norm:
    name = f"layer {path} ({op.kind})"
    if op.kind not in ("layernorm", "rmsnorm") or (
        op.kind == "rmsnorm" and op.bias is not None
    ):
        raise ValueError(f"Invalid norm at {name}")
    if type(op.eps) is not float or not math.isfinite(op.eps) or op.eps < 0:
        raise ValueError(f"{name} requires a finite nonnegative float eps")
    if features == 0:
        raise ValueError(f"{name} needs at least one feature")
    if op.features is not None and op.features != features:
        raise ValueError(f"{name} expects {op.features} features, got {features}")

    for a in (op.weight, op.bias):
        if a is not None and a.shape != (features,):
            raise ValueError(f"{name} expects parameter shape {(features,)}")
    return op._replace(features=features)


def infer(
    path: str,
    op: Operation,
    operands: tuple[tuple[int, ...], ...],
) -> tuple[Operation, tuple[int, ...]]:
    """Check one operation on static input shapes and return its output shape."""
    op, output = infer_spec(path, op, operands)
    return op, output.shape


def infer_spec(
    path: str,
    op: Operation,
    operands: tuple[tuple[int, ...], ...],
    *,
    types: tuple[str, ...] | None = None,
    frozen_source: bool = False,
) -> tuple[Operation, Input]:
    """Resolve one operation. Shape-only callers omit operand types."""
    name = f"layer {path} ({ops.kind(op)})"
    count = len(operands)
    arity = {ops.Param: 0, ops.Attention: 3, ops.Update: 3}.get(
        type(op), 2 if op in ("add", "mul", "gather", "le") else 1
    )
    if isinstance(op, ops.Concat):
        if count < 2:
            raise ValueError(f"{name} expects at least two inputs")
    elif count != arity and not (isinstance(op, ops.Attention) and count == 4):
        expected = ("no inputs", "one input", "two inputs", "three inputs")[arity]
        raise ValueError(f"{name} expects {expected}, got {count}")
    if isinstance(op, ops.Param):
        if not op.value.shape:
            raise NotImplementedError(f"{name} needs an array")
        _check_array_shape(op.value.shape, name)
        dtype = "float32" if op.value.dtype == np.uint16 else op.value.dtype.name
        return op, Input(dtype, op.value.shape)
    dtype = "float32"
    if types and "int8" in types and op != "gather":
        raise ValueError(f"{name} can only read an INT8 table via gather")
    if (
        types
        and op not in ("gather", "le")
        and not isinstance(op, (ops.Reshape, ops.Update, ops.Attention))
    ):
        if any(t != "float32" for t in types):
            raise ValueError(f"{name} requires float32, got {types}")
    result = operands[0]
    if op == "gather":
        if len(result) != 2:
            raise ValueError(f"{name} expects a (V,E) table")
        if types and (
            not frozen_source or types not in (("float32", "int32"), ("int8", "int32"))
        ):
            raise ValueError(f"{name} requires a frozen table and int32 indices")
        result = (*operands[1], result[1])
        _check_array_shape(result, name)
    elif isinstance(op, ops.Norm):
        op = _plan_norm(path, op, result[-1])
    elif isinstance(op, ops.Projection):
        result = _plan_projection(path, op, result)
    elif isinstance(op, ops.Pool):
        k, s, p = op
        for pair in (k, s):
            if len(pair) != 2 or min(pair) <= 0 or max(pair) >= 2**31:
                raise ValueError(f"{name} needs positive int32 kernel and stride pairs")
        if len(p) != 4 or any(not 0 <= v <= k[i // 2] // 2 for i, v in enumerate(p)):
            raise ValueError(f"{name} padding must be between zero and half the kernel")
        grid = _windows(name, result, k, s, p)
        result = (1, result[1], *grid)
    elif op == "global_avg":
        result = (1, _image(name, result)[0], 1, 1)
    elif isinstance(op, ops.Reshape):
        if types:
            dtype = types[0]
        if not all(type(d) is int and d >= -1 for d in op.shape):
            raise ValueError(f"{name} has invalid dimensions")
        # Infer -1 and check the element count without allocating a tensor.
        try:
            result = np.broadcast_to(np.float32(0), result).reshape(op.shape).shape
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if not result:
            raise ValueError(f"{name} needs an array")
        _check_array_shape(result, name)
    elif isinstance(op, ops.Permute):
        if (
            not all(type(d) is int for d in op.axes)
            or sorted(op.axes) != list(range(len(result)))
            or op.axes[0] != 0
        ):
            raise ValueError(f"{name} expects a permutation keeping the batch axis")
        result = tuple(result[i] for i in op.axes)
    elif isinstance(op, (ops.Slice, ops.Concat, ops.Update)):
        axis = op.axis
        if type(axis) is not int or not 0 < axis < len(result):
            raise ValueError(f"{name} needs a non-batch axis")
        before, after = result[:axis], result[axis + 1 :]
        if isinstance(op, ops.Update):
            index, src = operands[1:]
            if len(index) != 1 or src != (*before, *index, *after):
                raise ValueError(
                    f"{name} needs a vector index and matching source rows"
                )
            if types and (frozen_source or types != ("float32", "int32", "float32")):
                raise ValueError(
                    f"{name} requires a cache, int32 indices and float32 rows"
                )
        elif isinstance(op, ops.Slice):
            item = op.item
            if type(item) is int:
                if not -result[axis] <= item < result[axis]:
                    raise ValueError(
                        f"{name}: Index {item} out of range for axis {axis}"
                    )
                result = before + after
            elif type(item) is not slice or any(
                v is not None and type(v) is not int for v in (item.start, item.stop)
            ):
                raise ValueError(f"{name} has invalid bounds")
            else:
                start, stop, _ = item.indices(result[axis])
                result = (*before, max(0, stop - start), *after)
        else:
            if any(
                len(s) != len(result) or s[:axis] != before or s[axis + 1 :] != after
                for s in operands
            ):
                raise ValueError(f"{name} needs matching shapes except on axis {axis}")
            size = sum(s[axis] for s in operands)
            result = (*before, size, *after)
        _check_array_shape(result, name)
    elif isinstance(op, ops.Attention):
        q, key, v, *mask = operands
        if types and types != ("float32", "float32", "float32") + (
            ("bool",) if mask else ()
        ):
            if mask:
                raise ValueError(f"{name} requires float32 Q/K/V and a bool mask")
            raise ValueError(f"{name} requires float32, got {types}")
        if (
            any(len(s) != 4 or min(s) <= 0 for s in (q, key, v))
            or q[0] != key[0]
            or q[0] != 1
            or q[1] % key[1]
            or key[:3] != v[:3]
            or q[-1] != key[-1]
        ):
            raise ValueError(
                f"{name} expects (1,H,T,D), (1,Hkv,S,D), (1,Hkv,S,Dv) with H divisible by Hkv"
            )
        if type(op.causal) is not bool or type(op.gqa) is not bool:
            raise ValueError(f"{name} needs boolean causal and GQA flags")
        if not op.gqa and q[1] != key[1]:
            raise ValueError(f"{name} needs enable_gqa=True for unequal head counts")
        if op.causal and q[2] != key[2]:
            raise ValueError(f"{name} causal attention requires T == S")
        if op.scale is not None and (
            type(op.scale) not in (float, int) or not math.isfinite(op.scale)
        ):
            raise ValueError(f"{name} expects a finite scale")
        result = (*q[:3], v[-1])
        _check_array_shape(result, name)
        scores = (*q[:3], key[2])
        _check_array_shape(scores, name)
        if mask:
            if op.causal:
                raise ValueError(f"{name} cannot combine causal attention with a mask")
            aligned = (1,) * (4 - len(mask[0])) + mask[0]
            if len(aligned) > 4 or any(
                m not in (1, s) for m, s in zip(aligned, scores)
            ):
                raise ValueError(f"{name} cannot broadcast mask {mask[0]} to {scores}")
    elif op in ("add", "mul", "le"):
        if op == "le":
            if types and types[0] != types[1]:
                raise ValueError(
                    f"{name} needs matching bool, int32 or float32 operands"
                )
            dtype = "bool"
        try:
            result = np.broadcast_shapes(*operands)
        except ValueError as exc:
            raise ValueError(f"{name} cannot broadcast {operands}") from exc
        _check_array_shape(result, name)
    elif op not in get_args(Elementwise):
        raise NotImplementedError(f"Unsupported layer {path} ({op})")
    if types and dtype == "float32" and not ops.valid_input(dtype, result):
        raise ValueError(f"{name} must preserve batch size one")
    return op, Input(dtype, result)
