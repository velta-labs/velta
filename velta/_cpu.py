"""Execute a compiled plan with NumPy."""

import math

import numpy as np

from . import _bf16
from . import _ir as ops
from ._ir import Step, Value


def _dot(a: np.ndarray, b: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    result = _bf16.dot(a, b) if np.int8 in (a.dtype, b.dtype) else a @ b
    if bias is not None:
        result += bias
    return result


def _columns(grid: np.ndarray) -> np.ndarray:
    """Pack each patch in channel, row, column order."""
    channels, rows, cols, h, w = grid.shape
    columns = grid.transpose(0, 3, 4, 1, 2)
    return np.ascontiguousarray(columns).reshape(channels * h * w, rows * cols)


def _grid(op, shape, x):
    weight, _, stride, padding, _ = op
    if any(padding):
        x = np.pad(x, ((0, 0), (0, 0), padding[:2], padding[2:]))
    _, _, rows, cols = shape
    h, w = weight.shape[2:]
    sh, sw = stride
    if (h, w) == stride:
        image = x[:, :, : rows * h, : cols * w]
        grid = image.reshape(-1, rows, h, cols, w).transpose(0, 1, 3, 2, 4)
    else:
        windows = np.lib.stride_tricks.sliding_window_view(x[0], (h, w), axis=(1, 2))
        grid = windows[:, ::sh, ::sw]
    return grid, x.size


def _project(op: ops.Projection, shape: tuple[int, ...], x: np.ndarray) -> np.ndarray:
    weight, bias, stride, _, groups = op
    if isinstance(weight, ops.QInt4):
        result = _bf16.dot4(x, weight)
        if bias is not None:
            result += bias
        return result
    if isinstance(weight, ops.QInt8):
        raw = op._replace(weight=weight.codes, bias=None)
        result = _project(raw, shape, x)
        channels = (-1,) if stride is None else (1, -1, 1, 1)
        result *= weight.scale.reshape(channels)
        if bias is not None:
            result += bias.reshape(channels)
        return result
    if stride is None:
        # A strided dot product can sum the same features in a different order.
        x = np.ascontiguousarray(x)
        if x.ndim > 2:
            x = x.reshape(math.prod(x.shape[:-1]), x.shape[-1])
        result = _dot(x, weight.T, bias)
        return result if len(shape) == 2 else result.reshape(shape)

    _, outputs, rows, cols = shape
    channels = weight.shape[1]
    if weight.dtype == np.int8 and groups == outputs and channels == 1:
        return _bf16.depthwise(x, weight, shape, stride, op.padding)
    grid, size = _grid(op, shape, x)
    weight = weight.reshape(outputs, -1)
    if bias is not None:
        bias = bias[:, None]
    if groups == 1 and grid.size <= size:
        return _dot(weight, _columns(grid), bias).reshape(shape)

    # Pack at most one group's worth of input patches at a time.
    capacity = size // groups // weight.shape[1]
    width = min(cols, capacity)
    height = capacity // width
    out = np.empty(shape, dtype=x.dtype)
    n = outputs // groups
    for g in range(groups):
        patches = grid[g * channels : (g + 1) * channels]
        target = slice(g * n, (g + 1) * n)
        b = None if bias is None else bias[target]
        for i in range(0, rows, height):
            for j in range(0, cols, width):
                block = patches[:, i : i + height, j : j + width]
                dst = out[0, target, i : i + height, j : j + width]
                dst[:] = _dot(weight[target], _columns(block), b).reshape(dst.shape)
    return out


@np.errstate(invalid="ignore", over="ignore")
def _attention(op, q, k, v, mask=None, *, bf16):
    _, heads, length, dim = q.shape
    group = heads // k.shape[1]
    if mask is not None:
        mask = np.broadcast_to(mask, (1, heads, length, k.shape[2]))
    scale = np.float32(1 / math.sqrt(dim) if op.scale is None else op.scale)
    out = np.empty((*q.shape[:3], v.shape[-1]), dtype=np.float32)
    # When splitting, use a multiple of common BLAS tile sizes (8, 12, 16).
    block = length if length <= 128 else 96
    for j, (keys, values) in enumerate(zip(k[0], v[0])):
        h = slice(j * group, (j + 1) * group)
        for start in range(0, length, block):
            rows = slice(start, start + block)
            queries = q[0, h, rows]
            scores = _bf16.dot(queries, keys.T) if bf16 else queries @ keys.T
            visible = None
            if op.causal:
                visible = (
                    np.arange(length)
                    <= np.arange(start, start + scores.shape[1])[:, None]
                )
            elif mask is not None:
                visible = mask[0, h, rows]
            if bf16:
                out[0, h, rows] = _bf16.attention(scores, values, scale, visible)
                continue
            scores *= scale
            if visible is not None:
                # Add the mask so NaNs in masked keys still propagate.
                np.add(scores, -np.inf, out=scores, where=~visible)
            peak = scores.max(axis=-1, keepdims=True)
            scores -= peak
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=-1, keepdims=True)
            np.copyto(scores, 0, where=peak == -np.inf)
            out[0, h, rows] = scores @ values
            del scores  # Release this block before allocating the next one.
    return out


def operands(step, values):
    return tuple(
        _bf16.encode(values[i]) if i in step.round_inputs else values[i]
        for i in step.inputs
    )


def apply(step: Step, operands, *, inplace=False) -> Value:
    op = step.op
    if isinstance(op, ops.Param):
        return op.value
    x = operands[0]
    if isinstance(op, ops.Reshape):
        return x.reshape(step.output_shape)
    if isinstance(op, ops.Permute):
        return x.transpose(op.axes).copy()
    if isinstance(op, ops.Slice):
        return x[(slice(None),) * op.axis + (op.item,)].copy()
    if isinstance(op, ops.Concat):
        return np.concatenate(operands, axis=op.axis)
    if op == "gather" or isinstance(op, ops.Update):
        ids = operands[1]
        limit = x.shape[0] if op == "gather" else x.shape[op.axis]
        name = f"step {step.path} ({ops.kind(op)})"
        if ids.size and (ids.min() < 0 or ids.max() >= limit):
            raise ValueError(f"{name} requires indices in [0, {limit})")
        if op == "gather":
            if isinstance(x, ops.QInt8):
                return _bf16.encode(x.codes[ids] * x.scale[ids, None])
            return x[ids]
        if np.unique(ids).size != ids.size:
            raise ValueError(f"{name} rejects duplicate indices")
        dest = x if inplace else x.copy()
        src = operands[2]
        if np.shares_memory(dest, src):
            src = src.copy()
        np.moveaxis(dest, op.axis, 0)[ids] = np.moveaxis(src, op.axis, 0)
        return dest
    bf16 = x.dtype == np.uint16
    if bf16:
        if op in ("silu", "mish", "tanh", "gelu", "gelu_tanh", "relu", "relu6"):
            return _bf16.lookup(op, x)
        operands = tuple(
            _bf16.decode(a) if a.dtype == np.uint16 else a for a in operands
        )
        x = operands[0]
    if op == "le":
        return x <= operands[1]
    if isinstance(op, ops.Attention):
        x = _attention(op, *map(np.ascontiguousarray, operands), bf16=bf16)
    elif op == "neg":
        x = -x
    elif isinstance(op, ops.Projection):
        x = _project(op, step.output_shape, x)
    elif isinstance(op, ops.Pool):
        kernel, (sh, sw), p = op
        if any(p):
            x = np.pad(x, ((0, 0), (0, 0), p[:2], p[2:]), constant_values=-np.inf)
        windows = np.lib.stride_tricks.sliding_window_view(x, kernel, axis=(2, 3))
        grid = windows[:, :, ::sh, ::sw]
        # Keep the first maximum (including signed zero) and the last NaN.
        x = np.full(step.output_shape, -np.inf, dtype=x.dtype)
        for i, j in np.ndindex(kernel):
            pixel = grid[..., i, j]
            np.copyto(x, pixel, where=(pixel > x) | np.isnan(pixel))
    elif op == "global_avg":
        if bf16:
            x = _bf16.mean(x.reshape(*x.shape[:2], -1)).reshape(step.output_shape)
        else:
            x = np.ascontiguousarray(x).mean(axis=(2, 3), keepdims=True)
    elif isinstance(op, ops.Norm):
        if bf16:
            x = _bf16.norm(op, x)
        else:
            # Strided reductions can sum features in a different order.
            x = np.ascontiguousarray(x)
            if op.kind == "layernorm":
                x = x - x.mean(axis=-1, keepdims=True)
            rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + np.float32(op.eps))
            x = x / rms if op.kind == "layernorm" else x * (1 / rms)
        if op.weight is not None:
            x *= op.weight
        if op.bias is not None:
            x += op.bias
    elif op == "add":
        x = x + operands[1]
    elif op == "mul":
        x = x * operands[1]
    elif op in ("relu", "relu6"):
        # PyTorch preserves the sign of zero.
        x = np.where(x < 0, 0, x)
        if op == "relu6":
            np.minimum(x, 6, out=x)
    elif op == "silu":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            x = x / (1 + np.exp(-x))
    elif op == "mish":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            x = x * np.tanh(np.where(x > 20, x, np.log1p(np.exp(x))))
    elif op == "tanh":
        x = np.tanh(x)
    elif op == "gelu_tanh":
        # Bound the cubic where tanh already rounds to ±1.
        z = np.clip(x, -8, 8)
        t = np.tanh(math.sqrt(2 / math.pi) * z * (1 + 0.044715 * z * z))
        x = x * (0.5 + 0.5 * t)
    elif op == "gelu":
        erf = np.vectorize(math.erf, otypes=[np.float32])
        x = x * (0.5 + 0.5 * erf(x / math.sqrt(2)))
    else:
        raise NotImplementedError(f"Unsupported step at {step.path}")
    return _bf16.encode(x) if bf16 and not step.fp32_output else x


def run(
    plan: tuple[Step, ...],
    last_use: tuple[int, ...],
    xs: list[np.ndarray],
    *,
    execute=None,
) -> dict[int, Value]:
    execute = execute or apply
    values: dict[int, Value] = dict(enumerate(xs))
    for k, step in enumerate(plan):
        x = execute(step, operands(step, values))
        values[len(xs) + k] = x
        for i in step.inputs:
            if last_use[i] == k:
                values.pop(i, None)
    return values


def run_arena(
    plan: tuple[Step, ...],
    offsets: tuple[int, ...],
    arena_bytes: int,
    xs: list[np.ndarray],
) -> list[Value]:
    arena = np.empty(arena_bytes, dtype=np.uint8)
    values: list[Value] = []
    for i, x in enumerate(xs):
        out = np.ndarray(x.shape, x.dtype, arena, offsets[i])
        out[:] = x
        values.append(out)
    for i, step in enumerate(plan, len(xs)):
        args = operands(step, values)
        reuse = (
            isinstance(step.op, ops.Update) and offsets[i] == offsets[step.inputs[0]]
        )
        result = apply(step, args, inplace=reuse)
        if not reuse and not step.view and not isinstance(step.op, ops.Param):
            out = np.ndarray(step.output_shape, result.dtype, arena, offsets[i])
            out[:] = result
            result = out
        values.append(result)
    return values
