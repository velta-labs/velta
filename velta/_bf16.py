"""BF16 storage and ordered fp32 arithmetic. See docs/arithmetic.md."""

import math
import os
from functools import cache

import numpy as np

from ._ir import Q4_GROUP, QInt4, QInt8


def encode(x):
    bits = x.view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return np.where(np.isnan(x), 0x7FC0, rounded).astype(np.uint16)


def decode(x):
    return np.left_shift(x, 16, dtype=np.uint32).view(np.float32)


def nearest(x, scale, high=127, low=None):
    q = np.divide(x, scale, out=np.zeros_like(x), where=scale != 0)
    np.rint(q, out=q)
    np.clip(q, -high if low is None else low, high, out=q)
    return q.astype(np.int8, order="C")


def quantize(x, name="weight"):
    axes = tuple(range(1, x.ndim))
    scale = np.abs(x).max(axis=axes, keepdims=True, initial=0) / np.float32(127)
    if not np.isfinite(scale).all():
        raise ValueError(f"{name} must be finite")
    codes = nearest(x, scale)
    scale = scale.ravel()
    codes.flags.writeable = scale.flags.writeable = False
    return QInt8(codes, scale)


def pack4(q, scale):
    bits = q.view(np.uint8)
    codes = bits[:, ::2] & 15
    codes[:, : q.shape[1] // 2] |= bits[:, 1::2] << 4
    codes.flags.writeable = scale.flags.writeable = False
    return QInt4(codes, scale, q.shape)


def unpack4(w):
    q = np.empty(w.shape, np.int8)
    q[:, ::2] = ((w.codes & 15) ^ 8).astype(np.int8) - 8
    q[:, 1::2] = w.codes[:, : w.shape[1] // 2].view(np.int8) >> 4
    return q


def quantize_int4(x, name="weight"):
    n, k = x.shape
    groups = (k + Q4_GROUP - 1) // Q4_GROUP
    if k % Q4_GROUP:
        x = np.pad(x, ((0, 0), (0, -k % Q4_GROUP)))
    blocks = x.reshape(n, groups, Q4_GROUP)
    hi = blocks.max(axis=2)
    lo = -blocks.min(axis=2)
    if not (np.isfinite(hi).all() and np.isfinite(lo).all()):
        raise ValueError(f"{name} must be finite")
    # Adding +0.0 canonicalizes -0.0 scales from all-zero groups to +0.0.
    scale = encode(np.maximum(hi / np.float32(7), lo / np.float32(8)) + np.float32(0))
    q = nearest(blocks, decode(scale)[..., None], 7, -8)
    return pack4(q.reshape(x.shape)[:, :k], scale)


quantize4 = quantize_int4


def dot4(x, w):
    q = unpack4(w)
    total = np.zeros((*x.shape[:-1], w.shape[0]), np.float32)
    for g, scale in enumerate(decode(w.scale).T):
        cols = slice(g * w.group_size, (g + 1) * w.group_size)
        total += dot(x[..., cols], q[:, cols].T) * scale
    return total


@cache
@np.errstate(all="ignore")
def table(name):
    x = decode(np.arange(65536, dtype=np.uint16)).astype(np.float64)
    if name in ("relu", "relu6"):
        y = np.where(x < 0, 0, x)
        if name == "relu6":
            y = np.minimum(y, 6)
    elif name == "tanh":
        y = np.tanh(x)
    elif name == "exp":
        y = np.exp(x)
    elif name == "mish":
        y = x * np.tanh(np.log1p(np.exp(x)))
    elif name == "gelu":
        # Avoid cancellation in the negative tails of both GELUs.
        y = x * 0.5 * np.vectorize(math.erfc)(-x / math.sqrt(2))
    elif name in ("silu", "gelu_tanh"):
        t = x
        if name == "gelu_tanh":
            t = 2 * math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)
        y = x / (1 + np.exp(-t))
    else:
        raise ValueError(f"Unknown BF16 function {name}")

    # Round directly from float64. The only midpoint hits are tiny x/2
    # terms whose omitted positive quadratic correction breaks ties upward.
    positive = np.append(x[:0x7F80], 2.0**128)
    mid = (positive[:-1] + positive[1:]) * 0.5
    codes = np.searchsorted(mid, np.abs(y)).astype(np.uint16)
    codes[np.signbit(y)] |= 0x8000
    codes[np.isnan(y)] = 0x7FC0
    if name in ("silu", "gelu", "gelu_tanh"):
        codes[1:256:2] += 1  # Negative ties already rounded toward zero.
    if name in ("silu", "mish", "gelu", "gelu_tanh"):
        codes[0xFF80] = 0x8000  # Limit at -inf.
    codes.flags.writeable = False
    return codes


def _threads():
    value = os.getenv("VELTA_THREADS") or os.getenv("OMP_NUM_THREADS")
    if value is not None:
        try:
            return max(1, int(value))
        except ValueError:
            pass
    return min(4, os.cpu_count() or 1)


def lookup(name, x):
    return table(name)[x]


def depthwise(x, weight, shape, stride, padding):
    """Accumulate one kernel tap at a time across all channels and pixels."""
    if any(padding):
        x = np.pad(x, ((0, 0), (0, 0), padding[:2], padding[2:]))
    sh, sw = stride
    _, _, rows, cols = shape
    out = np.zeros(shape, np.float32)
    for i, j in np.ndindex(weight.shape[2:]):
        pixels = x[:, :, i : i + rows * sh : sh, j : j + cols * sw : sw]
        out += pixels * weight[:, 0, i, j, None, None]
    return out


def dot(a, b):
    """(..., M, K) by (K, N), one rounded outer product per update."""
    rows = math.prod(a.shape[:-1])
    out = np.zeros((*a.shape[:-1], b.shape[1]), np.float32)
    # Keep a contiguous accumulator and product in about 512 KiB of L2.
    width = max(1, 65536 // max(1, rows))
    columns = np.ascontiguousarray(np.moveaxis(a, -1, 0), dtype=np.float32)[..., None]
    for i in range(0, b.shape[1], width):
        # Convert INT8 once per panel only when multiple rows reuse it.
        cols = slice(i, i + width)
        panel = np.ascontiguousarray(b[:, cols], np.float32 if rows > 1 else None)
        acc = np.ascontiguousarray(out[..., cols])
        term = np.empty_like(acc)
        for x, w in zip(columns, panel):
            np.multiply(x, w, out=term)
            acc += term
        out[..., cols] = acc
    return out


def seqsum(x):
    """Sum each row left to right, including the initial positive zero."""
    terms = np.empty((*x.shape[:-1], x.shape[-1] + 1), np.float32)
    terms[..., 0] = 0
    terms[..., 1:] = x
    np.add.accumulate(terms, axis=-1, out=terms)
    return terms[..., -1:].copy()


def mean(x):
    return seqsum(x) / np.float32(x.shape[-1])


def norm(op, x):
    if op.kind == "layernorm":
        x = x - mean(x)
    rms = np.sqrt(mean(x * x) + np.float32(op.eps))
    return x * (np.float32(1) / rms)


def attention(scores, values, scale, visible=None):
    scores *= scale
    if visible is not None:
        np.add(scores, -np.inf, out=scores, where=~visible)
    peak = scores.max(axis=-1, keepdims=True, initial=-np.inf)
    e = decode(lookup("exp", encode(scores - peak)))
    out = dot(e, values) * (np.float32(1) / seqsum(e))
    return np.where(peak == -np.inf, np.float32(0), out)
