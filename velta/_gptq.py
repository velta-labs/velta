"""Offline GPTQ calibration. Only the stored projection codes change."""

import math
from dataclasses import replace

import numpy as np

from . import _bf16, _cpu
from ._ir import Param, Projection, QInt4, QInt8


def _quantize(weight, rtn, gram):
    q4 = isinstance(rtn, QInt4)
    codes = _bf16.unpack4(rtn) if q4 else rtn.codes.copy()
    scales = _bf16.decode(rtn.scale) if q4 else rtn.scale
    width = gram.shape[-1]
    n = len(weight) // len(gram)
    for i, g in enumerate(gram):
        d = np.diag(g)
        if not np.isfinite(d).all():
            raise ValueError("Expected finite calibration activations")
        if not d.any():
            continue  # No signal for this group. Keep its fp32 RTN codes.
        order = np.argsort(-d, kind="stable")
        h = g[np.ix_(order, order)]
        h.flat[:: width + 1] += 0.01 * d.mean()
        u = np.linalg.cholesky(np.linalg.inv(h)).T.copy()
        rows = slice(i * n, (i + 1) * n)
        w = weight[rows].reshape(n, width)
        v = np.ascontiguousarray(w[:, order].T, dtype=np.float64)
        scale = scales[rows].astype(np.float64)
        q = np.empty_like(v, dtype=np.int8)
        for start in range(0, width, 64):
            end = min(start + 64, width)
            errors = np.empty_like(v[start:end])
            for j in range(start, end):
                # Activation order can interleave columns from different K groups.
                s = scale[:, order[j] // rtn.group_size] if q4 else scale
                q[j] = _bf16.nearest(v[j], s, 7, -8) if q4 else _bf16.nearest(v[j], s)
                err = (v[j] - q[j] * s) / u[j, j]
                errors[j - start] = err
                v[j + 1 : end] -= u[j, j + 1 : end, None] * err
            v[end:] -= u[start:end, end:].T @ errors
        codes[rows].reshape(n, width)[:, order] = q.T
    if q4:
        return _bf16.pack4(codes, rtn.scale)
    codes.flags.writeable = False
    return QInt8(codes, rtn.scale)


# Bound the resident float64 Grams, except for a single wider layer.
_GRAM_BYTES = 2 << 30


def _batches(sizes):
    batch, total = [], 0
    for key, size in sizes.items():
        if batch and total + size > _GRAM_BYTES:
            yield batch
            batch, total = [], 0
        batch.append(key)
        total += size
    yield batch


def gram_shapes(layers, n):
    """Map each calibrated projection weight id to its Gram shape (G, K, K).

    `layers` holds (path, op, inputs) after `n` program inputs. Gathered tables
    keep RTN codes, so a projection tied to one gets no Gram. Each use of a
    shared weight adds to one Gram whose G is the lcm of its group counts.
    """
    layers = list(layers)
    tables = set()
    for _, op, inputs in layers:
        if op == "gather" and inputs and inputs[0] >= n:
            table = layers[inputs[0] - n][1]
            if isinstance(table, Param):
                tables.add(id(table.value))
    shapes = {}
    for _, op, _ in layers:
        if isinstance(op, Projection) and id(op.weight) not in tables:
            k = math.prod(op.weight.shape[1:])
            g = shapes.get(id(op.weight), (1,))[0]
            shapes[id(op.weight)] = math.lcm(g, op.groups), k, k
    return shapes


def peak_gram_bytes(layers, n):
    """Largest float64 Gram storage held during one calibration pass."""
    sizes = {key: 8 * math.prod(shape) for key, shape in gram_shapes(layers, n).items()}
    return max(sum(sizes[k] for k in batch) for batch in _batches(sizes))


def calibrate(program, layers, examples, calibration):
    # Replay with original weights and BF16 writes, including table lookups.
    replay, targets, last = {}, {}, {}
    steps = ((s.path, s.op, s.inputs) for s in program._plan)
    shapes = gram_shapes(steps, len(program._inputs))
    for step, (_, source, _) in zip(program._plan, layers, strict=True):
        op = step.op
        if isinstance(op, Param) and isinstance(op.value, QInt8):
            replay[step] = replace(step, op=Param(_bf16.encode(source.value)))
        elif isinstance(op, Projection):
            # Give BLAS the same layout for equivalent frontend weights.
            weight = np.ascontiguousarray(source.weight)
            replay[step] = replace(step, op=op._replace(weight=weight))
            key = id(op.weight)
            if key in shapes:
                targets[step] = key
                last[key] = step

    def collect(step, operands):
        key = targets.get(step)
        if key in grams:
            x = _bf16.decode(operands[0])
            m, k, _ = step.matrix
            if step.op.stride is None:
                z = np.ascontiguousarray(x).reshape(m, k).T[None]
            else:
                grid, _ = _cpu._grid(step.op, step.output_shape, x)
                z = _cpu._columns(grid).reshape(step.op.groups, k, m)
            z = z.astype(np.float64)
            # A use with fewer groups adds to G / groups consecutive Gram blocks.
            gram = grams[key].reshape(len(z), len(grams[key]) // len(z), k, k)
            gram += (z @ z.swapaxes(1, 2))[:, None]
        return _cpu.apply(replay.get(step, step), operands)

    def observations():
        count = 0
        for count, xs in enumerate(calibration, 1):
            if not isinstance(xs, tuple):
                raise ValueError("Expected a tuple of calibration inputs")
            inputs = program._values(xs, program._read)
            if any(x.dtype != t.dtype for x, t in zip(xs, examples)):
                raise ValueError("Calibration dtypes must match example_inputs")
            yield inputs
        if not count:
            raise ValueError("Expected nonempty calibration data")

    sizes = {key: 8 * math.prod(shapes[key]) for key in last}
    batches = list(_batches(sizes))
    samples = observations()
    if len(batches) > 1:
        # Snapshot indices and masks too: an iterator can reuse input buffers.
        samples = [
            [x if x.dtype == np.uint16 else x.copy() for x in xs] for xs in samples
        ]
    fitted = {}
    for batch in batches:
        grams = {key: np.zeros(shapes[key]) for key in batch}
        plan = program._plan
        if batch is not batches[-1]:
            end = max(j for j, s in enumerate(plan) if targets.get(s) in grams)
            plan = plan[: end + 1]
        for inputs in samples:
            _cpu.run(plan, program._last_use, inputs, execute=collect)
        for key in batch:
            step = last[key]
            fitted[key] = _quantize(
                replay[step].op.weight, step.op.weight, grams.pop(key)
            )

    plan = []
    for step in program._plan:
        if step in targets:
            step = replace(step, op=step.op._replace(weight=fitted[targets[step]]))
        plan.append(step)
    return replace(program, _plan=tuple(plan), _backing=None)
