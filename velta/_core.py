"""Freeze parameters and build a static execution plan."""

import math
from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np

from . import _bf16, _plan
from . import _ir as ops
from ._infer import _check_array_shape, infer_spec
from ._infer import infer as infer
from ._ir import Arithmetic as Arithmetic
from ._ir import Elementwise as Elementwise
from ._ir import Input, Layer, Step
from ._ir import Operation as Operation
from ._plan import lifetimes as _lifetimes
from ._program import _T, Program, _Read
from ._program import _read_numpy as _read_numpy
from ._program import load as load
from ._program import load_file as load_file


def build(
    layers: Iterable[Layer],
    specs: tuple[Input, ...],
    arithmetic: Arithmetic,
    read: _Read[_T],
    write: Callable[[np.ndarray], _T],
    *,
    output: int | tuple[int, ...] | None = None,
    frozen: bool = False,
) -> Program[_T]:
    """Check shapes on every pass. Only the first pass freezes parameters."""
    n = len(specs)
    if not n:
        raise ValueError("Expected at least one input")
    for dtype, shape in specs:
        if not ops.valid_input(dtype, shape):
            raise ValueError(
                f"Expected batch size 1 with at least two axes, an index vector or bool mask, got {dtype} {shape}"
            )
        _check_array_shape(shape, "input")

    layers = tuple(layers)
    if output is None:
        output = n + len(layers) - 1
    outputs = output if isinstance(output, tuple) else (output,)
    if not outputs or any(
        type(i) is not int or not 0 <= i < n + len(layers) for i in outputs
    ):
        raise ValueError("Invalid program outputs")

    # Gathered tables are INT8 per row, like projection weights. A table can
    # appear before its projection. Other frozen operands use BF16.
    bf16 = arithmetic != "float32"
    tables = set()
    if bf16 and not frozen:
        tables = {ids[0] for _, op, ids in layers if op == "gather" and ids}
    tied = set()
    if arithmetic == "bf16-int4" and tables:
        tied = {
            id(op.value)
            for i, (_, op, _) in enumerate(layers, n)
            if i in tables and isinstance(op, ops.Param)
        }
    arrays: dict[tuple[int, type | None], tuple[ops.Value, ops.Value]] = {}

    def freeze(a, storage=None, name="weight"):
        if a is None:
            return None
        # Share a source only when both uses have the same storage format.
        if frozen or not bf16:
            storage = None
        key = id(a), storage
        if key in arrays:
            return arrays[key][1]
        if frozen:
            b = a
        elif storage == np.int8:
            use_q4 = (
                arithmetic == "bf16-int4"
                and a.ndim == 2
                and min(a.shape) >= ops.Q4_GROUP
                and id(a) not in tied
            )
            b = _bf16.quantize_int4(a, name) if use_q4 else _bf16.quantize(a, name)
        else:
            if storage == np.uint16 and a.dtype == np.float32:
                b = _bf16.encode(a)
            elif a.dtype == np.bool_:
                # A bool view can contain any nonzero byte.
                b = a.view(np.uint8) != 0
            else:
                b = a.copy(order="C")
            b.flags.writeable = False
        arrays[key] = a, b  # Keep sources alive to prevent id reuse.
        return b

    float_bytes = 2 if bf16 else 4
    values = list(specs)
    widths = [x.width(float_bytes) for x in specs]
    sizes = [math.prod(x.shape) * w for x, w in zip(specs, widths)]
    returned = set(outputs)
    fp32: set[int] = set()
    params: dict[int, int] = {}  # bytes in each frozen operand or view
    last_use = [-1] * n
    plan = []
    for k, (path, op, inputs) in enumerate(layers):
        y = n + k
        for i in inputs:
            if type(i) is not int or not 0 <= i < y:
                raise ValueError(f"layer {path} has invalid input value {i}")
            last_use[i] = k
        name = f"layer {path} ({ops.kind(op)})"
        if isinstance(op, ops.Param):
            op = ops.Param(
                freeze(op.value, np.int8 if y in tables else np.uint16, name)
            )
            params[y] = op.value.nbytes
        operands = tuple(values[i].shape for i in inputs)
        types = tuple(values[i].dtype for i in inputs)
        op, spec = infer_spec(
            path,
            op,
            operands,
            types=types,
            frozen_source=bool(inputs) and inputs[0] in params,
        )
        result = spec.shape
        if isinstance(op, ops.Reshape) and inputs[0] in params:
            params[y] = params[inputs[0]]
        values.append(spec)
        # Keep a returned result once. Internal readers round it on load, even
        # when the reader is a reshape that would otherwise alias its input.
        computes = isinstance(op, (ops.Projection, ops.Norm, ops.Attention)) or op in (
            "add",
            "mul",
            "neg",
            "global_avg",
        )
        if bf16 and computes and y in returned:
            fp32.add(y)
        rounded = tuple(i for i in inputs if i in fp32)
        widths.append(4 if y in fp32 else values[y].width(float_bytes))
        size = 0 if y in params else math.prod(result) * widths[y]
        sizes.append(size)
        traffic = weights = 0
        if rounded or not isinstance(op, (ops.Param, ops.Reshape)):
            traffic = sum(sizes[i] for i in inputs) + size
            if op == "gather":
                weights = (
                    math.prod(operands[1]) * (result[-1] + 4)
                    if types[0] == "int8"
                    else size
                )
            else:
                weights = sum(params.get(i, 0) for i in set(inputs))
            if isinstance(op, (ops.Projection, ops.Norm)):
                storage = np.int8 if isinstance(op, ops.Projection) else None
                op = op._replace(
                    weight=freeze(op.weight, storage, name + " weight"),
                    bias=freeze(op.bias),
                )
                weights += sum(a.nbytes for a in (op.weight, op.bias) if a is not None)
        plan.append(
            Step(
                path, inputs, operands, result, op, traffic, weights, y in fp32, rounded
            )
        )
        last_use.append(-1)

    for i in outputs:
        if not ops.valid_input(*values[i]):
            raise ValueError("Output must have batch size one")
        last_use[i] = len(plan)  # Returning a value is a read after the final step.
    for k, step in enumerate(plan):
        if last_use[n + k] == -1:
            raise ValueError(f"layer {step.path} has an unused output")
    roots, end = _lifetimes(plan, last_use)
    # Only updates declare resident state. Ordinary elementwise reuse is local.
    input_views = set(range(n))
    updated = set()
    for y, step in enumerate(plan, n):
        if isinstance(step.op, ops.Update) and roots[y] != y:
            dest, index, src = step.inputs
            # The source read may already count as parameter traffic.
            written = math.prod(values[src].shape) * widths[dest]
            traffic = sizes[index] + sizes[src] + written
            plan[y - n] = replace(step, activation_bytes=traffic)
            if dest in input_views:
                updated.add(y)
        if step.view:
            for group in (input_views, updated):
                if step.inputs[0] in group:
                    group.add(y)
    aliases = tuple((j, roots[i]) for j, i in enumerate(outputs) if i in updated)
    macs = sum(step.macs for step in plan)
    parameter_bytes = sum(b.nbytes for _, b in arrays.values())
    moved = sum(step.activation_bytes + step.parameter_bytes for step in plan)
    offsets, arena = _plan.layout(roots, sizes, end, n, widths)
    peak = _plan.verify(plan, roots, sizes, last_use, offsets, arena)
    return Program(
        specs,
        output,
        tuple(values),
        aliases,
        tuple(plan),
        tuple(last_use),
        offsets,
        read,
        write,
        arithmetic,
        macs,
        parameter_bytes,
        peak,
        moved,
        arena,
    )
