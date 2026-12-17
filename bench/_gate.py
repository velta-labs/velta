"""Shared program construction and output checks."""

import ctypes as ct
import math
import os
import platform
from importlib import import_module

import numpy as np

from velta import _core
from velta import _layers as ops


def build(arithmetic, xs, nodes, output=None, *, frozen=False):
    specs = tuple(ops.Input(x.dtype.name, x.shape) for x in xs)
    layers = [(ops.kind(op), op, inputs) for op, inputs in nodes]
    return _core.build(
        layers, specs, arithmetic, np.asarray, np.asarray, output=output, frozen=frozen
    )


def backend(name):
    if name in ("run_numpy", "simulate"):
        return getattr(_core.Program, name)
    module, sep, attr = name.partition(":")
    if not sep:
        raise ValueError("Expected run_numpy, simulate or module:callable")
    return getattr(import_module(module), attr)


def check(expected, actual, label, mode="exact", *, rtol=1e-4, atol=1e-5):
    if isinstance(expected, tuple):
        if not isinstance(actual, tuple) or len(actual) != len(expected):
            raise AssertionError(f"{label} expected {len(expected)} outputs")
        for i, (a, b) in enumerate(zip(expected, actual)):
            check(a, b, f"{label} output {i}", mode, rtol=rtol, atol=atol)
        return
    a, b = expected, actual
    if not isinstance(b, np.ndarray) or a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(
            f"{label} expected {a.shape} {a.dtype}, got "
            f"{getattr(b, 'shape', None)} {getattr(b, 'dtype', type(b))}"
        )
    bits = f"u{a.itemsize}"
    left, right = a.view(bits), b.view(bits)
    if mode == "fast" and a.dtype == np.float32:
        equal = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    else:
        equal = left == right
    if not equal.all():
        idx = tuple(map(int, np.unravel_index(equal.argmin(), a.shape)))
        width = a.itemsize * 2
        raise AssertionError(
            f"{label} {a.shape} at {idx} expected 0x{left[idx]:0{width}x}, "
            f"got 0x{right[idx]:0{width}x}"
        )


def check_vnni(
    expected,
    actual,
    label,
    *,
    rms_tol=2e-2,
    rtol=2e-2,
    elem_rms_tol=5e-2,
    atol=1e-4,
):
    """Verify fast W8A8 (G=64 dynamic u8) outputs: exact NaN/Inf + bounded RMS & per-element error."""
    if isinstance(expected, tuple):
        if not isinstance(actual, tuple) or len(actual) != len(expected):
            raise AssertionError(f"{label} expected {len(expected)} outputs")
        for i, (a, b) in enumerate(zip(expected, actual)):
            check_vnni(
                a,
                b,
                f"{label} output {i}",
                rms_tol=rms_tol,
                rtol=rtol,
                elem_rms_tol=elem_rms_tol,
                atol=atol,
            )
        return
    a, b = expected, actual
    if not isinstance(b, np.ndarray) or a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(
            f"{label} expected {a.shape} {a.dtype}, got "
            f"{getattr(b, 'shape', None)} {getattr(b, 'dtype', type(b))}"
        )
    if a.dtype != np.float32:
        check(a, b, label, "exact")
        return
    if not (
        np.array_equal(np.isnan(a), np.isnan(b))
        and np.array_equal(np.isposinf(a), np.isposinf(b))
        and np.array_equal(np.isneginf(a), np.isneginf(b))
    ):
        raise AssertionError(f"{label} {a.shape} non-finite pattern mismatch")
    fin = np.isfinite(a)
    if not fin.any():
        return
    af, bf = a[fin].astype(np.float64), b[fin].astype(np.float64)
    diff = np.abs(af - bf)
    rms_a = float(np.sqrt(np.mean(af * af)))
    rms_err = float(np.sqrt(np.mean(diff * diff)))
    if rms_err > rms_tol * rms_a + atol:
        raise AssertionError(
            f"{label} {a.shape} rms_err={rms_err:.6g} exceeds "
            f"{rms_tol} * rms({rms_a:.6g}) + {atol}"
        )
    bound = rtol * np.abs(af) + elem_rms_tol * rms_a + atol
    ok = diff <= bound
    if not ok.all():
        i = int(ok.argmin())
        raise AssertionError(
            f"{label} {a.shape} expected {af[i]:.6g}, got {bf[i]:.6g} "
            f"(diff={diff[i]:.6g} > {bound[i]:.6g}, rms={rms_a:.6g})"
        )


def cpu_features():
    """Report dispatch features when available, including any runtime overrides."""
    from velta import _native

    try:
        fn = _native._lib().velta_cpu_features
    except (RuntimeError, AttributeError):
        return platform.machine()
    fn.restype = ct.c_char_p
    return fn().decode()


def vnni_active(target):
    """Whether target runs a dynamic-INT8 fast backend (AVX-VNNI or ARM64 DotProd)."""
    if target != "velta._native:run_fast":
        return False
    feats = cpu_features()
    return "AVX-VNNI" in feats or "DotProd" in feats


def _step_uses_vnni(step, *, force=False):
    """Mirror kernels/x86/fast_vnni.c dispatch criteria for bf16-int8 steps."""
    op = step.op
    if not isinstance(op, ops.Projection) or not isinstance(op.weight, ops.QInt8):
        return False
    y_count = math.prod(step.output_shape)
    if not y_count:
        return False
    if op.stride is None:
        n, k = op.weight.shape
        m = y_count // n
        if not k:
            return False
        if force:
            return True
        if m == 1:
            return k >= 64 and n * k >= 16384
        return k >= 16 and m * n * k >= 8192
    c_in = step.input_shape[1]
    c_out, c_in_g, kh, kw = op.weight.shape
    if op.groups == c_in and c_in == c_out:
        return False
    if (kh, kw) == (1, 1) and op.stride == (1, 1) and op.padding == (0, 0, 0, 0):
        return False
    k = c_in_g * kh * kw
    if not k:
        return False
    if force:
        return True
    return k >= 32 and y_count * k >= 32768


def _step_uses_sdot(step, *, force=False):
    """Mirror kernels/arm64/fast_sdot.c dispatch criteria for Q8 and Q4 steps."""
    op = step.op
    if not isinstance(op, ops.Projection) or not isinstance(
        op.weight, (ops.QInt8, ops.QInt4)
    ):
        return False
    y_count = math.prod(step.output_shape)
    if not y_count:
        return False
    if op.stride is None:
        n, k = op.weight.shape
        m = y_count // n
        if not k:
            return False
        if force:
            return True
        if m == 1:
            return k >= 64 and n * k >= 16384
        return k >= 64 and m * n * k >= 16384
    c_in = step.input_shape[1]
    c_out, c_in_g, kh, kw = op.weight.shape
    if op.groups == c_in and c_in == c_out:
        return False
    if (kh, kw) == (1, 1) and op.stride == (1, 1) and op.padding == (0, 0, 0, 0):
        return False
    k = c_in_g * kh * kw
    if not k:
        return False
    if force:
        return True
    return k >= 64 and y_count * k >= 32768


def vnni_outputs(program, *, force=None):
    """Return a bool per program output depending on a dynamic-INT8 fast kernel."""
    feats = cpu_features()
    is_sdot = "DotProd" in feats
    if is_sdot:
        if program.arithmetic not in ("bf16-int8", "bf16-int4"):
            return (False,) * len(program._outputs)
        if force is None:
            force = os.getenv("VELTA_SDOT") in ("2", "force")
        pred = _step_uses_sdot
    else:
        if program.arithmetic != "bf16-int8":
            return (False,) * len(program._outputs)
        if force is None:
            force = os.getenv("VELTA_VNNI") in ("2", "force")
        pred = _step_uses_vnni
    n = len(program._inputs)
    tainted = [False] * (n + len(program._plan))
    for y, step in enumerate(program._plan, n):
        tainted[y] = pred(step, force=force) or any(tainted[i] for i in step.inputs)
    return tuple(tainted[i] for i in program._outputs)


def check_outputs(program, expected, actual, label, mode="exact", *, vnni=False):
    """Verify program outputs, relaxing only those that actually depend on VNNI/sdot steps."""
    uses = (
        vnni_outputs(program)
        if vnni and mode == "fast"
        else (False,) * len(program._outputs)
    )
    elem_tol = 8e-2 if program.arithmetic == "bf16-int4" else 5e-2
    if isinstance(expected, tuple):
        if not isinstance(actual, tuple) or len(actual) != len(expected):
            raise AssertionError(f"{label} expected {len(expected)} outputs")
        for i, (a, b, is_vnni) in enumerate(zip(expected, actual, uses, strict=True)):
            item_label = f"{label} output {i}"
            if is_vnni:
                check_vnni(a, b, item_label, elem_rms_tol=elem_tol)
            else:
                check(a, b, item_label, mode)
        return
    if uses[0]:
        check_vnni(expected, actual, label, elem_rms_tol=elem_tol)
    else:
        check(expected, actual, label, mode)
