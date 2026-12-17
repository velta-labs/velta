"""The Metal plugin matches the CPU runtime and leaves CPU-only installations usable."""

import os
import shutil
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

import numpy as np

import velta
from bench import fuzz
from bench._gate import build, check
from tests.test_program import HEADER, PARAMS, checked
from velta import _bf16, _native
from velta import _layers as ops
from velta.__main__ import main

MODEL = checked(HEADER + PARAMS)
X = np.array([[1, 2, 4]], "f4")
TOOLS = shutil.which("make") and shutil.which("cc")
UNAVAILABLE = ("Cannot load libvelta_metal.dylib", "no Metal device")


def subnormal(bits, shape):
    return np.full(shape, bits, "u4").view("f4")


@unittest.skipUnless(TOOLS, "needs make and cc")
class TestBoundary(unittest.TestCase):
    @unittest.skipUnless(shutil.which("otool"), "needs otool")
    def test_cpu_linkage(self):
        deps = subprocess.check_output(["otool", "-L", _native._build()], text=True)
        self.assertNotIn("Metal.framework", deps)
        self.assertNotIn("libvelta_metal", deps)

    def test_missing_plugin_and_abi(self):
        program = velta.load(MODEL, backend="native")
        for path, message in (
            ("/nonexistent/libvelta_metal.dylib", "VELTA_METAL_LIB"),
            (str(_native._build()), "ABI mismatch"),
        ):
            with patch.dict(os.environ, VELTA_METAL_LIB=path):
                check(program.run_numpy(X), program(X), "cpu")
                with self.assertRaisesRegex(RuntimeError, message):
                    program.run_native(X, device="metal")


@unittest.skipUnless(TOOLS and sys.platform == "darwin", "needs macOS, make and cc")
class TestMetal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            velta.load(MODEL, device="metal")(X)
        except RuntimeError as exc:
            if any(msg in str(exc) for msg in UNAVAILABLE):
                raise unittest.SkipTest(str(exc)) from exc
            raise

    def same(
        self, xs, steps, output=None, arithmetic="bf16-int8", rtol=1e-4, atol=1e-5
    ):
        """Exact Metal matches the CPU bit for bit. Fast stays within tolerance."""
        p = build(arithmetic, xs, steps, output)
        expected = p.run_native(*xs, device="cpu", mode="exact")
        exact = "fast" if arithmetic == "float32" else "exact"
        check(expected, p.run_native(*xs, device="metal", mode="exact"), "exact", exact)
        actual = p.run_native(*xs, device="metal", mode="fast")
        check(expected, actual, "fast", "fast", rtol=rtol, atol=atol)
        return expected

    def test_cli_and_doctor(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            model = Path(tmp) / "model.velta"
            model.write_bytes(MODEL)
            inputs, outputs = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
            np.savez(inputs, X)
            args = [str(model), "--device", "metal"]
            main(["run", *args, str(inputs), "-o", str(outputs)])
            program = velta.load(MODEL, backend="numpy")
            with np.load(outputs) as archive:
                check(program(X), archive["arr_0"], "metal run")
            main(["bench", *args, "--samples", "2", "--warmup", "1"])
            self.assertIn(
                "backend: native | device: metal | mode: exact", out.getvalue()
            )
            x = np.random.default_rng(0).standard_normal(X.shape, dtype=np.float32)
            self.assertIn(sha256(program(x).tobytes()).hexdigest(), out.getvalue())
            main(["doctor"])
            self.assertIn("Metal plugin: found", out.getvalue())

    def test_file_and_cli(self):
        root = _native._RUNTIME
        subprocess.run(
            ["make", "-C", root, "velta-run"], check=True, capture_output=True
        )
        with TemporaryDirectory() as tmp:
            file, src, dest = [Path(tmp) / s for s in ("model.velta", "x", "y")]
            file.write_bytes(MODEL)
            X.tofile(src)
            args = [file, "--device", "metal", "--mode", "fast"]
            cli = root / "velta-run"
            p = velta.load_file(file, device="metal", mode="fast")
            for x in (X, -X, X):
                check(p.run_numpy(x), p(x), "replay")
            subprocess.check_output([cli, "run", *args, src, "-o", dest])
            check(p(X), np.fromfile(dest, "f4").reshape(p.output_shape), "run")
            out = subprocess.check_output(
                [cli, "bench", *args, "--samples", "3"], text=True
            )
            self.assertIn("median ms", out)

    def test_quick_fuzz(self):
        # One trial covers float32, bf16-int8 and bf16-int4.
        for mode in ("exact", "fast"):
            with self.subTest(mode=mode):
                fuzz.run(0, 1, mode, f"velta._native:run_metal_{mode}")

    @np.errstate(all="ignore")
    def test_q4_widths_shapes_and_specials(self):
        rng = np.random.default_rng(42)
        for m, n, k in ((3, 65, 64), (1, 77, 129), (4, 128, 256), (50, 96, 720)):
            with self.subTest(shape=(m, n, k)):
                x = rng.standard_normal((1, m, k), dtype="f4")
                w = rng.standard_normal((n, k), dtype="f4")
                b = rng.standard_normal(n, dtype="f4")
                p = build("bf16-int4", (x,), [(ops.Projection(w, b), (0,))])
                expected = p.run_numpy(x)
                check(expected, p.run_native(x, device="metal"), "q4 exact")
                check(
                    expected, p.run_native(x, device="metal", mode="fast"), "q4", "fast"
                )
        # Ordered group-64 sums, signed zeros, NaNs, Infs and subnormals.
        x = np.zeros((1, 6, 129), "f4")
        x[0, 0, [0, 1, 2, 63, 64, 65, 128]] = 2**24, 1, -(2**24), 3, 2**24, -(2**24), 2
        x[0, 1] = -0.0
        x[0, 2:, 0] = np.nan, np.inf, -np.inf, 2**-133
        w = np.zeros((64, 129), "f4")
        w[0] = np.repeat([7, 14, -21], [64, 64, 1])
        w[0, 1] = 1
        p = build("bf16-int4", (x,), [(ops.Projection(w, None), (0,))])
        expected = p.run_numpy(x)
        check(expected, p.run_native(x, device="metal"), "q4 specials")

    @np.errstate(all="ignore")
    def test_subnormals(self):
        # Apple GPUs flush subnormals in hardware. Exact mode must not.
        tiny = subnormal(0x00012345, (1, 4, 33))
        tiny[0, 1] *= -1
        half = np.full((1, 1, 33), 0.5, "f4")
        small = np.full((1, 4, 33), 2.0**-120, "f4")
        steps = [("mul", (0, 1)), ("add", (0, 2)), ("mul", (2, 2))]
        for arithmetic in ("bf16-int8", "float32"):
            p = build(arithmetic, (tiny, half, small), steps, (3, 4, 5))
            expected = p.run_native(tiny, half, small, device="cpu")
            if arithmetic == "bf16-int8":
                self.assertTrue((expected[0] != 0).any(), "expected subnormal products")
            actual = p.run_native(tiny, half, small, device="metal")
            for e, a in zip(expected, actual):
                np.testing.assert_array_equal(e.view("u4"), a.view("u4"))
        rng = np.random.default_rng(3)
        x = rng.standard_normal((1, 5, 40), dtype="f4") * np.float32(2.0**-110)
        w = rng.standard_normal((24, 40), dtype="f4")
        self.same((x,), [(ops.Projection(w, None), (0,))])
        self.same((x,), [(ops.Norm("rmsnorm", 0.0, None, None), (0,))])
        self.same((x,), [(ops.Norm("layernorm", 1e-30, None, None), (0,))])
        image = rng.standard_normal((1, 4, 6, 7), dtype="f4") * np.float32(2.0**-125)
        conv = ops.Projection(
            rng.standard_normal((4, 1, 3, 3), "f4"), None, (1, 1), (1,) * 4, 4
        )
        self.same((image,), [(conv, (0,)), ("global_avg", (1,))], (1, 2))
        q = rng.standard_normal((1, 2, 3, 8), dtype="f4") * np.float32(2.0**-70)
        self.same((q, q, q), [(ops.Attention(), (0, 1, 2))])

    def test_update_alias_and_recovery(self):
        x = np.arange(12, dtype="f4").reshape(1, 3, 4)
        before = x.copy()
        ids = np.array([2, 0, 1], "i4")
        for arithmetic in ("bf16-int8", "float32"):
            p = build(arithmetic, (x, ids), [(ops.Update(1), (0, 1, 0))])
            for mode in ("exact", "fast"):
                for bad, msg in ((-1, "bounds"), (3, "bounds"), (0, "duplicate")):
                    with self.assertRaisesRegex(ValueError, f"step 0 .*{msg}"):
                        p.run_native(
                            x, np.array([bad, 0, 1], "i4"), device="metal", mode=mode
                        )
                    actual = p.run_native(x, ids, device="metal", mode=mode)
                    check(p.run_numpy(x, ids), actual, arithmetic)
                    check(before, x, "input")
        # An out-of-place update keeps the original cache live.
        rows = np.ones((1, 2, 4), "f4")
        p = build("bf16-int8", (x, ids[:2], rows), [(ops.Update(1), (0, 1, 2))], (3, 0))
        check(
            p.run_numpy(x, ids[:2], rows),
            p.run_native(x, ids[:2], rows, device="metal"),
            "copy",
        )

    def test_gather_bounds(self):
        ids = np.array([[2, 0]], "i4")
        table = np.arange(12, dtype="f4").reshape(3, 4)
        for arithmetic in ("bf16-int8", "float32"):
            p = build(arithmetic, (ids,), [(ops.Param(table), ()), ("gather", (1, 0))])
            for bad in (-1, 3):
                with self.assertRaisesRegex(ValueError, "step 1 index out of bounds"):
                    p.run_native(np.array([[bad, 0]], "i4"), device="metal")
            check(p.run_numpy(ids), p.run_native(ids, device="metal"), "gather")

    def test_empty_tensors(self):
        # An empty result still needs index checks. An empty dot still adds bias.
        x = np.empty((1, 0, 8), "f4")
        ids = np.array([0], "i4")
        src = np.ones((1, 1, 8), "f4")
        xs = src, x, ids
        p = build("bf16-int8", xs, [(ops.Update(1), (1, 2, 0))])
        with self.assertRaisesRegex(ValueError, "index out of bounds"):
            p.run_native(*xs, device="metal")
        x = np.empty((1, 2, 0), "f4")
        w = ops.QInt8(np.empty((3, 0), "i1"), np.ones(3, "f4"))
        op = ops.Projection(w, np.arange(3, dtype="f4"))
        p = build("bf16-int8", (x,), [(op, (0,))], frozen=True)
        check(p.run_numpy(x), p.run_native(x, device="metal"), "empty dot")
        empty = np.empty((1, 0, 4), "f4")
        self.same((empty, empty), [("add", (0, 1)), (ops.Concat(1), (2, 0))])

    def test_empty_parameters(self):
        # Empty frozen arrays still get addresses. A zero-width dot is the bias.
        x = np.empty((1, 2, 0), "f4")
        bias = np.array([1, 2, 3], "f4")
        op = ops.Projection(np.empty((3, 0), "f4"), bias)
        expected = self.same((x,), [(op, (0,))], arithmetic="float32")
        check(np.tile(bias, (1, 2, 1)), expected, "bias")
        ids = np.array([1], "i4")
        table = ops.Param(np.empty((3, 0), "u2"))  # BF16 rows of width zero
        p = build("bf16-int8", (ids,), [(table, ()), ("gather", (1, 0))], frozen=True)
        for mode in ("exact", "fast"):
            actual = p.run_native(ids, device="metal", mode=mode)
            check(p.run_numpy(ids), actual, f"empty gather {mode}")
            with self.assertRaisesRegex(ValueError, "step 1 index out of bounds"):
                p.run_native(np.array([3], "i4"), device="metal", mode=mode)

    def test_q4_huge_scales(self):
        # Fast mode sums each group of 64 codes before scaling, like exact mode:
        # the code -8 times the BF16 scale 2^125 alone would overflow.
        codes = np.zeros((64, 64), "i1")
        codes[:, 0] = -8
        w = _bf16.pack4(codes, np.full((64, 1), 0x7E00, "u2"))
        for value, bits in ((0.5, 0xFF000000), (0.0, 0)):  # -2^127 and +0
            x = np.full((1, 5, 64), value, "f4")
            p = build("bf16-int4", (x,), [(ops.Projection(w, None), (0,))], frozen=True)
            for mode in ("exact", "fast"):
                with self.subTest(value=value, mode=mode):
                    y = p.run_native(x, device="metal", mode=mode)
                    np.testing.assert_array_equal(y.view("u4"), bits)

    def test_q4_gemv_overflow_before_cancellation(self):
        # 7 * (1 + 1/8 + ... + 1/8**8) rounds to 8 in float32. With scale
        # 2**124 the groups give +A, -A, 0, 0, +A, -A for A = 2**127.
        # Summing every fourth group first produces +inf and -inf.
        codes = np.full((1, 384), 7, "i1")
        w = _bf16.pack4(codes, np.full((1, 6), 0x7D80, "u2"))
        signs = np.array([1, -1, 0, 0, 1, -1], "f4")
        for m in range(1, 5):
            with self.subTest(m=m):
                x = np.zeros((1, m, 384), "f4")
                x[0, -1].reshape(6, 64)[:, :9] = signs[:, None] * 0.125 ** np.arange(9)
                p = build(
                    "bf16-int4", (x,), [(ops.Projection(w, None), (0,))], frozen=True
                )
                expected = p.run_numpy(x)
                np.testing.assert_array_equal(expected.view("u4"), 0)
                check(expected, _native.run_metal_fast(p, x), "q4 gemv cancellation")

    @np.errstate(all="ignore")
    def test_norm_tiny_rows(self):
        # Squares below 2^-126 flush on the GPU. 2^-70 squared is an fp32
        # subnormal, and 2^-130 squared underflows to zero on the CPU too.
        t = 2.0**-70
        rows = [t], [t, -t], [3 * t, t], [2.0**-130, -(2.0**-130)]
        for arithmetic in ("bf16-int8", "float32"):
            for kind in ("rmsnorm", "layernorm"):
                for row in rows:
                    with self.subTest(arithmetic=arithmetic, kind=kind, row=row):
                        x = np.array([row], "f4")
                        norm = ops.Norm(kind, 0.0, None, None)
                        self.same((x,), [(norm, (0,))], arithmetic=arithmetic)
        x = np.array([[t, -t]], "f4")
        y = self.same((x,), [(ops.Norm("rmsnorm", 0.0, None, None), (0,))])
        check(np.array([[1, -1]], "f4"), y, "unit")

    def test_unaligned_host_buffers(self):
        # Host inputs and outputs need not be aligned to their element size.
        def unaligned(a):
            raw = np.zeros(a.nbytes + 1, np.uint8)
            out = raw[1:].view(a.dtype).reshape(a.shape)
            out[...] = a
            self.assertFalse(out.flags.aligned)
            return out

        rng = np.random.default_rng(9)
        x = rng.standard_normal((1, 7, 24), "f4")
        w = rng.standard_normal((40, 24), "f4")
        for arithmetic in ("bf16-int8", "float32"):
            # Outputs of BF16, RETURN and float32 storage.
            steps = [(ops.Projection(w, None), (0,)), ("add", (0, 0))]
            p = build(arithmetic, (x,), steps, (1, 2))
            expected = p.run_native(x, device="cpu")
            for mode in ("exact", "fast"):
                with self.subTest(arithmetic=arithmetic, mode=mode):
                    xs = [unaligned(x)]
                    ys = [unaligned(np.zeros_like(e)) for e in expected]
                    ctx = _native._context(p, _native.MODES[mode], None, "metal")
                    ctx.run(xs, ys)
                    exact = mode == "exact" and arithmetic != "float32"
                    check(expected, tuple(ys), mode, "exact" if exact else "fast")

    def test_padded_conv_tile_and_unstaged_attention(self):
        # Rows past M in a 64-row conv tile would overflow 32-bit coordinates.
        large = 1 << 30
        rng = np.random.default_rng(12)
        image = rng.standard_normal((1, 2, 1, 3), "f4")
        w = rng.standard_normal((5, 2, 1, 1), "f4")
        conv = ops.Projection(w, None, (large, 1), (large, 0, 0, 0))
        for arithmetic in ("bf16-int8", "float32"):
            y = self.same((image,), [(conv, (0,))], arithmetic=arithmetic)
            self.assertEqual(y.shape, (1, 5, 2, 3))
            check(np.zeros((1, 5, 1, 3), "f4"), y[:, :, :1], "padding")
        # 16 query rows of width 128 exceed the staged queries (R * D > QMAX).
        q = rng.standard_normal((1, 1, 16, 128), "f4")
        k = rng.standard_normal((1, 1, 16, 128), "f4")
        v = rng.standard_normal((1, 1, 16, 128), "f4")
        for arithmetic in ("bf16-int8", "float32"):
            self.same(
                (q, k, v),
                [(ops.Attention(), (0, 1, 2))],
                None,
                arithmetic,
                1e-3,
                1e-4,
            )

    def test_projections(self):
        rng = np.random.default_rng(17)
        x = rng.standard_normal((1, 257, 67), dtype="f4")
        w = rng.standard_normal((1665, 67), dtype="f4")
        for arithmetic in ("bf16-int8", "float32"):
            self.same((x,), [(ops.Projection(w, None), (0,))], arithmetic=arithmetic)
        image = rng.standard_normal((1, 6, 11, 13), "f4")
        for kernel, groups, stride, padding in (
            (1, 1, 1, (0, 0, 0, 1)),
            (3, 1, 2, (1, 1, 1, 1)),
            (3, 2, 1, (0, 2, 1, 0)),
            (3, 6, 2, (1, 0, 0, 1)),
            (5, 3, 3, (2, 2, 2, 2)),
        ):
            with self.subTest(kernel=kernel, groups=groups, padding=padding):
                w = rng.standard_normal((6, 6 // groups, kernel, kernel), "f4")
                conv = ops.Projection(
                    w, rng.standard_normal(6, "f4"), (stride,) * 2, padding, groups
                )
                for arithmetic in ("bf16-int8", "float32"):
                    self.same((image,), [(conv, (0,))], arithmetic=arithmetic)
        pool = ops.Pool((3, 2), (2, 1), (1, 0, 1, 1))
        self.same((image,), [(pool, (0,)), ("global_avg", (0,))], (1, 2))

    def test_window_large_coordinates(self):
        # Only two output rows. Avoid materializing the padded image.
        large = 1 << 32
        x = np.ones((1, 2, 1, 1), "f4")
        for groups in (1, 2):
            w = np.ones((2, 2 // groups, 1, 1), "f4")
            op = ops.Projection(w, None, (large, 1), (large, 0, 0, 0), groups)
            p = build("bf16-int8", (x,), [(op, (0,))])
            expected = np.zeros((1, 2, 2, 1), "f4")
            expected[:, :, 1] = 2 // groups
            for mode in ("exact", "fast"):
                check(expected, p.run_native(x, device="metal", mode=mode), mode)

    def test_mask_and_nan(self):
        q = np.ones((1, 4, 3, 8), "f4")
        k = np.ones((1, 2, 5, 8), "f4")
        v = np.full((1, 2, 5, 4), np.nan, "f4")
        mask = np.zeros((1, 4, 1, 5), bool)
        k[0, 1, :, 0] = np.nan
        xs = q, k, v, mask
        p = build("bf16-int8", xs, [(ops.Attention(gqa=True), (0, 1, 2, 3))])
        for mode in ("exact", "fast"):
            bits = p.run_native(*xs, device="metal", mode=mode).view("u4")
            np.testing.assert_array_equal(bits[:, :2], 0)
            np.testing.assert_array_equal(bits[:, 2:], 0x7FC00000)

    def test_attention(self):
        rng = np.random.default_rng(104)
        q = rng.standard_normal((1, 6, 17, 64), "f4")
        k = rng.standard_normal((1, 2, 37, 64), "f4")
        v = rng.standard_normal((1, 2, 37, 40), "f4")
        mask = rng.random((1, 1, 17, 37)) > 0.3
        mask[:, :, 0, :] = False  # an all-masked row gives zeros
        steps = [
            ("add", (1, 1)),  # returned K and V are read after rounding
            ("add", (2, 2)),
            (ops.Attention(gqa=True), (0, 4, 5, 3)),
        ]
        for arithmetic in ("bf16-int8", "float32"):
            self.same((q, k, v, mask), steps, (4, 5, 6), arithmetic, 1e-3, 1e-4)
        for label, xs, attention in (
            ("mask_2d", (q, k, v, rng.random((17, 37)) > 0.3), ops.Attention(gqa=True)),
            (
                "mask_3d",
                (q, k, v, rng.random((6, 17, 37)) > 0.3),
                ops.Attention(gqa=True),
            ),
            ("causal", (q[:, :2, :, :8],) * 3, ops.Attention(causal=True)),
        ):
            with self.subTest(case=label):
                self.same(
                    xs,
                    [(attention, tuple(range(len(xs))))],
                    None,
                    "bf16-int8",
                    1e-3,
                    1e-4,
                )
        # More keys than fit in threadgroup memory use device scratch.
        long = rng.standard_normal((1, 1, 4100, 8), "f4")
        self.same(
            (q[:, :2, :3, :8], long, long),
            [(ops.Attention(gqa=True), (0, 1, 2))],
            None,
            "bf16-int8",
            1e-3,
            1e-4,
        )

    def test_transformer_block(self):
        rng = np.random.default_rng(42)
        t, h, kv_h, d = 20, 6, 2, 32
        dim = h * d
        x = rng.standard_normal((1, t, dim), dtype="f4")
        r = rng.standard_normal((1, t, dim), dtype="f4")
        cos = rng.standard_normal((1, 1, t, d), dtype="f4")
        sin = rng.standard_normal((1, 1, t, d), dtype="f4")
        mask = rng.random((1, 1, t, t)) > 0.25
        mask[:, :, :, 0] = True

        def proj(n):
            return ops.Projection(rng.standard_normal((n, dim), dtype="f4") / 8, None)

        steps = [
            ("add", (0, 1)),  # 5
            (
                ops.Norm("rmsnorm", 1e-5, rng.standard_normal(dim, dtype="f4"), None),
                (5,),
            ),
            (proj(dim), (6,)),  # 7
            (ops.Reshape((1, t, h, d)), (7,)),
            (ops.Permute((0, 2, 1, 3)), (8,)),  # 9
            ("mul", (9, 2)),
            (ops.Slice(3, slice(d // 2, d)), (9,)),
            ("neg", (11,)),
            (ops.Slice(3, slice(0, d // 2)), (9,)),
            (ops.Concat(3), (12, 13)),
            ("mul", (14, 3)),
            ("add", (10, 15)),  # 16
            (proj(kv_h * d), (6,)),
            (ops.Reshape((1, t, kv_h, d)), (17,)),
            (ops.Permute((0, 2, 1, 3)), (18,)),  # 19
            (proj(kv_h * d), (6,)),
            (ops.Reshape((1, t, kv_h, d)), (20,)),
            (ops.Permute((0, 2, 1, 3)), (21,)),  # 22
            (ops.Attention(gqa=True), (16, 19, 22, 4)),
            (ops.Permute((0, 2, 1, 3)), (23,)),
            (ops.Reshape((1, t, dim)), (24,)),
            ("add", (5, 25)),  # 26
            (
                ops.Norm("layernorm", 1e-5, None, rng.standard_normal(dim, dtype="f4")),
                (26,),
            ),
            (proj(dim), (27,)),
            ("silu", (28,)),
            (proj(dim), (27,)),
            ("mul", (29, 30)),
            ("add", (26, 31)),  # 32
        ]
        xs = (x, r, cos, sin, mask)
        for arithmetic, rtol, atol in (
            ("bf16-int8", 5e-2, 8e-2),
            ("bf16-int4", 5e-2, 8e-2),
            ("float32", 1e-3, 1e-3),
        ):
            with self.subTest(arithmetic=arithmetic):
                self.same(xs, steps, (5, 32), arithmetic, rtol, atol)

    def test_contexts_in_threads(self):
        rng = np.random.default_rng(5)
        programs = []
        for i in range(4):
            x = rng.standard_normal((1, 9, 48), "f4")
            w = rng.standard_normal((40 + i, 48), "f4")
            p = build(
                "bf16-int8", (x,), [(ops.Projection(w, None), (0,)), ("gelu", (1,))]
            )
            programs.append((p, x, p.run_native(x, device="cpu")))
        errors = []

        def work(p, x, expected):
            try:
                for mode in ("exact", "fast", "exact"):
                    for _ in range(5):
                        check(
                            expected,
                            p.run_native(x, device="metal", mode=mode),
                            mode,
                            mode,
                        )
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        threads = [Thread(target=work, args=item) for item in programs]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])

    def test_residual_broadcast_not_truncated(self):
        x = np.array([[[1.0], [2.0]]], dtype="f4")
        res = np.array([[[10.0, 20.0]]], dtype="f4")
        w = np.array([[1.0]], dtype="f4")
        steps = [(ops.Projection(w, None), (0,)), ("add", (2, 1))]
        self.same((x, res), steps, 3, "float32")

    def test_flash_edge_cases(self):
        # 1. Masked NaN in an all-masked leading tile must survive into later tiles.
        q = np.zeros((1, 1, 1, 1), dtype="f4")
        k = np.zeros((1, 1, 17, 1), dtype="f4")
        v = np.ones((1, 1, 17, 65), dtype="f4")
        v[0, 0, 0, :] = np.nan
        mask = np.zeros((1, 1, 1, 17), dtype=bool)
        mask[0, 0, 0, 16] = True
        one = np.ones((1, 1, 1, 65), dtype="f4")
        steps_nan = [(ops.Attention(scale=1.0), (0, 1, 2, 3)), ("mul", (5, 4))]
        self.same((q, k, v, mask, one), steps_nan, 6, "bf16-int8")

        # 2. BF16 RETURN attention with S=17 > BC=16 (DV=65) must stay within fast tol.
        q2 = np.ones((1, 1, 1, 1), dtype="f4")
        k2 = np.zeros((1, 1, 17, 1), dtype="f4")
        k2[0, 0, 16, 0] = 1.0
        v2 = np.zeros((1, 1, 17, 65), dtype="f4")
        v2[0, 0, 0, :] = 128.0
        v2[0, 0, 16, :] = -47.0
        mask2 = np.zeros((1, 1, 1, 17), dtype=bool)
        mask2[0, 0, 0, 0] = True
        mask2[0, 0, 0, 16] = True
        self.same(
            (q2, k2, v2, mask2),
            [(ops.Attention(scale=1.0), (0, 1, 2, 3))],
            4,
            "bf16-int8",
        )

        # 3. Early-tile finite V=2^125 overflow + late-tile tiny V=2^-120 recovery.
        k3 = np.zeros((1, 1, 17, 1), dtype="f4")
        k3[0, 0, 16, 0] = 128.0
        v3 = np.full((1, 1, 17, 65), np.float32(2.0**125), dtype="f4")
        v3[0, 0, 16, :] = np.float32(2.0**-120)
        scale_up = np.full((1, 1, 1, 65), np.float32(2.0**120), dtype="f4")
        steps_rec = [(ops.Attention(scale=1.0), (0, 1, 2)), ("mul", (4, 3))]
        self.same((q2, k3, v3, scale_up), steps_rec, 5, "bf16-int8")


if __name__ == "__main__":
    unittest.main()
