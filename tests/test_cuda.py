"""The optional plugin must leave CPU-only installations usable."""

import os
import shutil
import subprocess
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import velta
from bench import fuzz
from bench._gate import build, check
from tests.test_program import HEADER, PARAMS, checked
from velta import _layers as ops
from velta import _native
from velta.__main__ import main

MODEL = checked(HEADER + PARAMS)
X = np.array([[1, 2, 4]], "f4")
TOOLS = shutil.which("make") and shutil.which("cc")
UNAVAILABLE = (
    "Cannot load libvelta_cuda.so",
    "no CUDA-capable device",
    "CUDA driver version is insufficient",
    "driver is a stub",
    "no kernel image is available",
)


def cuda_exact(case, program, *arrays):
    """Run the CUDA exact mode, or skip `case` without a usable plugin or device."""
    try:
        return _native.run_cuda_exact(program, *arrays)
    except RuntimeError as exc:
        if any(msg in str(exc) for msg in UNAVAILABLE):
            case.skipTest(str(exc))
        raise


@unittest.skipUnless(TOOLS, "needs make and cc")
class TestBoundary(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ldd"), "needs ldd")
    def test_cpu_linkage(self):
        path = _native._build()
        deps = subprocess.check_output(["ldd", path], text=True)
        self.assertNotIn("libcuda", deps)

    def test_missing_plugin_and_abi(self):
        program = velta.load(MODEL, backend="native")
        for path, message in (
            ("/nonexistent/libvelta_cuda.so", "VELTA_CUDA_LIB"),
            (str(_native._build()), "ABI mismatch"),
        ):
            with patch.dict(os.environ, VELTA_CUDA_LIB=path):
                check(program.run_numpy(X), program(X), "cpu")
                with self.assertRaisesRegex(RuntimeError, message):
                    program.run_native(X, device="cuda")
        with self.assertRaisesRegex(ValueError, "device"):
            velta.load(MODEL, device="gpu")
        with self.assertRaisesRegex(ValueError, "native"):
            velta.load(MODEL, device="cuda", backend="numpy")


@unittest.skipUnless(TOOLS, "needs make and cc")
class TestCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            velta.load(MODEL, device="cuda")(X)
        except RuntimeError as exc:
            if any(msg in str(exc) for msg in UNAVAILABLE):
                raise unittest.SkipTest(str(exc)) from exc
            raise

    def test_cli(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            model = Path(tmp) / "model.velta"
            model.write_bytes(MODEL)
            inputs, outputs = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
            np.savez(inputs, X)
            args = [str(model), "--device", "cuda"]
            main(["run", *args, str(inputs), "-o", str(outputs)])
            program = velta.load(MODEL, backend="numpy")
            with np.load(outputs) as archive:
                check(program(X), archive["arr_0"], "cuda run")
            main(["bench", *args, "--samples", "2", "--warmup", "1"])
            self.assertIn(
                "backend: native | device: cuda | mode: exact", out.getvalue()
            )
            x = np.random.default_rng(0).standard_normal(X.shape, dtype=np.float32)
            self.assertIn(sha256(program(x).tobytes()).hexdigest(), out.getvalue())

    @np.errstate(all="ignore")
    def test_q4_widths_shapes_and_specials(self):
        rng = np.random.default_rng(42)
        for k in (1, 31, 32, 33, 63, 64, 65, 127, 128, 129):
            with self.subTest(k=k):
                w = rng.standard_normal((65, k), dtype="f4")
                b = rng.standard_normal(65, dtype="f4")
                x = rng.standard_normal((1, 3, k), dtype="f4")
                p = build("bf16-int4", (x,), [(ops.Projection(w, b), (0,))])
                expected = p.run_numpy(x)
                for mode in ("exact", "fast"):
                    check(
                        expected,
                        p.run_native(x, device="cuda", mode=mode),
                        f"q4 k={k} {mode}",
                        mode,
                    )

        # Exercise M=1 GEMV, small-M warp/Split-K, medium-M, and large-M Tensor Core tiles.
        for label, m, n, k in (
            ("m1_even", 1, 96, 192),
            ("m1_odd", 1, 77, 129),
            ("m4_vec", 4, 128, 256),
            ("m50_splitk", 50, 320, 720),
            ("m50_wide", 50, 960, 720),
            ("m197_med", 197, 768, 768),
            ("m257_large", 257, 1665, 129),
        ):
            with self.subTest(shape=label):
                x = rng.standard_normal((1, m, k), dtype="f4")
                w = rng.standard_normal((n, k), dtype="f4")
                b = rng.standard_normal(n, dtype="f4")
                p = build("bf16-int4", (x,), [(ops.Projection(w, b), (0,))])
                expected = p.run_native(x, device="cpu", mode="exact")
                check(
                    expected,
                    p.run_native(x, device="cuda", mode="exact"),
                    f"{label} exact",
                )
                check(
                    expected,
                    p.run_native(x, device="cuda", mode="fast"),
                    f"{label} fast",
                    "fast",
                )

        # Ordered group-64 sums, signed zeros, NaNs, Infs, subnormals, and shared RETURN input.
        x = np.zeros((1, 6, 129), "f4")
        x[0, 0, [0, 1, 2, 63, 64, 65, 128]] = 2**24, 1, -(2**24), 3, 2**24, -(2**24), 2
        x[0, 1] = -0.0
        x[0, 2:, 0] = np.nan, np.inf, -np.inf, 2**-133
        w = np.zeros((64, 129), "f4")
        w[0] = np.repeat([7, 14, -21], [64, 64, 1])
        w[0, 1] = 1
        p = build("bf16-int4", (x,), [(ops.Projection(w, None), (0,))])
        expected = p.run_numpy(x)
        check(
            expected, p.run_native(x, device="cuda", mode="exact"), "q4 specials exact"
        )

        # Shared Q4 weight + reading a RETURN (fp32) intermediate as Q4 Linear input.
        x2 = rng.standard_normal((1, 5, 65), dtype="f4")
        op = ops.Projection(rng.standard_normal((65, 65), dtype="f4"), None)
        p2 = build("bf16-int4", (x2,), [(op, (0,)), (op, (1,))], (1, 2))
        expected2 = p2.run_native(x2, device="cpu", mode="exact")
        for mode in ("exact", "fast"):
            check(
                expected2,
                p2.run_native(x2, device="cuda", mode=mode),
                f"q4 shared {mode}",
                mode,
            )

    def test_quick_fuzz(self):
        for mode in ("exact", "fast"):
            with self.subTest(mode=mode):
                fuzz.run(0, 1, mode, f"velta._native:run_cuda_{mode}")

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
                            x, np.array([bad, 0, 1], "i4"), device="cuda", mode=mode
                        )
                    actual = p.run_native(x, ids, device="cuda", mode=mode)
                    check(p.run_numpy(x, ids), actual, arithmetic)
                    check(before, x, "input")

    def test_gather_bounds(self):
        ids = np.array([[2, 0]], "i4")
        table = np.arange(12, dtype="f4").reshape(3, 4)
        p = build("bf16-int8", (ids,), [(ops.Param(table), ()), ("gather", (1, 0))])
        for bad in (-1, 3):
            with self.assertRaisesRegex(ValueError, "step 1 index out of bounds"):
                p.run_native(np.array([[bad, 0]], "i4"), device="cuda")
        check(p.run_numpy(ids), p.run_native(ids, device="cuda"), "gather")

    def test_large_projection(self):
        # Exercise the larger tile with a partial tile on all three axes.
        rng = np.random.default_rng(17)
        x = rng.standard_normal((1, 257, 67), dtype="f4")
        w = rng.standard_normal((1665, 67), dtype="f4")
        p = build("bf16-int8", (x,), [(ops.Projection(w, None), (0,))])
        expected = p.run_numpy(x)
        for mode in ("exact", "fast"):
            check(expected, p.run_native(x, device="cuda", mode=mode), "tiles", mode)

    def test_empty_tensors(self):
        # An empty result still needs index checks. An empty dot still adds bias.
        x = np.empty((1, 0, 8), "f4")
        ids = np.array([0], "i4")
        src = np.ones((1, 1, 8), "f4")
        xs = src, x, ids
        p = build("bf16-int8", xs, [(ops.Update(1), (1, 2, 0))])
        with self.assertRaisesRegex(ValueError, "index out of bounds"):
            p.run_native(*xs, device="cuda")
        x = np.empty((1, 2, 0), "f4")
        w = ops.QInt8(np.empty((3, 0), "i1"), np.ones(3, "f4"))
        op = ops.Projection(w, np.arange(3, dtype="f4"))
        p = build("bf16-int8", (x,), [(op, (0,))], frozen=True)
        check(p.run_numpy(x), p.run_native(x, device="cuda"), "empty dot")

    def test_mask_and_nan(self):
        q = np.ones((1, 4, 3, 8), "f4")
        k = np.ones((1, 2, 5, 8), "f4")
        v = np.full((1, 2, 5, 4), np.nan, "f4")
        mask = np.zeros((1, 4, 1, 5), bool)
        k[0, 1, :, 0] = np.nan
        xs = q, k, v, mask
        p = build("bf16-int8", xs, [(ops.Attention(gqa=True), (0, 1, 2, 3))])
        for mode in ("exact", "fast"):
            bits = p.run_native(*xs, device="cuda", mode=mode).view("u4")
            np.testing.assert_array_equal(bits[:, :2], 0)
            np.testing.assert_array_equal(bits[:, 2:], 0x7FC00000)

    def test_file_and_cli(self):
        root = _native._RUNTIME
        subprocess.run(
            ["make", "-C", root, "velta-run"], check=True, capture_output=True
        )
        with TemporaryDirectory() as tmp:
            file, src, dest = [Path(tmp) / s for s in ("model.velta", "x", "y")]
            file.write_bytes(MODEL)
            X.tofile(src)
            args = [file, "--device", "cuda", "--mode", "fast"]
            cli = root / "velta-run"
            p = velta.load_file(file, device="cuda", mode="fast")
            for x in (X, -X, X):
                check(p.run_numpy(x), p(x), "replay")
            subprocess.check_output([cli, "run", *args, src, "-o", dest])
            check(p(X), np.fromfile(dest, "f4").reshape(p.output_shape), "run")
            out = subprocess.check_output(
                [cli, "bench", *args, "--samples", "3"], text=True
            )
            self.assertIn("median ms", out)

    def _check_both(self, xs, steps, output=None, expected=None):
        p = build("bf16-int8", xs, steps, output)
        if expected is None:
            expected = p.run_native(*xs, device="cpu", mode="exact")
        for mode in ("exact", "fast"):
            with self.subTest(mode=mode):
                check(expected, p.run_native(*xs, device="cuda", mode=mode), mode)

    def test_swiglu_root_alias(self):
        gate = np.arange(1, 10, dtype="f4")[None]
        # Returning gate forces fresh SILU storage. MUL reuses it and its
        # returned view must not be packed over the still-live gate at offset 0.
        self._check_both(
            (gate, -gate),
            [("silu", (0,)), ("mul", (2, 1)), (ops.Reshape((1, 3, 3)), (3,))],
            (0, 4),
        )

    def test_swiglu_view_output(self):
        gate = np.arange(1, 10, dtype="f4")[None]
        self._check_both(
            (gate, -gate),
            [
                ("silu", (0,)),
                (ops.Reshape((1, 3, 3)), (2,)),
                (ops.Reshape((1, 1, 9)), (3,)),
                ("mul", (2, 1)),
                ("neg", (5,)),
            ],
            (0, 4, 6),
        )

    def test_swiglu_overwritten_gate(self):
        gate = np.arange(1, 10, dtype="f4")[None]
        # NEG overwrites gate before the proposed deferred SILU read.
        self._check_both(
            (gate,),
            [("silu", (0,)), ("neg", (0,)), ("mul", (2, 1)), ("neg", (3,))],
        )

    def test_attention_permute_view_output(self):
        q = np.ones((1, 2, 3, 4), "f4")
        v = np.arange(24, dtype="f4").reshape(q.shape)
        self._check_both(
            (q, v),
            [
                (ops.Attention(), (0, 0, 1)),
                (ops.Reshape((1, 6, 4)), (2,)),
                (ops.Permute((0, 2, 1, 3)), (2,)),
            ],
            (3, 4),
        )

    def test_rope_broadcast_and_alias(self):
        x = np.arange(1, 17, dtype="f4").reshape(1, 2, 2, 4)
        table = np.arange(1, 9, dtype="f4").reshape(1, 1, 2, 4)
        prefix = [
            (ops.Permute((0, 2, 1, 3)), (0,)),  # 3
            ("mul", (3, 1)),
            (ops.Slice(3, slice(2, 4)), (3,)),
            ("neg", (5,)),
            (ops.Slice(3, slice(0, 2)), (3,)),
            (ops.Concat(3), (6, 7)),  # 8
        ]
        # Same count and output shape, but one factor varies by head, not token.
        by_head = table.reshape(1, 2, 1, 4)
        for cos, sin in ((by_head, table), (table, by_head)):
            self._check_both(
                (x, cos, sin),
                prefix + [("mul", (8, 2)), ("add", (4, 9)), ("neg", (10,))],
            )
        # A correctly shaped sine can still depend on an eliminated slice.
        self._check_both(
            (x, table, table),
            prefix
            + [
                (ops.Reshape(table.shape), (5,)),
                ("mul", (8, 9)),
                ("add", (4, 10)),
                ("neg", (11,)),
            ],
        )
        # Both factors have T*D entries. The sine is a view of the upper
        # slice and broadcasting expands the result beyond the permuted shape.
        self._check_both(
            (x[:, :1], table[:, :, :1, :][None], table),
            prefix
            + [
                (ops.Reshape((1, 1, 4, 1)), (5,)),
                ("mul", (8, 9)),
                ("add", (4, 10)),
                ("neg", (11,)),
            ],
        )

    def test_conv1x1_asymmetric_padding(self):
        x = np.arange(1, 25, dtype="f4").reshape(1, 2, 3, 4)
        w = np.ones((3, 2, 1, 1), "f4")
        for padding in ((0, 0, 0, 1), (0, 1, 0, 0)):
            op = ops.Projection(w, None, (1, 1), padding)
            self._check_both((x,), [(op, (0,))])

    def test_window_large_coordinates(self):
        # Only two output rows. Avoid materializing the padded image.
        large = 1 << 32
        x = np.ones((1, 2, 1, 1), "f4")
        for groups in (1, 2):
            w = np.ones((2, 2 // groups, 1, 1), "f4")
            op = ops.Projection(w, None, (large, 1), (large, 0, 0, 0), groups)
            expected = np.zeros((1, 2, 2, 1), "f4")
            expected[:, :, 1] = 2 // groups
            self._check_both((x,), [(op, (0,))], expected=expected)

    def test_maxpool_grid_y_limit(self):
        # One row past the maximum height for 65535 blocks of 16 rows.
        x = np.ones((1, 1, 65535 * 16 + 1, 1), "f4")
        x[:, :, -1] = 7
        self._check_both((x,), [(ops.Pool((1, 1), (1, 1)), (0,))], expected=x)

    def test_peephole_fusions_and_dag(self):
        # Exercises all 4 bit-exact CUDA fusions (Permute+RoPE, ADD+Norm with live
        # residual, Attention+Permute(0,2,1,3), and SwiGLU) plus multi-stream DAG.
        rng = np.random.default_rng(42)
        t, h, kv_h, d = 20, 6, 2, 32
        dim = h * d
        x = rng.standard_normal((1, t, dim), dtype="f4")
        r = rng.standard_normal((1, t, dim), dtype="f4")
        cos = rng.standard_normal((1, 1, t, d), dtype="f4")
        sin = rng.standard_normal((1, 1, t, d), dtype="f4")
        mask = rng.random((1, 1, t, t)) > 0.25
        mask[:, :, :, 0] = True
        wq = rng.standard_normal((dim, dim), dtype="f4")
        wk = rng.standard_normal((kv_h * d, dim), dtype="f4")
        wv = rng.standard_normal((kv_h * d, dim), dtype="f4")
        wg = rng.standard_normal((dim, dim), dtype="f4")
        wu = rng.standard_normal((dim, dim), dtype="f4")
        nw = rng.standard_normal((dim,), dtype="f4")
        nb = rng.standard_normal((dim,), dtype="f4")
        steps = [
            ("add", (0, 1)),  # 5: residual add_out (kept live!)
            (ops.Norm("rmsnorm", 1e-5, nw, None), (5,)),  # 6: fused ADD+RMSNorm
            (ops.Projection(wq, None), (6,)),  # 7: Q
            (ops.Reshape((1, t, h, d)), (7,)),  # 8
            (ops.Permute((0, 2, 1, 3)), (8,)),  # 9: start of 8-step Perm+RoPE
            ("mul", (9, 2)),  # 10
            (ops.Slice(3, slice(d // 2, d)), (9,)),  # 11
            ("neg", (11,)),  # 12
            (ops.Slice(3, slice(0, d // 2)), (9,)),  # 13
            (ops.Concat(3), (12, 13)),  # 14
            ("mul", (14, 3)),  # 15
            ("add", (10, 15)),  # 16: Q_rope
            (ops.Projection(wk, None), (6,)),  # 17: K (parallel branch)
            (ops.Reshape((1, t, kv_h, d)), (17,)),  # 18
            (ops.Permute((0, 2, 1, 3)), (18,)),  # 19
            (ops.Projection(wv, None), (6,)),  # 20: V (parallel branch)
            (ops.Reshape((1, t, kv_h, d)), (20,)),  # 21
            (ops.Permute((0, 2, 1, 3)), (21,)),  # 22
            (ops.Attention(gqa=True), (16, 19, 22, 4)),  # 23: fused Attn+Perm
            (ops.Permute((0, 2, 1, 3)), (23,)),  # 24
            (ops.Reshape((1, t, dim)), (24,)),  # 25
            ("add", (5, 25)),  # 26: uses add_out (id=5) + fused ADD+LayerNorm
            (ops.Norm("layernorm", 1e-5, nw, nb), (26,)),  # 27
            (ops.Projection(wg, None), (27,)),  # 28: gate
            ("silu", (28,)),  # 29: fused SwiGLU
            (ops.Projection(wu, None), (27,)),  # 30: up (interleaved!)
            ("mul", (29, 30)),  # 31: silu(gate) * up
            ("add", (26, 31)),  # 32: uses add_out (id=26)
        ]
        xs = (x, r, cos, sin, mask)
        # Keep both inputs live so the residual gets a distinct buffer.
        # The view of each ADD output also checks both fused residual writes.
        steps += [(ops.Reshape((1, t, dim)), (i,)) for i in (5, 25, 26)]
        p = build("bf16-int8", xs, steps, (0, 1, 32, 33, 34, 35))
        expected = p.run_native(*xs, device="cpu", mode="exact")
        check(expected, p.run_native(*xs, device="cuda", mode="exact"), "fusions exact")
        actual_fast = p.run_native(*xs, device="cuda", mode="fast")
        # Unscaled N(0,1) SwiGLU amplifies tiny BF16 attention diffs onto std~300 outputs.
        for i in (0, 1, 3):
            check(expected[i], actual_fast[i], f"fusions fast out {i}", "fast")
        for i in (4, 5):
            check(
                expected[i],
                actual_fast[i],
                f"fusions fast out {i}",
                "fast",
                rtol=2e-2,
                atol=2e-1,
            )
        check(
            expected[2],
            actual_fast[2],
            "fusions fast out 2",
            "fast",
            rtol=5e-2,
            atol=1.0,
        )
        self.assertLess(
            float(np.mean(np.abs(actual_fast[2] - expected[2]))),
            1e-3 * float(np.std(expected[2])),
        )

    def test_splitk_and_flash_paths(self):
        # Exercises small-M Split-K GEMM, Split-K 1x1 Conv, 3x3 Conv, and Split-S GQA.
        rng = np.random.default_rng(7)

        def conv1x1(k):
            x = rng.standard_normal((1, k, 7, 7), "f4")
            w = rng.standard_normal((96, k, 1, 1), "f4")
            bias = rng.standard_normal((96,), "f4")
            return (x,), [(ops.Projection(w, bias, (1, 1)), (0,))]

        cases = [
            (
                "small_m_gemm",
                (rng.standard_normal((1, 50, 480), "f4"),),
                [(ops.Projection(rng.standard_normal((320, 480), "f4"), None), (0,))],
            ),
            ("conv1x1", *conv1x1(128)),
            (
                "conv3x3",
                (rng.standard_normal((1, 64, 15, 20), "f4"),),
                [
                    (
                        ops.Projection(
                            rng.standard_normal((96, 64, 3, 3), "f4"),
                            rng.standard_normal((96,), "f4"),
                            (1, 1),
                            (1, 1, 1, 1),
                        ),
                        (0,),
                    )
                ],
            ),
            (
                "gqa_splits",
                (
                    rng.standard_normal((1, 15, 50, 64), "f4"),
                    rng.standard_normal((1, 5, 131, 64), "f4"),
                    rng.standard_normal((1, 5, 131, 64), "f4"),
                    rng.random((1, 1, 50, 131)) > 0.2,
                ),
                [(ops.Attention(gqa=True), (0, 1, 2, 3))],
            ),
            (
                "causal_attn",
                (
                    rng.standard_normal((1, 4, 130, 64), "f4"),
                    rng.standard_normal((1, 4, 130, 64), "f4"),
                    rng.standard_normal((1, 4, 130, 64), "f4"),
                ),
                [(ops.Attention(causal=True), (0, 1, 2))],
            ),
            # Six 32-channel chunks permit three parallel K partitions.
            ("conv1x1_splitk", *conv1x1(192)),
            (
                "attention_scratch_fallback",
                (
                    rng.standard_normal((1, 2, 3, 8), "f4"),
                    rng.standard_normal((1, 2, 5, 8), "f4"),
                    rng.standard_normal((1, 2, 5, 129), "f4"),
                ),
                [(ops.Attention(), (0, 1, 2))],
            ),
        ]
        for name, xs, steps in cases:
            with self.subTest(case=name):
                p = build("bf16-int8", xs, steps)
                expected = p.run_native(*xs, device="cpu", mode="exact")
                check(
                    expected,
                    p.run_native(*xs, device="cuda", mode="exact"),
                    f"{name} exact",
                )
                actual = p.run_native(*xs, device="cuda", mode="fast")
                if name in ("gqa_splits", "causal_attn"):
                    # 1-pass online-softmax FlashAttention keeps intermediate scores in fp32.
                    check(
                        expected, actual, f"{name} fast", "fast", rtol=1e-2, atol=5e-3
                    )
                    ref_f32 = build("float32", xs, steps).run_numpy(*xs)
                    self.assertLessEqual(
                        float(np.mean(np.abs(actual - ref_f32))),
                        float(np.mean(np.abs(expected - ref_f32))) + 1e-3,
                    )
                else:
                    check(expected, actual, f"{name} fast", "fast")

    def test_inplace_add_norm_fusion(self):
        # Exercises C1: residual ADD marked in-place by plan.c fused with RMSNorm/LayerNorm,
        # both when the residual is reused downstream and when it is a program output.
        rng = np.random.default_rng(101)
        x = rng.standard_normal((1, 13, 64), "f4")
        r = rng.standard_normal((1, 13, 64), "f4")
        nw = rng.standard_normal((64,), "f4")
        nb = rng.standard_normal((64,), "f4")
        w = rng.standard_normal((64, 64), "f4")
        for kind, bias in (("rmsnorm", None), ("layernorm", nb)):
            with self.subTest(kind=kind):
                steps = [
                    ("add", (0, 1)),  # 2: in-place residual sum
                    (ops.Norm(kind, 1e-5, nw, bias), (2,)),  # 3: fused ADD+Norm
                    (ops.Projection(w, None), (3,)),  # 4
                    ("add", (2, 4)),  # 5: consumes residual sum 2
                ]
                for outputs in (5, (2, 3, 5)):
                    p = build("bf16-int8", (x, r), steps, outputs)
                    expected = p.run_native(x, r, device="cpu", mode="exact")
                    check(
                        expected,
                        p.run_native(x, r, device="cuda", mode="exact"),
                        f"inplace add+{kind} exact",
                    )
                    check(
                        expected,
                        p.run_native(x, r, device="cuda", mode="fast"),
                        f"inplace add+{kind} fast",
                        "fast",
                        rtol=1e-3,
                        atol=1e-3,
                    )

    def test_epilogue_fusions(self):
        # Exercises C5: CONV, DEPTHWISE, LINEAR, and ADD + unary epilogues.
        rng = np.random.default_rng(102)
        img = rng.standard_normal((1, 16, 11, 13), "f4")
        vec = rng.standard_normal((1, 19, 48), "f4")
        vec2 = rng.standard_normal((1, 19, 48), "f4")
        cases = [
            (
                "conv_relu6",
                (img,),
                [
                    (
                        ops.Projection(
                            rng.standard_normal((24, 16, 3, 3), "f4"),
                            rng.standard_normal((24,), "f4"),
                            (1, 1),
                            (1, 1, 1, 1),
                        ),
                        (0,),
                    ),
                    ("relu6", (1,)),
                    ("add", (2, 2)),
                ],
            ),
            (
                "dw_relu6",
                (img,),
                [
                    (
                        ops.Projection(
                            rng.standard_normal((16, 1, 3, 3), "f4"),
                            rng.standard_normal((16,), "f4"),
                            (1, 1),
                            (1, 1, 1, 1),
                            16,
                        ),
                        (0,),
                    ),
                    ("relu6", (1,)),
                    ("add", (2, 2)),
                ],
            ),
            (
                "linear_gelu",
                (vec,),
                [
                    (
                        ops.Projection(
                            rng.standard_normal((64, 48), "f4"),
                            rng.standard_normal((64,), "f4"),
                        ),
                        (0,),
                    ),
                    ("gelu", (1,)),
                    ("add", (2, 2)),
                ],
            ),
            (
                "linear_gelu_tanh",
                (vec,),
                [
                    (
                        ops.Projection(
                            rng.standard_normal((64, 48), "f4"),
                            rng.standard_normal((64,), "f4"),
                        ),
                        (0,),
                    ),
                    ("gelu_tanh", (1,)),
                    ("add", (2, 2)),
                ],
            ),
            (
                "add_relu",
                (vec, vec2),
                [("add", (0, 1)), ("relu", (2,)), ("add", (3, 3))],
            ),
        ]
        for name, xs, steps in cases:
            with self.subTest(case=name):
                p = build("bf16-int8", xs, steps)
                expected = p.run_native(*xs, device="cpu", mode="exact")
                check(
                    expected,
                    p.run_native(*xs, device="cuda", mode="exact"),
                    f"{name} exact",
                )
                check(
                    expected,
                    p.run_native(*xs, device="cuda", mode="fast"),
                    f"{name} fast",
                    "fast",
                    rtol=1e-2,
                    atol=1e-2,
                )

    def test_act_frozen_bn_fusion(self):
        # Exercises C5: CONV -> MUL(1,C,1,1) -> ADD(1,C,1,1) with optional RELU/RELU6,
        # including when ADD output is a RETURN program output.
        rng = np.random.default_rng(103)
        x = rng.standard_normal((1, 16, 15, 19), "f4")
        w = rng.standard_normal((32, 16, 3, 3), "f4")
        b = rng.standard_normal((32,), "f4")
        scale = rng.standard_normal((1, 32, 1, 1), "f4")
        shift = rng.standard_normal((1, 32, 1, 1), "f4")
        for act in (None, "relu", "relu6"):
            with self.subTest(act=act):
                steps = [
                    (ops.Projection(w, b, (1, 1), (1, 1, 1, 1)), (0,)),
                    (ops.Param(scale), ()),
                    (ops.Param(shift), ()),
                    ("mul", (1, 2)),
                    ("add", (4, 3)),
                ]
                if act is not None:
                    steps.append((act, (5,)))
                    steps.append(("add", (6, 6)))
                p = build("bf16-int8", (x,), steps)
                expected = p.run_native(x, device="cpu", mode="exact")
                check(
                    expected,
                    p.run_native(x, device="cuda", mode="exact"),
                    f"fbn {act} exact",
                )
                check(
                    expected,
                    p.run_native(x, device="cuda", mode="fast"),
                    f"fbn {act} fast",
                    "fast",
                    rtol=1e-2,
                    atol=1e-2,
                )

    def test_flash_attn_edge_cases_and_return_kv(self):
        # Exercises C2 & C6: odd T/S, all-masked rows, 2D/3D/4D broadcast masks,
        # causal, Split-K, dv > 64 (MAX_DV8=16), and RETURN K/V.
        rng = np.random.default_rng(104)
        q = rng.standard_normal((1, 6, 17, 64), "f4")
        k = rng.standard_normal((1, 2, 37, 64), "f4")
        v = rng.standard_normal((1, 2, 37, 64), "f4")
        mask = rng.random((1, 1, 17, 37)) > 0.3
        mask[:, :, 0, :] = False  # all-masked query row must produce 0, never NaN
        steps = [
            ("add", (1, 1)),  # 4: K also returned (RETURN storage!)
            ("add", (2, 2)),  # 5: V also returned (RETURN storage!)
            (ops.Attention(gqa=True), (0, 4, 5, 3)),  # 6
        ]
        p = build("bf16-int8", (q, k, v, mask), steps, (4, 5, 6))
        expected = p.run_native(q, k, v, mask, device="cpu", mode="exact")
        check(
            expected,
            p.run_native(q, k, v, mask, device="cuda", mode="exact"),
            "flash edge exact",
        )
        actual = p.run_native(q, k, v, mask, device="cuda", mode="fast")
        self.assertTrue(np.isfinite(actual[2]).all())
        self.assertTrue((actual[2][:, :, 0, :] == 0).all())
        check(expected, actual, "flash edge fast", "fast", rtol=2e-2, atol=1e-2)
        ref_f32 = build("float32", (q, k, v, mask), steps, (4, 5, 6)).run_numpy(
            q, k, v, mask
        )[2]
        self.assertLessEqual(
            float(np.mean(np.abs(actual[2] - ref_f32))),
            float(np.mean(np.abs(expected[2] - ref_f32))) + 1e-3,
        )

        # 2D / 3D / 4D broadcast masks, causal, Split-K (T <= 32, S >= 256), and dv > 64.
        extra = [
            (
                "mask_2d",
                (q, k, v, rng.random((17, 37)) > 0.3),
                [(ops.Attention(gqa=True), (0, 1, 2, 3))],
            ),
            (
                "mask_3d",
                (q, k, v, rng.random((6, 17, 37)) > 0.3),
                [(ops.Attention(gqa=True), (0, 1, 2, 3))],
            ),
            (
                "odd_causal_gqa",
                (rng.standard_normal((1, 6, 37, 64), "f4"), k, v),
                [(ops.Attention(causal=True, gqa=True), (0, 1, 2))],
            ),
            (
                "splitk_all_masked",
                (
                    rng.standard_normal((1, 4, 3, 64), "f4"),
                    rng.standard_normal((1, 2, 263, 64), "f4"),
                    rng.standard_normal((1, 2, 263, 64), "f4"),
                    np.concatenate(
                        [
                            np.zeros((1, 1, 1, 263), bool),
                            rng.random((1, 1, 2, 263)) > 0.25,
                        ],
                        axis=2,
                    ),
                ),
                [(ops.Attention(gqa=True), (0, 1, 2, 3))],
            ),
            (
                "dv96_causal",
                (
                    rng.standard_normal((1, 4, 41, 80), "f4"),
                    rng.standard_normal((1, 4, 41, 80), "f4"),
                    rng.standard_normal((1, 4, 41, 96), "f4"),
                ),
                [(ops.Attention(causal=True), (0, 1, 2))],
            ),
        ]
        for label, xs, est in extra:
            with self.subTest(case=label):
                ep = build("bf16-int8", xs, est)
                exp = ep.run_native(*xs, device="cpu", mode="exact")
                check(
                    exp,
                    ep.run_native(*xs, device="cuda", mode="exact"),
                    f"{label} exact",
                )
                act = ep.run_native(*xs, device="cuda", mode="fast")
                self.assertTrue(np.isfinite(act).all())
                check(exp, act, f"{label} fast", "fast", rtol=2e-2, atol=1e-2)
                ref = build("float32", xs, est).run_numpy(*xs)
                self.assertLessEqual(
                    float(np.mean(np.abs(act - ref))),
                    float(np.mean(np.abs(exp - ref))) + 1e-3,
                )

    def test_flash_attn_accumulator_overflow(self):
        # Early tiles with large finite V can overflow the unnormalized online accumulator
        # before a later high-score tile rescales it; fast must return finite 1.0, never NaN.
        # With 9 queries and 128 columns a thread can need all 64 recovery bits.
        for s, t, dv in ((48, 1, 1), (64, 1, 1), (256, 1, 1), (48, 9, 128)):
            with self.subTest(s=s, t=t, dv=dv):
                q = np.zeros((1, 1, t, 16), "f4")
                k = np.zeros((1, 1, s, 16), "f4")
                v = np.zeros((1, 1, s, dv), "f4")
                q[..., 0] = 4.0
                k[..., -1, 0] = 128.0
                v[..., :32, :] = np.float32(2.0**125)
                v[..., -1, :] = 1.0
                p = build("bf16-int8", (q, k, v), [(ops.Attention(), (0, 1, 2))])
                expected = p.run_native(q, k, v, device="cpu", mode="exact")
                check(
                    expected,
                    p.run_native(q, k, v, device="cuda", mode="exact"),
                    f"overflow s={s} exact",
                )
                actual = p.run_native(q, k, v, device="cuda", mode="fast")
                np.testing.assert_array_equal(actual, 1.0)
                check(expected, actual, f"overflow s={s} fast", "fast")
