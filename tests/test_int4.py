"""Mixed storage, group arithmetic and calibration for bf16-int4."""

import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import velta
from bench._gate import build, check, check_outputs, vnni_active
from tests.test_dag import saved
from tests.test_program import checked
from velta import _bf16, _core, _native
from velta import _layers as ops

MODE = "bf16-int4"


def projection(x, weight, bias=None):
    return build(MODE, (x,), [(ops.Projection(weight, bias), (0,))])


class TestInt4(unittest.TestCase):
    @np.errstate(all="ignore")
    def compare(self, p, x):
        expected = p.run_numpy(x)
        q = velta.load(p.to_bytes())
        self.assertEqual(q.to_bytes(), p.to_bytes())
        check(expected, q.run_numpy(x), "numpy")
        check(expected, q.simulate(x), "arena")
        if _native.available():
            check(expected, _native.run_exact(q, x), "native")
        return expected

    def test_widths(self):
        rng = np.random.default_rng(42)
        for k in (1, 31, 32, 33, 63, 64, 65, 127, 128, 129):
            with self.subTest(k=k):
                w = rng.standard_normal((65, k), dtype="f4")
                x = rng.standard_normal((1, 3, k), dtype="f4")
                p = projection(x, w, rng.standard_normal(65, dtype="f4"))
                q = p._plan[0].op.weight
                self.assertEqual(q.shape, w.shape)
                if k < 64:
                    self.assertIsInstance(q, ops.QInt8)
                    self.assertNotIn(b'"q4s64"', p.to_bytes())
                else:
                    self.assertIsInstance(q, ops.QInt4)
                    self.assertEqual(q.codes.shape, (65, (k + 1) // 2))
                    self.assertEqual(q.scale.shape, (65, (k + 63) // 64))
                    self.assertEqual((q.dtype, q.scale.dtype), ("u1", "u2"))
                    self.assertEqual(p.parameter_bytes, q.nbytes + 65 * 4)
                    if k % 2:
                        self.assertFalse((q.codes[:, -1] & 0xF0).any())
                self.compare(p, x)

    def test_output_width(self):
        x = np.ones((1, 64), "f4")
        for n, storage in ((63, ops.QInt8), (64, ops.QInt4)):
            p = projection(x, np.ones((n, 64), "f4"))
            self.assertIsInstance(p._plan[0].op.weight, storage)
            self.compare(p, x)

    def test_shapes_and_fast(self):
        if not _native.available():
            self.skipTest("requires native runtime")
        rng = np.random.default_rng(7)
        for m, n, k in ((1, 77, 129), (1, 96, 192), (7, 80, 257), (50, 80, 192)):
            with self.subTest(m=m, n=n, k=k):
                x = rng.standard_normal((1, m, k), dtype="f4")
                w = rng.standard_normal((n, k), dtype="f4")
                b = rng.standard_normal(n, dtype="f4")
                p = projection(x, w, b)
                expected = self.compare(p, x)
                check_outputs(
                    p,
                    expected,
                    _native.run_fast(p, x),
                    "fast",
                    "fast",
                    vnni=vnni_active("velta._native:run_fast"),
                )
        # Extreme finite scale exercises the fast-mode unscaled group fallback.
        x = np.full((1, 8, 128), 2.0**-120, dtype="f4")
        w = np.full((64, 128), 2.0**124, dtype="f4")
        p = projection(x, w)
        expected = self.compare(p, x)
        check(expected, _native.run_fast(p, x), "huge scale fast", "fast")

    def test_quantizer(self):
        w = np.zeros((1, 129), "f4")
        w[0, :6] = 14, -14, 1, 3, -5, -7
        w[0, 64:66] = 1, 0.07135  # rounds up only with the stored BF16 scale
        q = _bf16.quantize4(w)
        np.testing.assert_array_equal(q.scale, [[0x4000, 0x3E12, 0]])
        np.testing.assert_array_equal(q.codes[0, :3], [0x97, 0x20, 0xCE])
        self.assertEqual(q.codes[0, 32], 0x17)
        self.assertEqual(q.codes[0, -1], 0)
        # Sign-aware scale uses the full two's complement range [-8, 7].
        w_neg = np.zeros((1, 64), "f4")
        w_neg[0, :3] = -16, 14, -15
        q_neg = _bf16.quantize4(w_neg)
        np.testing.assert_array_equal(q_neg.scale, [[0x4000]])
        np.testing.assert_array_equal(_bf16.unpack4(q_neg)[0, :3], [-8, 7, -8])
        # Check packed -8 codes against the reference and fast CPU kernels.
        w_full = np.full((64, 129), -16.0, "f4")
        w_full[:, 1::2] = 14.0
        x_full = np.random.default_rng(11).standard_normal((1, 5, 129), "f4")
        p_full = projection(x_full, w_full)
        self.assertIn(-8, _bf16.unpack4(p_full._plan[0].op.weight))
        expected = self.compare(p_full, x_full)
        if _native.available():
            check_outputs(
                p_full,
                expected,
                _native.run_fast(p_full, x_full),
                "neg8 fast",
                "fast",
                vnni=vnni_active("velta._native:run_fast"),
            )
        for bad in (np.nan, np.inf, -np.inf):
            w[0, -1] = bad
            with self.assertRaisesRegex(ValueError, "finite"):
                _bf16.quantize4(w)

    def test_order_and_specials(self):
        # First group loses 1 in the ordered sum. Next group must start at +0.
        x = np.zeros((1, 6, 129), "f4")
        x[0, 0, [0, 1, 2, 63, 64, 65, 128]] = 2**24, 1, -(2**24), 3, 2**24, -(2**24), 2
        x[0, 1] = -0.0
        x[0, 2:, 0] = np.nan, np.inf, -np.inf, 2**-133
        w = np.zeros((64, 129), "f4")
        w[0] = np.repeat([7, 14, -21], [64, 64, 1])
        w[0, 1] = 1
        y = self.compare(projection(x, w), x)
        np.testing.assert_array_equal(
            y[0, :, 0], [-21, 0, np.nan, np.inf, -np.inf, 7 * 2**-133]
        )
        self.assertEqual(y[0, 1, 0].view("u4"), 0)
        np.testing.assert_array_equal(y[0, 2:5, 1].view("u4"), 0x7FC00000)

    def test_shared_weight_and_output(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((1, 65), dtype="f4")
        op = ops.Projection(rng.standard_normal((65, 65), dtype="f4"), None)
        p = build(MODE, (x,), [(op, (0,)), (op, (1,))], (1, 2))
        self.compare(p, x)
        data = p.to_bytes()
        self.assertEqual(data.count(b'"weight":0'), 2)
        self.assertEqual(data.count(b'"dtype":"q4s64"'), 1)
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, VELTA_BACKEND=""),
        ):
            path = Path(directory) / "test.velta"
            path.write_bytes(data)
            for q in (velta.load(data), velta.load_file(path)):
                w = q._plan[0].op.weight
                self.assertIs(w, q._plan[1].op.weight)
                self.assertEqual(q.parameter_bytes, 65 * (33 + 4))
                for a in (w.codes, w.scale):
                    self.assertFalse(a.flags.writeable)
                    self.assertTrue(
                        np.shares_memory(a, np.frombuffer(q._backing, "u1"))
                    )
                if _native.available():
                    self.assertEqual(
                        (q.backend, q.mode, q.device), ("native", "exact", "cpu")
                    )
                    native, _ = _native.attach(q)
                    self.assertEqual(
                        native.lib.velta_program_parameter_bytes(native.prog), w.nbytes
                    )
                check(p.run_numpy(x), q(x), "shared")

    def test_tied_head_and_conv(self):
        w = np.ones((67, 65), "f4")
        ids = np.array([[0, 2]], "i4")
        nodes = [
            (ops.Param(w), ()),
            ("gather", (1, 0)),
            (ops.Projection(w, None), (2,)),
        ]
        p = build(MODE, (ids,), nodes)
        self.assertIsInstance(p._plan[0].op.value, ops.QInt8)
        self.assertIs(p._plan[0].op.value, p._plan[2].op.weight)
        self.compare(p, ids)
        x = np.ones((1, 65, 2, 2), "f4")
        conv = ops.Projection(w[:, :, None, None], None, (1, 1))
        p = build(MODE, (x,), [(conv, (0,))])
        self.assertIsInstance(p._plan[0].op.weight, ops.QInt8)
        self.compare(p, x)

    def test_short_final_group(self):
        # The writer chooses Q8 for short rows. Readers can still decode a
        # single partial group supplied by a different writer.
        data = saved(
            (1, 3),
            [[{"op": "linear", "weight": 0}, [0]]],
            [("q4s64", [1, 3], b"\x21\x0f", b"\x80\x3f")],
            MODE,
        )
        self.assertEqual(
            self.compare(velta.load(data), np.ones((1, 3), "f4")).item(), 2
        )

    def test_wire_format(self):
        op = {"op": "linear", "weight": 0}
        codes = b"\x78" + bytes(63) + b"\x0f"
        scales = bytes.fromhex("803f 0000 0040")
        data = saved((1, 129), [[op, [0]]], [("q4s64", [1, 129], codes, scales)], MODE)
        codes += bytes(63)
        self.assertTrue(data.startswith(b"\x89VELTA\r\n"))
        x = np.ones((1, 129), "f4")
        self.assertEqual(self.compare(velta.load(data), x).item(), -3)
        header = data[: -32 - len(codes) - len(scales)]
        bad = [
            data[:-1] + bytes([data[-1] ^ 1]),
            checked(data[:-32].replace(b"\x89VELTA", b"\x89VELTB")),
            checked(data[:-32].replace(b"q4s64", b"q4s32")),
            checked(data[:-32].replace(b"bf16-int4", b"bf16-int8")),
            checked(header[:-1] + b"    \n" + codes + scales),
            checked(data[:-33]),
        ]
        for i, value in [(64, 0x10), (65, 1), (75, 1)]:
            payload = bytearray(codes + scales)
            payload[i] = value
            bad.append(checked(header + payload))
        for scale in (0x7FC0, 0x7F80, 0xFF80):
            bad.append(
                checked(header + codes + scale.to_bytes(2, "little") + scales[2:])
            )
        for invalid in bad:
            with self.subTest(data=invalid), self.assertRaises(ValueError):
                velta.load(invalid, backend="numpy")
            if _native.available():
                with self.subTest(native=invalid), self.assertRaises(ValueError):
                    _native._Program(invalid)

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_gptq(self):
        import torch

        rng = np.random.default_rng(42)
        w = rng.standard_normal((64, 129), dtype="f4")
        w[:, 64:128] *= 3
        model = torch.nn.Linear(129, 64, bias=False)
        model.weight.detach().copy_(torch.from_numpy(w))

        def sample():
            x = rng.standard_normal((1, 48, 129), dtype="f4")
            return torch.from_numpy(x[..., :1] + 0.05 * x)

        x = sample()
        target = model(x).detach()
        rtn = velta.compile(model, (x,), arithmetic=MODE)
        fit = velta.compile(
            model, (x,), arithmetic=MODE, calibration=[(sample(),) for _ in range(3)]
        )
        self.assertLess(
            (fit(x) - target).square().mean(), (rtn(x) - target).square().mean()
        )
        q = fit._plan[0].op.weight
        np.testing.assert_array_equal(q.scale, rtn._plan[0].op.weight.scale)
        unpacked = _bf16.unpack4(q)
        self.assertGreaterEqual(unpacked.min(), -8)
        self.assertLessEqual(unpacked.max(), 7)
        self.assertEqual(unpacked.min(), -8)
        self.compare(fit, x.numpy())
        dead = velta.compile(
            model, (x,), arithmetic=MODE, calibration=[(torch.zeros_like(x),)]
        )
        self.assertEqual(dead.to_bytes(), rtn.to_bytes())

    @unittest.skipUnless(_native.available(), "requires libvelta")
    def test_fast_q4_overflow_cancellation(self):
        # Pre-scaled GEMM overflow before cancellation (M=2, scale=2^119, x=[128,-128,...]).
        codes = np.full((64, 32), 0x77, dtype=np.uint8)
        scale_hi = np.full((64, 1), _bf16.encode(np.float32(2.0**119)), dtype=np.uint16)
        x_gemm = np.zeros((1, 2, 64), dtype=np.float32)
        x_gemm[:, :, 0] = 128.0
        x_gemm[:, :, 1] = -128.0
        p_gemm = _core.build(
            [("lin", ops.Projection(ops.QInt4(codes, scale_hi, (64, 64)), None), (0,))],
            (ops.Input("float32", x_gemm.shape),),
            MODE,
            np.asarray,
            np.asarray,
            frozen=True,
        )
        np.testing.assert_array_equal(
            _native.run_fast(p_gemm, x_gemm), p_gemm.run_numpy(x_gemm)
        )

        # M=1 split even/odd reduction overflow before cancellation (alternating +/-2^125).
        scale_one = np.full((64, 1), _bf16.encode(np.float32(1.0)), dtype=np.uint16)
        x_m1 = np.zeros((1, 64), dtype=np.float32)
        x_m1[0, 0] = 2.0**125
        x_m1[0, 1] = -(2.0**125)
        x_m1[0, 8] = 2.0**125
        x_m1[0, 9] = -(2.0**125)
        p_m1 = _core.build(
            [
                (
                    "lin",
                    ops.Projection(ops.QInt4(codes, scale_one, (64, 64)), None),
                    (0,),
                )
            ],
            (ops.Input("float32", x_m1.shape),),
            MODE,
            np.asarray,
            np.asarray,
            frozen=True,
        )
        np.testing.assert_array_equal(
            _native.run_fast(p_m1, x_m1), p_m1.run_numpy(x_m1)
        )
