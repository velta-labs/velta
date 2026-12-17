"""Black-box tests for program activation and memory-traffic accounting."""

import unittest
from importlib.util import find_spec

import numpy as np

import velta
from tests.test_dag import saved

HAS_TORCH = find_spec("torch") is not None


def _dyadic(shape, seed=0):
    i = np.arange(int(np.prod(shape)), dtype=np.float32) + seed
    return (((i % 7) - np.float32(3.0)) * np.float32(0.125)).reshape(shape)


def _saved(arithmetic, input_shape, steps, projections=()):
    params = []
    wire = []
    projections = iter(projections)
    for op, ids in steps:
        if op == "linear" or isinstance(op, dict) and op["op"] == "conv2d":
            _, w, b = next(projections)
            w = np.asarray(w)
            op = ({"op": op} if isinstance(op, str) else op.copy()) | {
                "weight": len(params)
            }
            if arithmetic == "float32":
                params.append(("f4", w.shape, w.astype("<f4").tobytes()))
            else:
                # These fixtures are exact multiples of 1/8.
                params.append(
                    (
                        "q8",
                        w.shape,
                        (w * 8).astype("i1").tobytes(),
                        np.full(len(w), 0.125, "<f4").tobytes(),
                    )
                )
            if b is not None:
                op["bias"] = len(params)
                params.append(("f4", np.shape(b), np.asarray(b, dtype="<f4").tobytes()))
        wire.append([op, ids])
    return saved(input_shape, wire, params, arithmetic)


def _diamond():
    w0, b0 = _dyadic((8, 4), 0), _dyadic((8,), 1)
    w2 = _dyadic((8, 4), 2)
    w4, b4 = _dyadic((2, 8), 3), _dyadic((2,), 4)
    steps = [
        ["linear", [0]],
        ["relu", [1]],
        ["linear", [0]],
        ["add", [2, 3]],
        ["linear", [4]],
    ]
    projections = [("linear", w0, b0), ("linear", w2, None), ("linear", w4, b4)]

    def ref(x):
        return (np.maximum(x @ w0.T + b0, np.float32(0.0)) + x @ w2.T) @ w4.T + b4

    return (1, 4), steps, projections, ref


class TestAccounting(unittest.TestCase):
    def _check(self, prog, *, params, peak, moved, macs=None):
        self.assertIs(type(prog.peak_activation_bytes), int)
        self.assertIs(type(prog.bytes_moved), int)
        self.assertEqual(prog.parameter_bytes, params)
        self.assertEqual(prog.peak_activation_bytes, peak)
        self.assertEqual(prog.bytes_moved, moved)
        if macs is not None:
            self.assertEqual(prog.macs, macs)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_case1_straight_chain_pytorch_linear_example(self):
        import torch

        from examples.linear import make_model

        model = make_model()
        x = torch.tensor([[2.0, -1.0, 1.0]])
        x4 = torch.tensor(
            [[[2.0, -1.0, 1.0], [-1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]
        )

        # Linear peaks at input + output. ReLU reuses the output but reads and writes it.
        # Float32 params (2*3+2)*4=32, peak 12+8=20, moved 32+20+16=68.
        prog_f32 = velta.compile(model, (x,))
        self._check(prog_f32, params=32, peak=20, moved=68)
        np.testing.assert_array_equal(prog_f32(x).numpy(), model(x).numpy())

        # Six codes, two scales and two biases take 22 bytes.
        compact = velta.compile(model, (x,), arithmetic="bf16-int8")
        self._check(compact, params=22, peak=10, moved=40)
        np.testing.assert_array_equal(compact(x).numpy(), [[6.03125, 0]])

        # Four rows in float32 give peak 48+32=80, moved 32+80+64=176.
        prog_f32_4 = prog_f32.with_shape((1, 4, 3))
        self._check(prog_f32_4, params=32, peak=80, moved=176)
        self._check(prog_f32, params=32, peak=20, moved=68)
        np.testing.assert_array_equal(prog_f32_4(x4).numpy(), model(x4).numpy())

        # Four rows in bf16-int8 give peak 24+16=40, moved 22+40+32=94.
        compact_4 = compact.with_shape((1, 4, 3))
        self._check(compact_4, params=22, peak=40, moved=94)
        np.testing.assert_array_equal(
            compact_4(x4).numpy(),
            np.stack([compact(row).numpy() for row in x4.unbind(1)], axis=1),
        )

    def test_case2_diamond(self):
        shape, steps, projections, ref = _diamond()
        x = np.array([[1.0, -0.5, 0.25, 0.5]], dtype=np.float32)
        expected = ref(x)

        # ReLU and add overwrite the left branch. Peak is the second projection
        # with input and both branches live (4+8+8=20). Traffic is 12+16+12+24+10=74.
        # Float32 params (32+8+32+16+2)*4=360, peak 20*4=80, moved 360+74*4=656.
        # INT8 params 80 codes + (18 scales + 10 biases)*4=192, moved 192+72*2+2*4=344.
        for arith, params, peak, moved in [
            ("float32", 360, 80, 656),
            ("bf16-int8", 192, 40, 344),
        ]:
            prog = velta.load(_saved(arith, shape, steps, projections))
            self.assertEqual((prog.input_shape, prog.output_shape), ((1, 4), (1, 2)))
            self._check(prog, params=params, peak=peak, moved=moved, macs=80)
            np.testing.assert_array_equal(prog(x), expected)

    def test_case2_wide_input_diamond(self):
        w0, w2, w4 = _dyadic((4, 10), 0), _dyadic((4, 10), 1), _dyadic((2, 4), 2)
        steps = [
            ["linear", [0]],
            ["relu", [1]],
            ["linear", [0]],
            ["add", [2, 3]],
            ["linear", [4]],
        ]
        projections = [("linear", w0, None), ("linear", w2, None), ("linear", w4, None)]

        # ReLU and add reuse v1. The second projection peaks at 40+16+16=72.
        # params (40+40+8)*4=352; moved 352+(56+32+56+48+24)=568
        prog = velta.load(_saved("float32", (1, 10), steps, projections))
        self._check(prog, params=352, peak=72, moved=568, macs=88)
        x = _dyadic((1, 10), 3)
        expected = (np.maximum(x @ w0.T, np.float32(0.0)) + x @ w2.T) @ w4.T
        np.testing.assert_array_equal(prog(x), expected)

    def test_case3_flatten_view_after_conv2d(self):
        conv_w, conv_b = _dyadic((10, 2, 2, 2), 1), _dyadic((10,), 2)
        lin_w, lin_b = _dyadic((36, 40), 3), _dyadic((36,), 4)
        steps = [
            [{"op": "conv2d", "stride": [2, 2]}, [0]],
            [{"op": "reshape", "shape": [1, -1]}, [1]],
            ["linear", [2]],
        ]
        projections = [("conv2d", conv_w, conv_b), ("linear", lin_w, lin_b)]

        # t0: in 128+v1 160=288; t1 (view): v1 160; t2: v1 160+v3 144=304 -> peak 304
        # params (90+1476)*4=6264; moved 6264+(288+0+304)=6856
        prog = velta.load(_saved("float32", (1, 2, 4, 4), steps, projections))
        self.assertEqual((prog.input_shape, prog.output_shape), ((1, 2, 4, 4), (1, 36)))
        self._check(prog, params=6264, peak=304, moved=6856, macs=1760)

        x = _dyadic((1, 2, 4, 4), 5)
        patches = x.reshape(1, 2, 2, 2, 2, 2)
        conv_out = (
            np.einsum("bchkwl,nckl->bnhw", patches, conv_w) + conv_b[:, None, None]
        )
        expected = conv_out.reshape(1, 40) @ lin_w.T + lin_b
        np.testing.assert_allclose(prog(x), expected, atol=1e-6, rtol=1e-6)

    def test_case4_add_input_with_itself(self):
        x = np.array([[1.0, -2.0, 0.5, 3.0, -0.25]], dtype=np.float32)

        # The FP32 result reuses a float32 input but needs a new buffer for BF16.
        for arith, peak, moved in [("float32", 20, 60), ("bf16-int8", 30, 40)]:
            prog = velta.load(_saved(arith, (1, 5), [["add", [0, 0]]]))
            self._check(prog, params=0, peak=peak, moved=moved, macs=0)
            self.assertEqual(prog.arena_bytes, 32 if arith == "bf16-int8" else peak)
            self.assertEqual(prog.simulate(x).tobytes(), prog.run_numpy(x).tobytes())
            np.testing.assert_array_equal(prog(x), x + x)

    def test_case5_empty_plan(self):
        x = np.array([[0.5, -1.0, 2.0, 0.0, -0.25, 1.5]], dtype=np.float32)

        # 5a (float32): no steps -> peak = in 24; params 0; moved 0
        # 5b (bf16-int8): no steps -> peak = in 12; params 0; moved 0
        for arith, peak in [("float32", 24), ("bf16-int8", 12)]:
            prog = velta.load(_saved(arith, (1, 6), []))
            self.assertEqual((prog.input_shape, prog.output_shape), ((1, 6), (1, 6)))
            self._check(prog, params=0, peak=peak, moved=0, macs=0)
            np.testing.assert_array_equal(prog(x), x)

    def test_case6_long_lived_skip(self):
        steps = [["relu", [0]], ["tanh", [1]], ["tanh", [2]], ["add", [3, 1]]]

        # ReLU overwrites the input. Both tanhs and add share a second
        # buffer while the skip stays live, so peak is 2*16=32.
        # params 0; moved 32+32+32+48=144
        prog = velta.load(_saved("float32", (1, 4), steps))
        self._check(prog, params=0, peak=32, moved=144, macs=0)

        x = np.array([[-1.0, 0.0, 0.5, 1.0]], dtype=np.float32)
        v1 = np.maximum(x, np.float32(0.0))
        np.testing.assert_allclose(
            prog(x), np.tanh(np.tanh(v1)) + v1, atol=1e-6, rtol=1e-6
        )

    def test_case7_diamond_with_shape(self):
        shape, steps, projections, ref = _diamond()
        x3 = _dyadic((1, 3, 4), 1)
        expected = ref(x3)

        # Each row peaks at 4+8+8=20 elements. Three rows move 3*74=222 elements.
        # Float32 peak 20*4=80 then 3*80=240, moved 360+222*4=1248.
        # BF16 peak 20*2=40 then 3*40=120, moved 192+216*2+6*4=648.
        for arith, params, base_peak, base_moved, peak, moved in [
            ("float32", 360, 80, 656, 240, 1248),
            ("bf16-int8", 192, 40, 344, 120, 648),
        ]:
            base = velta.load(_saved(arith, shape, steps, projections))
            resized = base.with_shape((1, 3, 4))
            self.assertEqual(
                (resized.input_shape, resized.output_shape), ((1, 3, 4), (1, 3, 2))
            )
            self._check(resized, params=params, peak=peak, moved=moved, macs=240)
            self._check(base, params=params, peak=base_peak, moved=base_moved)
            np.testing.assert_array_equal(resized(x3), expected)


if __name__ == "__main__":
    unittest.main()
