"""Rounding boundaries, adversarial sums and whole-program invariants."""

import struct
import unittest
from hashlib import sha256
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

import velta
from tests.test_dag import saved
from velta import _bf16, _core, _native
from velta._layers import Input, Norm, Param, Projection, Reshape, Update

if find_spec("torch"):
    import torch

MODE = "bf16-int8"


class TestArithmetic(unittest.TestCase):
    def test_pinned_tables(self):
        digests = {
            "relu": "7384660c434c99aaa0caaae544c329fd0562edb41fc5b5a202dea108c9e65c00",
            "relu6": "cba027b7ff476584dfeb1022ffd459541e4ba8da785e6d8b8cb288345b379d58",
            "silu": "8c728d8dcdf2cea3c4e28d1135dbcfb93621d32949dbbed8ccce7131f5e60f61",
            "mish": "cd7286ae73e84e82150d82175afcb7feec42e108a4650bf661e97f50a57c99eb",
            "tanh": "93b86a43386e016707432e45f56fda72e4312b1c5cd68ccbb588ed7c9cacf0c4",
            "gelu": "2347cc6b5a4ccb2184af62f8ab4cd856b62f0a2eb98355aac339b4fef725815a",
            "gelu_tanh": "b24e0c18ef9312f8dea07e610fe8ba8fb7c7f659f8ece705adbe9d1974c9bd6a",
            "exp": "3c4c43fcea32e4bed52a347938952d81fae5472b0496385521199e722c96a360",
        }
        for name, expected in digests.items():
            tables = {"python": _bf16.table(name)}
            if _native.available():
                ptr = _native._lib().velta_bf16_lut_by_name(name.encode())
                tables["native"] = np.ctypeslib.as_array(ptr, (65536,))
            for source, table in tables.items():
                with self.subTest(source=source, name=name):
                    self.assertEqual(table.nbytes, 131072)
                    self.assertEqual(
                        sha256(table.astype("<u2", copy=False)).hexdigest(), expected
                    )

    @np.errstate(all="ignore")
    def test_dot_order_and_strides(self):
        def check(a, b):
            expected = np.zeros((*a.shape[:-1], b.shape[1]), "f4")
            for k in range(b.shape[0]):
                expected += a[..., k, None].astype("f4") * b[k]
            actual = _bf16.dot(a, b)
            # Raw dot NaNs are canonicalized only on write or return.
            for y in (actual, expected):
                y[np.isnan(y)] = np.nan
            np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))

        rng = np.random.default_rng(17)
        for m, k, n in [
            (1, 1, 13),
            (3, 35, 1027),
            (9, 67, 19),
            (40, 70, 300),
            (101, 257, 65),
        ]:
            a = _bf16.decode(_bf16.encode(rng.standard_normal((2, m, k), dtype="f4")))
            w = rng.integers(-128, 128, (n, k), dtype="i1")
            check(a, w.T)
            check(w, a[0].T)
            check(a[:, ::-1], a[0].T)
            check(a, w[::-1, ::-1].T)
        check(np.zeros((3, 0), "f4"), np.zeros((0, 7), "i1"))

        x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 2**-133, -(2**-133)], "f4")
        check(x[:, None], np.arange(-8, 9, dtype="i1")[None])
        check(np.array([[np.nan, np.inf]], "f4"), np.zeros((2, 17), "i1"))
        # A fused multiply-add would leave a nonzero residual.
        eps = 2**-23
        check(
            np.array([[-1, 1 + eps]], "f4"),
            np.tile([[1], [1 - eps]], (1, 17)).astype("f4"),
        )

    @np.errstate(all="ignore")
    def test_reference_kernels(self):
        u = np.arange(65536, dtype=np.uint16)
        x = _bf16.decode(u)
        np.testing.assert_array_equal(_bf16.encode(x), np.where(np.isnan(x), 0x7FC0, u))
        # Rule 6 exactness on all 65,536 BF16 codes for relu and relu6.
        r = np.where(x < 0, np.float32(0), x)
        np.testing.assert_array_equal(_bf16.lookup("relu", u), _bf16.encode(r))
        np.testing.assert_array_equal(
            _bf16.lookup("relu6", u), _bf16.encode(np.minimum(r, np.float32(6)))
        )

        rng = np.random.default_rng(29)
        for rows in (1, 8, 19):
            s = _bf16.decode(_bf16.encode(rng.standard_normal((rows, 37), dtype="f4")))
            ref = np.zeros((rows, 1), "f4")
            for term in s.T:
                ref[:, 0] += term
            np.testing.assert_array_equal(_bf16.seqsum(s).view("u4"), ref.view("u4"))

        scores = _bf16.decode(_bf16.encode(rng.standard_normal((2, 5, 11), dtype="f4")))
        scores[0, 0, 3] = np.nan
        scores[0, 1, :] = -np.inf
        values = _bf16.decode(_bf16.encode(rng.standard_normal((11, 7), dtype="f4")))
        mask = rng.integers(0, 2, (2, 5, 11), dtype=bool)
        mask[1, 0, :] = False  # All-masked row must give +0.
        for vis in (None, mask):
            got = _bf16.attention(scores.copy(), values, np.float32(0.25), vis)
            self.assertTrue(np.isnan(got[0, 0]).all())
            np.testing.assert_array_equal(got[0, 1].view("u4"), 0)
            if vis is not None:
                np.testing.assert_array_equal(got[1, 0].view("u4"), 0)

        # Depthwise conv2d: stride 1 and 2, asymmetric padding, and 0 * inf = NaN.
        for stride, pad in (((1, 1), (1, 1, 1, 1)), ((2, 2), (0, 1, 1, 0))):
            img = _bf16.decode(
                _bf16.encode(rng.standard_normal((1, 5, 9, 10), dtype="f4"))
            )
            img[0, 0, 2, 2] = np.inf
            w = rng.integers(-128, 128, (5, 1, 3, 3), dtype="i1")
            w[0, 0, 1, 1] = 0
            padded = np.pad(img, ((0, 0), (0, 0), pad[:2], pad[2:]))
            patches = np.lib.stride_tricks.sliding_window_view(
                padded, (3, 3), axis=(2, 3)
            )
            patches = patches[:, :, :: stride[0], :: stride[1]]
            ref = np.zeros(patches.shape[:4], "f4")
            for i, j in np.ndindex(3, 3):
                ref += patches[..., i, j] * w[:, 0, i, j, None, None]
            got = _bf16.depthwise(img, w, ref.shape, stride, pad)
            np.testing.assert_array_equal(got.view("u4"), ref.view("u4"))

    @np.errstate(all="ignore")
    def test_mish_table(self):
        tbl = _bf16.table("mish")
        x = _bf16.decode(np.arange(65536, dtype=np.uint16)).astype(np.float64)
        y = x * np.tanh(np.log1p(np.exp(x)))
        # Every finite entry sits well clear of a rounding midpoint, so float64
        # libm error cannot flip a bit.
        positive = np.append(x[:0x7F80], 2.0**128)
        mid = (positive[:-1] + positive[1:]) * 0.5
        a = np.abs(y[np.isfinite(y) & (y != 0)])
        i = np.searchsorted(mid, a)
        gap = np.minimum(np.abs(a - mid[i]), np.abs(a - mid[np.maximum(i - 1, 0)]))
        self.assertGreater((gap / a).min(), 1e-12)
        self.assertEqual(
            [int(tbl[b]) for b in (0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1)],
            [0x0000, 0x8000, 0x7F80, 0x8000, 0x7FC0, 0x7FC0],
        )
        np.testing.assert_array_equal(
            tbl[0x3F80], _bf16.encode(np.float32([0.8650983882673103]))[0]
        )
        if _native.available():
            ptr = _native._lib().velta_bf16_lut_by_name(b"mish")
            np.testing.assert_array_equal(np.ctypeslib.as_array(ptr, (65536,)), tbl)

    @patch("subprocess.Popen", side_effect=AssertionError)
    @patch("ctypes.CDLL", side_effect=AssertionError)
    def test_no_compiler(self, *_):
        x = np.array([[1, 2]], "f4")
        np.testing.assert_array_equal(_bf16.dot(x, x.T), [[5]])

    def test_rounding(self):
        def reference(hi, lo):
            if hi & 0x7FFF > 0x7F80 or (hi & 0x7FFF == 0x7F80 and lo):
                return 0x7FC0
            return hi + (lo > 0x8000 or (lo == 0x8000 and hi % 2))

        high = np.arange(65536, dtype=np.uint32) << 16
        for lo in (0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF):
            expected = [reference(hi, lo) for hi in range(65536)]
            codes = _bf16.encode((high | lo).view(np.float32))
            np.testing.assert_array_equal(codes, expected)
            np.testing.assert_array_equal(
                _bf16.decode(codes).view("u4"), np.array(expected) << 16
            )

    def test_quantize(self):
        rows = np.array([[0, 0, 0, 0], [254, 1, -3, 5]], "f4")
        q, scale = _bf16.quantize(rows)
        np.testing.assert_array_equal(q, [[0] * 4, [127, 0, -2, 2]])
        np.testing.assert_array_equal(scale, [0, 2])
        for value in (np.nan, np.inf, -np.inf):
            rows[0, 0] = value
            with self.assertRaisesRegex(ValueError, "finite"):
                _bf16.quantize(rows)

    @np.errstate(over="ignore", invalid="ignore")
    def test_sum_order_and_specials(self):
        def product(x, w):
            return _bf16.dot(np.array([x], "f4"), np.array(w, "i1")[:, None])[0, 0]

        terms = [1, 2**24, 1, -(2**24)]
        tiled = np.zeros(64, "f4")
        tiled[[0, 31, 32, 63]] = terms
        for row in (terms, tiled, [-0.0, -0.0]):
            a = np.broadcast_to(np.array([*row, 1], "f4"), (2, 128, len(row) + 1))
            b = np.ones((len(row) + 1, 257), "i1")
            b[-1] = np.arange(257) % 127
            expected = np.broadcast_to(b[-1], (2, 128, 257)).astype("f4")
            np.testing.assert_array_equal(
                _bf16.dot(a, b).view("u4"), expected.view("u4")
            )
            np.testing.assert_array_equal(_bf16.seqsum(a[..., :-1]).view("u4"), 0)
        self.assertEqual(product([-0.0, -0.0], [1, 1]).view("u4"), 0)
        self.assertEqual(product([-(2**127), 2**127], [1, 2]), np.inf)
        self.assertTrue(np.isnan(product([np.inf], [0])))
        a = np.array([[1, 3]], "f4").T * np.float32(2**-75)
        np.testing.assert_array_equal(_bf16.dot(a, a[:1]).view("u4"), [[0], [2]])

    @np.errstate(invalid="ignore")
    def test_nan_output(self):
        x = np.zeros((1, 8), "f4")
        x[0, :2] = np.inf, -np.inf
        linear = Projection(np.ones((4, 8), "f4"), None)
        p = _core.build(
            [("linear", linear, (0,))],
            (Input("float32", x.shape),),
            MODE,
            np.asarray,
            np.asarray,
        )
        for run in (p.run_numpy, p.simulate):
            np.testing.assert_array_equal(run(x).view("u4"), 0x7FC00000)

    def test_subnormal(self):
        p = _core.build(
            [("add", "add", (0, 0)), ("relu", "relu", (1,))],
            (Input("float32", (1, 1)),),
            MODE,
            np.asarray,
            np.asarray,
        )
        x = np.array([[2**-133]], "f4")
        self.assertEqual(p.simulate(x).item(), 2**-132)
        if find_spec("torch") and torch.set_flush_denormal(True):
            try:
                with self.assertRaisesRegex(RuntimeError, "gradual underflow"):
                    p.run_numpy(x)
            finally:
                torch.set_flush_denormal(False)

    def test_storage_and_traffic(self):
        w = np.arange(15, dtype="f4").reshape(5, 3)
        b = np.ones(3, "f4")
        layers = [
            ("table", Param(w), ()),
            ("ids", "gather", (1, 0)),
            ("norm", Norm("layernorm", 1e-5, b, b), (2,)),
            ("head", Projection(w, np.zeros(5, "f4")), (3,)),
        ]
        p = _core.build(layers, (Input("int32", (1, 2)),), MODE, np.asarray, np.asarray)
        data = p.to_bytes()
        self.assertTrue(data.startswith(b"\x89VELTA\r\n"))
        self.assertIn(b'"dtype":"q8"', data)
        for prog in (p, velta.load(data)):
            self.assertEqual(prog.to_bytes(), data)
            self.assertEqual(prog.parameter_bytes, 15 + 20 + 12 + 20)
            self.assertIs(prog._plan[0].op.value, prog._plan[-1].op.weight)
            small = prog.with_shape((1, 1))
            self.assertIs(prog._plan[0].op.value.codes, small._plan[0].op.value.codes)
            self.assertEqual(prog.parameter_bytes, small.parameter_bytes)
            self.assertEqual(prog.bytes_moved, 14 + 24 + 55 + 8 + 4 * 12 + 40)
            self.assertEqual(prog.arena_bytes, 32 + 40)

    def test_split_and_shared_output(self):
        def build(layers, inputs, output=None):
            return _core.build(
                layers, inputs, MODE, np.asarray, np.asarray, output=output
            )

        # Halfway between BF16 neighbors, rounding down then up to even.
        x = np.array([[1, 1 + 2**-7]], "f4")
        delta = np.full_like(x, 2**-8)
        rounded = np.array([[1, 1 + 2**-6]], "f4")
        spec = Input("float32", x.shape)
        add = ("sum", "add", (0, 1))
        layers = [add, ("square", "mul", (2, 2))]
        first = build([add], (spec, spec))
        second = build([("square", "mul", (0, 0))], (spec,))
        whole = build(layers, (spec, spec))
        shared = build(
            layers + [("view", Reshape((1, 2, 1)), (2,))], (spec, spec), (2, 3, 4)
        )
        expected = (rounded * rounded).tobytes()
        for run in ("run_numpy", "simulate"):
            y = getattr(first, run)(x, delta)
            self.assertEqual(y.tobytes(), (x + delta).tobytes())
            self.assertEqual(getattr(second, run)(y).tobytes(), expected)
            self.assertEqual(getattr(whole, run)(x, delta).tobytes(), expected)
            for p in (shared, velta.load(shared.to_bytes())):
                out, square, view = getattr(p, run)(x, delta)
                self.assertEqual(out.tobytes(), y.tobytes())
                self.assertEqual(square.tobytes(), expected)
                self.assertEqual(view.tobytes(), rounded.tobytes())

    def test_shared_output_updates_resident_cache(self):
        row = np.array([[[1, 1 + 2**-7]]], "f4")
        cache = np.zeros_like(row)
        index = np.array([0], "i4")
        spec = Input("float32", row.shape)
        p = _core.build(
            [("square", "mul", (0, 0)), ("cache", Update(1), (1, 2, 3))],
            (spec, spec, Input("int32", index.shape)),
            MODE,
            np.asarray,
            np.asarray,
            output=(3, 4),
        )
        self.assertEqual(p.aliases, {1: 1})
        self.assertEqual(p._plan[-1].activation_bytes, 4 + 8 + 4)
        for run in (p.run_numpy, p.simulate):
            y, updated = run(row, cache, index)
            self.assertEqual(y.tobytes(), (row * row).tobytes())
            np.testing.assert_array_equal(updated, [[[1, 1 + 2**-6]]])

    def test_shared_source_with_different_storage(self):
        w = np.array([[1, 2]], "f4")
        layers = [
            ("offset", Param(w), ()),
            ("add", "add", (0, 1)),
            ("head", Projection(w, None), (2,)),
        ]
        # Float32 shares the matrix. BF16 stores the offset separately from
        # the projection's INT8 codes [64, 127] and float32 scale 2/127.
        for mode, size, expected in (
            ("float32", 8, 2),
            (MODE, 10, np.float32(256 / 127)),
        ):
            p = _core.build(
                layers, (Input("float32", (1, 2)),), mode, np.asarray, np.asarray
            )
            for program in (p, velta.load(p.to_bytes())):
                self.assertEqual(program.parameter_bytes, size)
                self.assertEqual(
                    program.simulate(np.array([[1, -2]], "f4")).item(), expected
                )

    def test_loaded_codes_and_scales(self):
        # Storage accepts all INT8 codes, including -128, and signed scales.
        layers = [[{"op": "linear", "weight": 0}, [0]]]
        params = [("q8", [1, 2], struct.pack("<bb", -128, 1), struct.pack("<f", -0.5))]
        data = saved((1, 2), layers, params, MODE)
        p = velta.load(data)
        self.assertEqual(p.to_bytes(), data)
        self.assertEqual(p(np.ones((1, 2), "f4")).item(), 63.5)

    def test_row_and_patch_invariance(self):
        rng = np.random.default_rng(123)
        for shape, kernel, stride in (
            ((1, 7, 8), (5, 8), None),
            ((1, 2, 6, 6), (5, 2, 2, 2), (1, 1)),
        ):
            x = rng.standard_normal(shape, dtype="f4")
            op = Projection(rng.standard_normal(kernel, dtype="f4"), None, stride)
            p = _core.build(
                [("p", op, (0,))],
                (Input("float32", shape),),
                MODE,
                np.asarray,
                np.asarray,
            )
            y = p.run_numpy(x)
            if stride:
                row, result = x[:, :, 2:4, 1:3], y[:, :, 2, 1]
            else:
                row, result = x[:, 2], y[:, 2]
            self.assertEqual(
                p.with_shape(row.shape).simulate(row).tobytes(), result.tobytes()
            )


@unittest.skipUnless(find_spec("torch"), "Install the torch extra")
class TestDecoder(unittest.TestCase):
    def test_cached_decode(self):
        from examples.decoder import Llama

        length = 129  # Cross the attention query block boundary.
        config = dict(
            hidden_size=8,
            vocab_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            max_position_embeddings=length,
            rms_norm_eps=1e-5,
            rope_theta=10000,
            intermediate_size=12,
            model_type="llama",
            tie_word_embeddings=True,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            model = Llama(config, capacity=length).eval()
            full = Llama(config).eval()
        full.load_state_dict(model.state_dict())
        pos = torch.arange(length, dtype=torch.int32)[None]
        ids = (pos + 3) % 16
        xs = (ids, pos, *model.empty_cache())
        p = velta.compile(model, xs, arithmetic=MODE)
        expected = velta.compile(full, (ids, pos), arithmetic=MODE)(ids, pos).numpy()
        arrays = [x.numpy() for x in xs]
        logits, *final = p.run_numpy(*arrays)
        self.assertEqual(logits.tobytes(), expected.tobytes())
        loaded = velta.load(p.to_bytes())
        self.assertEqual(loaded.to_bytes(), p.to_bytes())
        for actual, ref in zip(loaded.simulate(*arrays), (logits, *final), strict=True):
            self.assertEqual(actual.tobytes(), ref.tobytes())
        decode = loaded.with_shape((1, 1), (1, 1), *p.input_shapes[2:])
        self.assertEqual(decode.aliases, {i + 1: i + 2 for i in range(4)})
        cache = arrays[2:]
        for i in range(length):
            token = [x[:, i : i + 1] for x in arrays[:2]]
            y, *cache = decode.simulate(*token, *cache)
            self.assertEqual(y.tobytes(), expected[:, i].tobytes())
        for actual, ref in zip(cache, final, strict=True):
            self.assertEqual(actual.tobytes(), ref.tobytes())
        again = decode.run_numpy(*token, *cache)
        for actual, ref in zip(again, [y, *cache], strict=True):
            self.assertEqual(actual.tobytes(), ref.tobytes())
        if find_spec("tinygrad"):
            from tinygrad import Tensor

            from examples.decoder_tinygrad import Decoder

            inputs = tuple(Tensor(x, device="CPU") for x in arrays)
            twin = velta.compile(Decoder(model), inputs, arithmetic=MODE)
            self.assertEqual(twin.to_bytes(), p.to_bytes())
