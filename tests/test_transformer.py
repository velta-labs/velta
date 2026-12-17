"""Static transformer plans, including files that run with NumPy alone."""

import unittest
from importlib.util import find_spec

import numpy as np

import velta
from tests.test_dag import saved

if find_spec("torch"):
    import torch
    from torch import nn
    from torch.nn import functional as F

    from tests.test_graph import Apply


class TestTransformerPlan(unittest.TestCase):
    def test_movement(self):
        steps = [
            [{"op": "param", "tensor": 0}, []],
            [{"op": "permute", "axes": [0, 2, 1]}, [0]],
            [{"op": "concat", "axis": 1}, [1, 2, 1]],
            [{"op": "slice", "axis": 1, "start": 1, "stop": 4}, [3]],
            [{"op": "reshape", "shape": [1, -1]}, [4]],
        ]
        x = np.array([[[-16, 1], [16, -1], [7, -9]]], "f4")
        token = np.array([[[-3, 5, 32]]], "f4")
        expected = np.concatenate([x.transpose(0, 2, 1), token], axis=1).reshape(1, 9)
        for mode, width in (("float32", 4), ("bf16-int8", 2)):
            raw = (
                token.astype("<f4").tobytes()
                if width == 4
                else (token.view("u4") >> 16).astype("<u2").tobytes()
            )
            data = saved(
                x.shape, steps, [("f4" if width == 4 else "u2", token.shape, raw)], mode
            )
            p = velta.load(data)
            self.assertEqual(p.to_bytes(), data)
            self.assertEqual(p.parameter_bytes, 3 * width)
            # Permute 6+6, concat 6+12 plus one token read, slice 12+9.
            self.assertEqual(p.bytes_moved, (12 + 18 + 3 + 21) * width)
            self.assertEqual(p.peak_activation_bytes, 21 * width)
            np.testing.assert_array_equal(p(x), expected)
            self.assertEqual(p.simulate(x).tobytes(), expected.tobytes())

    def test_param_views_are_read_only_and_outside_scratch(self):
        x = np.ones((1, 2), "f4")
        w = np.array([[-2, 3]], "<f4")
        steps = [
            [{"op": "param", "tensor": 0}, []],
            [{"op": "reshape", "shape": [1, 2]}, [1]],
        ]
        p = velta.load(saved(x.shape, steps, [("f4", [1, 1, 2], w.tobytes())]))
        p(x).fill(0)
        np.testing.assert_array_equal(p(x), w)
        self.assertEqual(p.arena_bytes, x.nbytes)
        steps.extend([["add", [2, 0]], ["add", [3, 0]]])
        p = velta.load(saved(x.shape, steps, [("f4", [1, 1, 2], w.tobytes())]))
        self.assertEqual(p.peak_activation_bytes, 2 * x.nbytes)
        self.assertEqual(p.arena_bytes, 2 * x.nbytes)
        for _ in range(2):
            np.testing.assert_array_equal(p.simulate(x), w + x + x)

    def test_attention_stability(self):
        x = np.array([[[[1000, 0], [0, 1000], [-1000, 0]]]], "f4")
        steps = [[{"op": "attention", "scale_bits": None}, [0, 0, 0]]]
        p = velta.load(saved(x.shape, steps))
        np.testing.assert_array_equal(p(x), x)
        np.testing.assert_array_equal(p.simulate(x), x)
        self.assertEqual(p.macs, 36)
        self.assertEqual(p.bytes_moved, 4 * x.nbytes)
        self.assertEqual(p.arena_bytes, 2 * x.nbytes)
        self.assertEqual(p.peak_activation_bytes, 2 * x.nbytes)

    def test_invalid_files(self):
        with self.assertRaisesRegex(ValueError, "recompile"):
            velta.load(b"VELTA\x02")
        for op, inputs in (
            ({"op": "reshape", "shape": [1, -1, -1]}, [0]),
            ({"op": "reshape", "shape": [1, -2]}, [0]),
            ({"op": "reshape", "shape": [1, 7]}, [0]),
            ({"op": "reshape", "shape": [2, 3]}, [0]),
            ({"op": "permute", "axes": [0, 1, 1]}, [0]),
            ({"op": "permute", "axes": [1, 0, 2]}, [0]),
            ({"op": "slice", "axis": 1, "start": False, "stop": 1}, [0]),
            ({"op": "slice", "axis": 1, "start": 0, "stop": 3.0}, [0]),
            ({"op": "slice", "axis": 2, "index": -4}, [0]),
            ({"op": "concat", "axis": 0}, [0, 0]),
            ({"op": "concat", "axis": 1}, [0]),
            ({"op": "attention", "scale_bits": 1.0}, [0, 0]),
            ({"op": "attention", "scale_bits": None}, [0, 0, 0]),
            ("flatten", [0]),
        ):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "layer 0"):
                velta.load(saved((1, 2, 3), [[op, inputs]]))
        for scale in (True, 0x7FC00000, 0x7F800000, "default"):
            with self.assertRaisesRegex(ValueError, "scale"):
                velta.load(
                    saved(
                        (1, 2, 3, 4),
                        [[{"op": "attention", "scale_bits": scale}, [0, 0, 0]]],
                    )
                )


@unittest.skipUnless(find_spec("torch"), "Install the torch extra")
class TestTransformerTorch(unittest.TestCase):
    def check(self, model, x, mode="float32"):
        p = velta.compile(model, (x,), arithmetic=mode)
        torch.testing.assert_close(p(x), model(x), atol=1e-6, rtol=0)
        data = p.to_bytes()
        loaded = velta.load(data)
        self.assertEqual(data, loaded.to_bytes())
        self.assertEqual(p(x).numpy().tobytes(), loaded.simulate(x.numpy()).tobytes())
        return p

    def test_static_shapes_and_frozen_operands(self):
        class Tokens(nn.Module):
            def __init__(self):
                super().__init__()
                self.cls = nn.Parameter(torch.tensor([[[1.0, 2.0, 3.0]]]))
                self.register_buffer("pos", torch.ones(1, 5, 3))

            def forward(self, x):
                n, c, h, w = x.shape
                torch._assert(h == 2, "wrong height")
                y = x.view(n, c, (h * w) // 1).permute(0, 2, 1)
                y = torch.cat([self.cls.expand(n, -1, -1), y], dim=1)
                torch._assert(y.dim() == 3, "wrong rank")
                return (y + self.pos + self.pos)[:, 0]

        x = torch.arange(12.0).reshape(1, 3, 2, 2)
        for mode, width in (("float32", 4), ("bf16-int8", 2)):
            model = Tokens()
            p = self.check(model, x, mode)
            self.assertEqual(p.parameter_bytes, 18 * width)
            model.pos.zero_()
            model.cls.detach().zero_()
            torch.testing.assert_close(p(x), torch.tensor([[3.0, 4.0, 5.0]]))
        with self.assertRaisesRegex(
            ValueError, r"wrong height.*test_transformer.py:\d+"
        ):
            velta.compile(Tokens(), (x.reshape(1, 3, 1, 4),))

    def test_exact_gelu(self):
        x = torch.linspace(-7, 7, 4096)[None]
        for model in (
            nn.GELU(),
            Apply(F.gelu),
            Apply(lambda x: F.gelu(x, approximate="none")),
        ):
            p = self.check(model, x)
            self.assertEqual(p.peak_activation_bytes, x.numel() * 4)

    def test_sdpa(self):
        x = torch.linspace(-2, 2, 24).reshape(1, 2, 3, 4)
        for scale in (None, 0.0, 0.25, -1.0):

            def attend(x):
                k = torch.cat([x, x], 2)
                v = torch.reshape(k, (1, 2, 6, 2, 2)).reshape(1, 2, 6, 4)
                return F.scaled_dot_product_attention(
                    x, k, torch.cat([v, v], 3), scale=scale
                )

            p = self.check(Apply(attend), x)
            self.assertEqual(p.macs, 2 * 3 * 6 * (4 + 8))
            self.assertEqual(p.output_shape, (1, 2, 3, 8))

    def test_multihead_attention(self):
        class Block(nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.attn = nn.MultiheadAttention(8, 2, dropout=0.3, **kwargs)

            def forward(self, x):
                y, _ = self.attn(x, x, x)
                return y

        x = torch.linspace(-1, 1, 40).reshape(1, 5, 8)
        for first in (True, False):
            for bias in (False, True):
                model = Block(batch_first=first, bias=bias).eval()
                p = self.check(model, x if first else x.transpose(0, 1))
                self.assertEqual(p.macs, 4 * 5 * 8 * 8 + 2 * 2 * 5 * 5 * 4)
                self.assertEqual(p.parameter_bytes, 4 * 4 * 8 * (8 + bias))
                shape = (1, 3, 8) if first else (3, 1, 8)
                self.assertEqual(p.with_shape(shape).output_shape, shape)
        for options in ({"add_zero_attn": True}, {"add_bias_kv": True}, {}):
            model = Block(batch_first=True, **options)
            if options:
                model.eval()
            with self.assertRaisesRegex(
                NotImplementedError, "attn.*MultiheadAttention"
            ):
                velta.compile(model, (x,))

    def test_attention_layouts_and_masks(self):
        class Block(nn.Module):
            def __init__(self, first, k, v):
                super().__init__()
                self.attn = nn.MultiheadAttention(
                    8, 2, batch_first=first, kdim=k, vdim=v
                )

            def forward(self, q, k, v, padding, mask):
                if case == "self":
                    return self.attn(q, q, q)[0]
                return self.attn(
                    query=q,
                    key=k,
                    value=v,
                    need_weights=case == "padding",
                    key_padding_mask=padding if case in ("padding", "both") else None,
                    attn_mask=mask if case in ("mask", "both") else None,
                )[0]

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(42)
            for first in (True, False):
                for case in ("self", "cross", "padding", "mask", "both"):
                    kd, vd = (6, 4) if case in ("padding", "both") else (8, 8)
                    model = Block(first, kd, vd).eval()
                    model.attn.in_proj_bias.copy_(torch.linspace(-0.25, 0.25, 24))
                    q, k, v = (
                        torch.randn(1, t, d) if first else torch.randn(t, 1, d)
                        for t, d in ((3, 8), (5, kd), (5, vd))
                    )
                    padding = torch.tensor([[False, True, False, False, True]])
                    mask = torch.rand(2, 3, 5) < 0.3
                    mask[:, 0] = True
                    inputs = q, k, v, padding, mask if case == "both" else mask[0]
                    expected = model(*inputs).numpy()
                    arrays = tuple(x.numpy() for x in inputs)
                    for mode, tol in (("float32", 1e-6), ("bf16-int8", 0.01)):
                        with self.subTest(case=case, first=first, mode=mode):
                            p = velta.compile(model, inputs, arithmetic=mode)
                            y = p.run_numpy(*arrays)
                            np.testing.assert_allclose(y, expected, atol=tol, rtol=0)
                            self.assertEqual(y.tobytes(), p.simulate(*arrays).tobytes())
                            self.assertEqual(
                                y.tobytes(), velta.load(p.to_bytes())(*arrays).tobytes()
                            )

    def test_attention_rejections(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.MultiheadAttention(8, 2)

            def forward(self, x, mask):
                if weights:
                    return self.attn(x, x, x)[1]
                return self.attn(x, x, x, need_weights=False, attn_mask=mask)[0]

        x = torch.randn(4, 1, 8)
        for weights, mask, exc, error in (
            (True, torch.zeros(4, 4), NotImplementedError, "attention weights"),
            (False, torch.zeros(4, 4), NotImplementedError, "boolean attn_mask"),
            (False, torch.ones(1, 4, dtype=torch.bool), ValueError, "attn_mask shape"),
        ):
            with self.assertRaisesRegex(
                exc,
                rf"MultiheadAttention.*{error}.*test_transformer.py:\d+",
            ):
                velta.compile(Block().eval(), (x, mask))
        with self.assertRaisesRegex(NotImplementedError, "batch-first"):
            velta.compile(nn.Flatten(), (x,))

    def test_basic_indexing(self):
        x = torch.arange(24.0).reshape(1, 2, 3, 4)
        for op, steps in (
            (lambda x: x[:, 1:], 1),
            (lambda x: x[:, -1], 1),
            (lambda x: x[..., 1:3], 1),
            (lambda x: x[:, :, 0, -2:], 2),
            (lambda x: x[:, :], 0),
        ):
            with self.subTest(steps=steps):
                p = self.check(Apply(op), x)
                self.assertEqual(len(p._plan), steps)
        for op, error in (
            (lambda x: x[0], "batch"),
            (lambda x: x[:, ::2], "step-1"),
            (lambda x: x[:, None], "step-1"),
            (lambda x: x[:, 2], "out of range"),
        ):
            with self.subTest(error=error):
                with self.assertRaisesRegex((NotImplementedError, ValueError), error):
                    velta.compile(Apply(op), (x,))

    def test_replan_index_bounds(self):
        x = torch.arange(5.0).reshape(1, 5, 1)
        for op in (
            lambda x: x[:, -1] * x[:, -1],
            lambda x: x[:, 1:] + x[:, 1:],
            lambda x: x[:, -3:-1],
            lambda x: x[:, :3],
            lambda x: x[:, 1:, -1],
        ):
            with self.subTest(op=op):
                model = Apply(op)
                p = self.check(model, x[:, :3])
                torch.testing.assert_close(p.with_shape(x.shape)(x), model(x))
                loaded = velta.load(p.to_bytes()).with_shape(x.shape)
                np.testing.assert_array_equal(loaded.simulate(x.numpy()), model(x))

    def test_shape_slice(self):
        self.check(Apply(lambda x: x.reshape(x.shape[:2])), torch.ones(1, 3, 1))

    def test_rejects_unsupported_calls(self):
        x = torch.ones(1, 2, 3, 4)
        for op, name in (
            (lambda x: x.expand(2, -1, -1, -1), "expand"),
            (
                lambda x: F.scaled_dot_product_attention(
                    x, x, x, attn_mask=torch.zeros(3, 3)
                ),
                "scaled_dot_product_attention.*mask",
            ),
            (lambda x: torch.cat((x, torch.permute(x, (0, 2, 1, 3))), dim=1), "concat"),
            (
                lambda x: F.scaled_dot_product_attention(x, x, x, dropout_p=0.5),
                "attention",
            ),
            (
                lambda x: F.scaled_dot_product_attention(
                    x, x[:, :, :1], x[:, :, :1], is_causal=True
                ),
                "attention",
            ),
            (
                lambda x: F.scaled_dot_product_attention(x, x, x, attn_mask=x),
                "attention",
            ),
            (
                lambda x: F.scaled_dot_product_attention(
                    x, x, x[:, :1], enable_gqa=True
                ),
                "attention",
            ),
            (
                lambda x: F.scaled_dot_product_attention(x, x.permute(0, 2, 1, 3), x),
                "attention",
            ),
            (lambda x: F.relu(x.permute(0, 2, 1, 3), inplace=True), "inplace"),
        ):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex((NotImplementedError, ValueError), name),
            ):
                velta.compile(Apply(op), (x,))


@unittest.skipUnless(find_spec("tinygrad"), "Install the tinygrad extra")
class TestTinygradRejections(unittest.TestCase):
    def test_missing_operands(self):
        from tinygrad import Tensor

        for op in ("reshape", "permute", "cat", "scaled_dot_product_attention"):
            with self.assertRaisesRegex(NotImplementedError, op):
                velta.compile(
                    lambda x: getattr(x, op)(), (Tensor.ones(1, 2, device="CPU"),)
                )
