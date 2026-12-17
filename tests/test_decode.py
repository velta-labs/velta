"""Caller-owned cache updates, typed masks and output lifetimes."""

import unittest
from hashlib import sha256
from importlib.util import find_spec

import numpy as np

import velta
from velta import _format

if find_spec("torch"):
    import torch
    from torch import nn
    from torch.nn import functional as F


class TestOutputFormat(unittest.TestCase):
    def test_outputs(self):
        def load(output):
            values = output if type(output) is list else [output]
            fields = dict(
                arithmetic="float32",
                inputs=[dict(dtype="f4", shape=[1, 2])],
                outputs=[dict(value=i) for i in values],
                tensors=[],
                steps=[{"op": "relu", "in": [0]}],
            )
            if type(output) is list and len(output) == 1:
                fields["return_tuple"] = True
            body = _format._header(fields)
            return velta.load(body + sha256(body).digest())

        x = np.array([[-1, 2]], dtype="f4")
        for bad in ([], True, [False], [1.0], [2], [-1], [[1]], [0], None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load(bad)
        with self.assertRaisesRegex(ValueError, "recompile"):
            velta.load(b"VELTA\x05")
        for out in (load([0, 1, 0]), velta.load(load([0, 1, 0]).to_bytes())):
            a, b, c = out.simulate(x)
            np.testing.assert_array_equal(b, [[0, 2]])
            for t in a, c:
                np.testing.assert_array_equal(t, x)
                self.assertFalse(np.shares_memory(t, x))
            self.assertEqual(out.aliases, {})
        self.assertIsInstance(load(1)(x), np.ndarray)
        self.assertIsInstance(load([1])(x), tuple)


@unittest.skipUnless(find_spec("torch"), "Install the torch extra")
class TestDecode(unittest.TestCase):
    def test_bool_parameter_encoding(self):
        class Mask(nn.Module):
            def __init__(self):
                super().__init__()
                raw = torch.tensor([[0, 2, 255]], dtype=torch.uint8)
                self.register_buffer("mask", raw.view(torch.bool))

            def forward(self, x):
                return self.mask

        x = torch.ones(1, 1)
        data = velta.compile(Mask(), (x,)).to_bytes()
        loaded = velta.load(data)
        self.assertEqual(loaded.to_bytes(), data)
        np.testing.assert_array_equal(loaded(x.numpy()), [[False, True, True]])

    def check(self, program, xs, expected):
        data = program.to_bytes()
        loaded = velta.load(data)
        self.assertEqual(loaded.to_bytes(), data)
        self.assertEqual(loaded.aliases, program.aliases)
        arrays = tuple((x.int() if x.dtype == torch.long else x).numpy() for x in xs)
        before = [x.tobytes() for x in arrays]
        actual = program(*xs)
        self.assertIsInstance(actual, tuple)
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a.numpy(), b)
        for run in (program.run_numpy, program.simulate, loaded, loaded.simulate):
            ys = run(*arrays)
            self.assertIsInstance(ys, tuple)
            self.assertEqual(len(ys), len(expected))
            for y, ref in zip(ys, expected):
                self.assertEqual(y.dtype, ref.dtype)
                self.assertEqual(y.tobytes(), ref.tobytes())
                self.assertFalse(any(np.shares_memory(y, x) for x in arrays))
            self.assertEqual(before, [x.tobytes() for x in arrays])

    def test_update_and_compare_codes(self):
        class Write(nn.Module):
            def forward(self, cache, pos, x):
                y = cache.index_copy(-2, pos[0], x)
                return torch.le(y, y[:, :1]), y

        ids = torch.tensor([[2, 0]])
        xs = (
            torch.zeros(1, 3, 2),
            ids,
            torch.tensor([[[1 + 1 / 256, -16], [1, 16]]]),
        )
        y = np.array([[[1, 16], [0, 0], [1, -16]]], dtype="f4")
        p = velta.compile(Write(), xs, arithmetic="bf16-int8")
        self.check(p, xs, (y <= y[:, :1], y))
        self.assertEqual(p.aliases, {1: 0})
        self.assertEqual(p.output_shapes, ((1, 3, 2),) * 2)
        with self.assertRaisesRegex(ValueError, "output_shapes"):
            _ = p.output_shape
        # Update reads two positions and four codes and writes four codes.
        # Slice reads six codes and writes two. Compare reads eight and writes six bools.
        self.assertEqual(p.bytes_moved, 24 + 16 + 22)
        for bad in ([-1, 0], [3, 0], [2, 2]):
            with self.assertRaisesRegex(ValueError, "step index_copy .*update"):
                p(xs[0], torch.tensor([bad]), xs[2])

    def test_live_old_view_and_inplace_method(self):
        class Copy(nn.Module):
            def forward(self, cache, pos, src):
                old = cache.view(1, -1)
                return cache.index_copy(1, pos, src), old

        class Mutate(nn.Module):
            def forward(self, cache, pos, src):
                cache.index_copy_(1, pos, src)
                return (cache,)

        xs = (
            torch.arange(6.0).reshape(1, 3, 2),
            torch.tensor([1]),
            torch.tensor([[[7.0, 8.0]]]),
        )
        updated = np.array([[[0, 1], [7, 8], [4, 5]]], dtype="f4")
        p = velta.compile(Copy(), xs)
        self.check(p, xs, (updated, xs[0].numpy().reshape(1, 6)))
        self.assertEqual(p.aliases, {})
        self.assertEqual(p.bytes_moved, 24 + 4 + 8 + 24)
        q = velta.compile(Mutate(), xs)
        self.check(q, xs, (updated,))
        self.assertEqual(q.aliases, {0: 0})
        self.assertEqual(q.bytes_moved, 4 + 8 + 8)
        self.assertEqual(q.peak_activation_bytes, 36)
        self.assertEqual(q.arena_bytes, 36)
        with self.assertRaisesRegex(ValueError, "index_copy"):
            velta.compile(Copy(), (xs[0], xs[1].bool(), xs[2]))
        with self.assertRaisesRegex(ValueError, "index_copy"):
            velta.compile(Copy(), (xs[0], xs[1], xs[0]))

    def test_unreturned_inplace_update(self):
        class Drop(nn.Module):
            def forward(self, x, idx, cache):
                cache.index_copy_(1, idx, x)
                return x * x

        xs = torch.ones(1, 1), torch.tensor([0]), torch.zeros(1, 3)
        with self.assertRaisesRegex(
            NotImplementedError, r"index_copy_.*test_decode.py:\d+"
        ):
            velta.compile(Drop(), xs)

    def test_only_input_views_can_be_cache_destinations(self):
        class Write(nn.Module):
            def __init__(self, scaled):
                super().__init__()
                self.w = nn.Parameter(torch.ones(3))
                self.scaled = scaled

            def forward(self, x, idx, rows):
                dest = x * self.w if self.scaled else x.view(1, -1)
                return dest.index_copy(1, idx, rows)

        xs = torch.ones(1, 3), torch.tensor([0]), torch.zeros(1, 1)
        for scaled in (True, False):
            p = velta.compile(Write(scaled), xs)
            self.assertEqual(p.aliases, {} if scaled else {0: 0})

    def test_mask(self):
        class Masked(nn.Module):
            def forward(self, q, k, v, mask):
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, enable_gqa=True
                )

        q = torch.ones(1, 2, 3, 1)
        k = torch.ones(1, 1, 3, 1)
        v = torch.full_like(k, 2)
        mask = torch.tensor(
            [
                [
                    [[True, False, False], [False, True, False], [False, False, False]],
                    [[False, False, False], [True, False, False], [True, False, False]],
                ]
            ]
        )
        xs = q, k, v, mask
        p = velta.compile(Masked(), xs)
        self.assertEqual(p.input_dtypes[-1], "bool")
        self.assertEqual(p.bytes_moved, 4 * (6 + 3 + 3 + 6) + 18)
        for bad in (None, "key", "value"):
            with self.subTest(bad=bad):
                k[:, :, -1] = float("nan") if bad == "key" else 1
                v[:, :, -1] = float("nan") if bad == "value" else 2
                expected = Masked()(*xs)
                for fn in (p.run_numpy, p.simulate, velta.load(p.to_bytes())):
                    np.testing.assert_array_equal(
                        fn(*(x.numpy() for x in xs)), expected
                    )
        with self.assertRaisesRegex(ValueError, "mask"):
            velta.compile(Masked(), (q, k, v, mask[:, :, :2]))

    def test_steps(self):
        class Cache(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("slots", torch.arange(5).reshape(1, 5))

            def forward(self, pos, *cache):
                mask = self.slots <= pos.view(-1, 1)
                return mask, cache[0].index_copy(1, pos.reshape(-1), cache[1])

        x = torch.zeros(1, 5, 1)
        pos = torch.tensor([[0, 1, 2]])
        src = torch.arange(3.0).reshape(1, 3, 1)
        p = velta.compile(Cache(), (pos, x, src))
        d = p.with_shape((1, 1), x.shape, (1, 1, 1))
        self.assertEqual(d.aliases, {1: 1})
        for prog, pts, rows in ((p, pos, src), (d, torch.tensor([[3]]), src[:, :1])):
            xs = (pts, x, rows)
            self.check(prog, xs, tuple(t.numpy() for t in Cache()(*xs)))

    def test_generation(self):
        from examples.decoder import Llama, generate

        config = dict(
            hidden_size=8,
            vocab_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            max_position_embeddings=6,
            rms_norm_eps=1e-5,
            rope_theta=10000,
            intermediate_size=12,
            model_type="llama",
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(123)
            cached = Llama(config, capacity=6, last_only=True).eval()
            full = Llama(config).eval()
            full.load_state_dict(cached.state_dict())
            ids = torch.tensor([[3, 4, 5]])
            positions = torch.arange(3)[None]
            p = velta.compile(cached, (ids, positions, *cached.empty_cache()))
            self.assertEqual(p.output_shapes[0], (1, 1, 16))
            actual = list(generate(cached, ids, 4))
            for token in actual:
                logits = full(ids, torch.arange(ids.shape[1])[None])
                expected = logits[0, -1].argmax().item()
                self.assertEqual(token, expected)
                ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
