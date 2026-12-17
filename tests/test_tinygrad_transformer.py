"""Both frontends must produce the same serialized transformer programs."""

import unittest
from functools import partial
from importlib.util import find_spec
from inspect import signature

import numpy as np

import velta

if find_spec("tinygrad"):
    from tinygrad import Tensor, nn
if find_spec("torch"):
    import torch
    from torch.nn import functional as F


@unittest.skipUnless(find_spec("tinygrad"), "Install the tinygrad extra")
class TestTracing(unittest.TestCase):
    def test_unsupported(self):
        sample = Tensor.ones(1, 2, 3, device="CPU")
        for name, fn in (
            ("getitem", lambda x: x[:, ::2]),
            ("getitem", lambda x: x[0]),
            ("add", lambda x: x + x.flatten(1)),
            ("permute", lambda x: x.permute(1, 0, 2)),
            ("transpose", lambda x: x.transpose(1, 4)),
            ("unsqueeze", lambda x: x.unsqueeze(-5)),
            ("cat", lambda x: x.cat(x)),
            (
                "scaled_dot_product_attention",
                lambda x: x.scaled_dot_product_attention(x, x, dropout_p=0.1),
            ),
            (
                "scaled_dot_product_attention",
                lambda x: x.scaled_dot_product_attention(x, x, scale=0.1),
            ),
            ("scatter", lambda x: x.scatter(1, x, x)),
            ("return", lambda x: ()),
        ):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(
                    (NotImplementedError, ValueError),
                    rf"Tensor\.{name} .*test_tinygrad_transformer.py:{fn.__code__.co_firstlineno}\b",
                ),
            ):
                velta.compile(fn, (sample,))

    def test_restores_tinygrad_after_failure(self):
        embedding, add = nn.Embedding.__call__, Tensor.add
        with self.assertRaises(NotImplementedError):
            velta.compile(lambda x: x.sin(), (Tensor.ones(1, 2, device="CPU"),))
        self.assertIs(nn.Embedding.__call__, embedding)
        self.assertIs(Tensor.add, add)

    def test_bad_indices_and_mask(self):
        ids = Tensor([[1, 2]], device="CPU")
        table = Tensor.ones(3, 4, device="CPU")
        p = velta.compile(lambda i: (table[i],), (ids,))
        self.assertIsInstance(p(ids), tuple)
        with self.assertRaisesRegex(ValueError, "gather"):
            p(Tensor([[0, -1]], device="CPU"))
        q = Tensor.ones(1, 1, 2, 2, device="CPU")
        with self.assertRaisesRegex(ValueError, "bool mask"):
            velta.compile(lambda x: x.scaled_dot_product_attention(x, x, x), (q,))


@unittest.skipUnless(
    find_spec("tinygrad") and find_spec("torch"), "Install both extras"
)
class TestTransformerParity(unittest.TestCase):
    def check(self, model, twin, *xs):
        inputs = tuple(Tensor(x.numpy(), device="CPU") for x in xs)
        a, b = velta.compile(model, xs), velta.compile(twin, inputs)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        expected, actual = a(*xs), b(*inputs)
        if not isinstance(expected, tuple):
            expected, actual = (expected,), (actual,)
        self.assertIsInstance(actual, tuple)
        for x, y in zip(expected, actual, strict=True):
            self.assertEqual(x.numpy().tobytes(), y.numpy().tobytes())
        return b

    def test_movement_and_parameters(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cls = torch.nn.Parameter(torch.ones(1, 1, 4))
                self.scale = torch.nn.Parameter(torch.arange(4.0))

            def forward(self, x, y):
                z = torch.cat((self.cls, x), dim=1)
                t = (self.scale * z + y.unsqueeze(1)).permute(0, -1, 1)
                return (
                    -t[:, 0],
                    t[..., 1:3].transpose(-2, -1).reshape(1, -1),
                    x.flatten(1),
                )

        model = Model()
        cls = Tensor(model.cls.detach().numpy(), device="CPU")
        scale = Tensor(model.scale.detach().numpy(), device="CPU")

        def twin(x, y):
            z = cls.cat(x, dim=1)
            t = (scale * z + y.unsqueeze(1)).permute((0, -1, 1))
            return (
                -t[:, 0],
                t[..., 1:3].transpose(-2, -1).reshape((1, -1)),
                x.flatten(1),
            )

        self.check(model, twin, torch.arange(12.0).reshape(1, 3, 4), torch.ones(1, 4))

    def test_exact_gelu(self):
        def gelu(x):
            return x.gelu(approximate="none")

        x = torch.arange(-4.0, 5.0)[None]
        if "approximate" in signature(Tensor.gelu).parameters:
            self.check(torch.nn.GELU(), gelu, x)
            self.check(torch.nn.GELU(), [partial(Tensor.gelu, approximate="none")], x)
        else:
            with self.assertRaisesRegex(NotImplementedError, "Tensor.gelu.*0.13"):
                velta.compile(gelu, (Tensor(x.numpy(), device="CPU"),))

    def test_tied_embedding(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.tokens = torch.nn.Embedding(5, 3)
                self.head = torch.nn.Linear(3, 5, bias=False)
                self.head.weight = self.tokens.weight

            def forward(self, ids):
                return self.head(
                    self.tokens(ids) + F.embedding(ids, self.tokens.weight)
                )

        model = Model()
        tokens, head = nn.Embedding(5, 3), nn.Linear(3, 5, bias=False)
        tokens.weight = head.weight = Tensor(
            model.tokens.weight.detach().numpy(), device="CPU"
        )
        p = self.check(
            model,
            lambda i: head(tokens(i) + tokens.weight[i]),
            torch.tensor([[3, 4]], dtype=torch.int32),
        )
        self.assertEqual(p.parameter_bytes, 5 * 3 * 4)

    def test_attention(self):
        class Model(torch.nn.Module):
            def forward(self, q, k, v, mask):
                return (
                    F.scaled_dot_product_attention(q, q, q),
                    F.scaled_dot_product_attention(
                        q, k, v, is_causal=True, enable_gqa=True
                    ),
                    F.scaled_dot_product_attention(q, k, v, mask, enable_gqa=True),
                )

        def twin(q, k, v, mask):
            return (
                q.scaled_dot_product_attention(q, q),
                q.scaled_dot_product_attention(k, v, is_causal=True, enable_gqa=True),
                q.scaled_dot_product_attention(k, v, mask, enable_gqa=True),
            )

        q = torch.arange(12.0).reshape(1, 2, 3, 2)
        self.check(Model(), twin, q, q[:, :1], q[:, 1:], torch.eye(3, dtype=torch.bool))

    def test_cache(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("slots", torch.arange(4))

            def forward(self, positions, cache, rows):
                index = positions[0]
                mask = self.slots <= positions.reshape(-1, 1)
                return cache.index_copy(-2, index, rows), mask

        slots = Tensor([0, 1, 2, 3], device="CPU")

        def twin(positions, cache, rows):
            index = positions[0]
            mask = slots <= positions.reshape(-1, 1)
            expanded = index.reshape(1, 1, -1, 1).expand(rows.shape)
            return cache.scatter(-2, expanded, rows), mask

        cache = torch.zeros(1, 2, 4, 3)
        rows = torch.arange(12.0).reshape(1, 2, 2, 3)
        p = self.check(
            Model(), twin, torch.tensor([[2, 1]], dtype=torch.int32), cache, rows
        )
        with self.assertRaisesRegex(ValueError, "update"):
            p.run_numpy(np.array([[1, 1]], "i4"), cache.numpy(), rows.numpy())

    def test_plain_decoder(self):
        from examples import decoder, decoder_tinygrad

        config = dict(
            hidden_size=8,
            vocab_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            max_position_embeddings=8,
            rms_norm_eps=1e-5,
            rope_theta=10000,
            intermediate_size=12,
            model_type="llama",
            tie_word_embeddings=True,
        )
        for capacity in (None, 5):
            model = decoder.Llama(config, capacity).eval()
            twin = decoder_tinygrad.Decoder(model)
            self.check(
                model,
                twin,
                torch.tensor([[3, 4, 5]], dtype=torch.int32),
                torch.arange(3, dtype=torch.int32)[None],
                *model.empty_cache(),
            )
