"""Typed inputs, tied weights and blocked attention for decoder prefill."""

import json
import math
import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import velta
from tests.test_dag import saved

if find_spec("torch"):
    import torch
    from torch import nn
    from torch.nn import functional as F


class TestReferences(unittest.TestCase):
    def test_rejects_older_versions_and_invalid_references(self):
        with self.assertRaisesRegex(ValueError, "recompile"):
            velta.load(b"VELTA\x03")
        for index in (-1, 1, True, "0"):
            steps = [[{"op": "linear", "weight": 0, "bias": index}, [0]]]
            with self.assertRaisesRegex(ValueError, "reference"):
                velta.load(saved((1, 2), steps, [("f4", [1, 2], bytes(8))]))
        # A float32 bias cannot alias INT8 weights.
        steps = [[{"op": "linear", "weight": 0, "bias": 0}, [0]]]
        with self.assertRaisesRegex(ValueError, "reference"):
            velta.load(
                saved((1, 2), steps, [("q8", [1, 2], bytes(2), bytes(4))], "bf16-int8")
            )


@unittest.skipUnless(find_spec("torch"), "Install the torch extra")
class TestPrefill(unittest.TestCase):
    def check(self, model, *inputs, mode="float32"):
        p = velta.compile(model, inputs, arithmetic=mode)
        data = p.to_bytes()
        loaded = velta.load(data)
        self.assertEqual(data, loaded.to_bytes())
        xs = [(t.int() if t.dtype == torch.long else t).numpy() for t in inputs]
        result = p(*inputs)
        torch.testing.assert_close(result, model(*inputs), atol=2e-6, rtol=0)
        for call in (p.run_numpy, p.simulate, loaded, loaded.simulate):
            self.assertEqual(call(*xs).tobytes(), result.numpy().tobytes())
        return p

    def test_safetensors_dtypes(self):
        from examples.decoder import read_tensor

        expected = np.array([[1.5, -2.25]], dtype="<f4")
        for dtype, raw in (
            ("F32", expected.tobytes()),
            ("F16", expected.astype("<f2").tobytes()),
            ("BF16", bytes.fromhex("c03f10c0")),
        ):
            entry = {"data_offsets": [3, 3 + len(raw)], "dtype": dtype, "shape": [1, 2]}
            array = read_tensor(BytesIO(b"head" + b"pad" + raw), 4, entry)
            self.assertEqual(array.dtype, np.float32)
            np.testing.assert_array_equal(array, expected)

    def test_tied_head_conditioning(self):
        from examples.decoder import GPT2, Llama

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(1)
            gpt = GPT2(
                dict(
                    n_embd=8,
                    vocab_size=16,
                    n_head=2,
                    n_layer=1,
                    n_positions=8,
                    layer_norm_epsilon=1e-5,
                )
            ).double()
            gpt.ln_f.bias.normal_()
            rope = Llama(
                dict(
                    model_type="llama",
                    hidden_size=8,
                    vocab_size=16,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    num_hidden_layers=1,
                    intermediate_size=12,
                    max_position_embeddings=8,
                    rope_theta=10000,
                    rms_norm_eps=1e-6,
                    tie_word_embeddings=True,
                )
            ).double()
            inputs = torch.tensor([[15, 2, 7]]), torch.arange(3)[None]
            for m, tokens, norm, pos in (
                (gpt, gpt.wte, gpt.ln_f, gpt.wpe),
                (rope, rope.embed_tokens, rope.norm, None),
            ):
                tokens.weight[:, 0].div_(64).add_(2)
                tokens.weight[:, 1].fill_(1)
                expected = m(*inputs)
                m.condition_head(tokens, norm, pos)
                self.assertIs(m.lm_head.weight, tokens.weight)
                self.assertLess(m.inv_scale[0].item(), 1)
                self.assertEqual(m.inv_scale[1].item(), 1)
                torch.testing.assert_close(m(*inputs), expected, atol=1e-12, rtol=0)
                p = velta.compile(m.float().eval(), inputs, arithmetic="bf16-int8")
                self.assertEqual(p(*inputs).shape, expected.shape)
                self.assertIn(b'"weight":0', p.to_bytes())

    def test_opt_checkpoint(self):
        from examples.decoder import OPT, load

        config = dict(
            model_type="opt",
            hidden_size=4,
            vocab_size=8,
            num_attention_heads=2,
            num_hidden_layers=1,
            ffn_dim=8,
            max_position_embeddings=4,
        )
        with (
            torch.random.fork_rng(devices=[]),
            torch.no_grad(),
            TemporaryDirectory() as tmp,
        ):
            torch.manual_seed(12)
            ref = OPT(config)
            header, data = {}, bytearray()
            for name, param in ref.named_parameters():
                if name == "embed_positions.weight":
                    param = F.pad(param, (0, 0, 2, 0))
                start = len(data)
                data.extend(param.numpy().astype("<f4").tobytes())
                header["model.decoder." + name] = dict(
                    dtype="F32",
                    shape=list(param.shape),
                    data_offsets=[start, len(data)],
                )
            raw = json.dumps(header).encode()
            (Path(tmp) / "config.json").write_text(json.dumps(config))
            (Path(tmp) / "model.safetensors").write_bytes(
                len(raw).to_bytes(8, "little") + raw + data
            )
            ids, pos = torch.tensor([[3]]), torch.tensor([[1]])
            x = ref.embed_tokens(ids) + ref.embed_positions(pos)
            block = ref.layers[0]
            a = block.self_attn
            x = x + a.out_proj(a.v_proj(block.self_attn_layer_norm(x)))
            x = x + block.fc2(F.relu(block.fc1(block.final_layer_norm(x))))
            expected = ref.lm_head(ref.final_layer_norm(x))
            m = load(tmp)
            self.assertIs(m.embed_tokens.weight, m.lm_head.weight)
            torch.testing.assert_close(self.check(m, ids, pos)(ids, pos), expected)

    def test_rope_rounds_once_to_float32(self):
        from examples.decoder import Llama

        # With one frequency the angle is just the position, including the
        # long-context rows where CPU float32 cosine varied between loads.
        model = Llama(
            dict(
                hidden_size=2,
                vocab_size=2,
                num_attention_heads=1,
                num_key_value_heads=1,
                num_hidden_layers=0,
                max_position_embeddings=32768,
                rope_theta=1000000,
                rms_norm_eps=1e-6,
            )
        )
        for table, fn in ((model.cos, math.cos), (model.sin, math.sin)):
            expected = torch.tensor([fn(i) for i in range(32768)], dtype=torch.float32)
            torch.testing.assert_close(
                table, expected[:, None].expand(-1, 2), rtol=0, atol=0
            )

    def test_repeated_attention_weights(self):
        class Twice(nn.Module):
            def __init__(self):
                super().__init__()
                self.attend = nn.MultiheadAttention(8, 2, batch_first=True)

            def forward(self, x):
                y, _ = self.attend(x, x, x, need_weights=False)
                z, _ = self.attend(y, y, y, need_weights=False)
                return z

        model = Twice().eval()
        p = self.check(model, torch.ones(1, 3, 8))
        self.assertEqual(
            p.parameter_bytes, sum(a.numel() * 4 for a in model.parameters())
        )

    def test_tied_embedding(self):
        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.tokens = nn.Embedding(5, 2)
                rows = torch.arange(5.0) / 4
                self.tokens.weight.detach().copy_(torch.stack((rows, -rows), dim=1))
                self.head = nn.Linear(2, 5, bias=False)
                self.head.weight = self.tokens.weight

            def forward(self, ids, pos):
                x = self.tokens(ids) + F.embedding(pos, self.tokens.weight)
                return self.head(x)

        ids, pos = torch.tensor([[2, 0]]), torch.tensor([[0, 1]], dtype=torch.int32)
        for mode, width, row in (("float32", 4, 8), ("bf16-int8", 2, 6)):
            model = Tied()
            p = self.check(model, ids, pos, mode=mode)
            self.assertEqual(p.input_shapes, ((1, 2), (1, 2)))
            self.assertEqual(p.input_dtypes, ("int32", "int32"))
            with self.assertRaisesRegex(ValueError, "input_shapes"):
                _ = p.input_shape
            self.assertEqual(p.parameter_bytes, 5 * row)
            self.assertIn(b'"weight":0', p.to_bytes())
            # Two lookups (read ids, table, write rows), add, then projection.
            self.assertEqual(
                p.bytes_moved, 16 + 9 * row + (8 + 12 + 4) * width + 10 * 4
            )
            small = p.with_shape((1, 1), (1, 1))
            model.tokens.weight.detach().zero_()
            torch.testing.assert_close(
                small(ids[:, :1], pos[:, :1]), p(ids, pos)[:, :1]
            )
            for call in (p, p.run_numpy, p.simulate, p.with_shape):
                self.assertRaises(ValueError, call, ids)
                self.assertRaises(ValueError, call, ids, pos, pos)

    def test_index_checks(self):
        ids = torch.tensor([[1, 2]])
        model = nn.Embedding(3, 2)
        p = velta.compile(model, (ids,))
        for i in (-1, 3):
            bad = torch.full_like(ids, i)
            with self.assertRaisesRegex(ValueError, "step 0 .*gather"):
                p(bad)
            with self.assertRaisesRegex(ValueError, "step 1 .*gather"):
                velta.load(p.to_bytes()).simulate(bad.int().numpy())
        for i in (-(2**31) - 1, 2**31):
            bad = torch.full_like(ids, i)
            with self.assertRaisesRegex(ValueError, "int32"):
                velta.compile(model, (bad,))
            with self.assertRaisesRegex(ValueError, "int32"):
                p(bad)
        for bad in (ids.numpy(), ids.float().numpy(), ids.int().numpy()[:, :1]):
            self.assertRaises(ValueError, p.run_numpy, bad)
        for op, x in ((model, ids.float()), (nn.ReLU(), ids)):
            with self.assertRaisesRegex(ValueError, "int32"):
                velta.compile(op, (x,))
        for opts in ({"max_norm": 1.0}, {"sparse": True}):
            with self.assertRaisesRegex(NotImplementedError, "Embedding"):
                velta.compile(nn.Embedding(3, 2, **opts), (ids,))

    def test_mixed_input_alignment_and_broadcast(self):
        class Lookup(nn.Module):
            def __init__(self):
                super().__init__()
                self.tokens = nn.Embedding.from_pretrained(torch.ones(4, 3))
                self.scale = nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

            def forward(self, x, ids):
                return torch.neg(x + self.tokens(ids)) * self.scale

        x = torch.arange(3.0).view(1, 3)
        ids = torch.tensor([[0, 1]])
        p = self.check(Lookup(), x, ids, mode="bf16-int8")
        # First input uses six bytes. Align ids to four. Only the full
        # embedding output has room for the sum and can be reused.
        self.assertEqual(p._offsets[:2], (0, 8))
        self.assertEqual(p._offsets[3:6], (16, 16, 16))
        # The 24-byte FP32 product must fit after the live 12-byte operand.
        self.assertEqual((p.peak_activation_bytes, p.arena_bytes), (36, 52))

    def test_two_sided_broadcast_and_views(self):
        class Outer(nn.Module):
            def forward(self, x, y):
                z = x.unsqueeze(-1) * torch.unsqueeze(y, dim=1)
                return z.transpose(1, -1)

        x, y = torch.arange(3.0)[None], torch.arange(4.0)[None]
        for mode, width in (("float32", 4), ("bf16-int8", 2)):
            p = self.check(Outer(), x, y, mode=mode)
            self.assertEqual(p.output_shape, (1, 4, 3))
            self.assertEqual(p._offsets[:5], (0, 3 * width, 0, 3 * width, 7 * width))

    def test_attention_blocks(self):
        class Attend(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )

        rng = torch.Generator().manual_seed(71)
        q, k, v = (
            torch.randn(1, h, 137, d, generator=rng)
            for h, d in ((6, 4), (2, 4), (2, 3))
        )
        p = self.check(Attend(), q, k, v)
        self.assertEqual(p.macs, 6 * 137 * 137 * (4 + 3))
        self.assertEqual(
            p._offsets[:3], (0, q.numel() * 4, (q.numel() + k.numel()) * 4)
        )
        # Causal masking also propagates non-finite values.
        k[:, :, -1] = v[:, :, -1] = float("nan")
        torch.testing.assert_close(p(q, k, v), Attend()(q, k, v), equal_nan=True)
        with self.assertRaisesRegex(ValueError, "divisible"):
            velta.compile(Attend(), (q[:, :5], k, v))
        with self.assertRaisesRegex(ValueError, "causal"):
            velta.compile(Attend(), (q[:, :, :2], k, v))
