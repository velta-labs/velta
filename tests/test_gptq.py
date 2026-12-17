"""GPTQ changes projection codes only, leaving arithmetic and storage intact."""

import hashlib
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

import velta

if find_spec("torch"):
    import torch
    from torch import nn


def build(model, x, calibration=None):
    return velta.compile(model, (x,), arithmetic="bf16-int8", calibration=calibration)


@unittest.skipUnless(find_spec("torch"), "Install the torch extra")
class TestGPTQ(unittest.TestCase):
    def test_correlated_inputs(self):
        for model, shape, axis in (
            (nn.Linear(73, 16, bias=False), (1, 48, 73), 2),
            (nn.Conv2d(8, 16, (2, 3), 2, 1, groups=2, bias=False), (1, 8, 13, 16), 1),
        ):
            rng = np.random.default_rng(42)
            w = rng.standard_normal(model.weight.shape, dtype="f")
            model.weight.detach().copy_(torch.from_numpy(w))

            def sample():
                x = rng.standard_normal(shape, dtype="f")
                return torch.from_numpy(x.take([0], axis) + 0.05 * x)

            data = [(sample(),) for _ in range(3)]
            x = sample()
            target = model(x).detach()
            rtn = build(model, x)
            g = build(model, x, iter(data))
            self.assertLess(
                (g(x) - target).square().mean(), (rtn(x) - target).square().mean()
            )
            self.assertEqual(g.parameter_bytes, rtn.parameter_bytes)
            restored = velta.load(g.to_bytes())
            self.assertEqual(
                restored.simulate(x.numpy()).tobytes(), g(x).numpy().tobytes()
            )

    def test_rtn_and_dead_inputs(self):
        model = nn.Linear(3, 2, bias=False)
        model.weight.detach().copy_(torch.tensor([[0.1, 0.3, -0.5], [1, 2, 3]]))
        x = torch.zeros(1, 3)
        rtn = build(model, x).to_bytes()
        # Pin the pre-calibration payload across version and checksum changes.
        self.assertEqual(
            hashlib.sha256(
                rtn[(24 + int.from_bytes(rtn[16:24], "little") + 63) & ~63 : -32]
            ).hexdigest(),
            "c365e4ab0535f490088c4529a558984a3bb1b65d0298d797f7beec65214894f9",
        )
        self.assertEqual(build(model, x, [(x,)]).to_bytes(), rtn)

    def test_tied_and_untied_heads(self):
        from velta import _gptq, _torch

        w = torch.randn(12, 16, generator=torch.Generator().manual_seed(12))
        head = nn.Linear(16, 12, bias=False)
        model = nn.Sequential(nn.Embedding.from_pretrained(w), head)
        ids = torch.tensor([[1, 4, 3, 1]])
        for tied in (False, True):
            head.weight = model[0].weight if tied else nn.Parameter(w.clone())
            p = build(model, ids)
            g = build(model, ids, [(ids,)])
            self.assertEqual(p.to_bytes() == g.to_bytes(), tied)
            # The export estimate excludes the same tied head.
            layers, _ = _torch.capture(model, (_torch.spec(ids),))
            self.assertEqual(_gptq.peak_gram_bytes(layers, 1), 0 if tied else 8 * 16**2)
            if not tied:
                # Calibration sees the original table with BF16 writes.
                x = w[ids]
                expected = build(head, x, [(x,)])
                np.testing.assert_array_equal(
                    g._plan[-1].op.weight.codes, expected._plan[0].op.weight.codes
                )
            self.assertEqual(g._plan[0].op.value is g._plan[-1].op.weight, tied)
            np.testing.assert_array_equal(
                p._plan[0].op.value.codes, g._plan[0].op.value.codes
            )

    @unittest.skipUnless(find_spec("tinygrad"), "Install the tinygrad extra")
    def test_frontends(self):
        from tinygrad import Tensor
        from tinygrad import nn as tiny

        # Opposite weight layouts can select different BLAS reduction orders.
        w = np.array([[2**24, 1, -(2**24), 0]] * 2 + [[1, 0, 0, 0]] * 6, "f")
        head = np.array([[0.4] * 7 + [127]], "f")
        a = nn.Sequential(nn.Linear(4, 8, bias=False), nn.Linear(8, 1, bias=False))
        b = [tiny.Linear(4, 8, bias=False), tiny.Linear(8, 1, bias=False)]
        for layer, other, weight in zip(a, b, (w, head)):
            layer.weight = nn.Parameter(torch.from_numpy(weight.copy(order="F")))
            other.weight = Tensor(weight, device="CPU")
        x = torch.ones(1, 4)
        y = Tensor(x.numpy(), device="CPU")

        data = build(a, x, [(x,)]).to_bytes()
        self.assertNotEqual(data, build(a, x).to_bytes())
        self.assertEqual(data, build(a, x, [(x,)]).to_bytes())
        self.assertEqual(data, build(b, y, [(y,)]).to_bytes())

    def test_batched_replay(self):
        from velta import _gptq

        rng = torch.Generator().manual_seed(12)
        shared = nn.Linear(64, 64, bias=False)
        model = nn.Sequential(nn.Embedding(16, 64), shared, nn.Linear(64, 64), shared)
        for w in model.parameters():
            w.detach().normal_(generator=rng)
        ids = torch.randint(16, (1, 32), generator=rng)
        samples = [(ids,), (15 - ids,)]

        def reuse_buffer():
            buf = torch.empty_like(ids)
            for (x,) in samples:
                yield (buf.copy_(x),)

        for mode in ("bf16-int8", "bf16-int4"):
            expected = velta.compile(
                model, (ids,), arithmetic=mode, calibration=samples
            )
            with (
                patch.object(_gptq, "_GRAM_BYTES", 1),
                patch.object(_gptq._cpu, "run", wraps=_gptq._cpu.run) as run,
            ):
                actual = velta.compile(
                    model, (ids,), arithmetic=mode, calibration=reuse_buffer()
                )
            self.assertEqual(run.call_count, 4)
            self.assertEqual(actual.to_bytes(), expected.to_bytes())

    def test_shared_weight_mixed_groups(self):
        from velta import _bf16, _gptq, _torch

        grouped = nn.Conv2d(4, 4, 1, groups=2, bias=False)
        dense = nn.Conv2d(2, 4, 1, bias=False)
        dense.weight = grouped.weight

        class Model(nn.Module):
            def __init__(self, *convs):
                super().__init__()
                self.convs = nn.ModuleList(convs)

            def forward(self, x):
                a, b = (c(x if c.groups == 2 else x[:, :2]) for c in self.convs)
                return a + b

        rng = np.random.default_rng(5)
        samples = [
            (torch.from_numpy(rng.standard_normal((1, 4, 3, 5), dtype="f")),)
            for _ in range(3)
        ]
        x = samples[0][0]
        # Group g of the grouped use reads channels 2g and 2g + 1. The dense use
        # reads channels 0 and 1 for every output row.
        expected = np.zeros((2, 2, 2))
        for (sample,) in samples:
            z = _bf16.decode(_bf16.encode(sample.numpy()))[0].reshape(4, -1)
            z = z.astype(np.float64)
            for g in range(2):
                expected[g] += z[2 * g : 2 * g + 2] @ z[2 * g : 2 * g + 2].T
                expected[g] += z[:2] @ z[:2].T
        for convs in ((grouped, dense), (dense, grouped)):
            with self.subTest(first=convs[0].groups):
                model = Model(*convs)
                layers, _ = _torch.capture(model, (_torch.spec(x),))
                shapes = _gptq.gram_shapes(layers, 1)
                self.assertEqual(list(shapes.values()), [(2, 2, 2)])
                with patch.object(_gptq, "_quantize", wraps=_gptq._quantize) as fit:
                    program = build(model, x, samples)
                self.assertEqual(fit.call_count, 1)
                np.testing.assert_allclose(fit.call_args.args[2], expected, rtol=1e-12)
                a, b = (s.op for s in program._plan if s.matrix)
                self.assertIs(a.weight, b.weight)
                torch.testing.assert_close(
                    torch.from_numpy(program.simulate(x.numpy())),
                    model(x).detach(),
                    atol=0.05,
                    rtol=0.05,
                )

    def test_zero_width_linear_calibration(self):
        model = nn.Linear(0, 3)
        x = torch.zeros(1, 2, 0)
        program = build(model, x, [(x,)])
        torch.testing.assert_close(
            torch.from_numpy(program.simulate(x.numpy())),
            model(x).detach(),
            atol=1e-2,
            rtol=1e-2,
        )

    def test_bad_calibration(self):
        model, x = nn.Linear(3, 2), torch.ones(1, 3)
        with self.assertRaisesRegex(ValueError, "bf16-int8"):
            velta.compile(model, (x,), calibration=[(x,)])
        for data in (
            [],
            [x],
            [()],
            [(x, x)],
            [(x.int(),)],
            [(x[:, :2],)],
            [(x * torch.nan,)],
        ):
            with self.assertRaises(ValueError):
                build(model, x, data)
        ids = torch.zeros(1, 2, dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "dtypes"):
            build(nn.Embedding(5, 2), ids, [(ids.int(),)])
