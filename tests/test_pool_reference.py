import unittest
from importlib.util import find_spec

import numpy as np

import velta

has_torch = find_spec("torch") is not None
if has_torch:
    import torch
    import torch.nn.functional as F
    from torch import nn

has_tinygrad = find_spec("tinygrad") is not None
if has_tinygrad:
    from tinygrad import Tensor
    from tinygrad import nn as tnn

REJECT = (NotImplementedError, ValueError, TypeError)


def _f32(arr):
    return torch.from_numpy(np.asarray(arr, dtype=np.float32))


def _init(m, rng: np.random.Generator):
    m.eval().requires_grad_(False)
    if isinstance(m, nn.BatchNorm2d):
        n = m.num_features
        m.running_mean.copy_(_f32(rng.uniform(-0.5, 0.5, n)))
        m.running_var.copy_(_f32(rng.uniform(0.5, 2.0, n)))
        m.weight.copy_(_f32(rng.uniform(0.5, 1.5, n)))
        m.bias.copy_(_f32(rng.uniform(-0.5, 0.5, n)))
        return m
    m.weight.copy_(_f32(rng.standard_normal(m.weight.shape) * 0.25))
    if m.bias is not None:
        m.bias.copy_(_f32(rng.standard_normal(m.bias.shape) * 0.25))
    return m


if has_torch:

    class _Fn(nn.Module):
        def __init__(self, fn):
            super().__init__()
            self._fn = fn

        def forward(self, x):
            return self._fn(x)

    class _MiniResNet(nn.Module):
        def __init__(self, seed: int = 7):
            super().__init__()
            rng = np.random.default_rng(seed)
            cs = ((3, 8, 2), (8, 8, 1), (8, 8, 1))
            self.convs = nn.ModuleList(
                [_init(nn.Conv2d(i, o, 3, s, 1, bias=False), rng) for i, o, s in cs]
            )
            self.bns = nn.ModuleList([_init(nn.BatchNorm2d(8), rng) for _ in range(3)])
            self.pool, self.gap = nn.MaxPool2d(3, 2, 1), nn.AdaptiveAvgPool2d(1)
            self.fc = _init(nn.Linear(8, 5), rng)

        def forward(self, x):
            (c0, c1, c2), (b0, b1, b2) = self.convs, self.bns
            x = self.pool(F.relu(b0(c0(x))))
            h = b2(c2(F.relu(b1(c1(x)))))
            return self.fc(torch.flatten(self.gap(F.relu(h + x)), 1))


def _tg_twin(pt):
    def tg(t):
        return Tensor(t.detach().numpy().copy(), device="CPU")

    def cp(m):
        if isinstance(m, nn.Conv2d):
            o = tnn.Conv2d(m.in_channels, m.out_channels, 3, m.stride, 1, bias=False)
        elif isinstance(m, nn.BatchNorm2d):
            o = tnn.BatchNorm2d(m.num_features, eps=m.eps)
            o.running_mean, o.running_var = tg(m.running_mean), tg(m.running_var)
        else:
            o = tnn.Linear(m.in_features, m.out_features)
        o.weight = tg(m.weight)
        if m.bias is not None:
            o.bias = tg(m.bias)
        return o

    (c0, c1, c2), (b0, b1, b2), fc = map(cp, pt.convs), map(cp, pt.bns), cp(pt.fc)

    def forward(x):
        x = b0(c0(x)).relu().max_pool2d(kernel_size=3, stride=2, padding=1)
        h = b2(c2(b1(c1(x)).relu()))
        return fc((h + x).relu().mean((2, 3), keepdim=True).flatten(1))

    return forward


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestTorchPoolReference(unittest.TestCase):
    def _check_rt(self, prog, x, out):
        x_np, raw = x.detach().numpy(), out.detach().numpy().tobytes()
        self.assertEqual(raw, prog.run_numpy(x_np).tobytes())
        self.assertEqual(raw, prog.simulate(x_np).tobytes())
        self.assertEqual(raw, velta.load(prog.to_bytes())(x_np).tobytes())

    def _check_pool(self, model, x, tol: float, equal_nan: bool = False):
        prog = velta.compile(model, (x,))
        out, exp = prog(x), model(x)
        self.assertEqual(tuple(out.shape), tuple(exp.shape))
        torch.testing.assert_close(out, exp, rtol=tol, atol=tol, equal_nan=equal_nan)
        self._check_rt(prog, x, out)
        buf = (x.numel() + exp.numel()) * 4
        self.assertEqual((prog.macs, prog.parameter_bytes), (0, 0))
        self.assertEqual((prog.peak_activation_bytes, prog.bytes_moved), (buf, buf))
        return out

    def test_max_pool2d_and_gap_parity(self):
        rng = np.random.default_rng(1)
        x_ns = _f32(rng.standard_normal((1, 3, 7, 9)))
        x_neg = _f32(-rng.uniform(1.0, 5.0, (1, 2, 5, 7)))
        x_nan = _f32(rng.standard_normal((1, 2, 5, 6)))
        x_nan[0, 0, 1, 1] = x_nan[0, 1, 4, 5] = float("nan")
        ns = nn.MaxPool2d((2, 3), stride=(1, 2), padding=(1, 1))
        for name, m, x, nan in (
            ("k3_s2_p1", nn.MaxPool2d(3, 2, 1), x_ns, False),
            ("fn_k3_s2_p1", _Fn(lambda t: F.max_pool2d(t, 3, 2, 1)), x_ns, False),
            ("k2_s2_p0", nn.MaxPool2d(2, 2, 0), x_ns, False),
            ("nonsquare", ns, x_ns, False),
            ("neg_padded", nn.MaxPool2d(3, 2, 1), x_neg, False),
            ("nan_padded", nn.MaxPool2d(3, 2, 1), x_nan, True),
        ):
            with self.subTest(pool=name):
                out = self._check_pool(m, x, tol=0, equal_nan=nan)
                if nan:
                    self.assertTrue(
                        torch.isnan(out).any() and (~torch.isnan(out)).any()
                    )
        for name, m, shape in (
            ("adaptive_int", nn.AdaptiveAvgPool2d(1), (1, 3, 1, 1)),
            ("adaptive_tuple", nn.AdaptiveAvgPool2d((1, 1)), (1, 3, 1, 1)),
            ("functional", _Fn(lambda t: F.adaptive_avg_pool2d(t, 1)), (1, 3, 1, 1)),
            ("mean_keepdim", _Fn(lambda t: t.mean((2, 3), keepdim=True)), (1, 3, 1, 1)),
            ("mean_flat", _Fn(lambda t: t.mean((2, 3))), (1, 3)),
        ):
            with self.subTest(gap=name):
                self.assertEqual(tuple(m(x_ns).shape), shape)
                self._check_pool(m, x_ns, tol=1e-6)

    def test_classifier_resnet_block(self):
        model = _MiniResNet(seed=7).eval()
        x = _f32(np.random.default_rng(3).standard_normal((1, 3, 32, 32)) * 0.5)
        prog = velta.compile(model, (x,))
        out, exp = prog(x), model(x)
        torch.testing.assert_close(out, exp, rtol=1e-5, atol=1e-5)
        self._check_rt(prog, x, out)
        # (1,3,32,32): stem 3->8 k3 s2 p1 = 16*16*8*3*9 = 55,296; MaxPool(3,2,1)->8x8;
        # res1+res2 (2x 8->8 k3 s1 p1) = 2*8*8*8*8*9 = 73,728; GAP+flatten = 0;
        # fc 8->5 = 40. Total MACs = 55,296 + 73,728 + 40 = 129,064 (BN folded).
        self.assertEqual((prog.macs, prog.parameter_bytes), (129_064, 5748))

    def test_rejections(self):
        img = torch.zeros(1, 2, 6, 6)
        for name, m in (
            ("ceil", nn.MaxPool2d(2, ceil_mode=True)),
            ("dilation", nn.MaxPool2d(2, dilation=2)),
            ("gap2", nn.AdaptiveAvgPool2d(2)),
            ("indices", nn.MaxPool2d(2, return_indices=True)),
            ("indices_fn", _Fn(lambda t: F.max_pool2d(t, 2, return_indices=True)[0])),
        ):
            with self.subTest(case=name), self.assertRaises(REJECT):
                velta.compile(m, (img,))


@unittest.skipUnless(has_tinygrad and has_torch, "Install torch and tinygrad extras")
class TestTinygradPoolParity(unittest.TestCase):
    def test_twin_parity(self):
        pt, rng = _MiniResNet(seed=7).eval(), np.random.default_rng(3)
        pt_mp = nn.MaxPool2d((2, 3), stride=(1, 2), padding=(1, 1))

        def tg_mp(t):
            return t.max_pool2d((2, 3), (1, 2), padding=(1, 1))

        def tg_g(t):
            return t.mean((2, 3))

        pt_g = _Fn(tg_g)
        for name, pt_m, tg_m, arr, tol in (
            ("cls", pt, _tg_twin(pt), rng.standard_normal((1, 3, 32, 32)) * 0.5, 1e-5),
            ("mp", pt_mp, tg_mp, -rng.uniform(1.0, 5.0, (1, 2, 5, 7)), 1e-6),
            ("gap", pt_g, tg_g, rng.standard_normal((1, 4, 5, 7)), 1e-6),
        ):
            x_np = arr.astype("f4")
            pt_x, tg_x = torch.from_numpy(x_np), Tensor(x_np, device="CPU")
            tg_ref = tg_m(tg_x).numpy()
            for mode in ("float32", "bf16-int8"):
                with self.subTest(case=name, arithmetic=mode):
                    pt_p = velta.compile(pt_m, (pt_x,), arithmetic=mode)
                    tg_p = velta.compile(tg_m, (tg_x,), arithmetic=mode)
                    self.assertEqual(pt_p.to_bytes(), tg_p.to_bytes())
                    tg_out = tg_p(tg_x).numpy()
                    self.assertEqual(tg_out.tobytes(), pt_p(pt_x).numpy().tobytes())
                    self.assertEqual(tg_out.tobytes(), tg_p.simulate(x_np).tobytes())
                    if mode == "float32":
                        np.testing.assert_allclose(tg_out, tg_ref, rtol=tol, atol=tol)


@unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
class TestTinygradPoolRejections(unittest.TestCase):
    def test_rejections(self):
        img = Tensor.zeros(1, 2, 6, 6, device="CPU")
        for name, fn in (
            ("ceil", lambda t: t.max_pool2d(2, ceil_mode=True)),
            ("dilation", lambda t: t.max_pool2d(2, dilation=2)),
            ("indices", lambda t: t.max_pool2d(2, return_indices=True)[0]),
        ):
            with self.subTest(case=name), self.assertRaises(REJECT):
                velta.compile(fn, (img,))
