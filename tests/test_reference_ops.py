import unittest
from importlib.util import find_spec

import numpy as np

import velta

has_torch = find_spec("torch") is not None
if has_torch:
    import torch
    from torch import nn

has_tinygrad = find_spec("tinygrad") is not None
if has_tinygrad:
    from tinygrad import Tensor, helpers
    from tinygrad import nn as tnn

REJECT = (NotImplementedError, ValueError)


def _f32(arr):
    return torch.from_numpy(np.asarray(arr, dtype=np.float32))


def _init_conv(conv, rng: np.random.Generator, scale: float = 0.25):
    conv.requires_grad_(False)
    conv.weight.copy_(_f32(rng.standard_normal(conv.weight.shape) * scale))
    if conv.bias is not None:
        conv.bias.copy_(_f32(rng.standard_normal(conv.bias.shape) * scale))
    return conv


def _init_bn(bn, rng: np.random.Generator):
    bn.eval().requires_grad_(False)
    n = bn.num_features
    bn.running_mean.copy_(_f32(rng.uniform(-0.5, 0.5, n)))
    bn.running_var.copy_(_f32(rng.uniform(0.5, 2.0, n)))
    if bn.affine:
        bn.weight.copy_(_f32(rng.uniform(0.5, 1.5, n)))
        bn.bias.copy_(_f32(rng.uniform(-0.5, 0.5, n)))
    return bn


def _mobilenet_torch(seed: int = 42):
    rng = np.random.default_rng(seed)
    return nn.Sequential(
        _init_conv(nn.Conv2d(4, 12, 1, bias=False), rng),
        _init_bn(nn.BatchNorm2d(12), rng),
        nn.ReLU6(),
        _init_conv(nn.Conv2d(12, 12, 3, padding=1, groups=12, bias=False), rng),
        _init_bn(nn.BatchNorm2d(12), rng),
        nn.ReLU6(),
        _init_conv(nn.Conv2d(12, 6, 1, bias=True), rng),
        _init_bn(nn.BatchNorm2d(6), rng),
    ).eval()


def _tg(t):
    return Tensor(t.detach().numpy().copy(), device="CPU")


def _to_tg(layer):
    if isinstance(layer, nn.Conv2d):
        out = tnn.Conv2d(
            layer.in_channels,
            layer.out_channels,
            layer.kernel_size,
            layer.stride,
            layer.padding,
            groups=layer.groups,
            bias=layer.bias is not None,
        )
        out.weight = _tg(layer.weight)
        if layer.bias is not None:
            out.bias = _tg(layer.bias)
        return out
    if isinstance(layer, nn.BatchNorm2d):
        out = tnn.BatchNorm2d(layer.num_features, eps=layer.eps, affine=layer.affine)
        out.running_mean = _tg(layer.running_mean)
        out.running_var = _tg(layer.running_var)
        if layer.affine:
            out.weight, out.bias = _tg(layer.weight), _tg(layer.bias)
        return out
    return Tensor.relu6


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestTorchReferenceOps(unittest.TestCase):
    def _check_eager(self, model, x, rtol: float = 1e-5, atol: float = 1e-5):
        prog = velta.compile(model, (x,))
        out, expected = prog(x), model(x)
        torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)
        x_np, raw = x.detach().numpy(), out.detach().numpy().tobytes()
        self.assertEqual(raw, velta.load(prog.to_bytes())(x_np).tobytes())
        self.assertEqual(raw, prog.run_numpy(x_np).tobytes())
        return prog, expected

    def test_conv2d_variants(self):
        rng = np.random.default_rng(1)
        x = _f32(rng.standard_normal((1, 4, 5, 7)))
        cases = [
            ("pad_int", nn.Conv2d(4, 3, 3, padding=1)),
            ("pad_tuple", nn.Conv2d(4, 3, 3, padding=(1, 2))),
            ("pad_same_4x4", nn.Conv2d(4, 3, 4, stride=1, padding="same")),
            ("pad_valid", nn.Conv2d(4, 3, 3, padding="valid")),
            ("strided_padded", nn.Conv2d(4, 5, 3, stride=(2, 1), padding=(1, 2))),
            ("grouped_2", nn.Conv2d(4, 6, 3, padding=1, groups=2)),
            ("depthwise_s2_p1", nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=4)),
        ]
        for name, conv in cases:
            with self.subTest(config=name):
                _init_conv(conv, rng, scale=0.4)
                prog, exp = self._check_eager(nn.Sequential(conv), x)
                oc, oh, ow = exp.shape[1:]
                kh, kw = conv.kernel_size
                macs = oh * ow * oc * (conv.in_channels // conv.groups) * kh * kw
                self.assertEqual(prog.macs, macs)

    def test_silu(self):
        rng = np.random.default_rng(2)
        hi = np.array([-100.0, -1e-30, -0.0, 0.0, 1e-30, 100.0], dtype="f4")
        x = _f32(np.concatenate([hi, rng.standard_normal(10) * 3.0])[None])
        prog, exp = self._check_eager(nn.Sequential(nn.SiLU()), x)
        out = prog(x)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(
            out[:, [1, 4]], exp[:, [1, 4]], rtol=1e-5, atol=1e-35
        )

    def test_relu6_exact(self):
        x = torch.tensor([[-2.5, -0.0, 0.0, 3.25, 6.0, 7.0, float("nan")]])
        model = nn.Sequential(nn.ReLU6())
        out, exp = velta.compile(model, (x,))(x), model(x)
        torch.testing.assert_close(out, exp, rtol=0, atol=0, equal_nan=True)
        ok = ~torch.isnan(x)
        self.assertEqual(out[ok].signbit().tolist(), exp[ok].signbit().tolist())

    def test_norm_variants(self):
        rng = np.random.default_rng(3)
        x = _f32(rng.standard_normal((1, 5, 16)) * 2.0)
        layers = [
            ("ln_affine", nn.LayerNorm(16)),
            ("ln_no_affine", nn.LayerNorm(16, elementwise_affine=False)),
            ("ln_no_bias", nn.LayerNorm(16, bias=False)),
            ("rms_default_eps", nn.RMSNorm(16)),
            ("rms_explicit_eps", nn.RMSNorm(16, eps=1e-5)),
            ("rms_no_affine_eps", nn.RMSNorm(16, eps=1e-6, elementwise_affine=False)),
            ("rms_no_affine_none", nn.RMSNorm(16, elementwise_affine=False)),
        ]
        for name, layer in layers:
            with self.subTest(layer=name):
                layer.requires_grad_(False)
                if getattr(layer, "weight", None) is not None:
                    layer.weight.copy_(_f32(rng.uniform(0.5, 1.5, 16)))
                if getattr(layer, "bias", None) is not None:
                    layer.bias.copy_(_f32(rng.uniform(-0.5, 0.5, 16)))
                self._check_eager(nn.Sequential(layer), x)

    def test_conv_batchnorm_folding(self):
        rng = np.random.default_rng(4)
        x = _f32(rng.standard_normal((1, 4, 5, 6)))
        cases = [
            ("bias_affine", nn.Conv2d(4, 6, 3, padding=1), nn.BatchNorm2d(6)),
            ("nobias", nn.Conv2d(4, 6, 3, padding=1, bias=False), nn.BatchNorm2d(6)),
            (
                "grouped_noaffine",
                nn.Conv2d(4, 6, 3, padding=1, groups=2, bias=False),
                nn.BatchNorm2d(6, affine=False),
            ),
        ]
        for name, conv, bn in cases:
            with self.subTest(case=name):
                model = nn.Sequential(_init_conv(conv, rng), _init_bn(bn, rng)).eval()
                self._check_eager(model, x)

    def test_mobilenet_inverted_residual(self):
        rng = np.random.default_rng(5)
        prog, _ = self._check_eager(
            _mobilenet_torch(42), _f32(rng.standard_normal((1, 4, 6, 8)))
        )
        # (1, 4, 6, 8) -> 48 positions (stride 1, dw pad 1), BN folded (0 MACs):
        #   expand 1x1 (4 -> 12):      6 * 8 * 12 * 4 * 1 * 1 = 2304
        #   depthwise 3x3 (12, g=12):  6 * 8 * 12 * 1 * 3 * 3 = 5184
        #   project 1x1 (12 -> 6):     6 * 8 * 6 * 12 * 1 * 1 = 3456 -> total = 10944
        self.assertEqual(prog.macs, 10944)

    def test_rejections(self):
        img = torch.zeros(1, 4, 5, 5)
        c1, bn = nn.Conv2d(4, 4, 1), nn.BatchNorm2d(4)
        bad_dil = nn.Sequential(nn.Conv2d(4, 4, 3, dilation=2))
        bad_pad = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1, padding_mode="reflect"))
        cases = [
            ("bn_standalone", nn.Sequential(bn).eval(), img),
            ("bn_after_relu", nn.Sequential(c1, nn.ReLU(), bn).eval(), img),
            ("bn_training", nn.Sequential(c1, nn.BatchNorm2d(4)).train(), img),
            ("conv_dilation_2", bad_dil, img),
            ("conv_reflect", bad_pad, img),
        ]
        for name, model, x in cases:
            with self.subTest(case=name), self.assertRaises(REJECT):
                velta.compile(model, (x,))


@unittest.skipUnless(has_tinygrad and has_torch, "Install torch and tinygrad extras")
class TestTinygradParity(unittest.TestCase):
    def _check_parity(self, pt_model, tg_layers, x_np: np.ndarray):
        pt_x, tg_x = torch.from_numpy(x_np), Tensor(x_np, device="CPU")
        pt_ref = pt_model(pt_x).detach().numpy()
        tg_ref = tg_x.sequential(tg_layers).numpy()
        for mode in ("float32", "bf16-int8"):
            with self.subTest(arithmetic=mode):
                pt_p = velta.compile(pt_model, (pt_x,), arithmetic=mode)
                tg_p = velta.compile(tg_layers, (tg_x,), arithmetic=mode)
                self.assertEqual(pt_p.to_bytes(), tg_p.to_bytes())
                self.assertEqual(pt_p.macs, tg_p.macs)
                tg_out = tg_p(tg_x).numpy()
                np.testing.assert_array_equal(tg_out, pt_p(pt_x).numpy())
                restored = velta.load(tg_p.to_bytes())(x_np)
                self.assertEqual(tg_out.tobytes(), restored.tobytes())
                if mode == "float32":
                    np.testing.assert_allclose(tg_out, tg_ref, rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(tg_out, pt_ref, rtol=1e-5, atol=1e-5)

    def test_mobilenet_inverted_residual_parity(self):
        pt = _mobilenet_torch(42)
        tg = [_to_tg(layer) for layer in pt]
        x_np = np.random.default_rng(10).standard_normal((1, 4, 6, 8)).astype("f4")
        self._check_parity(pt, tg, x_np)

    def test_ops_byte_parity(self):
        rng = np.random.default_rng(11)
        conv = _init_conv(nn.Conv2d(4, 6, 3, padding=(1, 2), groups=2), rng)
        img = rng.standard_normal((1, 4, 5, 7)).astype("f4")
        self._check_parity(
            nn.Sequential(conv, nn.ReLU6()),
            [_to_tg(conv), Tensor.relu6],
            img,
        )
        w, b = _f32(rng.uniform(0.5, 1.5, 16)), _f32(rng.uniform(-0.5, 0.5, 16))
        pt_ln = nn.LayerNorm(16, eps=1e-5).requires_grad_(False)
        pt_ln.weight.copy_(w)
        pt_ln.bias.copy_(b)
        pt_rms = nn.RMSNorm(16, eps=1e-6).requires_grad_(False)
        pt_rms.weight.copy_(w)
        tg_ln, tg_rms = tnn.LayerNorm(16, eps=1e-5), tnn.RMSNorm(16, eps=1e-6)
        tg_ln.weight, tg_ln.bias, tg_rms.weight = _tg(w), _tg(b), _tg(w)
        vec = rng.standard_normal((1, 5, 16)).astype("f4")
        self._check_parity(
            nn.Sequential(pt_ln, nn.SiLU(), pt_rms),
            [tg_ln, Tensor.silu, tg_rms],
            vec,
        )


@unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
class TestTinygradRejections(unittest.TestCase):
    def test_rejections(self):
        z, o = Tensor.zeros, Tensor.ones
        img = z(1, 4, 5, 5, device="CPU")
        conv = tnn.Conv2d(4, 4, 1)
        conv.weight, conv.bias = z(4, 4, 1, 1, device="CPU"), z(4, device="CPU")
        bn = tnn.BatchNorm2d(4)
        bn.weight, bn.bias = o(4, device="CPU"), z(4, device="CPU")
        bn.running_mean, bn.running_var = z(4, device="CPU"), o(4, device="CPU")
        for name, layers, x in (
            ("bn_standalone", [bn], img),
            ("bn_after_relu", [conv, Tensor.relu, bn], img),
        ):
            with self.subTest(case=name), self.assertRaises(REJECT):
                velta.compile(layers, (x,))
        train_ctx = (
            helpers.Context(TRAINING=1)
            if hasattr(helpers, "TRAINING")
            else Tensor.train()
        )
        with train_ctx, self.assertRaises(REJECT):
            velta.compile([conv, bn], (img,))
