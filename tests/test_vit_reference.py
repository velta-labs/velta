"""Black-box reference tests for ViT operations, accounting and rejections."""

import unittest
from importlib.util import find_spec

import numpy as np

import velta

has_torch = find_spec("torch") is not None
if has_torch:
    import torch
    import torch.nn.functional as F
    from torch import nn

has_torchvision = find_spec("torchvision") is not None
if has_torchvision:
    import torchvision

has_tinygrad = find_spec("tinygrad") is not None
if has_tinygrad:
    from tinygrad import Tensor

REJECT = (NotImplementedError, ValueError, TypeError)


def _f32(arr):
    return torch.from_numpy(np.asarray(arr, dtype=np.float32))


def _init(m, rng: np.random.Generator):
    m.eval().requires_grad_(False)
    for k, p in m.named_parameters():
        hi = isinstance(m, nn.LayerNorm) and k == "weight"
        p.copy_(
            _f32(
                rng.uniform(0.5, 1.5, p.shape)
                if hi
                else rng.standard_normal(p.shape) * 0.25
            )
        )
    return m


if has_torch:

    class _Fn(nn.Module):
        def __init__(self, fn, param=None):
            super().__init__()
            self._fn = fn
            if param is not None:
                self.p = nn.Parameter(_f32(param))

        def forward(self, x):
            return self._fn(x, self.p) if hasattr(self, "p") else self._fn(x)

    class _SDPA(nn.Module):
        def __init__(self, k, v, **kw):
            super().__init__()
            self.k, self.v, self._kw = nn.Parameter(k), nn.Parameter(v), kw
            if kw.pop("use_mask", False):
                self.mask = nn.Parameter(torch.zeros_like(k))

        def forward(self, q):
            kw = self._kw | ({"attn_mask": self.mask} if hasattr(self, "mask") else {})
            return F.scaled_dot_product_attention(q, self.k, self.v, **kw)

    class _BadMHA(nn.Module):
        def __init__(self, batch_first=True, mask=False, **kw):
            super().__init__()
            self.bad_mha = nn.MultiheadAttention(8, 2, batch_first=batch_first)
            self.mask = nn.Parameter(torch.zeros(4, 4))
            self._cfg = (mask, kw)

        def forward(self, t):
            mask, kw = self._cfg
            return self.bad_mha(
                t, t, t, **(kw | ({"attn_mask": self.mask} if mask else {}))
            )[0]

    class _TinyViT(nn.Module):
        """(1,3,4,4) -> patch 2 (4 patches) -> cls+pos (T=5,D=8,H=2,M=32) -> 5."""

        def __init__(self, seed: int = 11):
            super().__init__()
            r = np.random.default_rng(seed)
            self.conv = _init(nn.Conv2d(3, 8, 2, 2), r)
            self.cls = nn.Parameter(_f32(r.standard_normal((1, 1, 8)) * 0.25))
            self.pos = nn.Parameter(_f32(r.standard_normal((1, 5, 8)) * 0.25))
            self.ln1 = _init(nn.LayerNorm(8), r)
            self.attn = _init(nn.MultiheadAttention(8, 2, batch_first=True), r)
            self.ln2 = _init(nn.LayerNorm(8), r)
            self.fc1, self.act = _init(nn.Linear(8, 32), r), nn.GELU()
            self.fc2 = _init(nn.Linear(32, 8), r)
            self.head = _init(nn.Linear(8, 5), r)

        def forward(self, x):
            n, _, h, w = x.shape
            torch._assert(h == 4, "expected height 4")
            torch._assert(w == 4, "expected width 4")
            x = self.conv(x).reshape(n, 8, 4).permute(0, 2, 1)
            x = torch.cat([self.cls.expand(n, -1, -1), x], dim=1) + self.pos
            y = self.ln1(x)
            y, _ = self.attn(y, y, y, need_weights=False)
            x = x + y
            x = x + self.fc2(self.act(self.fc1(self.ln2(x))))
            return self.head(x[:, 0])


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestViTReference(unittest.TestCase):
    def _check_rt(self, prog, x, out):
        x_np, raw = x.detach().numpy(), out.detach().numpy().tobytes()
        self.assertEqual(raw, prog.run_numpy(x_np).tobytes())
        self.assertEqual(raw, prog.simulate(x_np).tobytes())
        blob = prog.to_bytes()
        loaded = velta.load(blob)
        self.assertEqual((loaded.to_bytes(), loaded(x_np).tobytes()), (blob, raw))

    def _stats(self, p, macs, p_b, peak, moved):
        self.assertEqual((p.macs, p.parameter_bytes), (macs, p_b))
        self.assertEqual((p.peak_activation_bytes, p.bytes_moved), (peak, moved))

    def test_data_movement_and_param_ops(self):
        rng = np.random.default_rng(1)
        x = _f32(rng.standard_normal((1, 3, 4)))  # 12 floats = 48 B
        cls, pos = rng.standard_normal((1, 1, 4)), rng.standard_normal((1, 3, 4))
        # Views (reshape/view/flatten): share input (48 B), 0 bytes moved.
        # Copies: permute 48+48=96; slice 1:3 (32 B) -> 80; x[:,0] (16 B) -> 64.
        # Params excluded from peak, read once by consumer in bytes_moved:
        # cat(cls,x)->64 B: peak 48+64=112, moved 16+48+64=128;
        # x+pos reuses x in place: peak 48, moved 48+48+48=144.
        cat = _Fn(lambda t, p: torch.cat([p.expand(t.shape[0], -1, -1), t], 1), cls)
        for name, m, p_b, peak, moved in (
            ("reshape", _Fn(lambda t: t.reshape(1, 2, 6)), 0, 48, 0),
            ("view", _Fn(lambda t: t.view(1, 6, 2)), 0, 48, 0),
            ("flatten_m", _Fn(lambda t: t.flatten(1)), 0, 48, 0),
            ("flatten_fn", _Fn(lambda t: torch.flatten(t, 1)), 0, 48, 0),
            ("flatten_mod", nn.Flatten(), 0, 48, 0),
            ("permute", _Fn(lambda t: t.permute(0, 2, 1)), 0, 96, 96),
            ("slice_range", _Fn(lambda t: t[:, 1:3, :]), 0, 80, 80),
            ("slice_index", _Fn(lambda t: t[:, 0]), 0, 64, 64),
            ("concat_param", cat, 16, 112, 128),
            ("add_param", _Fn(lambda t, p: t + p, pos), 48, 48, 144),
        ):
            with self.subTest(op=name):
                prog = velta.compile(m.eval(), (x,))
                out, exp = prog(x), m(x)
                self.assertEqual(tuple(out.shape), tuple(exp.shape))
                torch.testing.assert_close(out, exp, rtol=0, atol=0)
                self._check_rt(prog, x, out)
                self._stats(prog, 0, p_b, peak, moved)

    def test_gelu_erf_and_tanh(self):
        edge = [-1e6, -100, -20, -0.0, 0.0, 20, 100, 1e6, -np.inf, np.inf, np.nan]
        xs = np.concatenate(
            [np.linspace(-12, 12, 241, dtype="f4"), np.array(edge, "f4")]
        )
        x = _f32(xs.reshape(1, -1))  # 252 floats = 1,008 B
        for name, m in (
            ("mod", nn.GELU()),
            ("fn_default", _Fn(lambda t: F.gelu(t))),
            ("fn_none", _Fn(lambda t: F.gelu(t, approximate="none"))),
        ):
            with self.subTest(gelu=name):
                prog = velta.compile(m, (x,))
                out, exp = prog(x), m(x)
                # Compare finite inputs against PyTorch and verify IEEE non-finite
                # edge cases directly (PyTorch AVX-512 SLEEF erf(+inf) returns NaN
                # on some releases while Velta preserves +inf * (0.5 + 0.5 * 1) = +inf).
                torch.testing.assert_close(out[:, :-3], exp[:, :-3], rtol=0, atol=1e-6)
                self.assertTrue(torch.isnan(out[0, -3]).item())
                self.assertTrue(torch.isposinf(out[0, -2]).item())
                self.assertTrue(torch.isnan(out[0, -1]).item())
                self._check_rt(prog, x, out)
                # Elementwise in-place reuse: peak 1,008 B, moved 2 * 1,008 = 2,016 B.
                self._stats(prog, 0, 0, 1008, 2016)
        # approximate="tanh" must still compile as tanh GELU (float32 and bf16-int8).
        xt = _f32([[0.5, 1.0, -1.0, 2.0]])
        for name, m in (
            ("mod_tanh", nn.GELU(approximate="tanh")),
            ("fn_tanh", _Fn(lambda t: F.gelu(t, approximate="tanh"))),
        ):
            with self.subTest(gelu=name):
                out = velta.compile(m, (xt,))(xt)
                exp_t = F.gelu(xt, approximate="tanh")
                torch.testing.assert_close(out, exp_t, rtol=0, atol=1e-6)
                self.assertGreater((out - F.gelu(xt)).abs().max().item(), 1e-4)
                p16 = velta.compile(m, (xt,), arithmetic="bf16-int8")
                self.assertEqual(tuple(p16(xt).shape), tuple(xt.shape))

    def test_attention_vs_pytorch(self):
        rng = np.random.default_rng(2)
        for name, h, t, s, d, dv, scale in (
            ("square", 2, 5, 5, 8, 8, None),
            ("s_ne_t", 3, 4, 7, 6, 6, None),
            ("dv_ne_d", 2, 3, 5, 6, 10, None),
            ("custom_scale", 2, 4, 6, 8, 8, 0.125),
        ):
            with self.subTest(case=name):
                q = _f32(rng.standard_normal((1, h, t, d)))
                k = _f32(rng.standard_normal((1, h, s, d)))
                v = _f32(rng.standard_normal((1, h, s, dv)))
                m = _SDPA(k, v, scale=scale).eval()
                prog = velta.compile(m, (q,))
                out, exp = prog(q), m(q)
                self.assertEqual(tuple(out.shape), (1, h, t, dv))
                torch.testing.assert_close(out, exp, rtol=1e-5, atol=1e-5)
                self._check_rt(prog, q, out)
                if scale is not None:
                    ref0 = F.scaled_dot_product_attention(q, k, v)
                    self.assertGreater((out - ref0).abs().max().item(), 1e-3)
                # k,v are params (not in peak); score temp excluded from peak.
                p_b, a_b = (k.numel() + v.numel()) * 4, (q.numel() + out.numel()) * 4
                macs = 2 * h * t * s * d if d == dv else prog.macs
                self._stats(prog, macs, p_b, a_b, p_b + a_b)
        # Activation-only q, k, v via last-axis slices (H=2, T=S=4, D=6).
        x_qkv = _f32(rng.standard_normal((1, 2, 4, 18)))

        def _act_sdpa(z):
            return F.scaled_dot_product_attention(
                z[:, :, :, :6], z[:, :, :, 6:12], z[:, :, :, 12:]
            )

        m_act = _Fn(_act_sdpa)
        p_act = velta.compile(m_act, (x_qkv,))
        torch.testing.assert_close(p_act(x_qkv), m_act(x_qkv), rtol=1e-5, atol=1e-5)
        self.assertEqual((p_act.macs, p_act.parameter_bytes), (2 * 2 * 4 * 4 * 6, 0))

    def test_tiny_vit_end_to_end(self):
        model = _TinyViT(seed=11).eval()
        x = _f32(np.random.default_rng(12).standard_normal((1, 3, 4, 4)) * 0.5)
        prog = velta.compile(model, (x,))
        out, exp = prog(x), model(x)
        torch.testing.assert_close(out, exp, rtol=1e-5, atol=1e-5)
        self._check_rt(prog, x, out)
        # Hand-counted MACs (T=5, D=8, H=2, d_h=4, M=32, classes=5):
        # conv 2*2*8*3*4=384; MHA QKV 3*5*64=960 + attn 2*2*25*4=400 + out 5*64=320;
        # MLP fc1 5*8*32=1,280 + fc2 5*32*8=1,280; head 1*8*5=40 -> total 4,664.
        # Hand-counted parameter_bytes (4 B each): conv 104, cls 8, pos 40, ln1 16,
        # mha 4*72=288, ln2 16, fc1 288, fc2 264, head 45 -> 1,069 * 4 = 4,276 B.
        # Peak activation bytes (score temp 200 B & params excluded; views share;
        # gelu & add reuse in place): MHA peak 5*160=800 B; MLP peak at fc1/fc2:
        # x(160) + ln2/fc2(160) + hidden(640) = 960 B (without gelu reuse: 1,440;
        # without score-temp exclusion: MHA 1,000).
        # bytes_moved = weights (4,276) + activations (9,108) = 13,384 B:
        # conv 320 + perm 256 + cat 288 + pos 320 + ln1 320 + MHA 20*160=3,200 + res1 480
        # + ln2 320 + fc1 800 + gelu 1,280 + fc2 800 + res2 480 + slice 192 + head 52.
        self._stats(prog, 4_664, 4_276, 960, 13_384)

    def test_rejections(self):
        x, q = torch.zeros(1, 4, 8), torch.zeros(1, 2, 4, 4)
        for name, m in (
            ("attn_mask", _BadMHA(mask=True, need_weights=False)),
            ("batch_first_false", _BadMHA(batch_first=False, need_weights=False)),
        ):
            with self.subTest(mha=name), self.assertRaisesRegex(REJECT, "bad_mha"):
                velta.compile(m.eval(), (x,))
        for name, kw in (
            ("mask", {"use_mask": True}),
            ("dropout", {"dropout_p": 0.1}),
        ):
            with self.subTest(sdpa=name), self.assertRaises(REJECT):
                velta.compile(_SDPA(q.clone(), q.clone(), **kw).eval(), (q,))
        with self.assertRaises(REJECT):
            velta.compile(_Fn(lambda t: t.expand(1, 3, 4)), (torch.zeros(1, 1, 4),))

        def _false_assert(t):
            _, _, h, _ = t.shape
            torch._assert(h == 99, "expected height 99")
            return t

        with self.assertRaisesRegex((ValueError, AssertionError), "expected height 99"):
            velta.compile(_Fn(_false_assert), (torch.zeros(1, 3, 4, 4),))

    def test_bf16_data_movement_bit_exact(self):
        x = _f32([[[-16, -1, 7], [13, 1, 257]]])
        token = np.array([[[-5, -0.0, 259]]], "f4")
        # Both input and token round at entry. The copies preserve signed zero.
        expected = _f32([[[-0.0, -1], [1, 260], [7, 256]]])

        def _pipe(t, p):
            return torch.cat([p, t], 1).permute(0, 2, 1)[:, 1:3, :].reshape(1, 3, 2)

        prog = velta.compile(_Fn(_pipe, token).eval(), (x,), arithmetic="bf16-int8")
        out = prog(x)
        self.assertEqual(out.numpy().tobytes(), expected.numpy().tobytes())
        self._check_rt(prog, x, out)
        # BF16 = 2 B/elem: p=6 B; peak at permute (18+18=36 B);
        # moved: cat (6+12+18=36) + perm (18+18=36) + slice (18+12=30) + reshape 0 = 102 B.
        self._stats(prog, 0, 6, 36, 102)


@unittest.skipUnless(has_torch and has_torchvision, "Install torch and torchvision")
class TestTorchvisionViTReference(unittest.TestCase):
    def test_vit_b_16_random_init(self):
        rng = np.random.default_rng(16)
        model = torchvision.models.vit_b_16(weights=None).eval().requires_grad_(False)
        _init(model.heads.head, rng)  # torchvision zero-initializes heads.head
        x = _f32(rng.standard_normal((1, 3, 224, 224)) * 0.5)
        prog = velta.compile(model, (x,))
        # Hand-verified ViT-B/16 (12L, D=768, M=3072, H=12, d_h=64, P=16, T=197, C=1000):
        # MACs: conv 14*14*768*3*256 = 115,605,504;
        #   12 * (MHA proj 4*197*768^2=464,781,312 + attn 2*12*197^2*64=59,610,624
        #         + MLP 2*197*768*3072=929,562,624) = 12*1,453,954,560 = 17,447,454,720;
        #   head 768*1000 = 768,000 -> total = 17,563,828,224.
        # Params (float32, 4 B): conv 590,592 + cls 768 + pos 151,296
        #   + 12*(2*LN 3,072 + MHA 2,362,368 + MLP 4,722,432) (=85,054,464)
        #   + final LN 1,536 + head 769,000 = 86,567,656 floats = 346,270,624 B.
        self.assertEqual(
            (prog.macs, prog.parameter_bytes), (17_563_828_224, 346_270_624)
        )
        out, exp = prog(x), model(x)
        torch.testing.assert_close(out, exp, rtol=1e-4, atol=1e-4)
        self.assertEqual(
            out.detach().numpy().tobytes(), prog.simulate(x.numpy()).tobytes()
        )


@unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
class TestTinygradViTOps(unittest.TestCase):
    def test_vit_ops(self):
        x = Tensor.zeros(1, 2, 4, 4, device="CPU")
        for name, fn in (
            ("permute", lambda t: t.permute(0, 2, 1, 3)),
            ("cat", lambda t: t.cat(t, dim=1)),
            ("sdpa", lambda t: t.scaled_dot_product_attention(t, t)),
        ):
            with self.subTest(op=name):
                result = velta.compile(fn, (x,))(x)
                np.testing.assert_array_equal(result.numpy(), fn(x).numpy())
