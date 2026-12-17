"""Black-box reference tests for decoder operations, accounting and rejections."""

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


def _t(a, dt=np.float32):
    return torch.from_numpy(np.asarray(a, dtype=dt))


def _i(a):
    return _t(a, np.int64)


def _to_np(t):
    a = t.detach().numpy()
    return a.astype(np.int32) if np.issubdtype(a.dtype, np.integer) else a


def _init(m, seed: int):
    r, nt = np.random.default_rng(seed), (nn.LayerNorm, nn.RMSNorm)
    m.eval().requires_grad_(False)
    nw = {id(s.weight) for s in m.modules() if isinstance(s, nt)}
    for p in m.parameters():
        v = r.uniform(0.5, 1.5, p.shape) if id(p) in nw else r.standard_normal(p.shape)
        p.copy_(_t(v if id(p) in nw else v * 0.25))
    return m


if has_torch:

    def _rope(x, cos, sin):
        return x * cos + torch.cat([-x[..., 2:], x[..., :2]], dim=-1) * sin

    class _Fn(nn.Module):
        def __init__(self, fn, param=None):
            super().__init__()
            self._fn = fn
            if param is not None:
                self.p = nn.Parameter(_t(param))

        def forward(self, x):
            return self._fn(x, self.p) if hasattr(self, "p") else self._fn(x)

    class _Fn2(nn.Module):
        def __init__(self, fn):
            super().__init__()
            self._fn = fn

        def forward(self, a, b):
            return self._fn(a, b)

    class _SDPA3(nn.Module):
        def __init__(self, **kw):
            super().__init__()
            self._kw = kw

        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, **self._kw)

    class _Emb(nn.Module):
        def __init__(self, v, d, seed=1, tied=False, **kw):
            super().__init__()
            self.tok_emb = nn.Embedding(v, d, **kw)
            if tied:
                self.lm_head = nn.Linear(d, v, bias=False)
                self.lm_head.weight = self.tok_emb.weight
            _init(self, seed)

        def forward(self, ids):
            y = self.tok_emb(ids)
            return self.lm_head(y) if hasattr(self, "lm_head") else y

    class _TinyLlama(nn.Module):
        """V=32, D=16, H=4, Hkv=2, dh=4, M=24, max_pos=16, tied lm_head."""

        def __init__(self, seed: int = 21):
            super().__init__()
            self.tok_emb = nn.Embedding(32, 16)
            inv = 1.0 / (10000.0 ** (np.arange(0, 4, 2, dtype=np.float32) / 4))
            emb = np.tile(np.outer(np.arange(16, dtype=np.float32), inv), (1, 2))
            self.register_buffer("cos", _t(np.cos(emb)))
            self.register_buffer("sin", _t(np.sin(emb)))
            for k in ("norm1", "norm2", "norm_f"):
                setattr(self, k, nn.RMSNorm(16, eps=1e-6))
            self.q_proj, self.o_proj = (
                nn.Linear(16, 16, False),
                nn.Linear(16, 16, False),
            )
            self.k_proj, self.v_proj = nn.Linear(16, 8, False), nn.Linear(16, 8, False)
            self.gate_proj = nn.Linear(16, 24, False)
            self.up_proj, self.down_proj = (
                nn.Linear(16, 24, False),
                nn.Linear(24, 16, False),
            )
            self.lm_head = nn.Linear(16, 32, False)
            self.lm_head.weight = self.tok_emb.weight
            _init(self, seed)

        def forward(self, ids, positions):
            n, t = ids.shape
            x = self.tok_emb(ids)
            cos = F.embedding(positions, self.cos).reshape(n, 1, t, 4)
            sin = F.embedding(positions, self.sin).reshape(n, 1, t, 4)
            h = self.norm1(x)
            q = _rope(self.q_proj(h).reshape(n, t, 4, 4).permute(0, 2, 1, 3), cos, sin)
            k = _rope(self.k_proj(h).reshape(n, t, 2, 4).permute(0, 2, 1, 3), cos, sin)
            v = self.v_proj(h).reshape(n, t, 2, 4).permute(0, 2, 1, 3)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            x = x + self.o_proj(a.permute(0, 2, 1, 3).reshape(n, t, 16))
            u = self.norm2(x)
            x = x + self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
            return self.lm_head(self.norm_f(x))

    class _TinyGPT2(nn.Module):
        """V=32, max_pos=16, D=16, H=4, dh=4, M=64, fused QKV, tanh GELU, tied."""

        def __init__(self, seed: int = 23):
            super().__init__()
            self.wte, self.wpe = nn.Embedding(32, 16), nn.Embedding(16, 16)
            for k in ("ln1", "ln2", "ln_f"):
                setattr(self, k, nn.LayerNorm(16))
            self.c_attn, self.c_proj = nn.Linear(16, 48), nn.Linear(16, 16)
            self.c_fc, self.c_mlp_proj = nn.Linear(16, 64), nn.Linear(64, 16)
            self.act = nn.GELU(approximate="tanh")
            self.lm_head = nn.Linear(16, 32, False)
            self.lm_head.weight = self.wte.weight
            _init(self, seed)

        def forward(self, ids, positions):
            n, t = ids.shape
            x = self.wte(ids) + self.wpe(positions)
            qkv = self.c_attn(self.ln1(x))
            q = qkv[:, :, :16].reshape(n, t, 4, 4).permute(0, 2, 1, 3)
            k = qkv[:, :, 16:32].reshape(n, t, 4, 4).permute(0, 2, 1, 3)
            v = qkv[:, :, 32:].reshape(n, t, 4, 4).permute(0, 2, 1, 3)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.c_proj(a.permute(0, 2, 1, 3).reshape(n, t, 16))
            x = x + self.c_mlp_proj(self.act(self.c_fc(self.ln2(x))))
            return self.lm_head(self.ln_f(x))


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestDecoderReference(unittest.TestCase):
    def _check_rt(self, prog, inputs, out):
        xs = tuple(_to_np(x) for x in inputs)
        raw = out.detach().numpy().tobytes()
        self.assertEqual(raw, prog.run_numpy(*xs).tobytes())
        self.assertEqual(raw, prog.simulate(*xs).tobytes())
        blob = prog.to_bytes()
        ld = velta.load(blob)
        self.assertEqual((ld.to_bytes(), ld(*xs).tobytes()), (blob, raw))

    def _verify(self, m, xs, stats, tol=0.0, arithmetic="float32"):
        prog = velta.compile(m.eval(), xs, arithmetic=arithmetic)
        out = prog(*xs)
        torch.testing.assert_close(out, m(*xs), rtol=tol, atol=tol)
        self._check_rt(prog, xs, out)
        self.assertEqual((prog.macs, prog.parameter_bytes), stats[:2])
        self.assertEqual((prog.peak_activation_bytes, prog.bytes_moved), stats[2:])
        return out

    def test_gather_and_tied_accounting(self):
        # Gather: table (16,8)=512 B; ids (1,4)=16 B; out (1,4,8)=128 B.
        # peak=16+128=144 B; moved=rows(128)+ids(16)+out(128)=272 B.
        ids64 = _i([[3, 0, 15, 3]])
        tbl = np.random.default_rng(2).standard_normal((16, 8)) * 0.25
        emb_m, femb_m = _Emb(16, 8, seed=2), _Fn(F.embedding, tbl)
        for name, m, ids in (
            ("nn_emb_i64", emb_m, ids64),
            ("nn_emb_i32", emb_m, ids64.to(torch.int32)),
            ("f_emb_i64", femb_m, ids64),
        ):
            with self.subTest(case=name):
                self._verify(m, (ids,), (0, 512, 144, 272))
        # Tied (16,4)=256 B (gather + lm_head), ids (1,3)=12 B, emb=48 B, out=192 B:
        # MACs=3*4*16=192; p_b=256 (stored once); peak=48+192=240.
        # Each step pays for the weights it reads: gather
        # reads 3 rows (48 B), lm_head reads the whole table (256 B).
        # moved = 48 + 256 + (12 + 48) + (48 + 192) = 604 B.
        tied, t_ids = _Emb(16, 4, seed=3, tied=True), _i([[2, 15, 0]])
        self._verify(tied, (t_ids,), (192, 256, 240, 604), tol=1e-5)

    def test_neg_op(self):
        # x (1,6)=24 B; unary elementwise reuses x in place -> peak=24, moved=48.
        x = _t([[-3.5, -0.0, 0.0, 2.25, -np.inf, np.inf]])
        for name, fn in (("unary_op", lambda t: -t), ("torch_neg", torch.neg)):
            with self.subTest(case=name):
                m = _Fn(fn)
                out = self._verify(m, (x,), (0, 0, 24, 48))
                arr = out.detach().numpy()
                self.assertEqual(arr.tobytes(), m(x).detach().numpy().tobytes())
                self.assertFalse(bool(np.signbit(arr[0, 1])))  # -(-0.0) == +0.0
                self.assertTrue(bool(np.signbit(arr[0, 2])))  # -(+0.0) == -0.0

    def test_broadcast_add_and_mul(self):
        r = np.random.default_rng(5)
        # Tensor x tensor: (1,2,3,4)=96, (1,1,3,4)=48, (1,2,3,1)=24, (1,3,4)=48 B.
        # op0/op1/rank reuse matching shape -> peak=144, moved=96+48+96=240.
        # no_reuse: (1,1,3,4)*(1,2,3,1)->(1,2,3,4) fresh -> peak=48+24+96=168, moved=168.
        # Tensor x param: x(48)+p(16) reuses x -> peak=48, moved=112;
        # x(16)*p(12)->out(48) fresh -> peak=64, moved=76.
        sh = ((1, 2, 3, 4), (1, 1, 3, 4), (1, 2, 3, 1), (1, 3, 4), (1, 3, 4), (1, 1, 4))
        a24, b12, b06, b3d, x12, x04 = (_t(r.standard_normal(s)) for s in sh)
        p04, p03 = r.standard_normal((1, 1, 4)), r.standard_normal((1, 3, 1))
        for name, m, xs, stats in (
            ("mul_op0_reuse", _Fn2(lambda u, v: u * v), (a24, b12), (0, 0, 144, 240)),
            ("add_op1_reuse", _Fn2(lambda u, v: u + v), (b12, a24), (0, 0, 144, 240)),
            ("mul_no_reuse", _Fn2(torch.mul), (b12, b06), (0, 0, 168, 168)),
            ("add_rank_diff", _Fn2(torch.add), (a24, b3d), (0, 0, 144, 240)),
            ("param_add_reuse", _Fn(torch.add, p04), (x12,), (0, 16, 48, 112)),
            ("param_mul_fresh", _Fn(torch.mul, p03), (x04,), (0, 12, 64, 76)),
        ):
            with self.subTest(case=name):
                self._verify(m, xs, stats)

    def test_causal_and_gqa_attention(self):
        r = np.random.default_rng(7)
        # 3-input (q,k,v)->out; score temp excluded; dense MACs=2*H*T*S*D.
        # peak = moved = (2*H*T*D + 2*Hkv*S*D)*4 B; parameter_bytes = 0.
        for name, h, hkv, t, s, d, causal, gqa, scale in (
            ("causal_mha", 2, 2, 5, 5, 8, True, False, None),
            ("gqa_noncausal", 6, 2, 4, 6, 8, False, True, None),
            ("gqa_causal_3to1", 9, 3, 5, 5, 4, True, True, None),
            ("mqa_causal", 4, 1, 6, 6, 8, True, True, None),
            ("gqa_causal_scale", 4, 2, 4, 4, 8, True, True, 0.125),
        ):
            with self.subTest(case=name):
                sh = ((h, t), (hkv, s), (hkv, s))
                q, k, v = (_t(r.standard_normal((1, c, n, d))) for c, n in sh)
                kw = {"is_causal": causal, "enable_gqa": gqa}
                if scale:
                    kw["scale"] = scale
                act = (2 * h * t * d + 2 * hkv * s * d) * 4
                st = (2 * h * t * s * d, 0, act, act)
                out = self._verify(_SDPA3(**kw), (q, k, v), st, tol=1e-5)
                if causal:
                    nc = kw | {"is_causal": False}
                    ref = F.scaled_dot_product_attention(q, k, v, **nc)
                    self.assertGreater((out - ref).abs().max().item(), 1e-3)

    def test_bf16_gather_and_neg(self):
        # Each row has four INT8 codes and a float32 scale. Negation reads
        # 24 BF16 bytes and writes a separate 48-byte FP32 result.
        table = np.array([[127, 0, -1, 2], [-254, 4, -6, 0]], "f4")
        ids = _i([[1, 0, 1]])
        self._verify(
            _Fn(lambda i, t: -F.embedding(i, t), table),
            (ids,),
            (0, 16, 72, 132),
            arithmetic="bf16-int8",
        )

    def test_tiny_llama_and_gpt2_decoders(self):
        # Llama (V=32,D=16,H=4,Hkv=2,dh=4,M=24,max_pos=16,T=5):
        # Params: tok_emb(tied) 512 + cos/sin 128 + 3*RMSNorm 48 + q/k/v/o 768
        #   + SwiGLU 1,152 = 2,608 f32 = 10,432 B (untied: 12,480 B).
        # MACs: q/k/v/o 3,840 + dense attn 800 + SwiGLU 5,760 + head 2,560 = 12,960.
        # GPT-2 (V=32,max_pos=16,D=16,H=4,dh=4,M=64,T=5):
        # Params: wte(tied) 512 + wpe 256 + 3*LN 96 + c_attn 816 + c_proj 272
        #   + c_fc 1,088 + c_mlp_proj 1,040 = 4,080 f32 = 16,320 B.
        # MACs: c_attn 3,840 + attn 800 + c_proj 1,280 + fc/proj 10,240 + head 2,560 = 18,720.
        pos = _i([[0, 1, 2, 3, 4]])
        for name, model, ids, macs, p_b in (
            ("llama", _TinyLlama(21), _i([[3, 17, 0, 31, 8]]), 12_960, 10_432),
            ("gpt2", _TinyGPT2(23), _i([[5, 12, 0, 29, 7]]), 18_720, 16_320),
        ):
            with self.subTest(model=name):
                prog = velta.compile(model, (ids, pos))
                out, exp = prog(ids, pos), model(ids, pos)
                self.assertEqual(tuple(out.shape), (1, 5, 32))
                torch.testing.assert_close(out, exp, rtol=1e-5, atol=1e-5)
                self.assertEqual(out.argmax(-1).tolist(), exp.argmax(-1).tolist())
                self._check_rt(prog, (ids, pos), out)
                self.assertEqual((prog.macs, prog.parameter_bytes), (macs, p_b))

    def test_runtime_errors(self):
        emb_p = velta.compile(_Emb(8, 4, seed=31), (_i([[0, 1, 7]]),))
        for bad in ([[0, 8, 1]], [[0, -1, 1]]):
            bt, bn = _i(bad), np.array(bad, dtype=np.int32)
            for fn in (emb_p, emb_p.run_numpy, emb_p.simulate):
                with self.assertRaisesRegex((ValueError, IndexError), "tok_emb"):
                    fn(bt if fn is emb_p else bn)
        with self.assertRaises((ValueError, OverflowError)):
            emb_p(_i([[0, 2**31, 1]]))
        x, ids3 = torch.zeros(1, 4), _i([[0, 1, 2]])
        add_p = velta.compile(_Fn2(torch.add).eval(), (x, x))
        f4, i4 = np.zeros((1, 4), np.float32), np.zeros((1, 4), np.int32)
        f3 = np.zeros((1, 3), np.float32)
        for fn in (add_p, add_p.run_numpy, add_p.simulate):
            a, b = (x, _i([[1, 2, 3, 4]])) if fn is add_p else (f4, i4)
            for args in ((a,), (a, a, a), (b, a)):
                with self.assertRaises((TypeError, ValueError)):
                    fn(*args)
        for fn in (emb_p, emb_p.run_numpy, emb_p.simulate):
            with self.assertRaises((TypeError, ValueError)):
                fn(torch.zeros(1, 3) if fn is emb_p else f3)
        with self.assertRaises((TypeError, ValueError)):
            emb_p(ids3, ids3)
        with self.assertRaises(ValueError):
            add_p(torch.zeros(1, 5), x)

    def test_compile_time_rejections(self):
        q4, k6 = torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 6, 4)
        with self.assertRaises(REJECT):
            velta.compile(_SDPA3(is_causal=True).eval(), (q4, k6, k6))
        for h, hkv in ((5, 2), (2, 4)):
            q, kv = torch.zeros(1, h, 4, 4), torch.zeros(1, hkv, 4, 4)
            with self.subTest(h=h, hkv=hkv), self.assertRaises(REJECT):
                velta.compile(_SDPA3(enable_gqa=True).eval(), (q, kv, kv))
        with self.assertRaisesRegex(REJECT, "tok_emb"):
            velta.compile(_Emb(16, 4, max_norm=1.0), (_i([[0, 1]]),))
        ids = _i([[0, 1, 2, 3]])
        for name, m, xs in (
            ("neg_int", _Fn(lambda t: -t).eval(), (ids,)),
            ("linear_int", nn.Linear(4, 4).eval(), (ids,)),
            ("add_int_float", _Fn2(torch.add).eval(), (ids, torch.zeros(1, 4))),
        ):
            with self.subTest(case=name), self.assertRaises(REJECT):
                velta.compile(m, xs)


@unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
class TestTinygradDecoderOps(unittest.TestCase):
    def test_decoder_ops(self):
        x, b = Tensor.zeros(1, 2, 4, device="CPU"), Tensor.zeros(1, 1, 4, device="CPU")
        ids = Tensor([[0, 1]], device="CPU")
        for name, fn, xs in (
            ("neg", lambda t: -t, (x,)),
            ("broadcast_add", lambda t, u: t + u, (x, b)),
            ("multi_input", lambda t, u: t + u, (x, x)),
            ("embedding", tnn.Embedding(8, 4), (ids,)),
        ):
            with self.subTest(op=name):
                result = velta.compile(fn, xs)(*xs)
                np.testing.assert_array_equal(result.numpy(), fn(*xs).numpy())
