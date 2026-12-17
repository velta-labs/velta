"""Black-box reference tests for cached decode: update, compare, masked SDPA, aliases."""

import unittest
from importlib.util import find_spec

import numpy as np

import velta

has_torch = find_spec("torch") is not None
if has_torch:
    import torch
    import torch.nn.functional as F
    from torch import nn


def _t(a, dt=np.float32):
    return torch.from_numpy(np.asarray(a, dtype=dt))


def _i(a):
    return _t(a, np.int64)


def _to_np(t):
    a = t.detach().numpy()
    return a.astype(np.int32) if np.issubdtype(a.dtype, np.integer) else a


def _stats(p):
    return (p.macs, p.parameter_bytes, p.peak_activation_bytes, p.bytes_moved)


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

    class _Update(nn.Module):
        def __init__(self, dim: int = 2, keep_old: bool = False):
            super().__init__()
            self._dim, self._keep_old = dim, keep_old

        def forward(self, cache, positions, new_rows):
            updated = cache.index_copy(self._dim, positions[0], new_rows)
            return updated + cache if self._keep_old else updated

    class _CompareLE(nn.Module):
        def forward(self, a, b):
            return a <= b

    class _SlotsLE(nn.Module):
        def __init__(self, cap: int):
            super().__init__()
            s = torch.arange(cap, dtype=torch.int32).reshape(1, 1, 1, cap)
            self.register_buffer("slots", s)

        def forward(self, positions):
            return self.slots <= positions.reshape(1, 1, -1, 1)

    class _MaskedSDPA(nn.Module):
        """Build bool attn_mask via compare(le) so program inputs stay f32/i32."""

        def __init__(self, **kw):
            super().__init__()
            self._kw = kw

        def forward(self, q, k, v, lhs, rhs):
            m = lhs <= rhs
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m, **self._kw)

    class _TinyCachedLlama(nn.Module):
        """1-layer cached Llama decoder; optional RoPE/MLP for exact byte-count config."""

        def __init__(self, v=32, d=16, h=4, hkv=2, mlp=24, cap=8, rope=True, seed=41):
            super().__init__()
            dh = d // h
            self._h, self._hkv, self._dh, self._d = h, hkv, dh, d
            self._rope, self._has_mlp = rope, mlp > 0
            self.tok_emb = nn.Embedding(v, d)
            if rope:
                inv = 1.0 / (10000.0 ** (np.arange(0, dh, 2, dtype=np.float32) / dh))
                emb = np.tile(np.outer(np.arange(cap, dtype=np.float32), inv), (1, 2))
                self.register_buffer("cos", _t(np.cos(emb)))
                self.register_buffer("sin", _t(np.sin(emb)))
            s = torch.arange(cap, dtype=torch.int32).reshape(1, 1, 1, cap)
            self.register_buffer("slots", s)
            self.norm1, self.norm_f = nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
            self.q_proj, self.o_proj = nn.Linear(d, d, False), nn.Linear(d, d, False)
            self.k_proj = nn.Linear(d, hkv * dh, False)
            self.v_proj = nn.Linear(d, hkv * dh, False)
            if mlp > 0:
                self.norm2 = nn.RMSNorm(d, eps=1e-6)
                self.gate_proj = nn.Linear(d, mlp, False)
                self.up_proj = nn.Linear(d, mlp, False)
                self.down_proj = nn.Linear(mlp, d, False)
            self.lm_head = nn.Linear(d, v, False)
            self.lm_head.weight = self.tok_emb.weight
            _init(self, seed)

        def forward(self, ids, positions, k_cache, v_cache):
            x = self.tok_emb(ids)
            h = self.norm1(x)
            q = self.q_proj(h).reshape(1, -1, self._h, self._dh).permute(0, 2, 1, 3)
            k = self.k_proj(h).reshape(1, -1, self._hkv, self._dh).permute(0, 2, 1, 3)
            v = self.v_proj(h).reshape(1, -1, self._hkv, self._dh).permute(0, 2, 1, 3)
            if self._rope:
                cos = F.embedding(positions, self.cos).reshape(1, 1, -1, self._dh)
                sin = F.embedding(positions, self.sin).reshape(1, 1, -1, self._dh)
                q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            idx = positions[0]
            k_cache = k_cache.index_copy(2, idx, k)
            v_cache = v_cache.index_copy(2, idx, v)
            mask = self.slots <= positions.reshape(1, 1, -1, 1)
            a = F.scaled_dot_product_attention(
                q, k_cache, v_cache, attn_mask=mask, enable_gqa=True
            )
            x = x + self.o_proj(a.permute(0, 2, 1, 3).reshape(1, -1, self._d))
            if self._has_mlp:
                u = self.norm2(x)
                x = x + self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
            return self.lm_head(self.norm_f(x)), k_cache, v_cache


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestDecodeReference(unittest.TestCase):
    def _check_rt(self, prog, inputs, out):
        xs = tuple(_to_np(x).copy() for x in inputs)
        snaps = tuple(a.copy() for a in xs)
        outs = out if isinstance(out, tuple) else (out,)
        raw = tuple(t.detach().numpy().tobytes() for t in outs)
        blob = prog.to_bytes()
        ld = velta.load(blob)
        self.assertEqual(ld.to_bytes(), blob)
        runners = (
            ("run_numpy", prog.run_numpy),
            ("simulate", prog.simulate),
            ("load", ld),
        )
        for name, fn in runners:
            res = fn(*xs)
            arrs = res if isinstance(res, tuple) else (res,)
            self.assertEqual(tuple(a.tobytes() for a in arrs), raw, name)
            for got, want in zip(xs, snaps, strict=True):
                self.assertEqual(got.tobytes(), want.tobytes(), f"{name} mutated input")

    def test_update_alone_accounting_and_purity(self):
        r = np.random.default_rng(11)
        # cache (1,2,8,4)=256 B, pos (1,3) i32=12 B, src (1,2,3,4)=96 B.
        # positions[0] drops the size-1 batch axis at zero cost (view/unwrap).
        # In-place: out 0 aliases in 0 -> peak=256+12+96=364 B; moved=12+96+96=204 B.
        cache = _t(r.standard_normal((1, 2, 8, 4)))
        pos, src = _i([[5, 1, 3]]), _t(r.standard_normal((1, 2, 3, 4)))
        c1, p1, s1 = (
            _t(r.standard_normal((1, 6, 4))),
            _i([[4, 0]]),
            _t(r.standard_normal((1, 2, 4))),
        )
        cases = (
            ("dim2", 2, cache, pos, src, (0, 0, 364, 204)),
            ("neg_dim", -2, cache, pos, src, (0, 0, 364, 204)),
            ("dim1", 1, c1, p1, s1, (0, 0, 136, 72)),  # 96+8+32=136; 8+32+32=72
        )
        for name, dim, c_t, p_t, s_t, stats in cases:
            with self.subTest(case=name):
                m = _Update(dim=dim).eval()
                prog = velta.compile(m, (c_t, p_t, s_t))
                c_snap = c_t.clone()
                out, exp = prog(c_t, p_t, s_t), m(c_t, p_t, s_t)
                self.assertIsInstance(out, torch.Tensor)  # single output unchanged
                self.assertEqual(out.numpy().tobytes(), exp.numpy().tobytes())
                self.assertTrue(torch.equal(c_t, c_snap))
                self.assertFalse(torch.equal(out, c_snap))
                self._check_rt(prog, (c_t, p_t, s_t), out)
                self.assertEqual(_stats(prog), stats)
                self.assertEqual(prog.aliases, {0: 0})
        # Non-in-place update (old cache also read by add): aliases empty, full copy.
        # peak = 256+12+96+256 = 620 B; moved = (256+12+96+256) + (256*3) = 1,388 B.
        m_cp = _Update(dim=2, keep_old=True).eval()
        p_cp = velta.compile(m_cp, (cache, pos, src))
        torch.testing.assert_close(
            p_cp(cache, pos, src), m_cp(cache, pos, src), rtol=0, atol=0
        )
        self.assertEqual(p_cp.aliases, {})
        self.assertEqual(_stats(p_cp), (0, 0, 620, 1388))
        # bf16-int8 update: cache 128 B, pos 12 B, src 48 B -> peak 188, moved 108.
        cq = _t(np.arange(-32, 32).reshape(1, 2, 8, 4))
        sq = _t(np.arange(24).reshape(1, 2, 3, 4))
        p_q = velta.compile(_Update(2).eval(), (cq, pos, sq), arithmetic="bf16-int8")
        self.assertEqual(
            p_q(cq, pos, sq).numpy().tobytes(),
            _Update(2).eval()(cq, pos, sq).numpy().tobytes(),
        )
        self.assertEqual(_stats(p_q), (0, 0, 188, 108))

    def test_update_runtime_errors(self):
        cache, src = torch.zeros(1, 2, 8, 4), torch.ones(1, 2, 3, 4)
        prog = velta.compile(_Update(dim=2).eval(), (cache, _i([[0, 1, 2]]), src))
        c_np, s_np = _to_np(cache), _to_np(src)
        bads = (("dup", [[2, 5, 2]]), ("oob_hi", [[0, 8, 1]]), ("neg", [[0, -1, 1]]))
        for name, bad in bads:
            bt, bn = _i(bad), np.array(bad, dtype=np.int32)
            for fn in (prog, prog.run_numpy, prog.simulate):
                with self.subTest(case=name, fn=getattr(fn, "__name__", "program")):
                    with self.assertRaises((ValueError, IndexError)):
                        fn(cache, bt, src) if fn is prog else fn(c_np, bn, s_np)
        with self.assertRaises((ValueError, OverflowError)):
            prog(cache, _i([[0, 2**31, 1]]), src)

    def test_compare_le_alone(self):
        # i32 (1,1,4)=16 B <= (1,3,1)=12 B -> bool (1,3,4)=12 B; peak=40, moved=40.
        a, b = _i([[[-5, 0, 2, 7]]]), _i([[[-5], [1], [2]]])
        m = _CompareLE().eval()
        prog = velta.compile(m, (a, b))
        out, exp = prog(a, b), m(a, b)
        self.assertEqual(out.dtype, torch.bool)
        self.assertTrue(torch.equal(out, exp))
        self.assertEqual(prog.run_numpy(_to_np(a), _to_np(b)).dtype, np.bool_)
        self._check_rt(prog, (a, b), out)
        self.assertEqual(_stats(prog), (0, 0, 40, 40))
        self.assertEqual(prog.aliases, {})
        # Frozen slots param (1,1,1,6)=24 B <= pos (1,2)=8 B -> bool (1,1,2,6)=12 B.
        # peak = 8 + 12 = 20 B; moved = 24 + 8 + 12 = 44 B.
        pos, ms = _i([[0, 3]]), _SlotsLE(6).eval()
        for arith in ("float32", "bf16-int8"):
            with self.subTest(arithmetic=arith):
                ps = velta.compile(ms, (pos,), arithmetic=arith)
                os_, es_ = ps(pos), ms(pos)
                self.assertTrue(torch.equal(os_, es_))
                self._check_rt(ps, (pos,), os_)
                self.assertEqual(_stats(ps), (0, 24, 20, 44))

    def test_masked_attention_nan_slots_and_fully_masked_row(self):
        r = np.random.default_rng(19)
        # GQA H=4, Hkv=2, T=3, S=6, D=4: q=192, k=192, v=192, lhs=24, rhs=12, mask=18, out=192.
        # peak = max(630, 786) = 786 B; moved = 54(cmp) + 786(attn) = 840 B; MACs = 576.
        q = _t(r.standard_normal((1, 4, 3, 4)))
        k, v = _t(r.standard_normal((1, 2, 6, 4))), _t(r.standard_normal((1, 2, 6, 4)))
        lhs, rhs = _i([[[[0, 1, 2, 3, 4, 5]]]]), _i([[[[0], [1], [2]]]])
        m = _MaskedSDPA(enable_gqa=True).eval()
        prog = velta.compile(m, (q, k, v, lhs, rhs))
        out, ref = prog(q, k, v, lhs, rhs), m(q, k, v, lhs, rhs)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        self._check_rt(prog, (q, k, v, lhs, rhs), out)
        self.assertEqual(_stats(prog), (576, 0, 786, 840))
        # Non-finite masked slots propagate through the attention products.
        k_bad, v_bad = k.clone(), v.clone()
        for slot, val in ((3, float("nan")), (4, float("inf")), (5, float("-inf"))):
            k_bad[:, :, slot, :], v_bad[:, :, slot, :] = val, -val
        out_bad = prog(q, k_bad, v_bad, lhs, rhs)
        torch.testing.assert_close(
            out_bad, m(q, k_bad, v_bad, lhs, rhs), equal_nan=True
        )
        self._check_rt(prog, (q, k_bad, v_bad, lhs, rhs), out_bad)
        # Row 1 has no visible keys. With finite K and V its output is zero.
        rhs = _i([[[[0], [-1], [2]]]])
        out_all = prog(q, k, v, lhs, rhs)
        self.assertEqual(torch.count_nonzero(out_all[:, :, 1, :]).item(), 0)
        torch.testing.assert_close(out_all, m(q, k, v, lhs, rhs), rtol=1e-5, atol=1e-5)

    def test_cached_llama_prefill_and_decode_steps(self):
        # V=32, D=16, H=4, Hkv=2, dh=4, M=24, L=8:
        # Params: tok_emb(tied) 512 + cos/sin 64 + slots 8 + 3*RMSNorm 48 + q/k/v/o 768
        #   + SwiGLU 1,152 = 2,552 * 4 = 10,208 B.
        # MACs T=3: qkvo 2,304 + attn 768 + SwiGLU 3,456 + head 1,536 = 8,064 (T=1: 2,688).
        model = _TinyCachedLlama(cap=8, seed=41)
        prompt, pos0 = _i([[3, 17, 5]]), _i([[0, 1, 2]])
        kc0, vc0 = torch.zeros(1, 2, 8, 4), torch.zeros(1, 2, 8, 4)
        prefill = velta.compile(model, (prompt, pos0, kc0, vc0))
        decode = prefill.with_shape((1, 1), (1, 1), (1, 2, 8, 4), (1, 2, 8, 4))
        self.assertEqual(
            prefill.output_shapes, ((1, 3, 32), (1, 2, 8, 4), (1, 2, 8, 4))
        )
        self.assertEqual(decode.output_shapes, ((1, 1, 32), (1, 2, 8, 4), (1, 2, 8, 4)))
        with self.assertRaises((ValueError, AttributeError)):
            _ = prefill.output_shape
        self.assertEqual(prefill.aliases, {1: 2, 2: 3})
        self.assertEqual(decode.aliases, {1: 2, 2: 3})
        self.assertEqual(
            (prefill.macs, decode.macs, prefill.parameter_bytes), (8_064, 2_688, 10_208)
        )
        # Prefill T=3 with zero-cache and NaN-cache vs eager PyTorch.
        kc_nan = torch.full((1, 2, 8, 4), float("nan"))
        ref_l, ref_k, ref_v = model(prompt, pos0, kc0.clone(), vc0.clone())
        v_l, v_k, v_v = prefill(prompt, pos0, kc0, vc0)
        n_l, n_k, n_v = prefill(prompt, pos0, kc_nan, kc_nan.clone())
        self.assertTrue(torch.equal(kc0, torch.zeros_like(kc0)))
        ref_nan = model(prompt, pos0, kc_nan, kc_nan.clone())
        torch.testing.assert_close((n_l, n_k, n_v), ref_nan, equal_nan=True)
        torch.testing.assert_close(v_l, ref_l, rtol=1e-5, atol=1e-5)
        self.assertEqual(v_l.argmax(-1).tolist(), ref_l.argmax(-1).tolist())
        self._check_rt(prefill, (prompt, pos0, kc0, vc0), (v_l, v_k, v_v))
        # 3 greedy decode steps via with_shape (positions 3, 4, 5).
        tok = v_l[:, -1:, :].argmax(-1)
        for step_pos in (3, 4, 5):
            p_t, vk_in, vv_in = _i([[step_pos]]), v_k, v_v
            vk_snap, vv_snap = vk_in.clone(), vv_in.clone()
            ref_l, ref_k, ref_v = model(tok, p_t, ref_k, ref_v)
            v_l, v_k, v_v = decode(tok, p_t, vk_in, vv_in)
            n_l, n_k, n_v = decode(tok, p_t, n_k, n_v)
            self.assertTrue(torch.equal(vk_in, vk_snap) and torch.equal(vv_in, vv_snap))
            ref_nan = model(tok, p_t, *ref_nan[1:])
            torch.testing.assert_close((n_l, n_k, n_v), ref_nan, equal_nan=True)
            torch.testing.assert_close(v_l, ref_l, rtol=1e-5, atol=1e-5)
            self.assertEqual(v_l.argmax(-1).tolist(), ref_l.argmax(-1).tolist())
            if step_pos == 3:
                self._check_rt(decode, (tok, p_t, vk_in, vv_in), (v_l, v_k, v_v))
            tok = v_l.argmax(-1)

    def test_hand_derived_decode_step_bytes_moved(self):
        # Small decode config (V=16, D=8, H=4, Hkv=2, dh=2, T=1, no RoPE slices/MLP):
        #   gather(1 row):     32(w) + 4(ids) + 32(x)                   =   68 B
        #   norm1(RMSNorm 8):  32(w) + 32 + 32                          =   96 B
        #   q/k/v_proj:        320 + 176 + 176                          =  672 B
        #   3x reshape:          0; 3x permute(q,k,v): 64 + 32 + 32     =  128 B
        #   2x update(in-plc): 2 * (4(pos) + 16(row) + 16(write))       =   72 B
        #   compare(le):       4*L(slots) + 4(pos) + 1*L(mask)          = 5*L + 4
        #   attention:         32(q) + 32*L(k,v) + 1*L(mask) + 32(a)    = 33*L + 64
        #   permute(a) 64 + o_proj 320 + add 96 + norm_f 96 + head 608  = 1,184 B
        # Total = 2,220 + 5*L + 4 + 33*L + 64 = 2,288 + 38*L:
        #   L=8 -> 2,592 B (macs=448, params=1,376 B); L=16 -> 2,896 B (576, 1,408 B).
        for cap, macs, p_b, moved in ((8, 448, 1_376, 2_592), (16, 576, 1_408, 2_896)):
            with self.subTest(L=cap):
                m = _TinyCachedLlama(16, 8, 4, 2, mlp=0, cap=cap, rope=False, seed=47)
                c = torch.zeros(1, 2, cap, 2)
                prog = velta.compile(m, (_i([[5]]), _i([[2]]), c, c.clone()))
                self.assertEqual((prog.macs, prog.parameter_bytes), (macs, p_b))
                self.assertEqual(prog.bytes_moved, moved)
                self.assertEqual(prog.aliases, {1: 2, 2: 3})
