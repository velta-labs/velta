"""Independent scalar reference and exhaustive tests for arithmetic='bf16-int8'."""

import math
import unittest
from decimal import ROUND_HALF_EVEN as RHE
from decimal import Decimal, localcontext
from functools import lru_cache, reduce
from importlib.util import find_spec

import numpy as np

import velta

has_torch = find_spec("torch") is not None
if has_torch:
    import torch
    from torch import nn
    from torch.nn import functional as F

F32, U32, U16 = np.float32, np.uint32, np.uint16
NAN16, NAN32 = 0x7FC0, 0x7FC00000
Z0, NINF, INF = F32(0.0), F32(-math.inf), math.inf
QUIET = np.errstate(all="ignore")
PI90 = Decimal(
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348"
)


def u32(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, F32).view(U32)


def f32_u32(u: int) -> np.float32:
    return U32(u & 0xFFFFFFFF).view(F32)


def bf16_u16(u: int) -> int:
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return NAN16
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def bf16(x) -> np.float32:
    return f32_u32(bf16_u16(int(F32(x).view(U32))) << 16)


def bf16_arr(arr, *, round_in: bool = True) -> np.ndarray:
    a = np.asarray(arr, F32)
    if not round_in:
        return a
    flat = a.reshape(-1).view(U32)
    out = np.fromiter((bf16_u16(int(u)) << 16 for u in flat), U32, a.size)
    return out.view(F32).reshape(a.shape)


def sum_fp32(xs) -> np.float32:
    return reduce(np.add, xs, Z0)


def dot_fp32(xs, ys) -> np.float32:
    return sum_fp32(map(np.multiply, xs, ys))


@QUIET
def quant_r12(w: np.ndarray) -> tuple[list[np.float32], np.float32]:
    vals = list(map(F32, np.asarray(w, F32).flat))
    if any(not math.isfinite(float(v)) for v in vals):
        raise ValueError("Non-finite weight")
    s = np.true_divide(max((np.abs(v) for v in vals), default=Z0), F32(127.0))
    if s == Z0:
        return [Z0] * len(vals), Z0
    qs = [F32(max(-127, min(127, round(float(np.true_divide(v, s)))))) for v in vals]
    return qs, s


@lru_cache(maxsize=1)
def build_r7_tables(prec: int = 80) -> dict[str, np.ndarray]:
    with localcontext() as ctx:
        ctx.prec = prec
        pi, one, two, half = +PI90, Decimal(1), Decimal(2), Decimal("0.5")
        inv_spi, s2pi, inv_s2 = one / pi.sqrt(), (two / pi).sqrt(), one / two.sqrt()
        c_gelu, pow2 = Decimal("0.044715"), {k: two**k for k in range(-140, 135)}
        sub_min, ovf = pow2[-126], Decimal(511) * pow2[119]
        tiny, tol, cut = Decimal("1e-300"), Decimal(10) ** (-(prec - 5)), Decimal("4.5")

        def erf_s(az: Decimal) -> Decimal:
            z2, t2, term, total, n = az * az, two * az * az, az, az, 1
            while (nxt := total + (term := term * t2 / (2 * n + 1))) != total:
                total, n = nxt, n + 1
            return two * inv_spi * (-z2).exp() * total

        def erfc_cf(x: Decimal) -> Decimal:
            fv, cv, dv, k = x, x, Decimal(0), 1
            while True:
                ak = Decimal(k) / 2
                dv, cv = one / (x + ak * dv or tiny), x + ak / cv or tiny
                fv *= (delta := cv * dv)
                if delta == 1 or abs(delta - 1) < tol:
                    return (-(x * x)).exp() * inv_spi / fv
                k += 1

        def rb(y: Decimal, s: int) -> int:
            if y >= ovf:
                return (s << 15) | 0x7F80
            if y < sub_min:
                return (s << 15) | int((y * pow2[133]).to_integral_value(RHE))
            k = math.floor(math.log2(float(y)))
            k += (y >= pow2[k + 1]) - (y < pow2[k])
            n = int((y * pow2[7 - k]).to_integral_value(RHE))
            hi = (k + 127 + (n == 256)) << 7
            return (s << 15) | hi | (0 if n == 256 else n - 128)

        def sig(x: Decimal, em: Decimal) -> tuple[int, int]:
            return rb(x / (one + em), 0), rb(x * em / (one + em), 1)

        names = ("silu", "mish", "tanh", "gelu", "gelu_tanh", "exp")
        tbl = {k: np.full(65536, NAN16, U16) for k in names}
        silu, mish, tanh, gelu, gelu_t, exp = (tbl[k] for k in names)
        pos = np.arange(0x7F81, dtype=U16)
        for arr in (silu, mish, gelu, gelu_t):
            arr[:0x7F81], arr[0x8000:0xFF81] = pos, 0x8000
        tanh[:0x7F81], tanh[0x8000:0xFF81] = 0x3F80, 0xBF80
        tanh[0], tanh[0x8000] = 0, 0x8000
        exp[:0x7F81], exp[0x8000:0xFF81] = 0x7F80, 0
        exp[0] = exp[0x8000] = 0x3F80

        for v in range(1, 0x42D4):
            e, m, un = v >> 7, v & 0x7F, 0x8000 | v
            ax = Decimal(m) * pow2[-133] if e == 0 else Decimal(128 + m) * pow2[e - 134]
            if ax <= 95:
                exp[v], exp[un] = rb(ax.exp(), 0), rb((-ax).exp(), 0)
            if ax <= 10:
                e2 = (-two * ax).exp() if ax >= pow2[-5] else None
                th = v if e2 is None else rb((one - e2) / (one + e2), 0)
                tanh[v], tanh[un] = th, th | 0x8000
            if ax <= 105:
                p, n = sig(ax, (-ax).exp())
                silu[v], silu[un] = (v if ax > 20 else p), n
                # With u = e^-|x|, tanh(softplus(x)) is a ratio of positive terms.
                u = (-ax).exp()
                mish[v] = rb(ax * (1 + 2 * u) / (1 + 2 * u + 2 * u * u), 0)
                mish[un] = rb(ax * u * (u + 2) / (u * u + 2 * u + 2), 1)
            if ax <= 14:
                az = ax * inv_s2
                ef = erf_s(az) if az <= cut else erfc_cf(az)
                fp, fn = (one + ef, one - ef) if az <= cut else (two - ef, ef)
                gelu[v], gelu[un] = rb(half * ax * fp, 0), rb(half * ax * fn, 1)
            if ax <= 13:
                em = (-two * s2pi * (ax + c_gelu * ax**3)).exp()
                gelu_t[v], gelu_t[un] = sig(ax, em)
    return tbl


def _pad4(p):
    return (p[0], p[0], p[1], p[1]) if len(p) == 2 else p


@QUIET
def ref_linear(x, weight, bias=None, *, round_in: bool = True) -> np.ndarray:
    xb, w = bf16_arr(x, round_in=round_in), np.asarray(weight, F32)
    b = None if bias is None else list(map(F32, np.asarray(bias, F32)))
    q_s, x2d = [quant_r12(r) for r in w], xb.reshape(-1, w.shape[1])
    out = np.empty((x2d.shape[0], w.shape[0]), F32)
    for m, row in enumerate(x2d):
        xm = list(map(F32, row))
        for n, (q, s) in enumerate(q_s):
            v = np.multiply(dot_fp32(xm, q), s)
            out[m, n] = v if b is None else np.add(v, b[n])
    return out.reshape(*xb.shape[:-1], w.shape[0])


@QUIET
def ref_conv2d(x, w, b=None, *, stride=(1, 1), pad=(0, 0), groups=1):
    xb, w = bf16_arr(x), np.asarray(w, F32)
    (_, _, hi, wi), (co, cig, kh, kw), (sh, sw) = xb.shape, w.shape, stride
    pt, pb, pl, pr = _pad4(pad)
    ho, wo = (hi + pt + pb - kh) // sh + 1, (wi + pl + pr - kw) // sw + 1
    xp, cog, parts = np.pad(xb, ((0, 0), (0, 0), (pt, pb), (pl, pr))), co // groups, []
    for g in range(groups):
        xr, s_o = xp[0, g * cig : (g + 1) * cig], slice(g * cog, (g + 1) * cog)
        wins = [
            xr[:, r * sh : r * sh + kh, c * sw : c * sw + kw].ravel()
            for r in range(ho)
            for c in range(wo)
        ]
        wg, bg = w[s_o].reshape(cog, -1), (None if b is None else b[s_o])
        y = ref_linear(np.asarray(wins, F32), wg, bg, round_in=False)
        parts.append(y.T.reshape(1, cog, ho, wo))
    return np.concatenate(parts, axis=1)


@QUIET
def ref_gather(ids, weight) -> np.ndarray:
    w, idx = np.asarray(weight, F32), np.asarray(ids, np.int32)
    q_s = [quant_r12(r) for r in w]
    qs = [q_s[int(i)] for i in idx.flat]
    rows = [[bf16(np.multiply(v, s)) for v in q] for q, s in qs]
    return np.array(rows, F32).reshape(*idx.shape, w.shape[1])


@QUIET
def ref_ew(fn, *xs, dtype=F32) -> np.ndarray:
    bs = np.broadcast_arrays(*(bf16_arr(x) for x in xs))
    vals = [fn(*map(F32, vs)) for vs in zip(*(a.flat for a in bs))]
    return np.array(vals, dtype).reshape(bs[0].shape)


@QUIET
def ref_norm(x, *, rms=False, weight=None, bias=None, eps=1e-5) -> np.ndarray:
    xb, n = bf16_arr(x), x.shape[-1]
    w = None if weight is None else list(map(F32, np.asarray(weight, F32)))
    b = None if bias is None else list(map(F32, np.asarray(bias, F32)))
    nf, ef, x2d = F32(n), F32(eps), xb.reshape(-1, n)
    out = np.empty_like(x2d)
    for row, rdata in enumerate(x2d):
        xs = list(map(F32, rdata))
        mu = Z0 if rms else np.true_divide(sum_fp32(xs), nf)
        cs = xs if rms else [np.subtract(xi, mu) for xi in xs]
        v = np.true_divide(dot_fp32(cs, cs), nf)
        r = np.true_divide(F32(1.0), np.sqrt(np.add(v, ef)))
        for i, ci in enumerate(cs):
            val = np.multiply(ci, r)
            val = val if w is None else np.multiply(val, w[i])
            out[row, i] = val if b is None else np.add(val, b[i])
    return out.reshape(xb.shape)


@QUIET
def ref_gap(x, *, keepdim=True) -> np.ndarray:
    xb, (_, c, h, w) = bf16_arr(x), x.shape
    nf = F32(h * w)
    vals = [np.true_divide(sum_fp32(map(F32, ch.flat)), nf) for ch in xb[0]]
    return np.array(vals, F32).reshape((1, c, 1, 1) if keepdim else (1, c))


@QUIET
def ref_max_pool2d(x, ks, *, stride=None, pad=(0, 0)) -> np.ndarray:
    xb, (_, c, hi, wi) = bf16_arr(x), x.shape
    (kh, kw), (sh, sw) = ks, (ks if stride is None else stride)
    pt, pb, pl, pr = _pad4(pad)
    ho, wo = (hi + pt + pb - kh) // sh + 1, (wi + pl + pr - kw) // sw + 1
    out = np.empty((1, c, ho, wo), F32)
    for ch in range(c):
        for oh in range(ho):
            r0, r1 = max(0, oh * sh - pt), min(hi, oh * sh - pt + kh)
            for ow in range(wo):
                c0, c1 = max(0, ow * sw - pl), min(wi, ow * sw - pl + kw)
                vs = list(map(F32, xb[0, ch, r0:r1, c0:c1].ravel()))
                has_nan = any(math.isnan(float(v)) for v in vs)
                out[0, ch, oh, ow] = f32_u32(NAN32) if has_nan else bf16(max(vs))
    return out


@QUIET
def ref_attention(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    qb, kb, vb = bf16_arr(q), bf16_arr(k), bf16_arr(v)
    (_, hq, tl, dk), (_, hkv, sl, _), dv = qb.shape, kb.shape, vb.shape[3]
    c = F32(scale if scale is not None else 1.0 / math.sqrt(dk))
    ma = None
    if attn_mask is not None:
        ma = np.broadcast_to(np.asarray(attn_mask, np.bool_), (1, hq, tl, sl))
    etbl, out = build_r7_tables()["exp"], np.empty((1, hq, tl, dv), F32)
    for h in range(hq):
        kh = (h * hkv) // hq
        kr = [list(map(F32, kb[0, kh, j])) for j in range(sl)]
        vc = [[F32(vb[0, kh, j, d]) for j in range(sl)] for d in range(dv)]
        for i in range(tl):
            qi, ts = list(map(F32, qb[0, h, i])), []
            for j in range(sl):
                tj = np.multiply(dot_fp32(qi, kr[j]), c)
                mk = (is_causal and j > i) or (ma is not None and not ma[0, h, i, j])
                ts.append(np.add(tj, NINF) if mk else tj)
            m = f32_u32(NAN32) if any(math.isnan(float(t)) for t in ts) else max(ts)
            if not math.isnan(float(m)) and m == NINF:
                out[0, h, i, :] = Z0
                continue
            ds = [bf16_u16(int(np.subtract(t, m).view(U32))) for t in ts]
            es = [f32_u32(int(etbl[d]) << 16) for d in ds]
            iz = np.true_divide(F32(1.0), sum_fp32(es))
            out[0, h, i] = [np.multiply(dot_fp32(es, col), iz) for col in vc]
    return out


SUB, SNAN, NNAN = f32_u32(0x00010000), f32_u32(0x7F800001), f32_u32(0xFFC00001)
P24, P25, P26 = 2.0**24, 2.0**25, 2.0**26


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestBf16Int8Reference(unittest.TestCase):
    def _fn(self, fn):
        n = fn.__code__.co_argcount - len(fn.__defaults__ or ())
        ns = {"fn": fn, "__name__": __name__}
        args = ", ".join(f"x{i}" for i in range(n))
        exec(f"def forward(self, {args}): return fn({args})", ns)
        return type("_Fn", (nn.Module,), {"forward": ns["forward"]})()

    def _layer(self, mod, w=None, b=None):
        mod.requires_grad_(False)
        if w is not None:
            mod.weight.copy_(torch.from_numpy(w))
        if b is not None:
            mod.bias.copy_(torch.from_numpy(b))
        return nn.Sequential(mod)

    def _f32(self, x, shape=None) -> np.ndarray:
        return np.asarray(x, F32).reshape(shape) if shape else np.asarray(x, F32)

    def _rn(self, rng, shape, scale=1.0) -> np.ndarray:
        return rng.standard_normal(shape).astype(F32) * scale

    def _mask(self, s: str) -> np.ndarray:
        return np.array([[[[c == "1" for c in r] for r in s.split("/")]]], np.bool_)

    def _check(self, model, xs, expected: np.ndarray):
        xs_pt = tuple(torch.from_numpy(x.copy()) for x in xs)
        prog = velta.compile(model, xs_pt, arithmetic="bf16-int8")
        raw = prog.to_bytes()
        ld = velta.load(raw)
        self.assertEqual(ld.to_bytes(), raw)
        outs = [prog.run_numpy(*xs), prog(*xs_pt).detach().numpy(), prog.simulate(*xs)]
        outs += [ld(*xs), ld.simulate(*xs)]
        key = (lambda a: a) if expected.dtype == np.bool_ else u32
        if expected.dtype == F32:
            expected = np.where(np.isnan(expected), f32_u32(NAN32), expected)
        for out in outs:
            self.assertEqual(out.dtype, expected.dtype)
            np.testing.assert_array_equal(key(out), key(expected))

    def _chk_attn(self, q, k, v, mask=None, exp=None, **kw):
        xs = (q, k, v) if mask is None else (q, k, v, mask)
        if exp is None:
            rkw = {a: b for a, b in kw.items() if a != "enable_gqa"}
            exp = ref_attention(q, k, v, attn_mask=mask, **rkw)
        sdpa = F.scaled_dot_product_attention
        if mask is not None:
            mod = self._fn(lambda q, k, v, m: sdpa(q, k, v, m, **kw))
        else:
            mod = self._fn(lambda q, k, v: sdpa(q, k, v, **kw))
        self._check(mod, xs, exp)

    def test_t2_unary_all_65536(self):
        x = (np.arange(65536, dtype=U32) << 16).view(F32).reshape(1, 65536)
        tbl = build_r7_tables()
        for k in ("silu", "gelu", "gelu_tanh"):
            got = [int(tbl[k][u]) for u in (0x0001, 0x0005, 0x8001, 0x8003)]
            self.assertEqual(got, [0x0001, 0x0003, 0x8000, 0x8001], k)
        ok = np.array_equal(tbl["tanh"][0x8000:0xFF81], tbl["tanh"][:0x7F81] ^ 0x8000)
        self.assertTrue(ok)
        mods = {"silu": nn.SiLU(), "mish": nn.Mish(), "tanh": nn.Tanh()}
        mods["gelu"] = nn.GELU()
        mods["gelu_tanh"] = nn.GELU(approximate="tanh")
        for name, mod in mods.items():
            exp = (tbl[name].astype(U32) << 16).view(F32).reshape(1, 65536)
            self._check(nn.Sequential(mod), (x,), exp)

    def test_t2_exp_via_attention(self):
        u16s = np.r_[U32(0), np.arange(0x8000, 0xFF80, dtype=U32)]
        q = (u16s << 16).view(F32).reshape(1, 1, -1, 1)
        k = self._f32([0, 1], (1, 1, 2, 1))
        v = self._f32([[0, 0, 1, 1], [1, 1.375, -1, -2]], (1, 1, 2, 4))
        idx = np.where(u16s == 0x8000, 0, u16s)
        e1 = (build_r7_tables()["exp"][idx].astype(U32) << 16).view(F32)
        with QUIET:
            iz = np.true_divide(F32(1.0), np.add(F32(1.0), e1))
            od = np.add(v[0, 0, 0], np.multiply(e1[:, None], v[0, 0, 1]))
            exp = np.multiply(od, iz[:, None]).reshape(1, 1, -1, 4)
        self._chk_attn(q, k, v, exp=exp, scale=1.0)
        qs = self._f32([1, -1, math.nan], (1, 1, 3, 1))
        ks, vs = self._f32([1, -1], (1, 1, 2, 1)), self._f32([2, 4], (1, 1, 2, 1))
        self._chk_attn(qs, ks, vs, self._mask("10/11/11"), scale=1.0)
        self._chk_attn(self._f32([1], (1, 1, 1, 1)), ks, vs, scale=0.0)

    def test_entry_movement_frozen_and_cache(self):
        hexs = (
            "00000000 80000000 3F808000 3F818000 3F808001 3F807FFF 7F7F7FFF "
            "7F7F8000 FF7F8000 00008000 00008001 00018000 80008001 007FFFFF "
            "7F800000 FF800000 7F800001 7FFFFFFF FFC01234 3F800000"
        )
        raw = np.array([int(h, 16) for h in hexs.split()], U32)
        x = raw.view(F32).reshape(1, 2, 10)

        def mv(t):
            p = t.permute(0, 2, 1)
            return torch.cat([p[:, :5], p[:, 5:]], 1).reshape(1, 20)

        self._check(self._fn(mv), (x,), bf16_arr(x).transpose(0, 2, 1).reshape(1, 20))
        fh = [0x3F808000, 0x3F818000, 0x00008001, 0x7F7F8000]
        frozen = np.array(fh, U32).view(F32).reshape(1, 4)

        class AddFrozen(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("b", torch.from_numpy(frozen.copy()))

            def forward(self, t):
                return t + self.b

        x2 = np.zeros((1, 4), F32)
        exp_f = ref_ew(np.add, x2, frozen)
        self._check(AddFrozen(), (x2,), exp_f)
        cache, idx = np.zeros((1, 4, 2), F32), np.array([2, 0], np.int32)
        rows = self._f32([1, -0.0, f32_u32(0x00008001), SNAN], (1, 2, 2))
        ec, er = bf16_arr(cache).copy(), bf16_arr(rows)
        ec[:, 2, :], ec[:, 0, :] = er[:, 0, :], er[:, 1, :]
        upd = self._fn(lambda c, i, r: c.index_copy(1, i, r))
        self._check(upd, (cache, idx, rows), ec)

    def test_linear(self):
        rng, f, ln = np.random.default_rng(101), self._f32, nn.Linear
        for xs, oc in (((1, 13), 9), ((1, 4, 11), 7)):
            for ub in (True, False):
                w = self._rn(rng, (oc, xs[-1]), 0.75)
                b = self._rn(rng, oc, 0.5) if ub else None
                x = self._rn(rng, xs, 1.5)
                mod = self._layer(ln(xs[-1], oc, bias=ub), w, b)
                self._check(mod, (x,), ref_linear(x, w, b))
        w5, w4 = f([[1, 1, 1, 1, 127]]), np.ones((1, 4), F32)
        w64 = np.ones((1, 64), F32)
        w64[0, 1] = 127.0
        so = [(w5, [1, P24, 1, -P24, 0]), (w5, [P25, 1, -P25, 1, 0])]
        so += [(w4, [1, P25, 1, -P25]), (w4, [P26, 1, -P26, 1])]
        for w, v in so:
            x, mod = f([v]), self._layer(ln(w.shape[1], 1, bias=False), w)
            self._check(mod, (x,), ref_linear(x, w))
        m64 = self._layer(ln(64, 1, bias=False), w64)
        for pos in ({0: 1, 31: P24, 32: 1, 63: -P24}, {0: P24, 32: 1, 33: 1, 63: -P24}):
            x = np.zeros((1, 64), F32)
            for k, val in pos.items():
                x[0, k] = val
            self._check(m64, (x,), ref_linear(x, w64))
        wz = f([[1, 1, 1, 1], [-1, -1, -1, -1]])
        wm, bm = f([[127, 0, 1], [0, 0, 0], [0, 0, 0]]), f([0, 0, -2.5])
        adv = [
            (wz, None, np.full((1, 4), -0.0, F32)),
            (wz, None, np.zeros((1, 4), F32)),
            (f([[127, -127]]), None, f([[2.0**121, 2.0**122]])),
            (f([[1]]), f([-1]), f([[1]])),
            (wm, bm, f([[0, 3, SUB]])),
            (wm, bm, f([[1, INF, 0]])),
            (wm, bm, f([[f32_u32(0xFFC12345), 1, 0]])),
        ]
        for w, b, x in adv:
            mod = self._layer(ln(w.shape[1], w.shape[0], bias=b is not None), w, b)
            self._check(mod, (x,), ref_linear(x, w, b))

    def test_conv2d(self):
        rng, f = np.random.default_rng(202), self._f32
        x = self._rn(rng, (1, 4, 6, 7), 1.2)
        c1 = nn.Conv2d(4, 6, 3, stride=(2, 1), padding=(1, 2), groups=2)
        c2 = nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=4, bias=False)
        c3 = nn.Conv2d(4, 3, 2, padding="same")
        specs = [(c1, (2, 1), (1, 1, 2, 2), 2), (c2, (2, 2), (1, 1), 4)]
        specs += [(c3, (1, 1), (0, 1, 0, 1), 1)]
        for conv, st, pad, grp in specs:
            w = self._rn(rng, conv.weight.shape, 0.6)
            b = self._rn(rng, conv.bias.shape, 0.4) if conv.bias is not None else None
            exp = ref_conv2d(x, w, b, stride=st, pad=pad, groups=grp)
            self._check(self._layer(conv, w, b), (x,), exp)
        w_so = f([1, 1, 1, 1, 0, 0, 0, 0], (2, 2, 2, 1))
        m_so = self._layer(nn.Conv2d(2, 2, (2, 1), bias=False), w_so)
        for vals in ([1, P25, 1, -P25], [P25, 1, -P25, 1]):
            xi = f(vals, (1, 2, 2, 1))
            self._check(m_so, (xi,), ref_conv2d(xi, w_so))
        wp, xp = f([1, 0, 0, 0], (1, 1, 2, 2)), f([INF], (1, 1, 1, 1))
        mod_p = self._layer(nn.Conv2d(1, 1, 2, padding=1, bias=False), wp)
        self._check(mod_p, (xp,), ref_conv2d(xp, wp, pad=(1, 1)))

    def test_norms(self):
        f, LN, RN = self._f32, nn.LayerNorm, nn.RMSNorm
        r1, r2 = [1, P24, 1, -P24], [P24, 1, -P24, 1]
        ln_a = f([r1, r2, [SUB, -SUB, SUB, -SUB], [1, SNAN, 2, 3]], (1, 4, 4))
        s2, s3 = [SUB, -SUB, 2 * SUB, -2 * SUB], [1, 4096, 1, -4096]
        rn_a = f([[-0.0, 0, -0.0, 0], s2, s3, [1, NNAN, 2, 3]], (1, 4, 4))
        ln_ls = [(LN(8), 1e-5), (LN(8, bias=False), 1e-5)]
        ln_ls += [(LN(8, elementwise_affine=False), 1e-5)]
        rn_ls = [(RN(8, eps=1e-5), 1e-5)]
        rn_ls += [(RN(8, eps=1e-6, elementwise_affine=False), 1e-6)]
        cfgs = ((303, False, ln_ls, ln_a), (404, True, rn_ls, rn_a))
        for seed, rms, layers, x_adv in cfgs:
            rng = np.random.default_rng(seed)
            x, u = self._rn(rng, (1, 3, 8), 2.0), rng.uniform
            for layer, eps in layers:
                lb = getattr(layer, "bias", None)
                w = u(0.5, 1.5, 8).astype(F32) if layer.weight is not None else None
                b = u(-0.5, 0.5, 8).astype(F32) if lb is not None else None
                exp = ref_norm(x, rms=rms, weight=w, bias=b, eps=eps)
                self._check(self._layer(layer, w, b), (x,), exp)
            cls = RN if rms else LN
            adv = self._layer(cls(4, eps=1e-5, elementwise_affine=False))
            self._check(adv, (x_adv,), ref_norm(x_adv, rms=rms, eps=1e-5))

    def test_elementwise_ops(self):
        rng, f, six = np.random.default_rng(505), self._f32, F32(6.0)
        ar, br = self._rn(rng, (1, 3, 4), 3.0), self._rn(rng, (1, 1, 4), 3.0)
        aa = f([-0.0, 0, SUB, INF, 2.0**127, SNAN], (1, 6, 1))
        ba = f([-0.0, 0, -SUB, 0, 2.0**127, -2], (1, 1, 6))
        bops = ((lambda x, y: x + y, np.add), (lambda x, y: x * y, np.multiply))
        for a, b in ((ar, br), (aa, ba)):
            for m, op in bops:
                exp = ref_ew(op, a, b)
                self._check(self._fn(m), (a, b), exp)
        exp_le = ref_ew(lambda x, y: bool(x <= y), aa, ba, dtype=np.bool_)
        self._check(self._fn(lambda x, y: x <= y), (aa, ba), exp_le)
        u1 = [-INF, -7, -SUB, -0.0, 0, SUB]
        u2 = [3.25, 6, 6.5, INF, SNAN, f32_u32(0xFFC12345)]
        xu = f(u1 + u2, (1, 12))
        e_neg = ref_ew(np.negative, xu)
        e_relu = ref_ew(lambda v: Z0 if v < Z0 else bf16(v), xu)
        e_r6 = ref_ew(lambda v: Z0 if v < Z0 else (six if v > six else bf16(v)), xu)
        self._check(self._fn(lambda x: -x), (xu,), e_neg)
        self._check(nn.Sequential(nn.ReLU()), (xu,), e_relu)
        self._check(nn.Sequential(nn.ReLU6()), (xu,), e_r6)

    def test_pooling(self):
        f, seq = self._f32, nn.Sequential
        xg = self._rn(np.random.default_rng(606), (1, 4, 5, 6), 2.0)
        gap = seq(nn.AdaptiveAvgPool2d(1))
        self._check(gap, (xg,), ref_gap(xg, keepdim=True))
        mean2d = self._fn(lambda x: x.mean((2, 3)))
        # Dropping the spatial axes ends the plan with a BF16 reshape.
        self._check(mean2d, (xg,), bf16_arr(ref_gap(xg, keepdim=False)))
        r1, r2 = [1, P24, 1, -P24], [P24, 1, -P24, 1]
        xga = f([r1, r2, [-0.0] * 4, [4 * SUB, 0, 0, 0], [1, SNAN, 2, 3]], (1, 5, 2, 2))
        self._check(gap, (xga,), ref_gap(xga, keepdim=True))
        xm = self._rn(np.random.default_rng(707), (1, 3, 5, 6), 2.0)
        mp1 = seq(nn.MaxPool2d((3, 2), (2, 1), (1, 1)))
        self._check(mp1, (xm,), ref_max_pool2d(xm, (3, 2), stride=(2, 1), pad=(1, 1)))
        t0, t1 = [-0.0, 0, -1, -2], [0, -0.0, -1, -2]
        t2, t3 = [-1, -0.0, 0, -2], [-1, 0, -0.0, -2]
        t4 = [[INF, 1, 2, NNAN], [-INF] * 4, [-SUB, SUB, -1, -2]]
        xma = f([t0, t1, t2, t3] + t4, (1, 7, 2, 2))
        self._check(seq(nn.MaxPool2d(2)), (xma,), ref_max_pool2d(xma, (2, 2)))
        xn = f([-INF, -5, -10, -INF], (1, 1, 2, 2))
        mp3 = seq(nn.MaxPool2d(3, 1, 1))
        self._check(mp3, (xn,), ref_max_pool2d(xn, (3, 3), stride=(1, 1), pad=(1, 1)))

    def test_embedding_and_tied_head(self):
        vocab, dim = 7, 5
        w = self._rn(np.random.default_rng(808), (vocab, dim), 0.8)
        w[3], w[5] = 0.0, self._f32([SUB, 0.0, -f32_u32(0x00020000), 0.0, 0.0])
        ids = np.array([[5, 3, 0, 6, 3, 2]], np.int32)
        gathered = ref_gather(ids, w)
        emb = nn.Embedding(vocab, dim).requires_grad_(False)
        emb.weight.copy_(torch.from_numpy(w))
        self._check(nn.Sequential(emb), (ids,), gathered)
        head = nn.Linear(dim, vocab, bias=False).requires_grad_(False)
        head.weight = emb.weight
        exp = ref_linear(gathered, w, round_in=False)
        self._check(nn.Sequential(emb, head), (ids,), exp)

    def test_attention_variants(self):
        rng = np.random.default_rng(909)
        qc, kc = self._rn(rng, (1, 3, 5, 7)), self._rn(rng, (1, 3, 5, 7))
        vc = self._rn(rng, (1, 3, 5, 6))
        self._chk_attn(qc, kc, vc, is_causal=True)
        qm, km = self._rn(rng, (1, 2, 4, 5)), self._rn(rng, (1, 2, 6, 5))
        vm = -np.abs(self._rn(rng, (1, 2, 6, 4))) - 1.0
        self._chk_attn(qm, km, vm, self._mask("101010/000000/011101/111111"))
        qg, kg = self._rn(rng, (1, 6, 4, 5)), self._rn(rng, (1, 2, 4, 5))
        vg = self._rn(rng, (1, 2, 4, 3))
        self._chk_attn(qg, kg, vg, is_causal=True, enable_gqa=True)
        self._chk_attn(qg, kg, vg, self._mask("1100/0000/1010/1111"), enable_gqa=True)
        for sc in (0.5, 0.0, -0.25):
            self._chk_attn(qc, kc, vc, scale=sc)

    def test_attention_adversarial(self):
        f = self._f32
        q0, qe = np.zeros((1, 1, 1, 1), F32), f([1, 1], (1, 1, 2, 1))
        ve = f([-0.0, SUB, -0.0, SUB], (1, 1, 2, 2))
        q_so = f([[1, P24, 1, -P24], [P24, 1, -P24, 1]], (1, 1, 2, 4))
        k_so = f([[1, 1, 1, 1], [0, 0, 0, 0]], (1, 1, 2, 4))
        v_pv = f([[1, P24], [P24, 1], [1, -P24], [-P24, 1]], (1, 1, 4, 2))
        q_fm = f([2.0**64, 2.0**64], (1, 1, 1, 2))
        k_fm = f([[-(2.0**63), 2.0**64], [0, 0]], (1, 1, 2, 2))
        v10, v_npv = f([1, 0], (1, 1, 2, 1)), f([2.0**127, 2.0**127, 0], (1, 1, 3, 1))
        v_7 = f([510, 510, 510, 510, 255, 120, 0], (1, 1, 7, 1))
        cases = [
            (q_so, k_so, v10, None),
            (q0, np.zeros((1, 1, 4, 1), F32), v_pv, None),
            (q_fm, k_fm, v10, None),
            (q0, np.zeros((1, 1, 3, 1), F32), v_npv, None),
            (q0, np.zeros((1, 1, 7, 1), F32), v_7, None),
            (qe, f([0, INF], (1, 1, 2, 1)), ve, self._mask("10/10")),
            (qe, np.zeros((1, 1, 2, 1), F32), ve, None),
        ]
        for q, k, v, m in cases:
            self._chk_attn(q, k, v, m, scale=1.0)

    def test_rejects_nonfinite_weights(self):
        f, z = self._f32, torch.zeros
        ok = self._layer(nn.Linear(2, 2, bias=False), np.ones((2, 2), F32))
        velta.compile(ok, (z(1, 2),), arithmetic="bf16-int8")
        z1, z2, z3 = z(1, 2), z(1, 1, 2, 2), z(1, 2, dtype=torch.int32)
        for bad in (INF, -INF, math.nan):
            m1 = self._layer(nn.Linear(2, 2, bias=False), f([[1, bad], [1, 1]]))
            m2 = self._layer(nn.Conv2d(1, 1, 1, bias=False), f([bad], (1, 1, 1, 1)))
            m3 = self._layer(nn.Embedding(2, 2), f([[1, 1], [bad, 1]]))
            for mod, inp in ((m1, z1), (m2, z2), (m3, z3)):
                with self.assertRaises(ValueError):
                    velta.compile(mod, (inp,), arithmetic="bf16-int8")
