"""Independent reference tests for in-place elementwise buffer reuse."""

import unittest
from importlib.util import find_spec

import numpy as np

import velta

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import torch.nn as nn


def _dyadic(shape, seed=0):
    i = np.arange(int(np.prod(shape)), dtype=np.float32) + seed
    return (((i % 7) - np.float32(3.0)) * np.float32(0.25)).reshape(shape)


def _init_model(model):
    with torch.no_grad():
        seed = 1
        for mod in model.modules():
            if isinstance(mod, (nn.Linear, nn.Conv2d)):
                mod.weight.copy_(torch.from_numpy(_dyadic(mod.weight.shape, seed)))
                seed += 3
                if mod.bias is not None:
                    mod.bias.copy_(torch.from_numpy(_dyadic(mod.bias.shape, seed)))
                    seed += 1
            elif isinstance(mod, nn.BatchNorm2d):
                c = mod.num_features
                mod.weight.fill_(0.5)
                mod.bias.copy_(torch.from_numpy(_dyadic((c,), seed)))
                mod.running_mean.copy_(torch.from_numpy(_dyadic((c,), seed + 1)))
                mod.running_var.fill_(1.0)
                seed += 2
    model.eval()
    return model


def _mobilenet_body(stride, out_ch):
    return nn.Sequential(
        nn.Conv2d(4, 12, 1, bias=False),
        nn.BatchNorm2d(12),
        nn.ReLU6(),
        nn.Conv2d(12, 12, 3, stride=stride, padding=1, groups=12, bias=False),
        nn.BatchNorm2d(12),
        nn.ReLU6(),
        nn.Conv2d(12, out_ch, 1, bias=False),
        nn.BatchNorm2d(out_ch),
    )


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestInplaceReference(unittest.TestCase):
    def _check_prog(self, prog, x_np, peak, moved):
        self.assertEqual(prog.bytes_moved, moved)
        self.assertGreaterEqual(prog.arena_bytes, prog.peak_activation_bytes)
        ref = prog.run_numpy(x_np)
        before = x_np.copy()
        sim = prog.simulate(x_np)
        np.testing.assert_array_equal(x_np, before)
        np.testing.assert_array_equal(sim.view(np.uint32), ref.view(np.uint32))
        self.assertEqual(prog.peak_activation_bytes, peak)

    # Buffer reuse below describes float32. Computed FP32 outputs in bf16-int8
    # need a separate buffer when their operands use two bytes per element.
    def _check(self, model, x_np, floating, compact, label=None):
        _init_model(model)
        x_t = torch.from_numpy(x_np.copy())
        for arith, (peak, moved) in (("float32", floating), ("bf16-int8", compact)):
            tag = {"arithmetic": arith} | ({"case": label} if label else {})
            with self.subTest(**tag):
                prog = velta.compile(model, (x_t,), arithmetic=arith)
                self._check_prog(prog, x_np, peak, moved)
                self._check_prog(velta.load(prog.to_bytes()), x_np, peak, moved)

    def test_case1_linear_relu_linear(self):
        # v0:(1,4)=4 [B0:-1..0]; s0 Linear(4->8)->v1:8 [B1:0..2];
        # s1 ReLU(v1)->v2:8 reuses B1 (last_reader(v1)=1); s2 Linear(8->2)->v3:2 [B2:2..2].
        # Live: s0=4+8=12, s1=8, s2=8+2=10 -> peak=12 (no-reuse s1=16); io=12+16+10=38.
        # f32: params=(32+8+16+2)*4=232, peak=12*4=48, moved=232+38*4=384.
        # bf16-int8: 48 codes + 10 scales + 10 biases = 128 bytes, moved=128+36*2+2*4=208.
        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        self._check(model, _dyadic((1, 4), 2), (48, 384), (24, 208))

    def test_case2_linear_relu_tanh_relu_chain(self):
        # v0:(1,2)=2 [B0:-1..0]; s0 Linear(2->6,bias=F)->v1:6 [B1:0..3];
        # s1 ReLU->v2, s2 Tanh->v3, s3 ReLU->v4 all reuse B1.
        # Live: s0=2+6=8, s1=s2=s3=6 -> peak=8 (no-reuse s1..s3=12); io=8+3*12=44.
        # f32: params=12*4=48, peak=8*4=32, moved=48+44*4=224.
        # bf16-int8: 12 codes + 6 scales + 0 biases = 36 bytes, moved=36+44*2=124.
        model = nn.Sequential(
            nn.Linear(2, 6, bias=False), nn.ReLU(), nn.Tanh(), nn.ReLU()
        )
        self._check(model, _dyadic((1, 2), 1), (32, 224), (16, 124))

    def test_case3_residual_blocks_relu_allows_add(self):
        class Residual(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(3, 6, bias=False)

            def forward(self, x):
                y = self.lin(x)
                z = torch.relu(y)
                return z + y

        # v0:(1,3)=3 [B0:-1..0]; s0 Linear->v1:6 [B1:0..2];
        # s1 ReLU(v1)->v2:6 cannot reuse B1 (v1 read at s2) -> [B2:1..2];
        # s2 add(v2,v1)->v3:6 reuses first operand B2 (last_reader(v2)=2).
        # Live: s0=3+6=9, s1=6+6=12, s2=6+6=12 -> peak=12 (no-reuse s2=18); io=9+12+18=39.
        # f32: params=18*4=72, peak=12*4=48, moved=72+39*4=228.
        # bf16-int8: 18 codes + 6 scales + 0 biases = 42 bytes, moved=42+33*2+6*4=132.
        self._check(Residual(), _dyadic((1, 3), 0), (48, 228), (48, 132))

    def test_case4_operand_order_reuses_second_operand(self):
        class ReuseSecond(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(2, 6, bias=False)

            def forward(self, x):
                a = self.lin(x)
                b = torch.relu(a)
                c = a + b
                return c * a

        # v0:(1,2)=2 [B0:-1..0]; s0 Linear->v1(a):6 [B1:0..3];
        # s1 ReLU(v1)->v2(b):6 new [B2:1..3] (v1 read at s2,s3);
        # s2 add(v1,v2)->v3(c):6 v1 live(last=3>2), v2 dies(last=2) -> reuses B2;
        # s3 mul(v3,v1)->v4:6 reuses first operand B2.
        # Live: s0=8, s1=s2=s3=12 -> peak=12 (no-reuse=18); io=8+12+18+18=56.
        # f32: params=12*4=48, peak=12*4=48, moved=48+56*4=272.
        # bf16-int8: 12 codes + 6 scales + 0 biases = 36 bytes, moved=36+50*2+6*4=160.
        self._check(ReuseSecond(), _dyadic((1, 2), 3), (48, 272), (48, 160))

    def test_case5_self_add_x_plus_x(self):
        class SelfAdd(nn.Module):
            def forward(self, x):
                return x + x

        # v0:(1,5)=5 [B0:-1..0]; s0 add(v0,v0)->v1:5 reuses B0 (last_reader(v0)=0).
        # Live: s0=5 -> peak=5 (no-reuse=10); io=5+5+5=15 (x read twice).
        # f32: params=0, peak=5*4=20, moved=15*4=60.
        # bf16-int8: params=0, peak=5*2+5*4=30, moved=10*2+5*4=40.
        self._check(SelfAdd(), _dyadic((1, 5), 1), (20, 60), (30, 40))

    def test_case6_input_reuse_first_step_relu(self):
        # v0:(1,6)=6 [B0:-1..1]; s0 ReLU(v0)->v1:6 reuses B0 (last_reader(v0)=0);
        # s1 Linear(6->2,bias=F)->v2:2 [B1:1..1].
        # Live: s0=6, s1=6+2=8 -> peak=8 (no-reuse s0=12); io=12+8=20.
        # f32: params=12*4=48, peak=8*4=32, moved=48+20*4=128.
        # bf16-int8: 12 codes + 2 scales + 0 biases = 20 bytes, moved=20+18*2+2*4=64.
        model = nn.Sequential(nn.ReLU(), nn.Linear(6, 2, bias=False))
        self._check(model, _dyadic((1, 6), 2), (32, 128), (20, 64))

    def test_case7_flatten_view_blocks_reuse(self):
        x_np = _dyadic((1, 1, 2, 2), 1)

        # 7a: conv->relu->flatten (reuse happens).
        # v0:(1,1,2,2)=4 [B0:-1..0]; s0 Conv(1->2,1x1,bias=F)->v1:8 [B1:0..2];
        # s1 ReLU(v1)->v2:8 reuses B1; s2 Flatten(v2)->v3:8 joins B1 (0 bytes moved).
        # Live: s0=4+8=12, s1=8, s2=8 -> peak=12 (no-reuse s1=16); io=12+16+0=28.
        # f32: params=2*4=8, peak=12*4=48, moved=8+28*4=120.
        # bf16-int8: 2 codes + 2 scales + 0 biases = 10 bytes, moved=10+28*2=66.
        plain = nn.Sequential(nn.Conv2d(1, 2, 1, bias=False), nn.ReLU(), nn.Flatten())
        self._check(plain, x_np, (48, 120), (24, 66), label="conv_relu_flatten")

        # 7b: flattened view of conv output is read after relu(conv_out), blocking reuse.
        # v0:4 [B0:-1..0]; s0 Conv->v1:8 [B1:0..4]; s1 Flatten(v1)->v2:8 joins B1;
        # s2 ReLU(v1)->v3:8 cannot reuse B1 (v2 in B1 has last_reader=4>2) -> [B2:2..4];
        # s3 Flatten(v3)->v4:8 joins B2; s4 add(v4,v2)->v5:8 reuses B2.
        # Live: s0=12, s1=8, s2=s3=s4=16 -> peak=16 (no-reuse s4=24); io=12+0+16+0+24=52.
        # f32: params=2*4=8, peak=16*4=64, moved=8+52*4=216.
        # bf16-int8: 2 codes + 2 scales + 0 biases = 10 bytes, moved=10+44*2+8*4=130.
        class FlattenBlocksReuse(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(1, 2, 1, bias=False)

            def forward(self, x):
                h = self.conv(x)
                flat_h = torch.flatten(h, 1)
                r = torch.relu(h)
                flat_r = torch.flatten(r, 1)
                return flat_r + flat_h

        self._check(
            FlattenBlocksReuse(), x_np, (64, 216), (64, 130), label="flatten_blocks"
        )

    def test_case8_output_reused_buffer_stays_live(self):
        # v0:(1,6)=6 [B0:-1..0]; s0 gelu_tanh(v0) or silu(v0) -> v1:6 reuses B0 as output.
        # B0 holds the program output so it stays live at s0 -> peak=6 (no-reuse=12).
        # io=6+6=12. f32: peak=24, moved=48; bf16-int8: peak=12, moved=24.
        x_np = _dyadic((1, 6), 0)
        self._check(
            nn.GELU(approximate="tanh"), x_np, (24, 48), (12, 24), label="gelu_tanh"
        )
        self._check(nn.SiLU(), x_np, (24, 48), (12, 24), label="silu")

    def test_case9_mobilenet_blocks(self):
        x_np = _dyadic((1, 4, 4, 4), 1)

        # 9a: Stride-1 inverted residual block on (1,4,4,4)=64 elems (12ch=192 elems).
        # Folded Conv+BNs have bias=True:
        #   s0 expand 1x1 (4->12): w=48, b=12 -> [B1:0..2]; s1 ReLU6 reuses B1;
        #   s2 dw 3x3 g=12 p=1 (12->12): w=108, b=12 -> [B2:2..4]; s3 ReLU6 reuses B2;
        #   s4 proj 1x1 (12->4): w=48, b=4 -> [B3:4..5]; s5 add(v5,v0) reuses B3.
        # B0(64):-1..5. Live: s0=256, s1=256, s2=64+192+192=448, s3=256, s4=320, s5=128.
        # Peak=448 (s2 depthwise conv dominates even with in-place ReLU6).
        # weights=204, biases=28; io=256+384+384+384+256+192=1856.
        # f32: params=232*4=928, peak=448*4=1792, moved=928+1856*4=8352.
        # bf16-int8: 204 codes + 28 scales + 28 biases = 428 bytes, moved=428+1792*2+64*4=4268.
        class MobileNetResidual(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = _mobilenet_body(stride=1, out_ch=4)

            def forward(self, x):
                return self.body(x) + x

        self._check(
            MobileNetResidual(), x_np, (1792, 8352), (896, 4268), label="residual_s1"
        )

        # 9b: Stride-2 MobileNet block (no residual) so ReLU6 reuse directly reduces peak.
        # s0 expand->192 [B1:0..2]; s1 ReLU6 reuses B1;
        # s2 dw stride=2->(1,12,2,2)=48 [B2:2..4]; s3 ReLU6 reuses B2;
        # s4 proj (12->8)->(1,8,2,2)=32 [B3:4..4].
        # Live: s0=64+192=256, s1=192, s2=240, s3=48, s4=80 -> peak=256 (no-reuse s1=384).
        # weights=48+108+96=252, biases=12+12+8=32; io=256+384+240+96+80=1056.
        # f32: params=284*4=1136, peak=256*4=1024, moved=1136+1056*4=5360.
        # bf16-int8: 252 codes + 32 scales + 32 biases = 508 bytes, moved=508+1024*2+32*4=2684.
        self._check(
            _mobilenet_body(stride=2, out_ch=8),
            x_np,
            (1024, 5360),
            (512, 2684),
            label="downsample_s2",
        )


if __name__ == "__main__":
    unittest.main()
