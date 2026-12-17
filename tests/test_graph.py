"""Capture PyTorch value graphs and check them against eager execution."""

import unittest
from importlib.util import find_spec

import velta

has_torch = find_spec("torch") is not None
if has_torch:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Apply(nn.Module):
        def __init__(self, op):
            super().__init__()
            self.op = op

        def forward(self, x):
            return self.op(x)


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestGraph(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(42)

    def check(self, model, x):
        model.eval()
        program = velta.compile(model, (x,))
        torch.testing.assert_close(program(x), model(x), rtol=1e-5, atol=1e-6)
        return program

    def test_frozen_parameters_and_buffers(self):
        class Frozen(nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.scale = nn.Parameter(torch.randn(4, dtype=torch.float16))
                self.register_buffer("offset", torch.randn(4, dtype=torch.bfloat16))
                self.register_buffer("positions", torch.tensor([0, 1, 2], dtype=dtype))
                self.register_buffer("mask", torch.tensor([True, False, True]))

            def forward(self, x, indices):
                allowed = (self.positions <= indices.unsqueeze(1)) <= self.mask
                y = x * self.scale + self.offset
                return F.scaled_dot_product_attention(y, y, y, attn_mask=allowed)

        x = torch.randn(1, 1, 3, 4)
        indices = torch.tensor([0, 1, 2])
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                model = Frozen(dtype).eval()
                run = velta.compile(model, (x, indices))
                torch.testing.assert_close(run(x, indices), model(x, indices))

    def test_pooling(self):
        x = -torch.rand(1, 2, 5, 8)
        for op in (
            nn.MaxPool2d(3, 2, 1),
            nn.MaxPool2d(2),
            lambda x: F.max_pool2d(x, (2, 3), (1, 2), (0, 1)),
            nn.AdaptiveAvgPool2d(1),
            nn.AdaptiveAvgPool2d((1, 1)),
            lambda x: F.adaptive_avg_pool2d(x, 1),
            lambda x: F.adaptive_avg_pool2d(x, (1, 1)),
            lambda x: x.mean((2, 3), keepdim=True),
            lambda x: x.mean((2, 3)),
            lambda x: x.mean([2, 3]),
        ):
            with self.subTest(op=op):
                self.check(Apply(op), x)
        x[0, 1, 1, 2] = float("nan")
        pool = nn.MaxPool2d(3, 2, 1)
        torch.testing.assert_close(
            velta.compile(pool, (x,))(x), pool(x), equal_nan=True
        )
        zeros = torch.tensor([[[[-0.0, 0.0], [0.0, -0.0]]]])
        pool = nn.MaxPool2d((1, 2))
        result = velta.compile(pool, (zeros,))(zeros)
        torch.testing.assert_close(result.signbit(), pool(zeros).signbit())

    def test_basic_block(self):
        class BasicBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(2, 4, 3, stride=2, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(4)
                self.relu = nn.ReLU(inplace=True)
                self.conv2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(4)
                self.downsample = nn.Sequential(
                    nn.Conv2d(2, 4, 1, stride=2, bias=False), nn.BatchNorm2d(4)
                )

            def forward(self, x):
                out = self.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                identity = self.downsample(x)
                out += identity
                return self.relu(out)

        program = self.check(BasicBlock(), torch.randn(1, 2, 4, 4))
        # At downsample, x (32 floats) and both 4x2x2 branches are live.
        self.assertEqual(program.peak_activation_bytes, 4 * (32 + 16 + 16))
        # Folded weights and biases, then reads + writes for conv1, relu,
        # conv2, downsample, add and relu, all in floats.
        params = (72 + 4) + (144 + 4) + (8 + 4)
        traffic = 48 + 32 + 32 + 48 + 48 + 32
        self.assertEqual(program.bytes_moved, 4 * (params + traffic))

    def test_in_place_updates_need_an_unshared_intermediate(self):
        class Update(nn.Module):
            def __init__(self, shared):
                super().__init__()
                self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 4)
                self.shared = shared

            def forward(self, x):
                h = self.a(x)
                skip = h
                h += self.b(x)
                h *= self.b(x)
                return skip * h if self.shared else h

        # Eager PyTorch updates h in place, so skip changes too.
        self.check(Update(shared=False), torch.randn(1, 4))
        with self.assertRaisesRegex(NotImplementedError, "in-place update"):
            velta.compile(Update(shared=True).eval(), (torch.randn(1, 4),))
        norm = nn.RMSNorm(4, eps=0)
        self.check(nn.Sequential(nn.Linear(4, 4), norm), torch.randn(1, 4))

    def test_inverted_residual(self):
        class InvertedResidual(nn.Module):
            def __init__(self):
                super().__init__()
                self.use_res_connect = True
                self.conv = nn.Sequential(
                    nn.Conv2d(2, 4, 1),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(4, 4, 3, padding=1, groups=4),
                    nn.BatchNorm2d(4),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(4, 2, 1),
                )

            def forward(self, x):
                if self.use_res_connect:
                    return x + self.conv(x)
                return self.conv(x)

        model = nn.Sequential(InvertedResidual())
        for connect in (True, False):
            model[0].use_res_connect = connect
            self.check(model, torch.randn(1, 2, 3, 5))

    def test_swiglu(self):
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.RMSNorm(4)
                self.gate = nn.Linear(4, 8)
                self.up = nn.Linear(4, 8)
                self.down = nn.Linear(8, 4)

            def forward(self, h):
                n = self.norm(h)
                return h + self.down(F.silu(self.gate(n)) * self.up(n))

        self.check(MLP(), torch.randn(1, 3, 4))

    def test_fold_preserves_shared_conv_and_prunes_unused_branch(self):
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(2, 3, 1, bias=False)
                self.bn = nn.BatchNorm2d(3)
                self.bn.running_mean.fill_(2)
                self.unused = nn.Conv2d(2, 8, 1)

            def forward(self, x):
                self.unused(x)
                y = self.conv(x)
                return y + self.bn(y)

        program = self.check(Shared(), torch.randn(1, 2, 3, 4))
        self.assertEqual(program.parameter_bytes, 4 * (6 + 6 + 3))
        self.assertEqual(program.macs, 2 * 6 * 3 * 4)

    def test_functions_methods_and_identity(self):
        class Functions(nn.Module):
            def __init__(self):
                super().__init__()
                self.skip = nn.Identity()

            def forward(self, x):
                a = torch.flatten(self.skip(x), 1).tanh().relu()
                b = F.relu6(F.tanh(x.flatten(start_dim=1)), inplace=True)
                c = F.gelu(torch.add(a, other=b), approximate="tanh")
                return torch.mul(torch.relu(c), torch.tanh(F.relu(a)))

        self.check(Functions(), torch.randn(1, 2, 3))
        self.check(nn.Linear(3, 4), torch.randn(1, 3))

    def test_bf16_join_paths_and_repeated_operands(self):
        class Join(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(nn.ReLU())

            def forward(self, x):
                y = self.body(x)
                return x + (y + y) * y

        x = torch.tensor([[-2.0, 0.5, 1.0]])
        model = Join()
        program = velta.compile(model, (x,), arithmetic="bf16-int8")
        self.assertEqual(
            [step.path for step in program._plan], ["body.0", "add", "mul", "add_1"]
        )
        torch.testing.assert_close(program(x), model(x), atol=0, rtol=0)

    def test_rejects_root_overrides(self):
        for method in ("forward", "_call_impl", "_compiled_call_impl"):
            model = Apply(torch.relu)
            setattr(model, method, lambda x: -x)
            with self.assertRaisesRegex(NotImplementedError, "Apply"):
                velta.compile(model, (torch.ones(1, 2),))

    def test_errors_report_operation_and_source(self):
        class Scale(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.ones(()))

            def forward(self, x):
                return x * self.scale

        def shared(x):
            y = x.tanh()
            return F.relu(y, inplace=True) + y

        def shared_view(x):
            y = x.tanh()
            return F.silu(y.flatten(1), inplace=True) + y.flatten(1)

        hooked = nn.ReLU()
        hooked.register_forward_hook(lambda *args: None)
        for model, error in (
            (Scale(), "get_attr.*scale"),
            (Apply(lambda x: x / x), "div.*scalar"),
            (Apply(lambda x: torch.add(x, x, alpha=1)), "add.*arguments"),
            (Apply(lambda x: torch.tanh(x, out=x)), "tanh.*arguments"),
            (Apply(lambda x: F.relu(x.tanh(), inplace=x)), "relu.*constant inplace"),
            (Apply(torch.flatten), "flatten.*batch"),
            (Apply(nn.GELU(approximate="bad")), "op.*GELU.*tanh"),
            (Apply(lambda x: F.gelu(x, approximate="bad")), "gelu.*tanh"),
            (Apply(nn.MaxPool2d(2, ceil_mode=True)), "MaxPool2d.*ceil_mode"),
            (Apply(lambda x: F.max_pool2d(x, 2, dilation=2)), "max_pool2d.*dilation"),
            (Apply(nn.MaxPool2d(2, return_indices=True)), "MaxPool2d.*return_indices"),
            (
                Apply(lambda x: F.max_pool2d(x, 2, return_indices=True)),
                "max_pool2d.*return_indices",
            ),
            (Apply(nn.AdaptiveAvgPool2d(2)), "AdaptiveAvgPool2d.*output_size"),
            (Apply(lambda x: F.adaptive_avg_pool2d(x, 2)), "adaptive_avg_pool2d"),
            (Apply(lambda x: x.mean((1, 2))), "mean"),
            (Apply(nn.ReLU(inplace=True)), "ReLU.*inplace.*input"),
            (Apply(shared), "relu.*inplace.*users"),
            (Apply(shared_view), "silu.*inplace.*users"),
            (Apply(nn.BatchNorm2d(2)), "BatchNorm2d.*Conv2d"),
            (Apply(hooked), "op.*ReLU.*hooks"),
        ):
            with (
                self.subTest(error=error),
                self.assertRaisesRegex(
                    NotImplementedError, error + r".*test_graph\.py:\d+"
                ),
            ):
                velta.compile(model.eval(), (torch.randn(1, 2, 3, 3),))

    def test_rejects_invalid_broadcasting_and_untraceable_graphs(self):
        class Pair(nn.Module):
            def forward(self, x, y):
                return x + y

        x = torch.randn(1, 2, 3)
        with self.assertRaisesRegex(ValueError, r"add.*broadcast.*test_graph\.py:\d+"):
            velta.compile(Apply(lambda x: x + x.flatten(1)), (x,))
        with self.assertRaisesRegex(ValueError, "example_inputs.*y"):
            velta.compile(Pair(), (x,))
        for model, error in (
            (Apply(lambda x: ((x,),)), "output"),
            (Apply(lambda x: x if x.sum() else x.relu()), "control flow"),
        ):
            with self.assertRaisesRegex(NotImplementedError, error):
                velta.compile(model, (x,))
