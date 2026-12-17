"""Scratch layout uses the same plan as run_numpy."""

import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

import velta
from examples.linear import BIAS, WEIGHT
from tests.test_accounting import _diamond, _saved
from velta import _core, _sim
from velta._layers import Input, Norm, Projection, Reshape, prune_outputs


def linear():
    steps = [["linear", [0]], ["relu", [1]]]
    return velta.load(_saved("float32", (1, 3), steps, [("linear", WEIGHT, BIAS)]))


class TestSimulation(unittest.TestCase):
    def check(self, program, x):
        actual = program.simulate(x)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual.shape, program.output_shape)
        self.assertFalse(np.shares_memory(actual, x))
        self.assertEqual(actual.tobytes(), program.run_numpy(x).tobytes())
        self.assertGreaterEqual(program.arena_bytes, program.peak_activation_bytes)

    def test_layout(self):
        chain = linear()
        # The three-float input occupies 12 bytes. ReLU overwrites Linear.
        self.assertEqual(chain._offsets, (0, 12, 12))
        self.assertEqual(chain.arena_bytes, chain.peak_activation_bytes)
        skip = [["relu", [0]], ["tanh", [1]], ["tanh", [2]], ["add", [3, 1]]]
        view = [
            [{"op": "reshape", "shape": [1, -1]}, [0]],
            ["relu", [1]],
            ["relu", [2]],
            ["add", [3, 1]],
        ]
        for shape, steps in (((1, 4), skip), ((1, 2, 2), view)):
            p = velta.load(_saved("float32", shape, steps))
            # v1 shares the input. The skip keeps it live while v2, v3 and
            # the add share the second buffer. Each takes 4*4=16 bytes.
            self.assertEqual(p._offsets, (0, 0, 16, 16, 16))
            self.assertEqual(p.arena_bytes, 32)
            self.assertEqual(p.peak_activation_bytes, 32)
            self.check(p, np.arange(-2, 2, dtype=np.float32).reshape(shape))

    def test_relu_chain_reuses_input(self):
        x = np.array([[-1, -0.0, 2]], np.float32)
        steps = [["relu", [i]] for i in range(3)]
        for mode, width in (("float32", 4), ("bf16-int8", 2)):
            data = _saved(mode, x.shape, steps)
            p = velta.load(data)
            self.assertEqual(p.to_bytes(), data)
            self.assertEqual(p._offsets, (0, 0, 0, 0))
            self.assertEqual(p.peak_activation_bytes, x.size * width)
            self.assertEqual(p.arena_bytes, x.size * width)
            self.assertEqual(p.bytes_moved, 3 * 2 * x.size * width)
            self.check(p, x)

    def test_later_reader_of_flatten_blocks_overwrite(self):
        x = np.arange(-2, 2, dtype=np.float32).reshape(1, 2, 2)
        # ReLU is the last direct read of x, but the add still needs its view.
        steps = [
            [{"op": "reshape", "shape": [1, -1]}, [0]],
            ["relu", [0]],
            [{"op": "reshape", "shape": [1, -1]}, [2]],
            ["add", [1, 3]],
        ]
        for mode, width in (("float32", 4), ("bf16-int8", 2)):
            p = velta.load(_saved(mode, x.shape, steps))
            size = x.size * width
            out = 0 if mode == "float32" else 2 * size
            self.assertEqual(p._offsets, (0, 0, size, size, out))
            self.check(p, x)

    def test_add_reuses_second_operand(self):
        x = np.array([[-1, 0.25, 2]], np.float32)
        steps = [["relu", [0]], ["add", [0, 1]], ["mul", [2, 0]]]
        for mode, width in (("float32", 4), ("bf16-int8", 2)):
            p = velta.load(_saved(mode, x.shape, steps))
            # mul needs x, so add overwrites ReLU. The FP32 result can
            # only overwrite an operand of the same width.
            size = x.size * width
            out = size if mode == "float32" else 2 * size
            self.assertEqual(p._offsets, (0, size, size, out))
            self.check(p, x)

    def test_diamond(self):
        shape, steps, projections, _ = _diamond()
        for mode, width in (("float32", 4), ("bf16-int8", 2)):
            base = velta.load(_saved(mode, shape, steps, projections))
            for p, unit in ((base, width), (base.with_shape((1, 3, 4)), 3 * width)):
                # The input and both branches fill 4+8+8=20 elements.
                # ReLU and add reuse the left branch. The final two fit at 0.
                self.assertEqual(
                    p._offsets, tuple(i * unit for i in (0, 4, 4, 12, 4, 0))
                )
                self.assertEqual(p.peak_activation_bytes, 20 * unit)
                self.assertEqual(p.arena_bytes, 20 * unit)
                self.check(p, np.ones(p.input_shape, np.float32))

    def test_output_lifetime_and_fragmentation(self):
        steps = [
            ["linear", [0]],
            ["linear", [1]],
        ]
        weights = [("linear", np.ones((2, 1)), None), ("linear", np.ones((3, 2)), None)]
        p = velta.load(_saved("float32", (1, 1), steps, weights))
        # Returning the output reads it after the two steps.
        roots, end = _core._lifetimes(p._plan, p._last_use)
        self.assertEqual(end[roots[-1]], 2)
        # The three-float output cannot fit in the input's one-float hole.
        self.assertEqual(p._offsets, (0, 4, 12))
        self.assertEqual(p.peak_activation_bytes, (2 + 3) * 4)
        self.assertEqual(p.arena_bytes, (1 + 2 + 3) * 4)
        self.check(p, np.ones(p.input_shape, np.float32))

    def test_verifier(self):
        # y = x + relu(x): relu needs its own buffer because the add reads x.
        layers = [("r", "relu", (0,)), ("a", "add", (0, 1))]
        p = _core.build(
            layers,
            (Input("float32", (1, 4)),),
            "float32",
            _core._read_numpy,
            np.asarray,
        )
        plan, last_use = list(p._plan), list(p._last_use)
        self.assertEqual(p._offsets, (0, 16, 0))
        self.assertEqual(
            _sim.verify(plan, [0, 1, 0], [16] * 3, last_use, p._offsets, 32), 32
        )
        for roots, offsets, arena, error in (
            ([0, 1, 0], [0, 0, 0], 32, "overlap"),
            ([0, 1, 0], [0, 16, 32], 32, "outside"),
            ([0, 1, 0], [0, 16, 16], 32, "detached"),
            ([0, 2, 0], [0, 0, 0], 32, "detached"),
            # A layout that lets relu overwrite x before the add reads it.
            ([0, 0, 0], [0, 0, 0], 16, "overwrites"),
        ):
            with self.subTest(roots=roots, offsets=offsets):
                with self.assertRaisesRegex(ValueError, error):
                    _sim.verify(plan, roots, [16] * 3, last_use, offsets, arena)

    def test_long_alias_chain(self):
        count = 4096
        step = linear()._plan[-1]
        plan = [step] * count
        roots = [0] * (count + 1)
        sizes = [16] * len(roots)
        last = list(range(count + 1))
        self.assertEqual(_sim.verify(plan, roots, sizes, last, roots, 16), 16)
        # A view may share a later read, but the next writer must respect it.
        plan[-2] = replace(step, op=Reshape((1, 4)))
        last[-3] = count
        with self.assertRaisesRegex(ValueError, "overwrites"):
            _sim.verify(plan, roots, sizes, last, roots, 16)

    def test_partial_overlap_and_reuse(self):
        # A small expired allocation beside a longer-lived one. Reusing the
        # former is legal, extending the writer one byte into the latter isn't.
        plan = [linear()._plan[0]]
        args = (plan, [0, 1, 2], [5, 4, 5], [-1, 0, 1])
        self.assertEqual(_sim.verify(*args, [0, 5, 0], 9), 9)
        with self.assertRaisesRegex(ValueError, "overlap"):
            _sim.verify(*args, [0, 5, 1], 9)

    def test_random_graphs(self):
        rng = np.random.default_rng(42)
        for mode in ("float32", "bf16-int8"):
            corrupted = 0
            for _ in range(80):
                nodes = []
                for i in range(24):
                    op = rng.choice(["add", "mul", "relu", "linear"])
                    count = 2 if op in ("add", "mul") else 1
                    inputs = tuple(rng.integers(i + 1, size=count).tolist())
                    if op == "linear":
                        op = Projection(
                            rng.uniform(-0.5, 0.5, (4, 4)).astype("f4"), None
                        )
                    nodes.append((str(i), op, inputs))
                x = rng.standard_normal((1, 4), dtype=np.float32)
                p = _core.build(
                    prune_outputs(nodes, (len(nodes),), 1)[0],
                    (Input("float32", x.shape),),
                    mode,
                    _core._read_numpy,
                    np.asarray,
                )
                self.check(p, x)
                broken = replace(p, _offsets=(0,) * len(p._offsets))
                corrupted += broken.simulate(x).tobytes() != p.run_numpy(x).tobytes()
            self.assertGreater(corrupted, 0)

    def test_strided_input(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((1, 37, 23), dtype=np.float32).transpose(0, 2, 1)
        x.setflags(write=False)
        for kind in ("layernorm", "rmsnorm"):
            layers = [("norm", Norm(kind, 1e-5, None, None), (0,))]
            p = _core.build(
                layers,
                (Input("float32", x.shape),),
                "float32",
                _core._read_numpy,
                np.asarray,
            )
            self.check(p, x)
        for mode in ("float32", "bf16-int8"):
            for steps in ([], [[{"op": "reshape", "shape": [1, -1]}, [0]]]):
                p = velta.load(_saved(mode, x.shape, steps))
                self.check(p, x)
                self.assertRaises(ValueError, p.simulate, x.astype("f8"))
                self.assertRaises(ValueError, p.simulate, x[0])

    def check_blocks(self, conv, mlp, tensor):
        rng = np.random.default_rng(1)
        image = rng.standard_normal((1, 2, 5, 7), dtype=np.float32)
        for mode in ("float32", "bf16-int8"):
            self.check(velta.compile(conv, (tensor(image),), arithmetic=mode), image)
        x = rng.standard_normal((1, 3, 4), dtype=np.float32)
        self.check(velta.compile(mlp, (tensor(x),)), x)

    @unittest.skipUnless(find_spec("torch"), "Install the torch extra")
    def test_torch(self):
        import torch
        from torch import nn

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(2, 2, 3, padding=1)

            def forward(self, x):
                return x + self.conv(x).relu()

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(4, 8)
                self.up = nn.Linear(4, 8)

            def forward(self, x):
                return nn.functional.silu(self.gate(x)) * self.up(x)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.check_blocks(Block(), MLP(), torch.from_numpy)

    @unittest.skipUnless(find_spec("tinygrad"), "Install the tinygrad extra")
    def test_tinygrad(self):
        from tinygrad import Tensor, nn

        conv = nn.Conv2d(2, 2, 3, padding=1)
        gate, up = nn.Linear(4, 8), nn.Linear(4, 8)
        self.check_blocks(
            lambda x: x + conv(x).relu(), lambda x: gate(x).silu() * up(x), Tensor
        )
