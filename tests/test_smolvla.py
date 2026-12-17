import itertools
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import velta

if find_spec("torch"):
    import torch
    from torch import nn
    from torch.nn import functional as F


@unittest.skipUnless(find_spec("torch"), "Install the torch extra")
class TestSmolVLA(unittest.TestCase):
    def test_action_programs(self):
        self.check_programs("float32")

    def test_bf16_int8(self):
        self.check_programs("bf16-int8")

    def check_programs(self, arithmetic):
        from examples.smolvla import Prefix, Step, Vision, programs

        def check(module, program, *inputs):
            arrays = [x.numpy() for x in inputs]
            expected = module(*inputs)
            actual = program.run_numpy(*arrays)
            simulated = program.simulate(*arrays)
            if not isinstance(expected, tuple):
                expected, actual, simulated = (expected,), (actual,), (simulated,)
            for ref, y, z in zip(expected, actual, simulated, strict=True):
                self.assertEqual(y.tobytes(), z.tobytes())
                if arithmetic == "float32":
                    torch.testing.assert_close(torch.from_numpy(y), ref)
            return tuple(torch.from_numpy(y) for y in actual)

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            vision = Vision(dim=4, grid=8, depth=1).eval()
            step = Step(length=12, dim=4, depth=2, chunk=3).eval()
            prefix = Prefix(12, step.layers, dim=4).eval()
            v, p, s = programs(vision, prefix, step, arithmetic)
            a, b = (check(vision, v, torch.randn(1, 3, 128, 128))[0] for _ in range(2))
            kv = check(prefix, p, a, b, torch.randn(1, 3, 60), torch.randn(1, 32))
            self.assertEqual(len(kv), 4)
            check(step, s, torch.randn(1, 3, 32), torch.randn(1, 3, 30), *kv)


def stats_step(mode, **stats):
    """A LeRobot normalizer step for one (1, 8) state and (1, 7) action feature."""
    features = {"observation.state": {"type": "STATE", "shape": [8]}}
    features["action"] = {"type": "ACTION", "shape": [7]}
    norm = {"STATE": mode, "ACTION": mode}
    return {"features": features, "norm_map": norm, "eps": 1e-8}, stats


@unittest.skipUnless(find_spec("torch"), "Install the torch extra")
class TestWholePolicy(unittest.TestCase):
    def setUp(self):
        from velta.lerobot._smolvla import Prefix, Step, Vision

        rng = np.random.default_rng(0)
        self.stats = {
            f"{key}.{name}": rng.random(n, dtype="f4") + 0.5 * (name == "std")
            for key, n in (("observation.state", 8), ("action", 7))
            for name in ("mean", "std")
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.vision = Vision(dim=4, grid=8, depth=1).eval()
            self.step = Step(length=12, dim=4, depth=2, chunk=3).eval()
            self.prefix = Prefix(12, self.step.layers, dim=4).eval()
            self.embedding = nn.Embedding(50, 60)
            self.inputs = (
                torch.rand(1, 3, 64, 64),
                torch.rand(1, 3, 64, 64),
                torch.randn(1, 8),
                torch.randn(1, 3, 32),
                torch.randint(0, 50, (1, 3), dtype=torch.int32),
            )

    def policy(self, num_steps, **options):
        from velta.lerobot import _processors as lu
        from velta.lerobot._smolvla import WholePolicy

        step = stats_step("MEAN_STD", **self.stats)
        state = lu.affine(step, "observation.state")
        action = lu.affine(step, "action", inverse=True)
        language = options.pop("language", self.embedding)
        parts = self.vision, self.prefix, self.step, state, action, language
        return WholePolicy(*parts, num_steps=num_steps, **options).eval()

    def reference(self, num_steps, front, wrist, state, noise, ids):
        """Compose the parts like LeRobot, independently of WholePolicy."""
        from velta.lerobot._smolvla import time_features

        s = {k: torch.from_numpy(v) for k, v in self.stats.items()}
        images = [
            F.interpolate(x, scale_factor=2, mode="bilinear") * 2 - 1
            for x in (front, wrist)
        ]
        state = (state - s["observation.state.mean"]) / (
            s["observation.state.std"] + 1e-8
        )
        lang = self.embedding(ids)
        cache = self.prefix(*map(self.vision, images), lang, F.pad(state, (0, 24)))
        x = noise
        for time in time_features(num_steps, 30):
            v = self.step(x, time.expand(1, 3, -1), *cache)
            x = x - (1 / num_steps) * v
        return x[..., :7] * s["action.std"] + s["action.mean"]

    def test_upsample(self):
        from velta.lerobot._processors import Upsample2x

        model = Upsample2x().eval()
        for shape in ((1, 3, 64, 64), (1, 2, 5, 7), (1, 1, 2, 1)):
            x = torch.rand(shape)
            expected = F.interpolate(x, scale_factor=2, mode="bilinear").numpy()
            program = velta.compile(model, (x,))
            for y in (model(x).numpy(), program.run_numpy(x.numpy())):
                self.assertEqual(y.shape, expected.shape)
                self.assertLessEqual(np.abs(y - expected).max(), 1e-6)

    def test_affine(self):
        from velta.lerobot._processors import affine

        x = torch.randn(1, 8) * 3
        lo, hi = np.arange(8, dtype="f4") - 4, np.arange(8, dtype="f4") ** 2
        hi[0] = lo[0]  # A zero span divides by eps instead.
        span = torch.from_numpy(np.where(hi == lo, 1e-8, hi - lo).astype("f4"))
        low, high = torch.from_numpy(lo), torch.from_numpy(hi)
        cases = (
            ("MEAN_STD", {"mean": lo, "std": hi}, (x - low) / (high + 1e-8)),
            ("MIN_MAX", {"min": lo, "max": hi}, 2 * (x - low) / span - 1),
            ("QUANTILES", {"q01": lo, "q99": hi}, 2 * (x - low) / span - 1),
            ("IDENTITY", {}, x),
        )
        for mode, values, expected in cases:
            stats = {f"observation.state.{k}": v for k, v in values.items()}
            step = stats_step(mode, **stats)
            with self.subTest(mode=mode):
                y = affine(step, "observation.state")(x)
                torch.testing.assert_close(y, expected, rtol=1e-6, atol=1e-6)
                back = affine(step, "observation.state", inverse=True)(y)
                torch.testing.assert_close(back[:, 1:], x[:, 1:], rtol=1e-5, atol=1e-5)
        for step, key, message in (
            (stats_step("MEAN_STD"), "observation.state", "needs stats"),
            (stats_step("QUANTILE99"), "action", "Unsupported normalization"),
            (stats_step("IDENTITY"), "observation.image", "no feature"),
            (
                stats_step("MIN_MAX", **{"action.min": lo, "action.max": hi}),
                "action",
                "do not fit",
            ),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                affine(step, key)

    def test_processor_step(self):
        from velta.lerobot._processors import processor_step

        data = np.arange(3, dtype="<f4")
        header = json.dumps(
            {"a.mean": {"dtype": "F32", "shape": [3], "data_offsets": [0, 12]}}
        ).encode()
        normalizer = {"registry_name": "normalizer_processor", "config": {"eps": 1}}
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with (tmp / "stats.safetensors").open("wb") as file:
                file.write(len(header).to_bytes(8, "little") + header + data.tobytes())
            for steps, count in (([normalizer], 1), ([], 0), ([normalizer] * 2, 2)):
                normalizer["state_file"] = "stats.safetensors"
                text = json.dumps({"steps": [{"registry_name": "x"}, *steps]})
                (tmp / "policy_preprocessor.json").write_text(text)
                args = tmp, "policy_preprocessor", "normalizer_processor"
                if count != 1:
                    with self.assertRaisesRegex(ValueError, f"got {count}"):
                        processor_step(*args)
                    continue
                config, stats = processor_step(*args)
                self.assertEqual(config, {"eps": 1})
                np.testing.assert_array_equal(stats["a.mean"], data)

    def test_whole_policy(self):
        from tests.test_native import standalone
        from velta import _native

        arrays = [x.numpy() for x in self.inputs]
        sizes = {}
        with torch.no_grad():
            for steps, mode in itertools.product((1, 10), ("float32", "bf16-int8")):
                model = self.policy(steps)
                program = velta.compile(model, self.inputs, arithmetic=mode)
                sizes[steps, mode] = program.parameter_bytes, program.arena_bytes
                y = program.run_numpy(*arrays)
                self.assertEqual(y.shape, (1, 3, 7))
                if mode == "float32":
                    expected = self.reference(steps, *self.inputs)
                    torch.testing.assert_close(model(*self.inputs), expected)
                    torch.testing.assert_close(torch.from_numpy(y), expected)
                    continue
                self.assertEqual(y.tobytes(), program.simulate(*arrays).tobytes())
                self.assertEqual(
                    y.tobytes(), _native.run_exact(program, *arrays).tobytes()
                )
        for mode, width in (("float32", 4), ("bf16-int8", 2)):
            # Ten steps add only nine (1, 1, 30) time vectors; weights stay shared.
            (one, arena), (ten, arena10) = sizes[1, mode], sizes[10, mode]
            self.assertEqual(ten - one, 9 * 30 * width)
            self.assertEqual(arena, arena10)

        # Repeated native calls with new inputs and noise leave the inputs intact.
        rng = np.random.default_rng(1)
        for _ in range(2):
            xs = [rng.random(x.shape, dtype="f4") for x in arrays[:4]]
            xs.append(rng.integers(0, 50, (1, 3), dtype="i4"))
            before = [x.copy() for x in xs]
            y = _native.run_exact(program, *xs)
            self.assertEqual(y.tobytes(), program.run_numpy(*xs).tobytes())
            for x, b in zip(xs, before):
                self.assertEqual(x.tobytes(), b.tobytes())
        self.assertEqual(y.tobytes(), standalone(program, *xs).tobytes())

        # GPTQ fits each shared weight once, so storage keeps the same layout.
        calibration = [self.inputs, tuple(torch.from_numpy(x) for x in xs)]
        fitted = velta.compile(
            model, self.inputs, arithmetic="bf16-int8", calibration=calibration
        )
        self.assertEqual(fitted.parameter_bytes, program.parameter_bytes)

        def header(p):
            data = p.to_bytes()
            return json.loads(data[24 : 24 + int.from_bytes(data[16:24], "little")])

        self.assertEqual(header(fitted), header(program))
        self.assertNotEqual(fitted.to_bytes(), program.to_bytes())
        y = fitted.run_numpy(*xs)
        self.assertEqual(y.tobytes(), _native.run_exact(fitted, *xs).tobytes())

    def test_frozen_task_and_noise(self):
        noise, ids = self.inputs[3:]
        with torch.no_grad():
            lang = self.embedding(ids)
            model = self.policy(2, language=lang, noise=noise)
            program = velta.compile(model, self.inputs[:3])
            expected = self.reference(2, *self.inputs)
        self.assertEqual(len(program.input_shapes), 3)
        torch.testing.assert_close(model(*self.inputs[:3]), expected)
        y = program.run_numpy(*(x.numpy() for x in self.inputs[:3]))
        torch.testing.assert_close(torch.from_numpy(y), expected)
