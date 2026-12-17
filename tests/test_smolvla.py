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
            ("MEAN_STD", {"other.mean": lo}, x),
        )
        for mode, values, expected in cases:
            stats = {
                (k if "." in k else f"observation.state.{k}"): v
                for k, v in values.items()
            }
            step = stats_step(mode, **stats)
            with self.subTest(mode=mode, has_stats=bool(values)):
                y = affine(step, "observation.state")(x)
                torch.testing.assert_close(y, expected, rtol=1e-6, atol=1e-6)
                back = affine(step, "observation.state", inverse=True)(y)
                torch.testing.assert_close(back[:, 1:], x[:, 1:], rtol=1e-5, atol=1e-5)
        for step, key, message in (
            (stats_step("MEAN_STD"), "observation.state", "needs stats"),
            (
                stats_step("MEAN_STD", **{"observation.state.mean": lo}),
                "observation.state",
                "needs stats",
            ),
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

    def test_resize_with_pad(self):
        from velta.lerobot._smolvla import ResizeWithPad, make_resizer

        for shape, target in (
            ((48, 64), (64, 64)),
            ((64, 48), (64, 64)),
            ((80, 60), (64, 64)),
            ((32, 32), (64, 64)),
            ((64, 64), (64, 64)),
        ):
            with self.subTest(shape=shape, target=target):
                x = torch.rand(1, 3, *shape)
                resizer = make_resizer(shape, target)
                h, w = shape
                th, tw = target
                ratio = max(w / tw, h / th)
                rh, rw = int(h / ratio), int(w / ratio)
                resized = F.interpolate(
                    x, size=(rh, rw), mode="bilinear", align_corners=False
                )
                expected = F.pad(resized, (tw - rw, 0, th - rh, 0), value=0.0)
                torch.testing.assert_close(resizer(x), expected, atol=1e-6, rtol=0)
                if not isinstance(resizer, nn.Identity):
                    program = velta.compile(resizer, (x,))
                    y = program.run_numpy(x.numpy())
                    np.testing.assert_allclose(y, expected.numpy(), atol=1e-6, rtol=0)
                if shape != target and target != (2 * h, 2 * w):
                    self.assertIsInstance(resizer, ResizeWithPad)

    def test_generalized_smolvla_layouts(self):
        """SO-100 (1 cam, 48x64 -> 64x64, 6-DOF, 0.75x expert) & 3-cam smolvla_base."""
        from velta.lerobot import _processors as lu
        from velta.lerobot._smolvla import (
            Prefix,
            Step,
            Vision,
            WholePolicy,
            make_resizer,
            whole_policy,
        )

        def write_safetensors(path, arrays):
            header = {}
            blobs = []
            offset = 0
            for name, arr in arrays.items():
                raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
                header[name] = {
                    "dtype": "F32",
                    "shape": list(arr.shape),
                    "data_offsets": [offset, offset + len(raw)],
                }
                blobs.append(raw)
                offset += len(raw)
            hbytes = json.dumps(header).encode()
            with Path(path).open("wb") as file:
                file.write(len(hbytes).to_bytes(8, "little") + hbytes + b"".join(blobs))

        def make_checkpoint(
            directory,
            *,
            cam_shapes,
            state_dim,
            action_dim,
            chunk_size,
            empty_cameras=0,
            expert_width=44,
            expert_mlp=128,
            depth=2,
            attention_mode="cross_attn",
            every=2,
        ):
            directory = Path(directory)
            # Tiny SmolVLA: dim=4, grid=8 (128x128), patch=16, scale_factor=4 -> 4 img tokens/cam.
            vis = Vision(dim=4, grid=8, depth=1).eval()
            cross_layers = [
                ("cross" in attention_mode) and not (every > 0 and i % every == 0)
                for i in range(depth)
            ]
            # Prefix length doesn't affect weights; use a dummy length=16 to generate weights.
            stp = Step(
                16,
                dim=4,
                depth=depth,
                chunk=chunk_size,
                width=expert_width,
                hidden=expert_mlp,
                max_action_dim=16,
                cross_layers=cross_layers,
            ).eval()
            pfx = Prefix(
                16,
                stp.layers,
                dim=4,
                max_state_dim=16,
                cross_layers=cross_layers,
            ).eval()
            embed = torch.randn(32, 60)

            vlm = "model.vlm_with_expert.vlm.model."
            exp = "model.vlm_with_expert.lm_expert."
            v = vlm + "vision_model."
            weights = {}

            def add(module, prefix):
                for k, t in module.state_dict().items():
                    weights[prefix + k] = t.detach().numpy()

            add(vis.patch, v + "embeddings.patch_embedding.")
            add(vis.position, v + "embeddings.position_embedding.")
            add(vis.layers, v + "encoder.layers.")
            add(vis.post, v + "post_layernorm.")
            add(vis.proj, vlm + "connector.modality_projection.proj.")
            add(pfx.layers, vlm + "text_model.layers.")
            add(pfx.state_proj, "model.state_proj.")
            for name, module in stp.named_children():
                path = exp if name in ("layers", "norm") else "model."
                add(module, path + name + ".")
            weights[vlm + "text_model.embed_tokens.weight"] = embed.numpy()
            write_safetensors(directory / "model.safetensors", weights)

            input_features = {
                f"observation.images.cam{i}": {"type": "VISUAL", "shape": [3, *hw]}
                for i, hw in enumerate(cam_shapes)
            }
            for i in range(empty_cameras):
                input_features[f"observation.images.empty_camera_{i}"] = {
                    "type": "VISUAL",
                    "shape": [3, 480, 640],
                }
            input_features["observation.state"] = {
                "type": "STATE",
                "shape": [state_dim],
            }
            config = {
                "type": "smolvla",
                "n_obs_steps": 1,
                "input_features": input_features,
                "output_features": {
                    "action": {"type": "ACTION", "shape": [action_dim]}
                },
                "chunk_size": chunk_size,
                "n_action_steps": chunk_size,
                "max_state_dim": 16,
                "max_action_dim": 16,
                "resize_imgs_with_padding": [128, 128],
                "empty_cameras": empty_cameras,
                "num_steps": 2,
                "attention_mode": attention_mode,
                "self_attn_every_n_layers": every,
            }
            (directory / "config.json").write_text(json.dumps(config))
            norm_stats = {
                "observation.state.mean": np.zeros(state_dim, dtype="f4"),
                "observation.state.std": np.ones(state_dim, dtype="f4"),
                "action.mean": np.zeros(action_dim, dtype="f4"),
                "action.std": np.ones(action_dim, dtype="f4"),
            }
            write_safetensors(directory / "stats.safetensors", norm_stats)
            pre = {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "state_file": "stats.safetensors",
                        "config": {
                            "features": input_features,
                            "norm_map": {"VISUAL": "IDENTITY", "STATE": "MEAN_STD"},
                            "eps": 1e-8,
                        },
                    }
                ]
            }
            post = {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "state_file": "stats.safetensors",
                        "config": {
                            "features": config["output_features"],
                            "norm_map": {"ACTION": "MEAN_STD"},
                            "eps": 1e-8,
                        },
                    }
                ]
            }
            (directory / "policy_preprocessor.json").write_text(json.dumps(pre))
            (directory / "policy_postprocessor.json").write_text(json.dumps(post))

        cases = (
            # SO-100/SO-101 style: 1 non-square camera + 2 empty camera slots, 6-DOF, 0.75x width.
            dict(
                cam_shapes=[(48, 64)],
                state_dim=6,
                action_dim=6,
                chunk_size=4,
                empty_cameras=2,
                expert_width=44,
                expert_mlp=128,
            ),
            # smolvla_base style: 3 square cameras, 6-DOF, pure self_attn mode.
            dict(
                cam_shapes=[(64, 64), (64, 64), (128, 128)],
                state_dim=6,
                action_dim=6,
                chunk_size=5,
                empty_cameras=0,
                expert_width=44,
                expert_mlp=128,
                attention_mode="self_attn",
            ),
            # Full state_dim == max_state_dim (zero padding).
            dict(
                cam_shapes=[(64, 64)],
                state_dim=16,
                action_dim=16,
                chunk_size=3,
                empty_cameras=1,
            ),
        )
        for case in cases:
            with (
                self.subTest(**case),
                torch.random.fork_rng(devices=[]),
                torch.no_grad(),
                TemporaryDirectory() as tmp,
            ):
                torch.manual_seed(7)
                make_checkpoint(tmp, **case)
                model, inputs = whole_policy(tmp, token_length=3, fixed_noise_seed=0)
                self.assertEqual(len(inputs), len(case["cam_shapes"]) + 2)
                xs = [
                    torch.rand(x.shape)
                    if x.ndim == 4
                    else (
                        torch.randint(0, 32, x.shape, dtype=torch.int32)
                        if x.dtype == torch.int32
                        else torch.randn(x.shape)
                    )
                    for x in inputs
                ]
                program = velta.compile(model, tuple(xs), arithmetic="float32")
                y = program.run_numpy(*(x.numpy() for x in xs))
                expected = model(*xs).numpy()
                self.assertEqual(y.shape, (1, case["chunk_size"], case["action_dim"]))
                np.testing.assert_allclose(y, expected, atol=1e-5, rtol=0)
        # Keep unused imports referenced cleanly if needed.
        self.assertTrue(
            callable(lu.affine) and callable(WholePolicy) and callable(make_resizer)
        )
