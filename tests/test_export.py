"""Offline CLI checks, including the NumPy-only installation."""

import json
import os
import stat
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import velta
from velta import _native
from velta.__main__ import main


@unittest.skipIf(find_spec("lerobot"), "needs an installation without LeRobot")
class TestInstall(unittest.TestCase):
    def test_install_hint(self):
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            main(["export", "lerobot", "missing", "-o", "unused.velta"])
        self.assertIn("pip install -e '.[lerobot]'", err.getvalue())


@unittest.skipUnless(find_spec("lerobot"), "Install the lerobot extra")
class TestExport(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.output = self.path / "policy.velta"

    def export(self, *flags, checkpoint=None):
        with redirect_stdout(StringIO()) as report:
            main(
                [
                    "export",
                    "lerobot",
                    str(checkpoint or self.path),
                    "-o",
                    str(self.output),
                    *map(str, flags),
                ]
            )
        return report.getvalue()

    def error(self, message, *flags):
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exit:
            self.export(*flags)
        self.assertEqual(exit.exception.code, 2)
        self.assertIn(message, err.getvalue())
        self.assertEqual(len(err.getvalue().splitlines()), 1)

    def act(self):
        from torch import nn

        from tests.test_act import sample_small
        from velta.lerobot._act import save_sample

        # Exercise real GPTQ without allocating ResNet's 4608 x 4608 Grams.
        def backbone(**kwargs):
            model = nn.Module()
            model.layer4 = nn.Conv2d(3, 8, 3, stride=16)
            model.fc = nn.Linear(8, 1)
            return model

        stub = patch("torchvision.models.resnet18", backbone)
        stub.start()
        self.addCleanup(stub.stop)
        policy, inputs = sample_small()
        save_sample(policy, self.path)
        return tuple(x.numpy() for x in inputs)

    def test_act(self):
        inputs = self.act()
        # Exported files get the mode open() gives, not the private temporary 0600.
        self.addCleanup(os.umask, os.umask(0o027))
        for mode in ("float32", "bf16-int8"):
            with (
                self.subTest(mode=mode),
                patch(
                    "os.umask",
                    side_effect=AssertionError("export must not mutate umask"),
                ),
            ):
                report = self.export(
                    "--arithmetic",
                    mode,
                    "--threads",
                    2,
                    "--max-error",
                    0.1 if mode == "bf16-int8" else 1e-5,
                )
                for text in (
                    "Export & Verification Report",
                    "Policy: act",
                    "Inputs: [0] observation.images.top float32",
                    "Output: float32 (1, 3, 14)",
                    "not evaluated (synthetic smoke)",
                    "LeRobot eager float32",
                    "parameter_bytes",
                    "arena_bytes",
                    "MiB",
                    "libvelta (exact)",
                    "threads: 2",
                    "median",
                    "p95",
                    "Numerical comparison only. Robot task success has not been evaluated.",
                ):
                    self.assertIn(text, report)
                self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o640)
                data = self.output.read_bytes()
                program = velta.load(data)
                self.assertEqual(program.arithmetic, mode)
                self.assertEqual(
                    program.input_names,
                    ("observation.images.top", "observation.state"),
                )
                self.assertEqual(program.output_names, ("action",))
                self.assertEqual(
                    program.metadata,
                    {
                        "schema": "velta.lerobot.v1",
                        "policy_family": "act",
                        "checkpoint": self.path.name,
                        "revision": None,
                        "chunk_size": 3,
                        "n_action_steps": 3,
                        "n_obs_steps": 1,
                        "input_roles": {
                            "observation.images.top": "image",
                            "observation.state": "state",
                        },
                    },
                )
                self.assertIn("Metadata: velta.lerobot.v1 | chunk_size 3", report)
                self.assertIn(
                    "backend: native | device: cpu | mode: exact | threads: 2", report
                )
                expected = program.run_numpy(*inputs)
                self.assertEqual(expected.shape, (1, 3, 14))
                actual = _native.run_exact(program, *inputs)
                if mode == "float32":
                    np.testing.assert_allclose(actual, expected, atol=1e-5)
                else:
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                self.error("File exists")
                self.assertEqual(self.output.read_bytes(), data)
                self.output.unlink()

    def test_act_cuda(self):
        from tests.test_cuda import MODEL, X, cuda_exact

        cuda_exact(self, velta.load(MODEL), X)
        inputs = self.act()
        report = self.export(
            "--device",
            "cuda",
            "--mode",
            "fast",
            "--arithmetic",
            "bf16-int8",
            "--max-error",
            0.1,
        )
        self.assertIn("libvelta (fast) on cuda", report)
        self.assertIn("median", report)
        program = velta.load(self.output, device="cuda", mode="fast")
        np.testing.assert_allclose(
            program(*inputs), program.run_numpy(*inputs), atol=0.01
        )

    def test_calibration_and_eval(self):
        image, state = self.act()
        train, test = self.path / "train.npz", self.path / "test.npz"
        np.savez(train, np.stack([image, image]), np.stack([state, state]))
        np.savez(test, np.stack([image] * 3), np.stack([-state] * 3))
        args = "--arithmetic", "bf16-int8", "--no-bench", "--calibration", train
        report = self.export(*args, "--samples", 1)
        self.assertIn("GPTQ: 1 samples, estimated Gram", report)
        self.assertIn("in-sample, n=1", report)
        self.assertIn("Latency: skipped", report)
        fitted = self.output.read_bytes()
        self.output.unlink()
        report = self.export(*args, "--eval", test)
        self.assertIn("held-out, n=3", report)
        self.output.unlink()
        report = self.export("--arithmetic", "bf16-int8", "--no-bench", "--eval", test)
        self.assertIn("held-out, n=3", report)
        self.assertNotEqual(self.output.read_bytes(), fitted)
        self.output.unlink()
        self.error("exceeds --max-error", *args, "--eval", test, "--max-error", 0)
        self.error("separate", *args, "--eval", train)
        self.assertFalse(self.output.exists())

    def test_errors(self):
        (self.path / "config.json").write_text('{"type":"unknown"}')
        self.error("Expected act, diffusion, smolvla, pi0 or pi05")
        self.error("--samples must be positive", "--samples", 0)
        self.error("--max-error must be finite", "--max-error", "nan")
        image, state = self.act()
        archive = self.path / "obs.npz"
        np.savez(archive, image[None], np.stack([state, state]))
        self.error("sample counts", "--eval", archive)
        np.savez(archive, image[None], state[None].astype("f8"))
        self.error("arr_1 float32", "--eval", archive)
        np.savez(archive, image[None], state[None] * np.nan)
        self.error("Non-finite", "--eval", archive)
        stats = self.path / "policy_postprocessor.json"
        config = json.loads(stats.read_text())
        del config["steps"][0]["state_file"]
        stats.write_text(json.dumps(config))
        self.error("needs stats")
        self.assertFalse(self.output.exists())

    def test_python_api_and_overwrite(self):
        from velta.lerobot import VeltaPolicy, export

        image, state = self.act()
        self.output.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            export(self.path, self.output, bench=False)
        self.assertEqual(self.output.read_bytes(), b"keep")
        with redirect_stdout(StringIO()):
            program = export(
                self.path, self.output, backend="numpy", bench=False, overwrite=True
            )
        self.assertEqual(program.backend, "numpy")
        self.assertEqual(self.output.read_bytes(), program.to_bytes())
        policy = VeltaPolicy(self.output)
        action = policy.select_action(
            {"observation.state": state, "observation.images.top": image}
        )
        self.assertEqual(action.shape, (1, 14))
        for options, message in (
            (dict(backend="numpy", mode="fast"), "fast"),
            (dict(task="pick", tokens=3), "either task or tokens"),
            (dict(revision="main"), "--revision applies to Hugging Face"),
        ):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, message):
                export(self.path, self.path / "other.velta", **options)
        self.assertFalse((self.path / "other.velta").exists())

    def test_fast_requires_native(self):
        self.act()
        with patch.object(_native, "available", return_value=False):
            with patch.object(_native, "_lib", side_effect=RuntimeError("no lib")):
                self.error("no lib", "--mode", "fast", "--no-bench")
        self.assertFalse(self.output.exists())

    def test_hub_and_fallback(self):
        self.act()
        snapshot = self.path / "snapshots" / ("a" * 40)
        snapshot.parent.mkdir()
        snapshot.symlink_to(self.path, target_is_directory=True)
        with (
            patch(
                "huggingface_hub.snapshot_download", return_value=str(snapshot)
            ) as download,
            patch.object(_native, "available", return_value=False),
        ):
            report = self.export("--no-bench", checkpoint="org/policy")
        download.assert_called_once_with("org/policy")
        self.assertIn(f"org/policy @ {snapshot.name}", report)
        self.assertIn("NumPy reference", report)
        meta = velta.load(self.output.read_bytes()).metadata
        self.assertEqual(
            (meta["checkpoint"], meta["revision"]), ("org/policy", snapshot.name)
        )
        self.output.unlink()
        with patch(
            "huggingface_hub.snapshot_download", return_value=str(snapshot)
        ) as download:
            self.export(
                "--no-bench", "--revision", "v1", "--backend", "numpy",
                checkpoint="org/policy",
            )  # fmt: skip
        download.assert_called_once_with("org/policy", revision="v1")

    def test_smolvla(self):
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import (
            SmolVLAConfig,
            SmolVLAPolicy,
        )

        from velta.lerobot import _smolvla as smolvla

        features = {
            f"observation.images.{k}": {"type": "VISUAL", "shape": [3, 256, 256]}
            for k in ("front", "wrist")
        }
        features["observation.state"] = {"type": "STATE", "shape": [8]}
        config = dict(
            type="smolvla",
            input_features=features,
            output_features={"action": {"type": "ACTION", "shape": [7]}},
            resize_imgs_with_padding=[512, 512],
            chunk_size=50,
            max_state_dim=32,
            max_action_dim=32,
            empty_cameras=0,
            num_steps=1,
            vlm_model_name=str(self.path),
        )
        (self.path / "config.json").write_text(json.dumps(config))
        for name, step in (("pre", "normalizer"), ("post", "unnormalizer")):
            processor = dict(
                registry_name=step + "_processor",
                config=dict(
                    features={**features, **config["output_features"]}, norm_map={}
                ),
            )
            (self.path / f"policy_{name}processor.json").write_text(
                json.dumps({"steps": [processor]})
            )
        self.error("requires --task TEXT or --tokens L")
        self.error("not allowed", "--task", "pick", "--tokens", 3)

        # Keep the real builder, tracing and runtime. Substitute reduced weights
        # and capture the inputs sent to LeRobot without downloading a VLM.
        def load(path, tokens):
            self.assertEqual(tokens, 3)
            vision = smolvla.Vision(dim=4, grid=32, depth=0)
            step = smolvla.Step(132, dim=4, depth=2)
            prefix = smolvla.Prefix(132, step.layers, dim=4)
            return vision, prefix, step, torch.randn(50, 60)

        policy = unittest.mock.Mock(
            config=SmolVLAConfig.from_pretrained(
                self.path, cli_overrides=["--device=cpu"]
            )
        )
        policy.predict_action_chunk.return_value = torch.zeros(1, 50, 7)
        with (
            patch.object(smolvla, "load", load),
            patch.object(smolvla, "tokenize", return_value=[1, 2, 3]) as tokenize,
            patch.object(SmolVLAPolicy, "from_pretrained", return_value=policy),
            patch(
                "lerobot.policies.factory.make_pre_post_processors",
                return_value=(dict, lambda x: x),
            ),
        ):
            report = self.export(
                "--task", "pick", "--fixed-noise", 42, "--mode", "fast", "--no-bench"
            )
            tokenize.assert_called_once_with(self.path, "pick", local_files_only=True)
            self.assertIn("Policy: smolvla", report)
            self.assertIn("libvelta (fast)", report)
            self.assertEqual(len(velta.load(self.output.read_bytes()).input_shapes), 3)
            call = policy.predict_action_chunk.call_args
            self.assertEqual(call.args[0]["task"], "pick")
            torch.testing.assert_close(
                call.kwargs["noise"],
                torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(42)),
            )
            self.output.unlink()
            image = np.zeros((1, 1, 3, 256, 256), "f4")
            noise = np.ones((1, 1, 50, 32), "f4")
            ids = np.array([[[4, 3, 2]]], "i4")
            archive = self.path / "eval.npz"
            np.savez(archive, image, image, np.zeros((1, 1, 8), "f4"), noise, ids)
            report = self.export("--tokens", 3, "--eval", archive, "--no-bench")
            self.assertIn("held-out, n=1", report)
            self.assertEqual(len(velta.load(self.output.read_bytes()).input_shapes), 5)
            call = policy.predict_action_chunk.call_args
            np.testing.assert_array_equal(
                call.args[0]["observation.language.tokens"], ids[0]
            )
            np.testing.assert_array_equal(call.kwargs["noise"], noise[0])
