"""Offline, random-init LeRobot Diffusion Policy in one file, compared with LeRobot."""

import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import velta


@unittest.skipUnless(
    find_spec("lerobot") and find_spec("diffusers"), "Install lerobot[diffusion] 0.7.1"
)
class TestDiffusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from velta.lerobot import _diffusion as diffusion

        cls.tmp = TemporaryDirectory()
        cls.checkpoint = Path(cls.tmp.name)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            diffusion.save_sample(diffusion.sample(), cls.checkpoint)
            cls.model, inputs = diffusion.whole_policy(cls.checkpoint)
            generator = torch.Generator().manual_seed(1)
            cls.inputs = diffusion.random_inputs(cls.model, inputs, generator)
            policy = diffusion.load(cls.checkpoint)
            keys = cls.model.keys
            cls.eager = diffusion.reference(policy, cls.checkpoint, keys, *cls.inputs)
        cls.arrays = tuple(x.numpy() for x in cls.inputs)
        cls.programs = {}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def program(self, arithmetic):
        if arithmetic not in self.programs:
            program = velta.compile(self.model, self.inputs, arithmetic=arithmetic)
            self.programs[arithmetic] = program
        return self.programs[arithmetic]

    def test_inputs(self):
        self.assertEqual(
            self.model.keys, ["observation.images.top", "observation.state", "noise"]
        )
        shapes = [x.shape for x in self.arrays]
        # Two observation steps, then a start row and nine DDPM variance rows.
        self.assertEqual(shapes, [(1, 2, 3, 48, 48), (1, 2, 2), (1, 10, 16, 2)])
        self.assertEqual(self.eager.shape, (1, 8, 2))

    def test_single_file(self):
        from tests.test_cuda import cuda_exact
        from tests.test_native import standalone
        from velta import _native

        for arithmetic, tol in (
            ("float32", 1e-5),
            ("bf16-int8", 0.05),
            ("bf16-int4", 0.1),
        ):
            with self.subTest(arithmetic=arithmetic):
                program = self.program(arithmetic)
                data = program.to_bytes()
                loaded = velta.load(data)
                self.assertEqual(loaded.to_bytes(), data)
                self.assertEqual(loaded.parameter_bytes, program.parameter_bytes)
                y = loaded.run_numpy(*self.arrays)
                self.assertEqual(y.tobytes(), program.run_numpy(*self.arrays).tobytes())
                np.testing.assert_allclose(y, self.eager.numpy(), atol=tol, rtol=0)
                if arithmetic == "bf16-int8":
                    # The same bits from NumPy, libvelta, velta-run and CUDA.
                    for run in (_native.run_exact, standalone):
                        self.assertEqual(
                            y.tobytes(), run(loaded, *self.arrays).tobytes()
                        )
                    cuda = cuda_exact(self, loaded, *self.arrays)
                    self.assertEqual(y.tobytes(), cuda.tobytes())

    def test_steps_share_weights(self):
        from velta.lerobot import _diffusion as diffusion

        ten = self.program("bf16-int8")
        one, inputs = diffusion.whole_policy(self.checkpoint, steps=1)
        self.assertEqual((len(one.steps), inputs[-1].shape[1]), (1, 1))
        one = velta.compile(one, inputs, arithmetic="bf16-int8")
        # Each extra step adds only a 16-wide time embedding and a few scalars.
        per_step = 2 * (16 + 8)
        self.assertLessEqual(ten.parameter_bytes - one.parameter_bytes, 9 * per_step)
        # Nine more U-Net calls of equal size.
        extra = ten.macs - one.macs
        self.assertEqual((extra > 0, extra % 9), (True, 0))

    def test_fixed_noise_and_ddim(self):
        import torch

        from velta.lerobot import _diffusion as diffusion

        for options in ({}, {"noise_scheduler_type": "DDIM", "num_inference_steps": 4}):
            with (
                self.subTest(**options),
                torch.random.fork_rng(devices=[]),
                torch.no_grad(),
                TemporaryDirectory() as checkpoint,
            ):
                torch.manual_seed(2)
                diffusion.save_sample(diffusion.sample(**options), checkpoint)
                model, inputs = diffusion.whole_policy(checkpoint, fixed_noise_seed=3)
                self.assertNotIn("noise", model.keys)
                shape = (1, 16, 2) if options else (1, 10, 16, 2)
                self.assertEqual(tuple(model.noise.shape), shape)
                xs = diffusion.random_inputs(model, inputs)
                policy = diffusion.load(checkpoint)
                eager = diffusion.reference(
                    policy, checkpoint, model.keys, *xs, noise=model.noise
                )
                program = velta.compile(model, xs)
                y = program.run_numpy(*(x.numpy() for x in xs))
                np.testing.assert_allclose(y, eager.numpy(), atol=1e-5, rtol=0)

    def test_resize_shape(self):
        import torch

        from velta.lerobot import _diffusion as diffusion

        for options in (
            {"resize_shape": (44, 44), "crop_shape": (40, 40)},
            {"resize_shape": (36, 36), "crop_shape": None},
        ):
            with (
                self.subTest(**options),
                torch.random.fork_rng(devices=[]),
                torch.no_grad(),
                TemporaryDirectory() as checkpoint,
            ):
                torch.manual_seed(4)
                diffusion.save_sample(diffusion.sample(**options), checkpoint)
                model, inputs = diffusion.whole_policy(checkpoint, fixed_noise_seed=5)
                xs = diffusion.random_inputs(model, inputs)
                policy = diffusion.load(checkpoint)
                eager = diffusion.reference(
                    policy, checkpoint, model.keys, *xs, noise=model.noise
                )
                program = velta.compile(model, xs)
                y = program.run_numpy(*(x.numpy() for x in xs))
                np.testing.assert_allclose(y, eager.numpy(), atol=1e-5, rtol=0)

    def test_unsupported(self):
        from velta.lerobot import _diffusion as diffusion

        policy = diffusion.sample()
        policy.config.prediction_type = "v_prediction"
        with self.assertRaisesRegex(ValueError, "prediction_type"):
            diffusion.schedule(policy.diffusion)
        policy = diffusion.sample()
        policy.diffusion.noise_scheduler.register_to_config(thresholding=True)
        with self.assertRaisesRegex(ValueError, "thresholding"):
            diffusion.schedule(policy.diffusion)

    def test_export_command(self):
        from velta.__main__ import main

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "policy.velta"
            args = ["export", "lerobot", str(self.checkpoint), "-o", str(output)]
            args += ["--arithmetic", "bf16-int8", "--max-error", "0.05", "--no-bench"]
            with redirect_stdout(StringIO()) as report:
                main([*args, "--fixed-noise", "0"])
            self.assertIn("Policy: diffusion", report.getvalue())
            self.assertIn("libvelta (exact)", report.getvalue())
            program = velta.load(output.read_bytes())
            self.assertEqual(program.input_shapes, ((1, 2, 3, 48, 48), (1, 2, 2)))
            output.unlink()
            eval_file = Path(tmp) / "eval.npz"
            np.savez(eval_file, *(np.stack([x, x]) for x in self.arrays))
            with redirect_stdout(StringIO()) as report:
                main([*args, "--eval", str(eval_file)])
            self.assertIn("held-out, n=2", report.getvalue())
            self.assertEqual(len(velta.load(output.read_bytes()).input_shapes), 3)
