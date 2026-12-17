"""Offline, random-init ACT action chunks compared with LeRobot."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import velta


@unittest.skipUnless(find_spec("lerobot"), "Install lerobot 0.7.1")
class TestACT(unittest.TestCase):
    def test_chunk(self):
        import torch

        from velta.lerobot._act import Inference, load, sample

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            policy, inputs = sample(
                64,
                96,
                dim_model=16,
                dim_feedforward=32,
                n_encoder_layers=1,
                n_vae_encoder_layers=1,
                chunk_size=3,
                n_action_steps=3,
            )
            eager = policy.predict_action_chunk(
                dict(zip(policy.config.input_features, inputs))
            )
            with TemporaryDirectory() as checkpoint:
                policy.save_pretrained(checkpoint)
                policy = load(checkpoint)
            model = Inference(policy.model, inputs[0]).eval()
            arrays = tuple(x.numpy() for x in inputs)
            for mode, tol in (("float32", 1e-5), ("bf16-int8", 0.05)):
                program = velta.compile(model, inputs, arithmetic=mode)
                y = program.run_numpy(*arrays)
                np.testing.assert_allclose(y, eager.numpy(), atol=tol, rtol=0)
                self.assertEqual(y.tobytes(), program.simulate(*arrays).tobytes())

    def test_whole_policy(self):
        import torch

        from tests.test_native import standalone
        from velta import _native
        from velta.lerobot._act import load, reference, save_sample, whole_policy

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            policy, _ = sample_small()
            with TemporaryDirectory() as checkpoint:
                save_sample(policy, checkpoint)
                model, inputs = whole_policy(checkpoint)
                image, state = torch.rand(inputs[0].shape), torch.randn(14)[None]
                eager = reference(load(checkpoint), checkpoint, image, state)
            arrays = image.numpy(), state.numpy()
            torch.testing.assert_close(model(image, state), eager)
            for mode, tol in (("float32", 1e-5), ("bf16-int8", 0.1)):
                program = velta.compile(model, (image, state), arithmetic=mode)
                # The single file runs without the framework.
                loaded = velta.load(program.to_bytes())
                y = loaded.run_numpy(*arrays)
                self.assertEqual(y.tobytes(), program.run_numpy(*arrays).tobytes())
                np.testing.assert_allclose(y, eager.numpy(), atol=tol, rtol=0)
                if mode == "bf16-int8":
                    for run in (type(program).simulate, _native.run_exact, standalone):
                        self.assertEqual(y.tobytes(), run(program, *arrays).tobytes())

    def _camera_models(self):
        import torch

        from velta.lerobot._act import load, reference, save_sample, whole_policy

        def build(**kwargs):
            policy, _ = sample_small(**kwargs)
            with TemporaryDirectory() as checkpoint:
                save_sample(policy, checkpoint)
                model, inputs = whole_policy(checkpoint)
                xs = tuple(
                    (torch.rand if x.ndim == 4 else torch.randn)(x.shape)
                    for x in inputs
                )
                eager = reference(load(checkpoint), checkpoint, *xs)
            return model, xs, eager

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            one, xs1, _ = build()
            two, xs, eager = build(wrist=(48, 64), env_state=5)
        return one, xs1, two, xs, eager

    def test_two_cameras(self):
        import torch

        from tests.test_native import standalone
        from velta import _native

        one, xs1, two, xs, eager = self._camera_models()
        shapes = [tuple(x.shape) for x in xs]
        self.assertEqual(shapes, [(1, 3, 64, 96), (1, 3, 48, 64), (1, 14), (1, 5)])
        # Each camera has its own normalization statistics.
        top, wrist = (two.normalize[i].scale for i in (0, 1))
        self.assertFalse(torch.equal(top, wrist))
        arrays = tuple(x.numpy() for x in xs)
        for mode, tol in (("float32", 1e-5), ("bf16-int8", 0.1)):
            program = velta.compile(two, xs, arithmetic=mode)
            single = velta.compile(one, xs1, arithmetic=mode)
            # Both cameras share one backbone in one file.
            self.assertLessEqual(program.parameter_bytes, single.parameter_bytes * 1.01)
            loaded = velta.load(program.to_bytes())
            self.assertEqual(loaded.parameter_bytes, program.parameter_bytes)
            y = loaded.run_numpy(*arrays)
            np.testing.assert_allclose(y, eager.numpy(), atol=tol, rtol=0)
            if mode == "bf16-int8":
                for run in (_native.run_exact, standalone):
                    self.assertEqual(y.tobytes(), run(program, *arrays).tobytes())

    def test_two_cameras_cuda(self):
        from tests.test_cuda import cuda_exact

        _, _, model, xs, _ = self._camera_models()
        program = velta.compile(model, xs, arithmetic="bf16-int8")
        arrays = tuple(x.numpy() for x in xs)
        actual = cuda_exact(self, program, *arrays)
        self.assertEqual(program.run_numpy(*arrays).tobytes(), actual.tobytes())

    def test_unsupported_checkpoints(self):
        import json

        import torch

        from velta.lerobot._act import input_keys, save_sample, whole_policy

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            policy, _ = sample_small()
            with TemporaryDirectory() as checkpoint:
                save_sample(policy, checkpoint)
                path = Path(checkpoint) / "policy_postprocessor.json"
                config = json.loads(path.read_text())
                config["steps"][0]["config"]["norm_map"]["ACTION"] = "LOG"
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "Unsupported normalization"):
                    whole_policy(checkpoint)
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    whole_policy(checkpoint)
            del policy.config.input_features["observation.state"]
            with self.assertRaisesRegex(ValueError, "observation.state"):
                input_keys(policy.config)


def sample_small(**kwargs):
    from velta.lerobot._act import sample

    options = dict(dim_model=16, dim_feedforward=32, n_encoder_layers=1)
    options.update(n_vae_encoder_layers=1, chunk_size=3, n_action_steps=3)
    return sample(64, 96, **kwargs, **options)
