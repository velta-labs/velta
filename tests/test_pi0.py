"""Offline, reduced LeRobot PI0 and PI0.5 policies in one file, compared with LeRobot."""

import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import velta

TASK = "pick up the cube"
PROMPT = "Task: pick up the cube, State: 12 200 7;\nAction: "


@unittest.skipUnless(
    find_spec("lerobot") and find_spec("transformers"), "Install lerobot[pi] 0.7.1"
)
class TestPi0(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from velta.lerobot import _pi0 as pi0

        cls.tmp = TemporaryDirectory()
        cls.checkpoints, cls.cases, cls.programs = {}, {}, {}
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            for kind in ("pi0", "pi05"):
                checkpoint = Path(cls.tmp.name) / kind
                pi0.save_sample(pi0.sample(kind), checkpoint)
                cls.checkpoints[kind] = checkpoint
            # PI0 freezes the task. PI0.5 takes its padded prompt tokens.
            cls.cases["pi0"] = cls.case("pi0", task=TASK)
            cls.cases["pi05"] = cls.case("pi05", tokens=cls.tokens("pi05", PROMPT))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def tokens(cls, kind, text, length=48):
        import torch

        from velta.lerobot import _pi0 as pi0

        ids = pi0.tokenize(cls.checkpoints[kind], text, local_files_only=True)
        tokens = torch.zeros(1, length, dtype=torch.int32)
        tokens[0, : len(ids)] = torch.tensor(ids)
        return tokens

    @classmethod
    def case(cls, kind, *, task=None, tokens=None, **options):
        """(policy, inputs, LeRobot float32 actions) on frames, state and noise."""
        import torch

        from velta.lerobot import _pi0 as pi0

        checkpoint = cls.checkpoints[kind]
        length = None if tokens is None else tokens.shape[1]
        model, inputs = pi0.whole_policy(
            checkpoint, task, token_length=length, **options
        )
        generator = torch.Generator().manual_seed(1)
        inputs = pi0.random_inputs(model, inputs, generator, tokens=tokens)
        policy = pi0.load(checkpoint)
        eager = pi0.reference(
            policy, checkpoint, model.keys, *inputs, task=task, noise=model.noise
        )
        return model, inputs, eager.numpy()

    def program(self, kind, arithmetic):
        if (kind, arithmetic) not in self.programs:
            model, inputs, _ = self.cases[kind]
            program = velta.compile(model, inputs, arithmetic=arithmetic)
            self.programs[kind, arithmetic] = program
        return self.programs[kind, arithmetic]

    def test_inputs(self):
        cameras = ["observation.images.top", "observation.images.wrist"]
        expected = {
            "pi0": (cameras + ["observation.state", "noise"], [(1, 3), (1, 4, 8)]),
            "pi05": (cameras + ["noise", "tokens"], [(1, 4, 8), (1, 48)]),
        }
        for kind, (keys, shapes) in expected.items():
            model, inputs, eager = self.cases[kind]
            self.assertEqual(model.keys, keys)
            # The wrist camera is resized and padded to 16x16 inside the file.
            self.assertEqual(
                [tuple(x.shape) for x in inputs[:2]], [(1, 3, 16, 16), (1, 3, 12, 20)]
            )
            self.assertEqual([tuple(x.shape) for x in inputs[2:]], shapes)
            self.assertEqual(eager.shape, (1, 4, 2))

    def test_single_file(self):
        from tests.test_native import standalone
        from velta import _native

        for kind in ("pi0", "pi05"):
            _, inputs, eager = self.cases[kind]
            arrays = tuple(x.numpy() for x in inputs)
            for arithmetic, tol in (
                ("float32", 1e-5),
                ("bf16-int8", 0.05),
                ("bf16-int4", 0.1),
            ):
                with self.subTest(kind=kind, arithmetic=arithmetic):
                    program = self.program(kind, arithmetic)
                    data = program.to_bytes()
                    loaded = velta.load(data)
                    self.assertEqual(loaded.to_bytes(), data)
                    self.assertEqual(loaded.parameter_bytes, program.parameter_bytes)
                    y = loaded.run_numpy(*arrays)
                    self.assertEqual(y.tobytes(), program.run_numpy(*arrays).tobytes())
                    np.testing.assert_allclose(y, eager, atol=tol, rtol=0)
                    if arithmetic == "float32":
                        continue
                    # The same bits from NumPy, libvelta and standalone velta-run.
                    for run in (_native.run_exact, standalone):
                        self.assertEqual(y.tobytes(), run(loaded, *arrays).tobytes())

    def test_single_file_cuda(self):
        from tests.test_cuda import cuda_exact

        for kind, (_, inputs, _) in self.cases.items():
            arrays = tuple(x.numpy() for x in inputs)
            for arithmetic in ("bf16-int8", "bf16-int4"):
                loaded = velta.load(self.program(kind, arithmetic).to_bytes())
                actual = cuda_exact(self, loaded, *arrays)
                self.assertEqual(loaded.run_numpy(*arrays).tobytes(), actual.tobytes())

    def test_runtime_tokens(self):
        """PI0 with runtime token IDs, including a prompt of padding only."""
        import torch

        tokens = self.tokens("pi0", TASK)
        model, inputs, eager = self.case("pi0", tokens=tokens)
        _, _, frozen = self.cases["pi0"]
        # Same instruction and paired noise as the frozen task.
        np.testing.assert_allclose(eager, frozen, atol=1e-5, rtol=0)
        program = velta.compile(model, inputs)
        y = program.run_numpy(*(x.numpy() for x in inputs))
        np.testing.assert_allclose(y, eager, atol=1e-5, rtol=0)
        pad = torch.zeros_like(tokens)
        _, inputs, eager = self.case("pi0", tokens=pad)
        y = program.run_numpy(*(x.numpy() for x in inputs))
        np.testing.assert_allclose(y, eager, atol=1e-5, rtol=0)

    def test_weights_shared(self):
        """Both cameras share SigLIP, and ten Euler steps share one expert."""
        from velta.lerobot import _pi0 as pi0

        for kind, width in (("pi0", 4), ("pi05", 2)):
            arithmetic = "float32" if width == 4 else "bf16-int8"
            model, inputs, _ = self.cases[kind]
            ten = self.program(kind, arithmetic)
            task = TASK if kind == "pi0" else None
            length = None if task else 48
            one, _ = pi0.whole_policy(
                self.checkpoints[kind], task, token_length=length, steps=1
            )
            one = velta.compile(one, inputs, arithmetic=arithmetic)
            # Each extra step stores only one 32-wide time embedding.
            extra = ten.parameter_bytes - one.parameter_bytes
            self.assertEqual(extra, 9 * 32 * width)
            self.assertEqual(ten.arena_bytes, one.arena_bytes)
            self.assertEqual((ten.macs - one.macs) % 9, 0)
            # Two patch convolutions, one stored kernel.
            convs = [s for s in ten._plan if "patch" in s.path]
            self.assertEqual(len(convs), 2)
            self.assertIs(convs[0].op.weight, convs[1].op.weight)

    def test_parameter_bytes(self):
        """The shape-only count matches compiled files, then sizes the full model."""
        from examples import pi0

        for kind in ("pi0", "pi05"):
            model = self.cases[kind][0]
            for arithmetic in ("float32", "bf16-int8", "bf16-int4"):
                with self.subTest(kind=kind, arithmetic=arithmetic):
                    program = self.program(kind, arithmetic)
                    predicted = pi0.parameter_bytes(model, arithmetic)
                    self.assertEqual(predicted, program.parameter_bytes)
        # PaliGemma 3B and the 300M expert with three 224x224 cameras on the
        # meta device. The 257,152-token table is left out with a frozen task.
        full = pi0.full_size("pi0")
        sizes = [
            pi0.parameter_bytes(full, a) for a in ("float32", "bf16-int8", "bf16-int4")
        ]
        self.assertEqual(sizes, [10_411_635_245, 2_610_056_147, 1_386_289_107])
        self.assertLess(sizes[2], 1.5 * 2**30)  # Leaves most of an 8 GB board free.

    def test_unsupported(self):
        from velta.lerobot import _pi0 as pi0

        with self.assertRaisesRegex(ValueError, "discretized state"):
            pi0.whole_policy(self.checkpoints["pi05"], TASK)
        with self.assertRaisesRegex(ValueError, "0 < L < 256"):
            pi0.whole_policy(self.checkpoints["pi0"], token_length=256)
        with self.assertRaisesRegex(ValueError, "either a task or token_length"):
            pi0.whole_policy(self.checkpoints["pi0"])
        with TemporaryDirectory() as checkpoint:
            pi0.save_sample(pi0.sample("pi0", use_relative_actions=True), checkpoint)
            with self.assertRaisesRegex(ValueError, "relative actions"):
                pi0.whole_policy(checkpoint, TASK)

    def test_export_command(self):
        from velta.__main__ import main

        runs = (
            ("pi0", ["--task", TASK, "--fixed-noise", "0"], "bf16-int8", 3),
            ("pi0", ["--tokens", "48"], "bf16-int4", 5),
            ("pi05", ["--tokens", "48", "--fixed-noise", "0"], "bf16-int4", 3),
        )
        with TemporaryDirectory() as tmp:
            for kind, options, arithmetic, count in runs:
                with self.subTest(kind=kind, options=options):
                    output = Path(tmp) / f"{kind}-{len(options)}.velta"
                    args = ["export", "lerobot", str(self.checkpoints[kind])]
                    args += ["-o", str(output), "--arithmetic", arithmetic]
                    args += ["--max-error", "0.1", "--no-bench", *options]
                    with redirect_stdout(StringIO()) as report:
                        main(args)
                    self.assertIn(f"Policy: {kind}", report.getvalue())
                    self.assertIn("libvelta (exact)", report.getvalue())
                    program = velta.load(output.read_bytes())
                    self.assertEqual(len(program.input_shapes), count)
            # Held-out samples with real prompt tokens.
            model, inputs, _ = self.cases["pi05"]
            eval_file = Path(tmp) / "eval.npz"
            np.savez(eval_file, *(np.stack([x.numpy()] * 2) for x in inputs))
            output = Path(tmp) / "held-out.velta"
            args = [
                "export",
                "lerobot",
                str(self.checkpoints["pi05"]),
                "-o",
                str(output),
            ]
            args += ["--tokens", "48", "--eval", str(eval_file), "--max-error", "1e-5"]
            with redirect_stdout(StringIO()) as report:
                main([*args, "--no-bench"])
            self.assertIn("held-out, n=2", report.getvalue())


if __name__ == "__main__":
    unittest.main()
