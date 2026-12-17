"""velta.lerobot without torch or LeRobot: lazy imports and the VeltaPolicy contract."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import velta
from bench._gate import build
from velta._layers import Reshape
from velta.lerobot import VeltaPolicy
from velta.lerobot._adapters import SCHEMA, Checkpoint, metadata, role

ROOT = Path(__file__).resolve().parents[1]


def policy_program(n_action_steps=None, schema=SCHEMA):
    """(1, 4) frames + (1, 4) state -> a (1, 4, 1) chunk with named inputs."""
    frames = np.zeros((1, 4), "f4")
    state = np.zeros((1, 4), "f4")
    program = build(
        "float32", (frames, state), [("add", (0, 1)), (Reshape((1, 4, 1)), (2,))]
    )
    meta = {"schema": schema, "chunk_size": 4, "n_action_steps": n_action_steps}
    if n_action_steps is None:
        del meta["n_action_steps"]
    return program.with_metadata(
        meta,
        input_names=("observation.images.top", "observation.state"),
        output_names=("action",),
    )


class TestLazyImport(unittest.TestCase):
    def test_no_torch_or_lerobot(self):
        code = (
            "import sys, velta, velta.lerobot\n"
            "from velta.lerobot import VeltaPolicy\n"
            "assert 'velta.lerobot._export' not in sys.modules\n"
            "bad = [m for m in ('torch', 'lerobot', 'transformers') if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print(sorted(velta.lerobot.__all__))\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True)
        self.assertEqual(out.strip(), "['VeltaPolicy', 'export']")

    def test_package_never_imports_examples(self):
        for path in (ROOT / "velta").rglob("*.py"):
            text = path.read_text()
            self.assertNotIn("from examples", text, path)
            self.assertNotIn("import examples", text, path)

    def test_unknown_attribute(self):
        import velta.lerobot

        with self.assertRaises(AttributeError):
            velta.lerobot.missing  # noqa: B018


class TestVeltaPolicy(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "policy.velta"
        self.frames = np.arange(4, dtype="f4").reshape(1, 4)
        self.state = np.full((1, 4), 10, "f4")
        self.named = {
            "observation.images.top": self.frames,
            "observation.state": self.state,
            "task": "ignored",
        }

    def test_named_observations_and_metadata_steps(self):
        policy_program(n_action_steps=2).save(self.path)
        policy = VeltaPolicy(self.path)
        self.assertEqual((policy.chunk_size, policy.n_action_steps), (4, 2))
        self.assertEqual(
            policy.input_names, ("observation.images.top", "observation.state")
        )
        self.assertEqual(policy.metadata["schema"], SCHEMA)
        self.assertEqual(
            (policy.backend, policy.device, policy.mode), ("numpy", "cpu", "exact")
        )
        np.testing.assert_array_equal(policy.select_action(self.named), [[10]])
        np.testing.assert_array_equal(policy.select_action(self.named), [[11]])
        # Two of four actions per chunk, then the observation refills the queue.
        changed = dict(self.named, **{"observation.state": -self.state})
        np.testing.assert_array_equal(policy.select_action(changed), [[-10]])
        chunk = policy.predict_action_chunk(changed)
        self.assertEqual(chunk.shape, (1, 4, 1))
        positional = policy.predict_action_chunk(self.frames, -self.state)
        np.testing.assert_array_equal(chunk, positional)

        # Array-likes such as CPU torch tensors are converted with NumPy, with
        # their own dtype, so float64 lists are rejected rather than cast.
        class Tensor:
            def __init__(self, a):
                self.a = a

            def __array__(self, dtype=None, copy=None):
                return self.a

        actual = policy.predict_action_chunk(Tensor(self.frames), Tensor(-self.state))
        np.testing.assert_array_equal(actual, chunk)
        with self.assertRaisesRegex(ValueError, "float32 dtype for input 0"):
            policy.predict_action_chunk(self.frames.tolist(), -self.state)

    def test_defaults_and_override(self):
        policy_program().save(self.path)
        self.assertEqual(VeltaPolicy(self.path).n_action_steps, 4)
        self.assertEqual(VeltaPolicy(self.path, n_action_steps=1).n_action_steps, 1)
        # Foreign metadata never sets the queue length.
        self.path.unlink()
        policy_program(n_action_steps=2, schema="other").save(self.path)
        self.assertEqual(VeltaPolicy(self.path).n_action_steps, 4)
        for bad in (0, 5, 1.5):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "1..4"):
                VeltaPolicy(self.path, n_action_steps=bad)

    def test_program_source(self):
        program = velta.load(policy_program(n_action_steps=3).to_bytes())
        policy = VeltaPolicy(program)
        self.assertIs(policy.program, program)
        self.assertEqual(policy.n_action_steps, 3)
        with self.assertRaisesRegex(ValueError, "velta.load"):
            VeltaPolicy(program, mode="fast")

    def test_errors_name_the_input(self):
        policy_program().save(self.path)
        policy = VeltaPolicy(self.path)
        with self.assertRaisesRegex(KeyError, "observation.state"):
            policy.select_action({"observation.images.top": self.frames})
        with self.assertRaisesRegex(ValueError, r"input 1 \('observation.state'\)"):
            policy.select_action((self.frames, self.state.astype("f8")))
        with self.assertRaisesRegex(
            ValueError, r"input 0 \('observation.images.top'\)"
        ):
            policy.select_action((self.frames[:, :2], self.state))

    def test_unnamed_files_need_positional_inputs(self):
        build("float32", (self.state,), [("relu", (0,))]).save(self.path)
        policy = VeltaPolicy(self.path)
        with self.assertRaisesRegex(ValueError, "no input names"):
            policy.select_action({"x": self.state})
        np.testing.assert_array_equal(policy.select_action(self.state), self.state)

    def test_duplicate_names_and_tuple_output(self):
        from velta import _core
        from velta import _layers as ops

        # Single-element tuple output is unwrapped cleanly.
        p = _core.build(
            [("relu", "relu", (0,))],
            (ops.Input("float32", self.state.shape),),
            "float32",
            np.asarray,
            np.asarray,
            output=(1,),
        )
        p.save(self.path)
        policy = VeltaPolicy(self.path)
        np.testing.assert_array_equal(policy.select_action(self.state), self.state)

        # Duplicate input names reject named dict calls.
        dup = policy_program().with_metadata(input_names=("x", "x"))
        dup_policy = VeltaPolicy(dup)
        with self.assertRaisesRegex(ValueError, "duplicate input names"):
            dup_policy.select_action({"x": self.state})

    def test_invalid_metadata_steps_rejected(self):
        for bad in (0, -1, True, 1.5):
            checkpoint = Checkpoint(
                Path("unused"),
                "org/policy",
                False,
                "a" * 40,
                {"type": "act", "n_action_steps": bad},
            )
            with self.assertRaises(ValueError):
                metadata(checkpoint, ("observation.state",), chunk_size=4)

    def test_execution_options(self):
        policy_program().save(self.path)
        with self.assertRaisesRegex(ValueError, "native"):
            VeltaPolicy(self.path, backend="numpy", mode="fast")
        with self.assertRaisesRegex(ValueError, "native"):
            VeltaPolicy(self.path, backend="numpy", device="cuda")

    def test_observation_history_queuing(self):
        # (1, 2, 2) state history -> (1, 2, 2) chunk where step 0 is obs[0] and step 1 is obs[1].
        state_hist = np.zeros((1, 2, 2), "f4")
        program = build("float32", (state_hist,), [("relu", (0,))])
        meta = {
            "schema": SCHEMA,
            "chunk_size": 2,
            "n_action_steps": 2,
            "n_obs_steps": 2,
            "input_roles": {"observation.state": "state"},
        }
        program.with_metadata(
            meta, input_names=("observation.state",), output_names=("action",)
        ).save(self.path)

        policy = VeltaPolicy(self.path)
        self.assertEqual(policy.n_obs_steps, 2)
        s0 = np.array([[1.0, 2.0]], "f4")
        s1 = np.array([[3.0, 4.0]], "f4")
        s2 = np.array([[5.0, 6.0]], "f4")
        # Tick 1: initial frame replicates -> history [s0, s0]; returns step 0 (s0).
        np.testing.assert_array_equal(
            policy.select_action({"observation.state": s0}), s0
        )
        # predict_action_chunk previews [s0, s2] without mutating queues.
        preview = policy.predict_action_chunk({"observation.state": s2})
        np.testing.assert_array_equal(preview, np.stack([s0, s2], axis=1))
        # Tick 2: pops queued step 1 (s0), while recording s1 into obs history -> [s0, s1].
        np.testing.assert_array_equal(
            policy.select_action({"observation.state": s1}), s0
        )
        # Tick 3: action queue empty; pushes s2 -> history [s1, s2], returns step 0 (s1).
        np.testing.assert_array_equal(
            policy.select_action({"observation.state": s2}), s1
        )
        # Tick 4: returns step 1 (s2).
        np.testing.assert_array_equal(
            policy.select_action({"observation.state": s2}), s2
        )
        # reset() clears both action and observation queues.
        policy.reset()
        np.testing.assert_array_equal(
            policy.select_action({"observation.state": s2}), s2
        )
        np.testing.assert_array_equal(
            policy.select_action({"observation.state": s0}), s2
        )
        # Pre-stacked (1, 2, 2) input still passes straight through.
        policy.reset()
        stacked = np.stack([s0, s2], axis=1)
        np.testing.assert_array_equal(
            policy.select_action({"observation.state": stacked}), s0
        )
        np.testing.assert_array_equal(
            policy.select_action({"observation.state": stacked}), s2
        )
        # Positional single-step call also buffers history.
        policy.reset()
        np.testing.assert_array_equal(policy.select_action(s1), s1)

    def test_automatic_noise_sampling(self):
        state = np.zeros((1, 2, 2), "f4")
        noise = np.zeros((1, 2, 2), "f4")
        program = build("float32", (state, noise), [("add", (0, 1))])
        meta = {
            "schema": SCHEMA,
            "chunk_size": 2,
            "n_action_steps": 2,
            "n_obs_steps": 2,
            "input_roles": {"observation.state": "state", "noise": "noise"},
        }
        program.with_metadata(
            meta,
            input_names=("observation.state", "noise"),
            output_names=("action",),
        ).save(self.path)

        expected_rng = np.random.default_rng(123)
        expected_noise_0 = expected_rng.standard_normal((1, 2, 2), dtype=np.float32)
        expected_noise_1 = expected_rng.standard_normal((1, 2, 2), dtype=np.float32)

        policy = VeltaPolicy(self.path, seed=123)
        s0 = np.array([[10.0, 20.0]], "f4")
        s1 = np.array([[30.0, 40.0]], "f4")
        s2 = np.array([[50.0, 60.0]], "f4")
        # Dict without "noise", single-step state (exact Diffusion Policy loop!).
        np.testing.assert_allclose(
            policy.select_action({"observation.state": s0}), s0 + expected_noise_0[:, 0]
        )
        # Tick 2 pops queued action; must NOT consume RNG on non-inference tick.
        np.testing.assert_allclose(
            policy.select_action({"observation.state": s1}), s0 + expected_noise_0[:, 1]
        )
        # Tick 3 runs inference with history [s1, s2] and expected_noise_1.
        np.testing.assert_allclose(
            policy.select_action({"observation.state": s2}), s1 + expected_noise_1[:, 0]
        )
        # Explicit noise overrides auto-sampling; preview shifts [s1, s2] -> [s2, s0].
        explicit = np.ones((1, 2, 2), "f4")
        chunk = policy.predict_action_chunk(
            {"observation.state": s0, "noise": explicit}
        )
        np.testing.assert_allclose(chunk, np.stack([s2, s0], axis=1) + explicit)
        # Positional call omitting trailing noise also samples automatically.
        policy_pos = VeltaPolicy(self.path, seed=123)
        np.testing.assert_allclose(
            policy_pos.select_action((s0,)), s0 + expected_noise_0[:, 0]
        )
        # Omitting non-noise input still raises KeyError.
        with self.assertRaisesRegex(KeyError, "observation.state"):
            policy.select_action({})


class TestMetadata(unittest.TestCase):
    def test_contract(self):
        checkpoint = Checkpoint(
            Path("unused"),
            "org/policy",
            False,
            "a" * 40,
            {"type": "smolvla", "n_action_steps": 80, "n_obs_steps": 1},
        )
        names = ("observation.images.front", "observation.state", "noise", "tokens")
        meta = metadata(checkpoint, names, chunk_size=50, task="pick", fixed_noise=3)
        self.assertEqual(
            meta,
            {
                "schema": SCHEMA,
                "policy_family": "smolvla",
                "checkpoint": "org/policy",
                "revision": "a" * 40,
                "chunk_size": 50,
                "n_action_steps": 50,  # Never more than one chunk.
                "n_obs_steps": 1,
                "input_roles": {
                    "observation.images.front": "image",
                    "observation.state": "state",
                    "noise": "noise",
                    "tokens": "tokens",
                },
                "task": "pick",
                "fixed_noise": 3,
            },
        )
        self.assertEqual(role("observation.environment_state"), "env_state")
        self.assertEqual(role("other"), "other")
        # The contract fits the .velta metadata block.
        program = policy_program().with_metadata(meta)
        self.assertEqual(velta.load(program.to_bytes()).metadata, meta)


if __name__ == "__main__":
    unittest.main()
