import unittest
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

import velta
from examples import fetch_reach
from examples.fetch_reach import actor_input
from examples.fetch_reach_rollout import Check, Comparison, compare, rollout

has_torch = find_spec("torch") is not None
if has_torch:
    import torch

HIT = Check(True, 40.0)
MISS = Check(False, 60.0)


def obs(x):
    return {
        "achieved_goal": [x, 0, 0],
        "desired_goal": [0] * 3,
        "observation": [0] * 10,
    }


@unittest.skipUnless(find_spec("tinygrad"), "Install the tinygrad extra")
class TestTinygradRollout(unittest.TestCase):
    def test_native_action_drives_its_own_arm(self):
        from tinygrad import Device, Tensor, nn

        if Device.DEFAULT != "CPU":
            self.skipTest("Set DEV=CPU to run the tinygrad actor")
        layer = nn.Linear(16, 4, bias=False)
        layer.weight = Tensor(np.eye(4, 16, dtype=np.float32))
        actor = [layer]
        x = actor_input(**obs(0), tinygrad=True)
        program = velta.compile(actor, (x,), arithmetic="bf16-int8")

        # BF16 rounds the halfway input to 1.
        native, compact = Mock(), Mock()
        native.reset.return_value = compact.reset.return_value = (obs(1 + 1 / 256), {})
        native.step.return_value = ({}, -0.04, True, False, {"is_success": 1.0})
        compact.step.return_value = ({}, -0.06, True, False, {"is_success": 0.0})
        result = compare(native, compact, actor, program, [7])
        np.testing.assert_array_equal(
            native.step.call_args.args[0], [1 + 1 / 256, 0, 0, 0]
        )
        np.testing.assert_array_equal(compact.step.call_args.args[0], [1, 0, 0, 0])
        self.assertEqual(result.max_error, 1 / 256)
        self.assertIn("tinygrad 40.000 mm, Velta 60.000 mm", result.first_failure or "")


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestFetchReach(unittest.TestCase):
    @unittest.skipUnless(find_spec("tinygrad"), "Install the tinygrad extra")
    def test_checkpoint_readers(self):
        from tinygrad import Device

        if Device.DEFAULT != "CPU":
            self.skipTest("Set DEV=CPU to load the tinygrad actor")
        state = {"critic.weight": torch.zeros(1)}
        for i, m, n in [(0, 16, 400), (2, 400, 300), (4, 300, 4)]:
            state[f"actor.mu.{i}.weight"] = torch.arange(m * n).reshape(n, m) / 2**17
            state[f"actor.mu.{i}.bias"] = torch.arange(n) / 512
        policy = BytesIO()
        torch.save(state, policy)
        with TemporaryDirectory() as cache:
            path = Path(cache) / "checkpoints" / fetch_reach.FILENAME
            path.parent.mkdir()
            with ZipFile(path, "w") as archive:
                archive.writestr("policy.pth", policy.getvalue())
            with (
                patch("torch.hub.get_dir", return_value=cache),
                patch("tinygrad.helpers.fetch", return_value=path),
                patch.object(
                    fetch_reach, "SHA256", sha256(path.read_bytes()).hexdigest()
                ),
            ):
                actor = fetch_reach.load_actor()
                layers = fetch_reach.load_tinygrad_actor()
                path.write_bytes(b"damaged")
                for load in (fetch_reach.load_actor, fetch_reach.load_tinygrad_actor):
                    with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                        load()
        x = fetch_reach.observation(0.1)
        t = fetch_reach.observation(0.1, tinygrad=True)
        np.testing.assert_array_equal(t.numpy(), x.numpy())
        self.assertEqual(
            velta.compile(actor, (x,)).to_bytes(),
            velta.compile(layers, (t,)).to_bytes(),
        )

    def test_actor_input(self):
        # The simulator returns float64 fields in a different order than the actor.
        obs = {
            "observation": np.arange(6.0, 16.0),
            "desired_goal": np.arange(3.0, 6.0),
            "achieved_goal": np.arange(3.0),
        }
        expected = torch.arange(16, dtype=torch.float32).reshape(1, 16)
        torch.testing.assert_close(actor_input(**obs), expected)

    def test_feedback_continues_after_success(self):
        for terminated in (True, False):
            with self.subTest(terminated=terminated):
                env = Mock()
                env.reset.return_value = (obs(-1), {})
                env.step.side_effect = [
                    (obs(0), -0.04, False, False, {"is_success": 1.0}),
                    ({}, -0.06, terminated, not terminated, {"is_success": 0.0}),
                ]
                checks = rollout(env, lambda x: -x[:, :4], seed=7)
                env.reset.assert_called_once_with(seed=7)
                self.assertEqual(checks, [HIT, MISS])
                actions = [call.args[0] for call in env.step.call_args_list]
                for action in actions:
                    self.assertIsInstance(action, np.ndarray)
                    self.assertEqual(action.dtype, np.float32)
                np.testing.assert_array_equal(actions, [[1, 0, 0, 0], [0, 0, 0, 0]])

    def test_agreement_does_not_imply_final_success(self):
        result = Comparison()
        result.record(1, [MISS, HIT], [MISS, Check(True, 42.0)])
        result.record(2, [HIT, MISS], [HIT, MISS])
        self.assertEqual(result.mismatches, 0)
        self.assertEqual(result.goals, 1)
        self.assertIn("off target at seed 2, step 2", result.first_failure or "")

    def test_counts_all_mismatches_and_keeps_the_first(self):
        result = Comparison()
        result.record(7, [MISS, HIT, HIT], [MISS, MISS, MISS])
        result.record(8, [MISS], [HIT])
        result.record(9, [HIT], [HIT])
        self.assertEqual(result.steps, 5)
        self.assertEqual(result.mismatches, 3)
        self.assertEqual(result.goals, 1)
        self.assertIn("seed 7, step 2", result.first_failure or "")
        self.assertIn("PyTorch 40.000 mm, Velta 60.000 mm", result.first_failure or "")

    def test_rejects_missing_steps(self):
        with self.assertRaisesRegex(AssertionError, "seed 7, step 1"):
            Comparison().record(7, [], [])
        with self.assertRaisesRegex(AssertionError, "seed 7, step 2"):
            Comparison().record(7, [HIT, HIT], [HIT])

    def test_compare_uses_torch_observations(self):
        torch_env, velta_env = Mock(), Mock()
        for env, second_x in ((torch_env, 2), (velta_env, 5)):
            env.reset.return_value = (obs(0), {})
            env.step.side_effect = [
                (obs(second_x), 0, False, False, {"is_success": 0.0}),
                ({}, 0, True, False, {"is_success": 1.0}),
            ]
        result = compare(
            torch_env, velta_env, lambda x: x[:, :4], lambda x: 2 * x[:, :4] + 1, [7]
        )
        # On the second PyTorch observation the actions are 2 and 5.
        # Comparing across trajectories would use 2 and 11 instead.
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.max_error, 3.0)
        self.assertIsNone(result.first_failure)
        for env in (torch_env, velta_env):
            env.reset.assert_called_once_with(seed=7)
        torch_actions = [call.args[0] for call in torch_env.step.call_args_list]
        velta_actions = [call.args[0] for call in velta_env.step.call_args_list]
        np.testing.assert_array_equal(torch_actions, [[0, 0, 0, 0], [2, 0, 0, 0]])
        np.testing.assert_array_equal(velta_actions, [[1, 1, 1, 1], [11, 1, 1, 1]])

    def test_rejects_invalid_actions_before_comparing_or_stepping(self):
        env = Mock()
        env.reset.return_value = (obs(0), {})
        env.step.return_value = ({}, 0, True, False, {"is_success": 1.0})
        # A single zero would broadcast to all four components and score zero error.
        invalid = (
            torch.zeros(1, 1),
            torch.full((1, 4), torch.nan),
            torch.full((1, 4), torch.inf),
        )
        for action in invalid:
            program = Mock(return_value=action)
            with self.assertRaisesRegex(AssertionError, "seed 7, step 1"):
                compare(env, env, lambda x: x[:, :4], program, [7])
            with self.assertRaisesRegex(AssertionError, "seed 7, step 1"):
                rollout(env, program, seed=7)
        env.step.assert_not_called()
