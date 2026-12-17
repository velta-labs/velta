"""Check a trained FetchReachDense-v4 actor on two hypothetical targets.

python -m examples.fetch_reach
"""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import velta

URL = (
    "https://huggingface.co/kuds/fetch-reach-dense-ddpg/resolve/"
    "fe2365f2dee0ac102a878cad5fecf89c3085b94a/best_model.zip"
)
SHA256 = "926ad68a7c825df03070fff1ed1daab2b6ce986c18c6d691e52f76492ded60b7"
FILENAME = f"fetch-reach-{SHA256[:8]}.zip"


def policy_bytes(path: Path) -> bytes:
    """Verify the pinned checkpoint before either reader unpacks it."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError(f"SHA256 mismatch. Remove {path} and try again.")
    with ZipFile(BytesIO(data)) as archive:
        return archive.read("policy.pth")


def actor_weights(state):
    return {
        key.removeprefix("actor.mu."): value
        for key, value in state.items()
        if key.startswith("actor.mu.")
    }


def load_actor():
    import torch
    from torch import nn

    path = Path(torch.hub.get_dir()) / "checkpoints" / FILENAME
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            URL, str(path), hash_prefix=SHA256, progress=False
        )
    state = torch.load(
        BytesIO(policy_bytes(path)), weights_only=True, map_location="cpu"
    )
    actor = nn.Sequential(
        nn.Linear(16, 400),
        nn.ReLU(),
        nn.Linear(400, 300),
        nn.ReLU(),
        nn.Linear(300, 4),
        nn.Tanh(),
    )
    actor.load_state_dict(actor_weights(state))
    return actor.eval().requires_grad_(False)


def load_tinygrad_actor() -> list:
    from tinygrad import Device, Tensor, nn
    from tinygrad.helpers import fetch
    from tinygrad.nn.state import load_state_dict, torch_load

    if Device.DEFAULT != "CPU":
        raise ValueError("Set DEV=CPU before importing tinygrad")
    path = fetch(URL, name=FILENAME)
    state = torch_load(Tensor(policy_bytes(path)))
    actor = [
        nn.Linear(16, 400),
        Tensor.relu,
        nn.Linear(400, 300),
        Tensor.relu,
        nn.Linear(300, 4),
        Tensor.tanh,
    ]
    load_state_dict(actor, actor_weights(state), verbose=False)
    return actor


def actor_input(achieved_goal, desired_goal, observation, *, tinygrad=False):
    """Pack one FetchReach observation in the order used by Stable-Baselines3."""
    values = [[*achieved_goal, *desired_goal, *observation]]
    if tinygrad:
        from tinygrad import Tensor, dtypes

        return Tensor(values, dtype=dtypes.float32)
    import torch

    return torch.tensor(values, dtype=torch.float32)


def observation(dx: float, *, tinygrad=False):
    position = [1.342, 0.749, 0.555]
    target = [position[0] + dx, *position[1:]]
    state = position + [0.0] * 7  # Closed fingers and no motion.
    return actor_input(position, target, state, tinygrad=tinygrad)


def check(actor) -> None:
    tinygrad = isinstance(actor, list)
    inputs = (observation(0.0, tinygrad=tinygrad),)
    floating = velta.compile(actor, inputs)
    compact = velta.compile(actor, inputs, arithmetic="bf16-int8")

    # BF16 actions from the scalar reference in tests/test_bf16_reference.py.
    for dx, expected in (
        (-0.10, [-1.0, 0.34375, -0.2255859375, 0.99609375]),
        (0.10, [1.0, 0.09130859375, 0.41015625, 1.0]),
    ):
        x = observation(dx, tinygrad=tinygrad)
        reference = x.sequential(actor) if tinygrad else actor(x)
        action = floating(x).numpy()
        quantized = compact(x).numpy()
        np.testing.assert_allclose(
            action, reference.numpy(), rtol=0, atol=1e-5, equal_nan=False
        )
        np.testing.assert_array_equal(quantized, [expected])
        if dx * action[0, 0] <= 0 or dx * quantized[0, 0] <= 0:
            raise AssertionError("Expected the x action to point toward the target")
        print(
            f"Target {dx:+.2f} m along x -> x action "
            f"{action[0, 0]:+.4f} (float32), {quantized[0, 0]:+.4f} (bf16-int8)"
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.rsplit("\n\n", 1)[0])
    parser.add_argument("--tinygrad", action="store_true", help="Use tinygrad on CPU")
    tinygrad = parser.parse_args().tinygrad
    framework = "tinygrad" if tinygrad else "torch"
    if find_spec(framework) is None:
        parser.error(f"Install '.[{framework}]' to use {framework}")
    check(load_tinygrad_actor() if tinygrad else load_actor())
