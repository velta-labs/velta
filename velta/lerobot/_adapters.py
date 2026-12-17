"""One export contract shared by every LeRobot policy family.

Each family module (_act, _diffusion, _smolvla, _pi0) provides
``export_spec(checkpoint, options) -> ExportSpec``. The export pipeline never
needs to know which family it is compiling.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

SCHEMA = "velta.lerobot.v1"
OUTPUT_NAMES = ("action",)
# config.json "type" -> family module.
FAMILIES = {
    "act": "_act",
    "diffusion": "_diffusion",
    "smolvla": "_smolvla",
    "pi0": "_pi0",
    "pi05": "_pi0",
}
TOKENS = "tokens"
NOISE = "noise"


@dataclass(frozen=True)
class Checkpoint:
    """A resolved local checkpoint directory and where it came from."""

    path: Path
    name: str  # Hugging Face repo ID, or the local directory name
    local: bool
    revision: str | None  # resolved Hub commit, if known
    config: dict

    @property
    def family(self) -> str | None:
        return self.config.get("type")


@dataclass(frozen=True)
class ExportOptions:
    """Family-specific choices. Families reject options that do not apply."""

    task: str | None = None
    tokens: int | None = None
    fixed_noise: int | None = None


@dataclass
class ExportSpec:
    """Everything the export pipeline needs from one policy family.

    ``reference_fn(*example_like_inputs)`` runs LeRobot's own preprocessor, policy
    and postprocessor in float32 on torch tensors and returns the action chunk.
    It loads the eager policy on its first call, after the model was compiled.
    """

    model: Any  # torch.nn.Module
    example_inputs: tuple
    input_names: tuple[str, ...]
    reference_fn: Callable[..., Any]
    metadata: dict
    output_names: tuple[str, ...] = OUTPUT_NAMES


class PolicyAdapter(Protocol):
    def __call__(self, checkpoint: Checkpoint, options: ExportOptions) -> ExportSpec:
        """Build the whole policy of a checkpoint for export."""
        ...


def adapter(family: str | None) -> PolicyAdapter:
    module = FAMILIES.get(family) if isinstance(family, str) else None
    if module is None:
        raise ValueError(
            f"Unsupported policy type {family!r} in config.json. "
            "Expected act, diffusion, smolvla, pi0 or pi05"
        )
    return import_module(f".{module}", __package__).export_spec


def resolve_checkpoint(name: str | Path, revision: str | None = None) -> Checkpoint:
    """Use a local directory, else download a Hugging Face snapshot."""
    path = Path(name).expanduser()
    local = path.exists()
    if local and revision is not None:
        raise ValueError("--revision applies to Hugging Face repo IDs only")
    if local:
        # Record a name, never an absolute local path. A Hub cache snapshot
        # (models--org--name/snapshots/<commit>) keeps its repo ID.
        resolved = path.resolve()
        repo = resolved.parent.parent.name
        if resolved.parent.name == "snapshots" and repo.startswith("models--"):
            label = repo.removeprefix("models--").replace("--", "/")
        else:
            label = resolved.name
    else:
        from huggingface_hub import snapshot_download

        label = str(name)
        if revision is None:
            path = Path(snapshot_download(label))
        else:
            path = Path(snapshot_download(label, revision=revision))
    # Hub snapshots are stored under snapshots/<commit>.
    resolved = path.name if path.parent.name == "snapshots" else None
    config = json.loads((path / "config.json").read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path / 'config.json'}: expected a JSON object")
    return Checkpoint(path, label, local, resolved or revision, config)


def role(name: str) -> str:
    """The kind of value an input carries, from its LeRobot feature key."""
    if name.startswith("observation.image"):
        return "image"
    if name == "observation.state":
        return "state"
    if name == "observation.environment_state":
        return "env_state"
    if name in (NOISE, TOKENS):
        return name
    return "other"


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"Expected {name} to be a positive int, got {value!r}")
    return value


def metadata(
    checkpoint: Checkpoint,
    input_names: Sequence[str],
    *,
    chunk_size: int,
    n_action_steps: int | None = None,
    n_obs_steps: int | None = None,
    task: str | None = None,
    fixed_noise: int | None = None,
    **extra,
) -> dict:
    """The structured policy contract stored in the file's "meta" block."""
    config = checkpoint.config
    chunk_size = _positive_int(chunk_size, "chunk_size")
    if n_action_steps is None:
        raw_steps = config.get("n_action_steps")
        n_action_steps = (
            chunk_size
            if raw_steps is None
            else _positive_int(raw_steps, "n_action_steps")
        )
    else:
        n_action_steps = _positive_int(n_action_steps, "n_action_steps")
    if n_obs_steps is None:
        raw_obs = config.get("n_obs_steps")
        n_obs_steps = 1 if raw_obs is None else _positive_int(raw_obs, "n_obs_steps")
    else:
        n_obs_steps = _positive_int(n_obs_steps, "n_obs_steps")
    meta = {
        "schema": SCHEMA,
        "policy_family": checkpoint.family,
        "checkpoint": checkpoint.name,
        "revision": checkpoint.revision,
        "chunk_size": chunk_size,
        "n_action_steps": min(n_action_steps, chunk_size),
        "n_obs_steps": n_obs_steps,
        "input_roles": {name: role(name) for name in input_names},
    }
    if task is not None:
        meta["task"] = task
    if fixed_noise is not None:
        meta["fixed_noise"] = int(fixed_noise)
    meta.update(extra)
    return meta


class Reference:
    """LeRobot's float32 reference, loaded on the first call.

    ``predict(policy, pre, post, batch)`` receives a dict of named torch inputs
    and returns the physical action chunk.
    """

    def __init__(self, checkpoint, names, load, predict, overrides=None):
        self.checkpoint, self.names = checkpoint, tuple(names)
        self.load, self.predict = load, predict
        self.overrides = overrides
        self.loaded = None

    def __call__(self, *inputs):
        if self.loaded is None:
            from lerobot.policies.factory import make_pre_post_processors

            policy = self.load()
            overrides = {"device_processor": {"device": "cpu"}}
            overrides.update(self.overrides(policy) if self.overrides else {})
            pre, post = make_pre_post_processors(
                policy.config,
                self.checkpoint.path,
                preprocessor_overrides=overrides,
            )
            self.loaded = policy, pre, post
        policy, pre, post = self.loaded
        batch = dict(zip(self.names, inputs, strict=True))
        return self.predict(policy, pre, post, batch)


def reject_language(family: str, options: ExportOptions) -> None:
    if (options.task, options.tokens) != (None, None):
        raise ValueError("--task and --tokens are for SmolVLA, PI0 and PI0.5 only")
    if family == "act" and options.fixed_noise is not None:
        raise ValueError("--fixed-noise is not for ACT")


def require_language(family: str, options: ExportOptions) -> None:
    if options.task is None and options.tokens is None:
        raise ValueError(f"{family} requires --task TEXT or --tokens L")
