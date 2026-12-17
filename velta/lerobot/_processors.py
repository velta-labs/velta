"""LeRobot 0.7.1 checkpoint readers, frozen processors and shared tensor helpers.

Nothing here imports LeRobot at module level. Only tokenize() needs transformers.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Normalization modes that map stats (lo, hi) to [-1, 1].
RANGES = {"MIN_MAX": ("min", "max"), "QUANTILES": ("q01", "q99")}
RANGES["QUANTILE10"] = ("q10", "q90")


def read_tensor(file, start, entry):
    """Read one little-endian safetensors array as native float32."""
    lo, hi = entry["data_offsets"]
    file.seek(start + lo)
    dtype = entry["dtype"]
    raw = np.frombuffer(
        file.read(hi - lo), {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[dtype]
    )
    if dtype == "BF16":
        raw = (raw.astype(np.uint32) << 16).view(np.float32)
    return raw.reshape(entry["shape"]).astype(np.float32)


def heads(x, count):
    """Split (1, L, count * D) into (1, count, L, D) attention heads."""
    return x.reshape(1, -1, count, x.shape[-1] // count).transpose(1, 2)


def merge(x):
    """Join (1, H, L, D) attention heads back into (1, L, H * D)."""
    return x.transpose(1, 2).reshape(1, -1, x.shape[1] * x.shape[-1])


def rotate(x, cos, sin):
    """Apply rotary position embeddings with the half-split convention."""
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def read_safetensors(path):
    """Read every array of a trusted safetensors file as float32 NumPy."""
    with Path(path).open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(size))
        header.pop("__metadata__", None)
        return {k: read_tensor(file, 8 + size, v) for k, v in header.items()}


def processor_step(checkpoint, processor, registry):
    """Return (config, stats) of the one `registry` step in `processor`.json."""
    path = Path(checkpoint) / f"{processor}.json"
    steps = json.loads(path.read_text())["steps"]
    found = [s for s in steps if s.get("registry_name") == registry]
    if len(found) != 1:
        raise ValueError(f"Expected one {registry} step in {path}, got {len(found)}")
    (step,) = found
    stats = step.get("state_file")
    return step["config"], read_safetensors(path.parent / stats) if stats else {}


def tokenize(checkpoint, task, *, local_files_only=False):
    """Token IDs of a task like LeRobot's tokenizer processor, without padding.

    Needs transformers. LeRobot 0.7.1 may save the tokenizer inside the checkpoint.
    """
    from transformers import AutoTokenizer

    config, _ = processor_step(checkpoint, "policy_preprocessor", "tokenizer_processor")
    name = config["tokenizer_name"]
    local = Path(checkpoint) / name
    tokenizer = AutoTokenizer.from_pretrained(
        local if local.is_dir() else name, local_files_only=local_files_only
    )
    text = task if task.endswith("\n") else task + "\n"
    out = tokenizer(
        text, max_length=config["max_length"], truncation=config["truncation"]
    )
    return out["input_ids"]


def input_keys(config):
    """Checkpoint feature keys in input order: cameras, state, environment state."""
    from lerobot.utils.constants import OBS_ENV_STATE

    if config.robot_state_feature is None:
        raise ValueError("Export needs observation.state")
    keys = [*config.image_features, "observation.state"]
    return keys + [OBS_ENV_STATE] * (config.env_state_feature is not None)


def random_inputs(keys, inputs, generator=None, tokens=None):
    """Frames in [0, 1] and other floats from a standard normal.

    Int32 token IDs stay as given, or become `tokens` when passed.
    """
    values = []
    for key, x in zip(keys, inputs, strict=True):
        if x.dtype == torch.int32:
            values.append(x if tokens is None else tokens)
        else:
            sample = torch.rand if key.startswith("observation.image") else torch.randn
            values.append(sample(x.shape, generator=generator))
    return tuple(values)


class Affine(nn.Module):
    """Compute (x + pre) * scale + post with frozen operands; None skips a step."""

    def __init__(self, pre=None, scale=None, post=None):
        super().__init__()
        for name, value in (("pre", pre), ("scale", scale), ("post", post)):
            if value is not None:
                value = torch.from_numpy(np.asarray(value, np.float32))
            self.register_buffer(name, value)

    def forward(self, x):
        for value, op in ((self.pre, "add"), (self.scale, "mul"), (self.post, "add")):
            if value is not None:
                x = x + value if op == "add" else x * value
        return x


def affine(step, key, *, inverse=False):
    """Freeze LeRobot's (un)normalization of feature `key` from processor_step()."""
    config, stats = step
    feature = config["features"].get(key)
    if feature is None:
        raise ValueError(f"Processor has no feature {key!r}")
    mode = config["norm_map"].get(feature["type"], "IDENTITY")
    if mode == "IDENTITY":
        return Affine()
    names = ("mean", "std") if mode == "MEAN_STD" else RANGES.get(mode)
    if names is None:
        raise ValueError(f"Unsupported normalization mode {mode} for {key!r}")
    if stats and not any(k.startswith(f"{key}.") for k in stats):
        # Matches LeRobot's NormalizerProcessorStep: absent feature stats are identity.
        return Affine()
    missing = [f"{key}.{n}" for n in names if f"{key}.{n}" not in stats]
    if missing:
        raise ValueError(f"{mode} for {key!r} needs stats {', '.join(missing)}")
    lo, hi = (stats[f"{key}.{n}"] for n in names)
    shape = (1, *feature["shape"])
    try:
        np.broadcast_shapes(shape, lo.shape, hi.shape)
    except ValueError:
        raise ValueError(f"Stats {lo.shape} for {key!r} do not fit {shape}") from None
    lo, hi = lo.reshape(1, *lo.shape), hi.reshape(1, *hi.shape)
    eps = np.float32(config.get("eps", 1e-8))
    if mode == "MEAN_STD":
        if inverse:
            return Affine(scale=hi, post=lo)
        return Affine(pre=-lo, scale=(1 / (hi + eps).astype("f8")).astype("f4"))
    span = np.where(hi - lo == 0, eps, hi - lo)
    if inverse:
        return Affine(np.ones_like(lo), span / 2, lo)
    return Affine(-lo, (2 / span.astype("f8")).astype("f4"), -np.ones_like(lo))


class Upsample2x(nn.Module):
    """Match F.interpolate(x, scale_factor=2, mode="bilinear") on (1, C, H, W)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("near", torch.tensor([0.75]))
        self.register_buffer("far", torch.tensor([0.25]))

    def double(self, x, axis):
        def cut(start, stop):
            return x[(slice(None),) * axis + (slice(start, stop),)]

        # Half-pixel centers give 0.75 * this + 0.25 * neighbor, replicating edges.
        near = x * self.near
        lo = near + torch.cat((cut(0, 1), cut(0, -1)), dim=axis) * self.far
        hi = near + torch.cat((cut(1, None), cut(-1, None)), dim=axis) * self.far
        y = torch.cat((lo.unsqueeze(axis + 1), hi.unsqueeze(axis + 1)), dim=axis + 1)
        c, h, w = x.shape[1], x.shape[2], x.shape[3]
        return y.reshape(1, c, h, -1) if axis == 3 else y.reshape(1, c, -1, w)

    def forward(self, x):
        return self.double(self.double(x, 3), 2)
