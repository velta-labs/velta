"""Compile a whole LeRobot 0.7.1 PI0 or PI0.5 policy, Euler steps included, into one file.

python -m examples.pi0 [CHECKPOINT] [--variant pi05] [--save policy.velta] [--sizes]

The file maps one RGB frame in [0, 1] per camera, the physical state (PI0 only),
flow-matching noise and optional token IDs to a chunk of physical actions. SigLIP,
PaliGemma and the action expert follow LeRobot, and every Euler step shares one
stored expert. Without a checkpoint, a reduced random policy built from LeRobot's
own classes stands in. --sizes prints the parameter bytes of the full-size model.
"""

import argparse
import json
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import OBS_STATE
from torch import nn

import velta
from velta.lerobot import _processors as lerobot_utils
from velta.lerobot._pi0 import (
    MODULES,
    POLICIES,
    SAMPLE,
    WholePolicy,
    build,
    check,
    example_inputs,
    inspect,
    load,
    predict,
    random_inputs,
    reference,
    sample,
    save_sample,
    save_tokenizer,
    sized,
    tokenize,
    whole_policy,
)

__all__ = [
    "MODULES",
    "POLICIES",
    "SAMPLE",
    "WholePolicy",
    "build",
    "check",
    "example_inputs",
    "full_size",
    "inspect",
    "load",
    "parameter_bytes",
    "predict",
    "random_inputs",
    "reference",
    "sample",
    "save_sample",
    "save_tokenizer",
    "sized",
    "sizes",
    "stored",
    "tokenize",
    "whole_policy",
]


def stored(model):
    """(tensor, kind) of each weight the traced graph reads, once per tensor."""
    from velta._torch import _trace

    root, graph = _trace(model)
    found = {}
    for node in graph.nodes:
        if node.op == "get_attr":
            t = attrgetter(node.target)(root)
            found[id(t)] = t, "operand"
        elif node.op == "call_module":
            m = root.get_submodule(node.target)
            kind = "table" if isinstance(m, nn.Embedding) else "fp32"
            kind = "weight" if isinstance(m, (nn.Linear, nn.Conv2d)) else kind
            for name, value in m.named_parameters(recurse=False):
                found[id(value)] = value, "fp32" if name == "bias" else kind
    return list(found.values())


def parameter_bytes(model, arithmetic):
    """Predict Program.parameter_bytes from shapes alone, even on the meta device.

    Follows rule 12 of docs/arithmetic.md and docs/arithmetic-int4.md: biases and
    norms stay fp32, other frozen operands are BF16, tables and narrow matrices INT8.
    """
    total = 0
    for t, kind in stored(model):
        if arithmetic == "float32" or kind == "fp32" or t.dtype != torch.float32:
            total += t.numel() * (1 if t.dtype == torch.bool else 4)
        elif kind == "operand":
            total += 2 * t.numel()
        elif (
            kind == "table"
            or arithmetic == "bf16-int8"
            or min(t.shape) < 64
            or t.ndim != 2
        ):
            total += t.numel() + 4 * t.shape[0]  # INT8 codes and fp32 row scales.
        else:  # q4s64: packed nibbles and a BF16 scale per 64 inputs.
            n, k = t.shape
            total += n * ((k + 1) // 2) + 2 * n * ((k + 63) // 64)
    return total


def full_size(kind="pi0", *, token_length=None, task_length=48):
    """The full-size policy (PaliGemma 3B + 300M expert) on the meta device."""
    cls = getattr(MODULES[kind], POLICIES[kind])
    image = PolicyFeature(FeatureType.VISUAL, (3, 224, 224))
    config = cls.config_class(
        device="cpu",
        input_features={
            **{f"observation.images.cam{i}": image for i in range(3)},
            OBS_STATE: PolicyFeature(FeatureType.STATE, (8,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
    )
    config.validate_features()
    with torch.device("meta"):
        model = getattr(MODULES[kind], f"{POLICIES[kind][:-6]}Pytorch")(config)
        affine = lerobot_utils.Affine
        ids = None if token_length else [0] * task_length
        return build(model, config, affine(), affine(), ids=ids, length=token_length)


def sizes():
    """Print stored parameters and bytes of full-size policies with three cameras."""
    for kind, token_length in (("pi0", None), ("pi0", 48), ("pi05", 200)):
        model = full_size(kind, token_length=token_length)
        count = sum(t.numel() for t, _ in stored(model))
        text = f"--tokens {token_length}" if token_length else "--task (48 tokens)"
        cells = [
            f"{mode} {parameter_bytes(model, mode):,} B"
            for mode in ("float32", "bf16-int8", "bf16-int4")
        ]
        print(f"{kind} {text}: {count:,} stored values; " + ", ".join(cells))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--variant", choices=("pi0", "pi05"), default="pi0")
    parser.add_argument("--arithmetic", choices=("float32", "bf16-int8", "bf16-int4"))
    parser.add_argument("--fixed-noise", type=int, metavar="SEED")
    parser.add_argument("--task", default="pick up the cube")
    parser.add_argument("--tokens", type=int, metavar="L", help="runtime token IDs")
    parser.add_argument("--save", type=Path, help="write one .velta file")
    parser.add_argument(
        "--sizes", action="store_true", help="full-size parameter bytes"
    )
    args = parser.parse_args()
    if args.sizes:
        return sizes()
    if args.save and not args.arithmetic:
        parser.error("--save needs --arithmetic")
    torch.manual_seed(0)
    with TemporaryDirectory() as tmp:
        checkpoint = args.checkpoint
        if checkpoint is None:
            checkpoint = Path(tmp)
            save_sample(sample(args.variant), checkpoint)
        kind = json.loads((checkpoint / "config.json").read_text())["type"]
        length = args.tokens or (48 if kind == "pi05" else None)
        task = None if length else args.task
        model, inputs = whole_policy(
            checkpoint, task, token_length=length, fixed_noise_seed=args.fixed_noise
        )
        tokens = None
        if length:
            tokens = torch.zeros(1, length, dtype=torch.int32)
            tokens[0, : min(8, length)] = torch.arange(2, 2 + min(8, length))
        inputs = random_inputs(model, inputs, tokens=tokens)
        expected = reference(
            load(checkpoint),
            checkpoint,
            model.keys,
            *inputs,
            task=task,
            noise=model.noise,
        ).numpy()
    arrays = tuple(x.numpy() for x in inputs)
    for mode in [args.arithmetic] if args.arithmetic else ("float32", "bf16-int8"):
        program = velta.compile(model, inputs, arithmetic=mode)
        error = np.abs(program.run_numpy(*arrays) - expected)
        print(
            f"{kind} {mode} {expected.shape}, {model.num_steps} steps,"
            f" {program.macs:,} MACs, max action error {error.max():.6g},"
            f" {program.parameter_bytes:,} parameter bytes"
        )
        if args.save:
            args.save.write_bytes(program.to_bytes())


if __name__ == "__main__":
    main()
