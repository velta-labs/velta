"""Compile cameras and robot state to an ACT action chunk (LeRobot 0.7.1).

python -m examples.act [CHECKPOINT [--save policy.velta]]

The policy code lives in velta.lerobot; this script compares it with LeRobot.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import velta
from velta.lerobot import _processors as lerobot_utils
from velta.lerobot._act import (
    Inference,
    WholePolicy,
    input_keys,
    load,
    predict,
    reference,
    sample,
    sample_inputs,
    save_sample,
    whole_policy,
)

__all__ = [
    "Inference",
    "WholePolicy",
    "input_keys",
    "load",
    "predict",
    "reference",
    "sample",
    "sample_inputs",
    "save_sample",
    "whole_policy",
]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.rsplit("\n\n", 1)[0])
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--arithmetic", choices=("float32", "bf16-int8"))
    parser.add_argument("--save", type=Path, help="write one .velta file")
    args = parser.parse_args()
    if args.save and not args.arithmetic:
        parser.error("--save needs --arithmetic")
    torch.manual_seed(0)
    with TemporaryDirectory() as tmp:
        checkpoint = args.checkpoint
        if checkpoint is None:
            checkpoint = Path(tmp)
            save_sample(sample()[0], checkpoint)
        model, inputs = whole_policy(checkpoint)
        policy = load(checkpoint)
        inputs = lerobot_utils.random_inputs(input_keys(policy.config), inputs)
        expected = reference(policy, checkpoint, *inputs).numpy()
    arrays = tuple(x.numpy() for x in inputs)
    for mode in [args.arithmetic] if args.arithmetic else ("float32", "bf16-int8"):
        program = velta.compile(model, inputs, arithmetic=mode)
        error = np.abs(program.run_numpy(*arrays) - expected)
        print(
            f"{mode} {expected.shape}, {program.macs:,} MACs, max action error", end=""
        )
        print(f" {error.max():.6g}, {program.parameter_bytes:,} parameter bytes")
        if args.save:
            args.save.write_bytes(program.to_bytes())


if __name__ == "__main__":
    main()
