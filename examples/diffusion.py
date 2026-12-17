"""Compile a whole LeRobot 0.7.1 Diffusion Policy, sampler included, into one file.

python -m examples.diffusion [CHECKPOINT] [--save policy.velta] [--fixed-noise SEED]

The file maps RGB frames in [0, 1] and physical states over the checkpoint's
observation steps, plus the sampler noise, to a chunk of physical actions. DDPM
takes noise (1, R, horizon, A): row 0 starts the sample and each later row is
the variance noise of the next step with t > 0. DDIM takes (1, horizon, A).
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import velta
from velta.lerobot._diffusion import (
    Conv1d,
    Encoder,
    GroupNorm,
    Keypoints,
    Unet,
    Upsample1d,
    WholePolicy,
    input_keys,
    load,
    lower,
    predict,
    random_inputs,
    reference,
    sample,
    save_sample,
    schedule,
    whole_policy,
)

__all__ = [
    "Conv1d",
    "Encoder",
    "GroupNorm",
    "Keypoints",
    "Unet",
    "Upsample1d",
    "WholePolicy",
    "input_keys",
    "load",
    "lower",
    "predict",
    "random_inputs",
    "reference",
    "sample",
    "save_sample",
    "schedule",
    "whole_policy",
]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument(
        "--arithmetic", choices=("float32", "bf16-int8", "bf16-int4"), default=None
    )
    parser.add_argument("--fixed-noise", type=int, metavar="SEED")
    parser.add_argument("--save", type=Path, help="write one .velta file")
    args = parser.parse_args()
    if args.save and not args.arithmetic:
        parser.error("--save needs --arithmetic")
    torch.manual_seed(0)
    with TemporaryDirectory() as tmp:
        checkpoint = args.checkpoint
        if checkpoint is None:
            checkpoint = Path(tmp)
            save_sample(sample(), checkpoint)
        model, inputs = whole_policy(checkpoint, fixed_noise_seed=args.fixed_noise)
        inputs = random_inputs(model, inputs)
        expected = reference(
            load(checkpoint), checkpoint, model.keys, *inputs, noise=model.noise
        ).numpy()
    arrays = tuple(x.numpy() for x in inputs)
    for mode in [args.arithmetic] if args.arithmetic else ("float32", "bf16-int8"):
        program = velta.compile(model, inputs, arithmetic=mode)
        error = np.abs(program.run_numpy(*arrays) - expected)
        print(
            f"{mode} {expected.shape}, {len(model.steps)} steps, {program.macs:,} MACs,"
            f" max action error {error.max():.6g},"
            f" {program.parameter_bytes:,} parameter bytes"
        )
        if args.save:
            args.save.write_bytes(program.to_bytes())


if __name__ == "__main__":
    main()
