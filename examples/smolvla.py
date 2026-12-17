"""Run HuggingFaceVLA/smolvla_libero @ 6721902 on a local LIBERO observation.

Pass the checkpoint directory and an npz with images (2,3,256,256) uint8 RGB,
state (8,) float32 and ids (1,L) unpadded SmolVLM2 tokens including the newline.
With --save, compile the whole policy into one .velta file and print physical actions.

python -m examples.smolvla smolvla_libero observation.npz [--save policy.velta]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import velta
from velta.lerobot import _processors as lerobot_utils
from velta.lerobot._processors import merge
from velta.lerobot._smolvla import (
    Block,
    Prefix,
    Step,
    Vision,
    VisionBlock,
    WholePolicy,
    load,
    predict,
    rope,
    tensors,
    time_features,
    tokenize,
    whole_policy,
)

__all__ = [
    "Block",
    "Prefix",
    "Step",
    "Vision",
    "VisionBlock",
    "WholePolicy",
    "load",
    "merge",
    "predict",
    "programs",
    "rope",
    "run",
    "tensors",
    "time_features",
    "tokenize",
    "whole_policy",
]


def programs(vision, prefix, step, arithmetic="float32"):
    def build(model, *shapes):
        return velta.compile(
            model, tuple(torch.empty(s) for s in shapes), arithmetic=arithmetic
        )

    v = build(vision, (1, 3, 16 * vision.grid, 16 * vision.grid))
    tokens = prefix.mask.shape[0] - 2 * v.output_shape[1] - 1
    lang = (1, tokens, v.output_shape[-1])
    p = build(prefix, v.output_shape, v.output_shape, lang, (1, 32))
    chunk = step.mask.shape[0]
    time = (1, chunk, step.action_in_proj.out_features)
    return v, p, build(step, (1, chunk, 32), time, *p.output_shapes)


def run(vision, prefix, step, images, lang, state, noise):
    """Return the normalized 50x7 action chunk from two RGB frames and normalized state."""
    images = F.interpolate(images.float() / 255, size=512, mode="bilinear") * 2 - 1
    features = [vision(image.unsqueeze(0)) for image in images]
    cache = prefix(*features, lang, F.pad(state.reshape(1, 8), (0, 24)))
    x = noise
    for time in time_features(10, 480):
        x = x - 0.1 * step(x, time.expand(1, 50, -1), *cache)
    return x[..., :7]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.rsplit("\n\n", 1)[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("observation", type=Path)
    parser.add_argument("--save", type=Path, help="write the whole policy here")
    parser.add_argument(
        "--arithmetic",
        default="bf16-int8",
        choices=("float32", "bf16-int8", "bf16-int4"),
    )
    parser.add_argument("--fixed-noise", type=int, metavar="SEED")
    args = parser.parse_args()
    obs = np.load(args.observation)
    noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(0))
    if args.save:
        ids = obs["ids"][0].tolist()
        seed = args.fixed_noise
        model, _ = whole_policy(args.checkpoint, ids, fixed_noise_seed=seed)
        images = torch.from_numpy(obs["images"]).float() / 255
        inputs = (*images.unsqueeze(1), torch.from_numpy(obs["state"])[None])
        inputs = inputs if seed is not None else (*inputs, noise)
        program = velta.compile(model, inputs, arithmetic=args.arithmetic)
        args.save.write_bytes(program.to_bytes())
        print(program.run_numpy(*(x.numpy() for x in inputs)))
        return
    vision, prefix, step, embedding = load(args.checkpoint, obs["ids"].shape[1])
    lang = embedding[torch.from_numpy(obs["ids"])]
    _, stats = lerobot_utils.processor_step(
        args.checkpoint, "policy_preprocessor", "normalizer_processor"
    )
    mean, std = (
        torch.from_numpy(stats[f"observation.state.{k}"]) for k in ("mean", "std")
    )
    state = (torch.from_numpy(obs["state"]) - mean) / (std + 1e-8)
    plans = programs(vision, prefix, step)
    print(run(*plans, torch.from_numpy(obs["images"]), lang, state, noise))


if __name__ == "__main__":
    main()
