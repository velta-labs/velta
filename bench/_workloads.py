"""Batch-one synthetic layers and optional local model fixtures."""

import os
from pathlib import Path

import numpy as np

import velta
from velta import _layers as ops

from ._gate import build

ROOT = Path(os.environ.get("VELTA_BENCH_DIR") or ".velta-bench").expanduser()
MODELS = {
    "ACT": ("act", "act/model.safetensors"),
    "SmolVLA": ("smol", "robo/smolvla_libero/model.safetensors"),
    "MobileNetV2": ("mobile", "mobilenet_v2-7ebf99e0.pth"),
    "ViT-B/16": ("vit", "vit_b_16-c867db91.pth"),
}
ENGINES = {"Velta-i8": "bf", "Velta-f32": "fp"}


def synthetics():
    rng = np.random.default_rng(0)

    def rand(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    def linear(m, k, n):
        return ops.Projection(rand(n, k), rand(n)), rand(1, m, k)

    def conv(c, h, w, n, k, groups=1):
        op = ops.Projection(
            rand(n, c // groups, k, k), rand(n), (1, 1), (k // 2,) * 4, groups
        )
        return op, rand(1, c, h, w)

    return {
        "ACT/conv": lambda: conv(64, 30, 40, 64, 3),
        "ACT/pool": lambda: (ops.Pool((3, 3), (2, 2), (1,) * 4), rand(1, 64, 240, 320)),
        "ACT/linear": lambda: linear(300, 512, 2048),
        "SmolVLA/linear": lambda: linear(50, 480, 1280),
        "SmolVLA/attention": lambda: (
            ops.Attention(gqa=True),
            rand(1, 15, 50, 64),
            rand(1, 5, 142, 64),
            rand(1, 5, 142, 64),
        ),
        "SmolVLA/gelu_tanh": lambda: ("gelu_tanh", rand(1, 1024, 3072)),
        "SmolVLA/rmsnorm": lambda: (
            ops.Norm("rmsnorm", 1e-5, rand(960), None),
            rand(1, 142, 960),
        ),
        "MobileNetV2/depthwise": lambda: conv(96, 56, 56, 96, 3, 96),
        "MobileNetV2/1x1": lambda: conv(24, 56, 56, 144, 1),
        "decode/linear": lambda: linear(1, 768, 3072),
    }


def synthetic(name):
    op, *xs = synthetics()[name]()
    program = build("bf16-int8", xs, [(op, tuple(range(len(xs))))])
    return [program], xs


def files(directory, model, engine):
    stem, _ = MODELS[model]
    count = 3 if model == "SmolVLA" else 1
    return [directory / f"{stem}{i}.{ENGINES[engine]}" for i in range(count)]


def prepare(model, engine, directory):
    """Reuse trusted plans or compile once outside the measured process."""
    stem, path = MODELS[model]
    fixture = ROOT / f"{stem}.npz"
    if not fixture.is_file():
        raise FileNotFoundError(f"missing inputs {fixture}")
    if all(p.is_file() for p in files(ROOT, model, engine)):
        return ROOT
    checkpoint = ROOT / "downloads" / path
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing checkpoint {checkpoint}")

    import torch

    arithmetic = "float32" if engine == "Velta-f32" else "bf16-int8"
    with torch.no_grad(), np.load(fixture) as data:
        xs = tuple(torch.from_numpy(x) for x in data.values())
        if model == "SmolVLA":
            from examples import smolvla

            vision, prefix, step, _ = smolvla.load(checkpoint.parent, xs[2].shape[1])
            plans = smolvla.programs(vision, prefix, step, arithmetic)
        else:
            if model == "ACT":
                from examples import act

                net = act.Inference(act.load(checkpoint.parent).model, xs[0])
            else:
                from torchvision import models

                net = (
                    models.mobilenet_v2()
                    if model == "MobileNetV2"
                    else models.vit_b_16()
                )
                net.load_state_dict(
                    torch.load(checkpoint, map_location="cpu", weights_only=True)
                )
            plans = [velta.compile(net.eval(), xs, arithmetic=arithmetic)]
        for program, dest in zip(plans, files(directory, model, engine), strict=True):
            dest.write_bytes(program.to_bytes())
    return directory


def workload(name, engine, directory, execute):
    if name in MODELS:
        plans = [velta.load(p.read_bytes()) for p in files(directory, name, engine)]
        if any(
            p.arithmetic != ("float32" if engine == "Velta-f32" else "bf16-int8")
            for p in plans
        ):
            raise ValueError(f"{name} plans do not match {engine}")
        with np.load(ROOT / f"{MODELS[name][0]}.npz") as data:
            xs = tuple(data.values())
    else:
        plans, xs = synthetic(name)
    if name != "SmolVLA":

        def predict():
            return execute(plans[0], *xs)

        predict.program = plans[0]
        return predict

    vision, prefix, step = plans

    def predict():
        cache = execute(
            prefix, execute(vision, xs[0]), execute(vision, xs[1]), *xs[2:4]
        )
        x = xs[4]
        for time in xs[5:]:
            x = x - 0.1 * execute(step, x, time, *cache)
        return x[..., :7]

    return predict
