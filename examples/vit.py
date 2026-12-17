"""Compare an unmodified torchvision ViT-B/16 with Velta, one image at a time.

python -m examples.vit
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import vit_b_16

import velta


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.rsplit("\n\n", 1)[0])
    parser.add_argument("--weights", type=Path, help="vit_b_16-c867db91.pth")
    parser.add_argument(
        "--images", type=Path, help="NPZ with normalized NCHW float32 images"
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    model = vit_b_16(weights=None).eval()
    if args.weights:
        model.load_state_dict(
            torch.load(args.weights, map_location="cpu", weights_only=True)
        )
    else:
        # The stock head starts at zero and would hide errors in the encoder.
        model.heads.head.reset_parameters()
    if args.images:
        with np.load(args.images) as data:
            images = torch.from_numpy(data["images"])
        images = F.interpolate(
            images, (224, 224), mode="bilinear", align_corners=False, antialias=False
        )
    else:
        images = torch.randn(1, 3, 224, 224)

    program = velta.compile(model, (images[:1],))
    print(f"{program.macs:,} MACs, {program.parameter_bytes:,} parameter bytes")
    matches = 0
    worst = 0.0
    for i, x in enumerate(images.split(1)):
        eager = model(x).numpy()
        actual = program.run_numpy(x.numpy())
        if program.simulate(x.numpy()).tobytes() != actual.tobytes():
            raise AssertionError(f"Simulator differs on image {i}")
        diff = np.max(np.abs(eager - actual))
        print(
            f"image {i}: top-1 eager {eager.argmax()}, Velta {actual.argmax()}, max error {diff:.6g}"
        )
        matches += int(eager.argmax() == actual.argmax())
        np.testing.assert_allclose(actual, eager, rtol=0, atol=1e-4)
        worst = max(worst, diff)
    print(
        f"Top-1 agreement {matches}/{len(images)}, max error {worst:.6g}, simulation bit-exact"
    )
    if matches != len(images):
        raise AssertionError("Top-1 mismatch")


if __name__ == "__main__":
    main()
