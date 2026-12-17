"""Check batch-one image and feature projections on synthetic float32 data.

python -m examples.projections
"""

import torch
from torch import nn

import velta


def check(
    name: str,
    layer: nn.Linear | nn.Conv2d,
    *positions: int,
    reuse: velta.Program[torch.Tensor] | None = None,
) -> velta.Program[torch.Tensor]:
    if isinstance(layer, nn.Conv2d):
        x = torch.randn(1, layer.in_channels, *positions)
    else:
        x = torch.randn(1, *positions, layer.in_features)
    if reuse is None:
        program = velta.compile(nn.Sequential(layer), (x,))
    else:
        program = reuse.with_shape(x.shape)
    y = program(x)
    torch.testing.assert_close(y, layer(x))
    print(
        f"{name} {tuple(x.shape)} -> {tuple(y.shape)}  "
        f"{program.macs:,} MACs, {program.parameter_bytes:,} parameter bytes"
        f"{' (shared)' if reuse is not None else ''}"
    )
    return program


if __name__ == "__main__":
    torch.manual_seed(0)
    with torch.inference_mode():
        check("ViT-B/16 patches", nn.Conv2d(3, 768, 16, stride=16), 224, 224)
        check("ViT-B/16 MLP", nn.Linear(768, 3072), 197)
        check("MobileNetV3-Small", nn.Conv2d(16, 16, 1, bias=False), 56, 56)
        up = nn.Linear(576, 1536, bias=False)
        prefill = check("SmolLM2 prefill", up, 128)
        check("SmolLM2 decode", up, 1, reuse=prefill)
        check("SmolVLA", nn.Linear(720, 32), 50)
        check("FetchReach", nn.Linear(400, 300))
