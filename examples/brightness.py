"""Compare the brightness of two image patches in float32 and bf16-int8.

DEV=CPU python -m examples.brightness
"""

from functools import partial

import numpy as np
from tinygrad import Tensor, nn

import velta


def make_model() -> list:
    average = nn.Conv2d(1, 1, 4, stride=4, bias=False)
    average.weight = Tensor.full(average.weight.shape, 1 / 16, device="CPU")
    return [average, partial(Tensor.flatten, start_dim=1)]


def winner(scores: np.ndarray) -> str:
    left, right = scores[0]
    if left == right:
        return "tie"
    return "left" if left > right else "right"


if __name__ == "__main__":
    layers = make_model()
    image = np.full((1, 1, 4, 8), 128, dtype=np.float32)
    example = Tensor(image, device="CPU")
    float32 = velta.compile(layers, (example,))
    compact = velta.compile(layers, (example,), arithmetic="bf16-int8")

    for level, expected in [(192, 132), (129, 128)]:
        image[0, 0, 0, 7] = level
        x = Tensor(image, device="CPU")
        scores = float32(x).numpy()
        rounded = compact.run_numpy(image)
        np.testing.assert_array_equal(scores, x.sequential(layers).numpy())
        np.testing.assert_array_equal(rounded, [[128, expected]])
        print(f"level {level:3}  float32 {winner(scores)}  bf16-int8 {winner(rounded)}")
