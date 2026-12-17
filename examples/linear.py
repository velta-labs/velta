"""Compile a Linear layer and ReLU once and check two inputs on CPU.

python -m examples.linear
"""

from argparse import ArgumentParser
from importlib.util import find_spec

import numpy as np

import velta

WEIGHT = [[1.0, -2.0, 1.0], [-1.0, 1.0, 2.0]]
BIAS = [1.0, -2.0]


def make_model():
    import torch
    from torch import nn

    linear = nn.Linear(3, 2).requires_grad_(False)
    linear.weight.copy_(torch.tensor(WEIGHT))
    linear.bias.copy_(torch.tensor(BIAS))
    return nn.Sequential(linear, nn.ReLU()).eval()


def make_tinygrad_model() -> list:
    from tinygrad import Tensor, nn

    linear = nn.Linear(3, 2)
    linear.weight = Tensor(WEIGHT)
    linear.bias = Tensor(BIAS)
    return [linear, Tensor.relu]


def check(model, tensor):
    x = tensor([[2.0, -1.0, 1.0]])
    program = velta.compile(model, (x,))
    print(f"{program.macs} MACs, {program.parameter_bytes} bytes of parameters")

    for sample in (x, tensor([[-1.0, 2.0, 1.0]])):
        eager = sample.sequential(model) if isinstance(model, list) else model(sample)
        result = program(sample)
        np.testing.assert_array_equal(result.numpy(), eager.numpy())
        print(f"{sample.tolist()} -> {result.tolist()}")
    return program


def main(argv=None) -> None:
    parser = ArgumentParser(description=__doc__.rsplit("\n\n", 1)[0])
    parser.add_argument("--tinygrad", action="store_true", help="Use tinygrad on CPU")
    parser.add_argument("--save", metavar="FILE", help="Save the program to a new file")
    args = parser.parse_args(argv)
    framework = "tinygrad" if args.tinygrad else "torch"
    if find_spec(framework) is None:
        parser.error(f"Install '.[{framework}]' to use {framework}")

    if args.tinygrad:
        from tinygrad import Device, Tensor

        if Device.DEFAULT != "CPU":
            parser.error("Set DEV=CPU before running with --tinygrad")
        program = check(make_tinygrad_model(), Tensor)
    else:
        import torch

        program = check(make_model(), torch.tensor)

    if args.save is not None:
        data = program.to_bytes()
        try:
            with open(args.save, "xb") as output:
                output.write(data)
        except OSError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
