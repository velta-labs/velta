"""Static value graph shared by the PyTorch and tinygrad tracers."""

from functools import partial

import numpy as np

from ._infer import infer_spec
from ._ir import Input, Layer, Param, Reshape


def prune_outputs(nodes: list[Layer], outputs: tuple[int, ...], n: int):
    """Keep dependencies of all outputs and renumber them after pruning."""
    keep = set(outputs)
    for k in reversed(range(len(nodes))):
        if n + k in keep:
            keep.update(nodes[k][2])
    number = {i: i for i in range(n)}
    layers: list[Layer] = []
    for i, (path, op, inputs) in enumerate(nodes, n):
        if i in keep:
            number[i] = n + len(layers)
            layers.append((path, op, tuple(number[j] for j in inputs)))
    return layers, tuple(number[i] for i in outputs)


class GraphBuilder:
    """Intern tensors by identity and infer shapes while source locations are known."""

    def __init__(self, specs: tuple[Input, ...], check, to_numpy, *, check_buffer=None):
        self.n = len(specs)
        self.shapes = [x.shape for x in specs]
        self.dtypes = [x.dtype for x in specs]
        self.nodes: list[Layer] = []
        self._frozen: set[int] = set()
        self.folds: dict = {}
        self._check = check
        # Standalone constants can include masks and indices. By default they
        # have the frontend's operand types, while layer weights are floating.
        self._check_buffer = check_buffer or partial(check, operand=True)
        self._to_numpy = to_numpy
        self._arrays = {}
        self._params: dict[int, int] = {}

    def parameter(self, x, name, *, split=False, transposed=False):
        if x is None:
            return None
        self._check(x, name, operand=False)
        return self._array(x, name, split, transposed)

    def _array(self, x, name, split=False, transposed=False):
        key = id(x), split, transposed
        if key not in self._arrays:
            a = self._to_numpy(x, name)
            if transposed:
                a = a.T
            # Retain temporary source tensors so their ids cannot be reused.
            self._arrays[key] = x, np.split(a, 3) if split else a
        return self._arrays[key][1]

    def param(self, x, path):
        if id(x) not in self._params:
            self._check_buffer(x, path)
            array = self._array(x, path)
            self._params[id(x)] = self.emit(path, Param(array))
        return self._params[id(x)]

    def emit(self, path, op, *inputs):
        frozen_source = bool(inputs) and inputs[0] in self._frozen
        _, spec = infer_spec(
            path,
            op,
            tuple(self.shapes[i] for i in inputs),
            types=tuple(self.dtypes[i] for i in inputs),
            frozen_source=frozen_source,
        )
        if isinstance(op, Param) or (isinstance(op, Reshape) and frozen_source):
            self._frozen.add(len(self.shapes))
        self.shapes.append(spec.shape)
        self.dtypes.append(spec.dtype)
        self.nodes.append((path, op, inputs))
        return len(self.shapes) - 1

    def finish(self, outputs, *, as_tuple):
        layers, ids = prune_outputs(self.nodes, outputs, self.n)
        return layers, ids if as_tuple else ids[0]
