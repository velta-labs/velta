"""NPZ archives of positional arrays (arr_0, arr_1, ...) for the CLI and exports."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np


def arrays(path: str | os.PathLike, count: int | None = None) -> tuple[np.ndarray, ...]:
    """Load exactly arr_0 .. arr_{count-1} (or every arr_i) without pickles."""
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError("expected an NPZ input archive")
    with data:
        keys = [f"arr_{i}" for i in range(len(data.files) if count is None else count)]
        if sorted(data.files) != sorted(keys):
            raise ValueError(f"expected NPZ arrays: {', '.join(keys)}")
        result = []
        for k in keys:
            arr = data[k]
            if not isinstance(arr, np.ndarray):
                raise ValueError(f"{path}: expected {k} to be a NumPy array")
            result.append(arr)
        return tuple(result)


def samples(
    path: str | os.PathLike,
    specs: Sequence[tuple[object, tuple[int, ...]]],
    limit: int | None = None,
) -> list[tuple[np.ndarray, ...]]:
    """Split stacked samples into per-sample input tuples.

    arr_i holds N samples of input i stacked on axis 0, shaped (N, *shape_i)
    with dtype_i. Every input must have the same N > 0. Returns at most
    ``limit`` tuples.
    """
    data = arrays(path, len(specs))
    count = data[0].shape[0] if data and data[0].ndim else 0
    if not count or any(x.ndim == 0 or len(x) != count for x in data):
        counts = ", ".join(str(x.shape[0] if x.ndim else 0) for x in data)
        raise ValueError(
            f"{path}: expected equal, nonzero sample counts on axis 0, got {counts}"
        )
    for i, (x, (dtype, shape)) in enumerate(zip(data, specs)):
        dtype = np.dtype(dtype)
        if x.shape[1:] != tuple(shape) or x.dtype != dtype:
            dims = ", ".join(map(str, shape))
            raise ValueError(
                f"{path}: expected arr_{i} {dtype} with shape (N, {dims}), "
                f"got {x.dtype} {x.shape}"
            )
    stop = count if limit is None else min(count, limit)
    return [tuple(x[j] for x in data) for j in range(stop)]
