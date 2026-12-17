"""Normalize frontend layer attributes and fold inference-only modules."""

import numpy as np

from ._ir import Norm, Permute, Pool, Projection, Reshape, Slice


def check_dropout(name: str, p: float, training: bool) -> None:
    """Dropout disappears from the plan only when training is off."""
    if training is not False:
        raise NotImplementedError(
            f"Unsupported {name} in training mode. Compile dropout in eval mode"
        )
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError(
            f"{name} needs a dropout probability p in [0, 1] as a Python int or float"
        )


def flattens_features(start: object, end: object) -> bool:
    return type(start) is int and type(end) is int and (start, end) == (1, -1)


def basic_index(index, shape):
    """Lower basic indexing to Slice steps whose bounds stay relative to the shape."""
    index = index if isinstance(index, tuple) else (index,)
    gaps = index.count(Ellipsis)
    if gaps > 1 or len(index) > len(shape) + gaps:
        raise NotImplementedError("Unsupported index")
    cuts, axis = [], 0
    for item in index:
        if item is Ellipsis:
            axis += len(shape) + 1 - len(index)
            continue
        if type(item) is int and axis:
            cuts.append(Slice(axis, item))
            continue
        if (
            type(item) is not slice
            or item.step not in (None, 1)
            or any(
                v is not None and type(v) is not int
                for v in (item.start, item.stop, item.step)
            )
        ):
            raise NotImplementedError(
                "Use ints and step-1 slices, and keep the whole batch axis"
            )
        if not axis:
            if item.indices(shape[0])[:2] != (0, shape[0]):
                raise NotImplementedError("Keep the whole batch axis")
        elif item.start not in (None, 0) or item.stop is not None:
            cuts.append(Slice(axis, item))
        axis += 1
    return cuts


def unsqueeze(dims, dim):
    if type(dim) is not int or not -len(dims) - 1 <= dim <= len(dims):
        raise ValueError("Invalid unsqueeze axis")
    axis = dim % (len(dims) + 1)
    return Reshape((*dims[:axis], 1, *dims[axis:]))


def transpose(dims, a, b):
    if any(type(d) is not int or not -len(dims) <= d < len(dims) for d in (a, b)):
        raise ValueError("Invalid transpose axes")
    axes = list(range(len(dims)))
    axes[a], axes[b] = axes[b], axes[a]
    return Permute(tuple(axes))


def spatial(value: object) -> tuple[int, ...] | None:
    if type(value) is int:
        return value, value
    if isinstance(value, (tuple, list)) and all(type(v) is int for v in value):
        return tuple(value)
    return None


def _padding(value, torch):
    """Normalize padding to top, bottom, left, right."""
    padding = spatial(value) or ()
    if len(padding) == 2:
        h, w = padding
        return h, h, w, w
    if not torch and len(padding) == 4:
        return (*padding[2:], *padding[:2])
    return ()


def read_pool(layer, name, *, torch):
    if (
        layer.ceil_mode is not False
        or getattr(layer, "return_indices", False) is not False
        or spatial(layer.dilation) != (1, 1)
    ):
        raise NotImplementedError(
            f"Unsupported {name}. Use ceil_mode=False, return_indices=False and dilation=1"
        )
    kernel = spatial(layer.kernel_size) or ()
    stride = kernel if layer.stride is None else spatial(layer.stride) or ()
    return Pool(kernel, stride, _padding(layer.padding, torch))


def conv2d_geometry(layer, name: str, *, torch: bool):
    kernel = spatial(layer.kernel_size) or ()
    stride = spatial(layer.stride) or ()
    padding = _padding(layer.padding, torch)
    if torch and layer.padding == "valid":
        padding = (0, 0, 0, 0)
    elif torch and layer.padding == "same" and stride == (1, 1) and len(kernel) == 2:
        h, w = kernel
        padding = ((h - 1) // 2, h // 2, (w - 1) // 2, w // 2)
    if (
        len(kernel) != 2
        or len(stride) != 2
        or min(*kernel, *stride) <= 0
        or type(layer.groups) is not int
        or layer.groups <= 0
        or not padding
        or min(padding) < 0
        or (torch and layer.padding_mode != "zeros")
        or spatial(layer.dilation) != (1, 1)
    ):
        raise NotImplementedError(
            f"Unsupported {name}. Use positive integers for 2D kernel and stride, "
            "positive groups, nonnegative padding, padding_mode='zeros' and dilation=1"
        )
    return kernel, stride, padding


def read_norm(layer, name, kind, eps, parameter) -> Norm:
    dims = getattr(layer, "normalized_shape", (None,))
    if len(dims) != 1 or getattr(layer, "axis", (-1,)) != (-1,):
        raise NotImplementedError(f"{name} must normalize only the last axis")
    weight = parameter(layer.weight, f"{name} weight")
    bias = parameter(getattr(layer, "bias", None), f"{name} bias")
    # Frameworks accept integer eps. Plans and files store floats.
    eps = float(eps) if type(eps) is int else eps
    return Norm(kind, eps, weight, bias, dims[0])


def fold_batchnorm(op: Projection, mean, var, eps, weight, bias) -> Projection:
    """Fold in float64 and round each frozen parameter once."""
    if op.stride is None:
        raise ValueError("BatchNorm requires Conv2d")
    for a in (mean, var, weight, bias, op.bias):
        if a is not None and a.shape != (op.weight.shape[0],):
            raise ValueError("BatchNorm and Conv2d channel counts must match")
    scale = (1 if weight is None else weight) / np.sqrt(var.astype(np.float64) + eps)
    offset = (0 if op.bias is None else op.bias) - mean.astype(np.float64)
    w = op.weight * scale[:, None, None, None]
    b = offset * scale + (0 if bias is None else bias)
    return op._replace(weight=w.astype(np.float32), bias=b.astype(np.float32))


def read_batchnorm(name, pending, layer, training, parameter, folds):
    """Fold BatchNorm into the pending Conv2d, reusing earlier folds.

    The folded weight depends only on the conv weight and BatchNorm, the folded
    bias only on the conv bias and BatchNorm. Stride, padding and groups stay
    with each call, so a reused pair shares its folded parameters.
    """
    if pending is None:
        raise NotImplementedError(f"{name} must immediately follow Conv2d")
    if training:
        raise NotImplementedError(f"Unsupported {name} in training mode")
    mean = getattr(layer, "running_mean", None)
    var = getattr(layer, "running_var", None)
    if not layer.track_running_stats or mean is None or var is None:
        raise ValueError(f"{name} requires running statistics")
    path, op = pending
    keys = ("weight", id(op.weight), id(layer)), ("bias", id(op.bias), id(layer))
    if not all(k in folds for k in keys):
        mean = parameter(mean, f"{name} running mean")
        var = parameter(var, f"{name} running variance")
        weight = parameter(layer.weight, f"{name} weight")
        bias = parameter(layer.bias, f"{name} bias")
        try:
            folded = fold_batchnorm(op, mean, var, layer.eps, weight, bias)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        # Keep the sources alive so their ids cannot be reused.
        folds.setdefault(keys[0], (op.weight, layer, folded.weight))
        folds.setdefault(keys[1], (op.bias, layer, folded.bias))
    return path, op._replace(weight=folds[keys[0]][2], bias=folds[keys[1]][2])
