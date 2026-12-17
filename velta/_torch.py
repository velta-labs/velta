"""Trace a PyTorch module into a static value graph."""

import math
import operator
import re
import traceback
from inspect import signature

import numpy as np
import torch
from torch import Tensor, fx, nn
from torch.nn import functional as F

from ._builder import GraphBuilder
from ._ir import (
    Attention,
    Concat,
    Input,
    Norm,
    Operation,
    Param,
    Permute,
    Projection,
    Reshape,
    Update,
)
from ._readers import (
    basic_index,
    check_dropout,
    conv2d_geometry,
    flattens_features,
    read_batchnorm,
    read_norm,
    read_pool,
    spatial,
    transpose,
    unsqueeze,
)


def _check_tensor(tensor: Tensor, name: str, *, operand=False) -> None:
    # A tensor subclass can override an operation even on a plain layer.
    if type(tensor) is not Tensor and type(tensor) is not nn.Parameter:
        raise TypeError(
            f"{name} must be a plain PyTorch tensor or nn.Parameter, "
            f"got {type(tensor).__name__}"
        )
    if tensor.device.type != "cpu":
        raise ValueError(f"{name} must be on CPU, got {tensor.device}")
    allowed = (
        (torch.float32, torch.int32, torch.int64, torch.bool)
        if operand
        else (torch.float32, torch.float16, torch.bfloat16)
    )
    if tensor.dtype not in allowed:
        expected = (
            "float32, bool, int32 or int64"
            if operand
            else "float32, float16 or bfloat16"
        )
        raise ValueError(f"{name} must be {expected}, got {tensor.dtype}")
    if tensor.is_nested or tensor.layout != torch.strided:
        layout = "a nested tensor" if tensor.is_nested else tensor.layout
        raise ValueError(f"{name} must be dense, got {layout}")


def read(x: Tensor, name="input", *, operand=True) -> np.ndarray:
    _check_tensor(x, name, operand=operand)
    return _to_numpy(x, name)


def _to_numpy(x, name):
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.detach().to(torch.float32)
    a = x.numpy(force=True)
    if a.dtype == np.int64:
        if a.size and (a.min() < -(2**31) or a.max() >= 2**31):
            raise ValueError(f"{name} indices must fit int32")
        return a.astype(np.int32)
    return a


def spec(x: Tensor) -> Input:
    a = read(x, "example input")
    return Input(a.dtype.name, a.shape)


def write(x: np.ndarray) -> Tensor:
    return torch.from_numpy(x)


def _check_forward(module: nn.Module, name: str) -> None:
    # Reading parameters directly bypasses instance overrides and hooks.
    if vars(module).get("_compiled_call_impl") is not None:
        raise NotImplementedError(f"Pass {name} before calling Module.compile()")
    for method in ("forward", "_conv_forward", "_call_impl"):
        if method in vars(module):
            raise NotImplementedError(f"Unsupported {name} with custom {method}")
    if (
        module._forward_pre_hooks
        or module._forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
    ):
        raise NotImplementedError(f"Unsupported {name} with forward hooks")


class _Proxy(fx.Proxy):
    def mean(self, dim=None, keepdim=False):
        if spatial(dim) != (2, 3) or type(keepdim) is not bool:
            raise NotImplementedError("Unsupported mean. Use mean((2, 3))")
        avg = F.adaptive_avg_pool2d(self, 1)
        return avg if keepdim else avg.flatten(1)

    # Python would rebind `out += y` to a plain add. Record the update instead.
    def __iadd__(self, other):
        return self.tracer.create_proxy(
            "call_function", operator.iadd, (self, other), {}
        )

    def __imul__(self, other):
        return self.tracer.create_proxy(
            "call_function", operator.imul, (self, other), {}
        )

    def __isub__(self, other):
        return self.tracer.create_proxy(
            "call_function", operator.isub, (self, other), {}
        )

    def __itruediv__(self, other):
        return self.tracer.create_proxy(
            "call_function", operator.itruediv, (self, other), {}
        )


class _Tracer(fx.Tracer):
    def proxy(self, node):
        return _Proxy(node, self)

    def is_leaf_module(self, module, path):
        _check_forward(module, f"layer {path} ({type(module).__name__})")
        # Keep inherited stock forwards subject to the plain-layer check too.
        return super().is_leaf_module(module, path) or (
            not isinstance(module, nn.Sequential)
            and type(module).forward.__module__.startswith("torch.nn.")
        )


def _source(stack):
    frames = re.findall(r'File "([^"]+)", line (\d+)', stack or "")
    for file, line in reversed(frames):
        if "/torch/" not in file and file != __file__:
            return f" at {file}:{line}"
    # A plain Sequential may have only PyTorch frames.
    if frames and frames[0][0] != __file__:
        file, line = frames[0]
        return f" at {file}:{line}"
    return ""


def _trace(model: nn.Module) -> tuple[nn.Module, fx.Graph]:
    tracer = _Tracer()
    tracer.record_stack_traces = True
    try:
        # FX always traces through the root, even for a standalone Linear.
        if tracer.is_leaf_module(model, "<root>"):
            model = nn.Sequential(model)
        return model, tracer.trace(model)
    except Exception as exc:
        source = _source("".join(traceback.format_tb(exc.__traceback__)))
        raise NotImplementedError(
            f"Cannot trace {type(model).__name__}.forward: {exc}{source}"
        ) from exc


def _embedding(
    input,
    weight,
    padding_idx=None,
    max_norm=None,
    norm_type=2.0,
    scale_grad_by_freq=False,
    sparse=False,
):
    if max_norm is not None or sparse is not False:
        raise NotImplementedError("Embedding needs max_norm=None and sparse=False")
    if not isinstance(weight, fx.Node) or weight.op != "get_attr":
        raise NotImplementedError("Embedding needs a frozen table")
    return "gather", (weight, input)


def _layer(layer, name: str, fresh: bool, parameter) -> Operation | None:
    kind = type(layer)
    if kind in (nn.Linear, nn.Conv2d):
        weight = parameter(layer.weight, f"{name} weight")
        actual = weight.shape
        bias = parameter(layer.bias, f"{name} bias")
        expected: tuple[int, ...]
        if kind is nn.Conv2d:
            kernel, stride, padding = conv2d_geometry(layer, name, torch=True)
            channels, remainder = divmod(layer.in_channels, layer.groups)
            if remainder:
                raise ValueError(f"{name} groups must divide input channels")
            expected = (layer.out_channels, channels, *kernel)
            op = Projection(weight, bias, stride, padding, layer.groups)
        else:
            expected = (layer.out_features, layer.in_features)
            op = Projection(weight, bias)
        if actual != expected:
            raise ValueError(f"Expected {name} weight shape {expected}, got {actual}")
        return op
    if kind is nn.MaxPool2d:
        return read_pool(layer, name, torch=True)
    if kind is nn.AdaptiveAvgPool2d:
        if spatial(layer.output_size) != (1, 1):
            raise NotImplementedError(f"Unsupported {name}. Use output_size=1")
        return "global_avg"
    if kind is nn.LayerNorm:
        return read_norm(layer, name, "layernorm", layer.eps, parameter)
    if kind is getattr(nn, "RMSNorm", None):
        eps = torch.finfo(torch.float32).eps if layer.eps is None else layer.eps
        return read_norm(layer, name, "rmsnorm", eps, parameter)
    if kind in (nn.ReLU, nn.ReLU6, nn.SiLU, nn.Mish):
        if isinstance(layer.inplace, fx.Node):
            raise NotImplementedError(f"{name} requires a constant inplace flag")
        if layer.inplace and not fresh:
            raise NotImplementedError(
                f"Unsupported {name} with inplace=True. It could change the input "
                "or a value with multiple users"
            )
        if kind in (nn.SiLU, nn.Mish):
            return "silu" if kind is nn.SiLU else "mish"
        return "relu6" if kind is nn.ReLU6 else "relu"
    if kind is nn.Dropout:
        check_dropout(name, layer.p, layer.training)
        return None
    if kind is nn.Identity:
        return None
    if kind is nn.Tanh:
        return "tanh"
    if kind is nn.GELU:
        if type(layer.approximate) is str and layer.approximate in ("none", "tanh"):
            return "gelu" if layer.approximate == "none" else "gelu_tanh"
        raise NotImplementedError(
            f"Unsupported {name}. Use approximate='none' or 'tanh'"
        )
    if kind is nn.Flatten:
        if not flattens_features(layer.start_dim, layer.end_dim):
            raise NotImplementedError(
                f"Unsupported {name}. Use nn.Flatten() to keep the batch axis"
            )
        return Reshape((1, -1))
    raise NotImplementedError(f"Unsupported {name}")


_FUNCTIONS = {
    F.max_pool2d: nn.MaxPool2d,
    F.avg_pool2d: nn.AvgPool2d,
    F.adaptive_avg_pool2d: nn.AdaptiveAvgPool2d,
    F.relu: nn.ReLU,
    F.relu6: nn.ReLU6,
    F.silu: nn.SiLU,
    F.mish: nn.Mish,
    F.gelu: nn.GELU,
    F.hardswish: nn.Hardswish,
    F.hardsigmoid: nn.Hardsigmoid,
}
_BINARY = {
    operator.le: "le",
    torch.le: "le",
    "le": "le",
    operator.add: "add",
    torch.add: "add",
    "add": "add",
    operator.iadd: "add",
    operator.sub: "sub",
    torch.sub: "sub",
    "sub": "sub",
    operator.isub: "sub",
    operator.mul: "mul",
    torch.mul: "mul",
    "mul": "mul",
    operator.imul: "mul",
    operator.truediv: "div",
    torch.div: "div",
    "div": "div",
    operator.itruediv: "div",
}


def _is_scalar(value) -> bool:
    return type(value) in (int, float)


def _clamp_bounds(min=None, max=None):
    if min is None and max is None:
        raise NotImplementedError("clamp needs at least one of min or max")
    for bound, label in ((min, "min"), (max, "max")):
        if bound is not None and (not _is_scalar(bound) or not math.isfinite(bound)):
            raise NotImplementedError(f"clamp requires a finite scalar {label}")
    lo = None if min is None else float(min)
    hi = None if max is None else float(max)
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"clamp min ({lo}) must be <= max ({hi})")
    return lo, hi


def _normalize(target, input, *args, **kwargs):
    """Normalize function and method calls to the same checks as modules."""
    if target in (torch.reshape, "reshape", "view", torch.permute, "permute", "expand"):
        permute = target in (torch.permute, "permute")
        if kwargs:
            key = "dims" if permute else "size" if target == "expand" else "shape"
            if args or kwargs.keys() != {key}:
                raise NotImplementedError("Unsupported arguments")
            args = (kwargs[key],)
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            args = tuple(args[0])
        if target == "expand":
            return args, (input,)
        if permute:
            return Permute(
                tuple(d + len(args) if type(d) is int and d < 0 else d for d in args)
            ), (input,)
        return Reshape(args), (input,)
    if target in _BINARY:
        if not args and "other" in kwargs:
            args = (kwargs.pop("other"),)
        if len(args) != 1 or kwargs:
            raise NotImplementedError("Expected two operands without extra arguments")
        return _BINARY[target], (input, args[0])
    if target in (torch.clamp, "clamp", torch.clip, "clip"):
        return ("clamp", _clamp_bounds(*args, **kwargs)), (input,)
    if not args and not kwargs:
        if target in (torch.neg, operator.neg, "neg"):
            return "neg", (input,)
        if target in (torch.relu, "relu"):
            return "relu", (input,)
        if target in (torch.tanh, F.tanh, "tanh"):
            return "tanh", (input,)
        if target in (torch.sigmoid, F.sigmoid, "sigmoid"):
            return "sigmoid", (input,)
    if target in (torch.flatten, "flatten"):
        # torch.flatten defaults to axis 0, unlike nn.Flatten.
        if not args and "start_dim" not in kwargs:
            raise NotImplementedError("Use flatten(1) to keep the batch axis")
        target = nn.Flatten(*args, **kwargs)
    elif target is F.max_pool2d_with_indices:
        raise NotImplementedError("Use max_pool2d with return_indices=False")
    elif target in _FUNCTIONS:
        target = _FUNCTIONS[target](*args, **kwargs)
    elif not isinstance(target, nn.Module) or args or kwargs:
        raise NotImplementedError("Unsupported operation or arguments")
    return target, (input,)


def _sdpa(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if dropout_p != 0:
        raise NotImplementedError("Attention requires zero dropout")
    args = (query, key, value) if attn_mask is None else (query, key, value, attn_mask)
    return Attention(scale, is_causal, enable_gqa), args


def _index_copy(input, dim, index, source):
    return Update(dim), (input, index, source)


def _mha(layer, name, emit, value, shapes, args, kwargs, parameter):
    call = signature(layer.forward).bind(*args, **kwargs)
    call.apply_defaults()
    opts = call.arguments
    if layer.bias_k is not None or layer.bias_v is not None or layer.add_zero_attn:
        raise NotImplementedError("Use add_bias_kv=False and add_zero_attn=False")
    if opts.get("is_causal", False) is not False:
        raise NotImplementedError("Use an explicit boolean mask without is_causal")
    if layer.dropout:
        check_dropout(name, layer.dropout, layer.training)
    h, d = layer.num_heads, layer.embed_dim
    inputs = [value(opts[k]) for k in ("query", "key", "value")]
    batch = 0 if layer.batch_first else 1
    if any(len(shapes[i]) != 3 or shapes[i][batch] != 1 for i in inputs):
        raise ValueError(f"Expected rank three with batch size one on axis {batch}")
    w, b = layer.in_proj_weight, layer.in_proj_bias
    if b is not None and b.shape != (3 * d,):
        raise ValueError(f"{name} has invalid input bias")
    if w is None:
        weights = [parameter(getattr(layer, f"{k}_proj_weight"), name) for k in "qkv"]
    else:
        if w.shape != (3 * d, d):
            raise ValueError(f"{name} has invalid input projections")
        weights = parameter(w, f"{name} in_proj_weight", split=True)
    biases = (
        [None] * 3 if b is None else parameter(b, f"{name} in_proj_bias", split=True)
    )
    # At batch one both layouts have the same linear order of tokens.
    heads = []
    for x, weight, bias in zip(inputs, weights, biases):
        if weight is None or weight.ndim != 2 or weight.shape[0] != d:
            raise ValueError(f"{name} has invalid input projections")
        y = emit(Projection(weight, bias), x)
        y = emit(Reshape((1, -1, h, d // h)), y)
        heads.append(emit(Permute((0, 2, 1, 3)), y))

    t, s = (shapes[i][2] for i in heads[:2])
    masks = []
    for key, allowed in (
        ("key_padding_mask", ((1, s),)),
        ("attn_mask", ((t, s), (h, t, s))),
    ):
        if opts[key] is not None:
            mask = value(opts[key], mask=key)
            if shapes[mask] not in allowed:
                raise ValueError(
                    f"Expected {key} shape in {allowed}, got {shapes[mask]}"
                )
            masks.append(mask)
    if masks:
        # MHA masks exclude keys, SDPA masks include them.
        false = emit(Param(np.array([False])))
        blocked = masks[0]
        if len(masks) == 2:
            # For booleans (not padding) <= mask is padding OR mask.
            blocked = emit("le", emit("le", blocked, false), masks[1])
        heads.append(emit("le", blocked, false))
    y = emit(Attention(), *heads)
    y = emit(Permute((0, 2, 1, 3)), y)
    y = emit(Reshape((1, -1, d) if layer.batch_first else (-1, 1, d)), y)
    out = layer.out_proj
    if out.weight.shape != (d, d):
        raise ValueError(f"{name} has invalid output projection")
    return emit(Projection(parameter(out.weight, name), parameter(out.bias, name)), y)


def _unsqueeze(input, dim):
    return dim, (input,)


def _transpose(input, dim0, dim1):
    return (dim0, dim1), (input,)


def _cat(tensors, dim=0):
    return Concat(dim), tensors


def _layer_norm_fn(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    return ("f_layer_norm", (normalized_shape, weight, bias, eps)), (input,)


def _group_norm_fn(input, num_groups, weight=None, bias=None, eps=1e-5):
    return ("f_group_norm", (num_groups, weight, bias, eps)), (input,)


def _interpolate_fn(
    input,
    size=None,
    scale_factor=None,
    mode="nearest",
    align_corners=None,
    recompute_scale_factor=None,
    antialias=False,
):
    return (
        "interpolate",
        (size, scale_factor, mode, align_corners, recompute_scale_factor, antialias),
    ), (input,)


def _pad_fn(input, pad, mode="constant", value=None):
    return ("f_pad", (pad, mode, value)), (input,)


def _softmax_fn(input, dim=None, _stacklevel=3, dtype=None):
    if dtype is not None:
        raise NotImplementedError("softmax does not support dtype override")
    return ("f_softmax", dim), (input,)


def _call(target, args, kwargs):
    try:
        if target is F.scaled_dot_product_attention:
            layer, args = _sdpa(*args, **kwargs)
        elif target in ("index_copy", "index_copy_", torch.index_copy):
            layer, args = _index_copy(*args, **kwargs)
        elif target is F.embedding:
            layer, args = _embedding(*args, **kwargs)
        elif target is F.layer_norm:
            layer, args = _layer_norm_fn(*args, **kwargs)
        elif target is F.group_norm:
            layer, args = _group_norm_fn(*args, **kwargs)
        elif target is F.interpolate:
            layer, args = _interpolate_fn(*args, **kwargs)
        elif target is F.pad:
            layer, args = _pad_fn(*args, **kwargs)
        elif target in (F.softmax, torch.softmax, "softmax"):
            layer, args = _softmax_fn(*args, **kwargs)
        elif target in ("unsqueeze", torch.unsqueeze):
            layer, args = _unsqueeze(*args, **kwargs)
        elif target in ("transpose", torch.transpose):
            layer, args = _transpose(*args, **kwargs)
        elif target is torch.cat:
            layer, args = _cat(*args, **kwargs)
        else:
            layer, args = _normalize(target, *args, **kwargs)
    except TypeError as exc:
        raise NotImplementedError(f"Unsupported arguments: {exc}") from exc
    if not args:
        raise NotImplementedError("Expected tensor operands")
    if layer in ("add", "mul", "sub", "div"):
        a, b = args
        if isinstance(a, fx.Node) and isinstance(b, fx.Node):
            return layer, args
        if (isinstance(a, fx.Node) and _is_scalar(b)) or (
            _is_scalar(a) and isinstance(b, fx.Node)
        ):
            return layer, args
        raise NotImplementedError("Expected tensor operands")
    if not all(isinstance(arg, fx.Node) for arg in args):
        raise NotImplementedError("Expected tensor operands")
    return layer, args


def capture(model: nn.Module, specs: tuple[Input, ...]):
    """Trace positional tensor inputs to a tensor or flat tuple."""
    if not isinstance(model, nn.Module):
        raise NotImplementedError("Expected a torch.nn.Module or a tinygrad layer list")
    builder = GraphBuilder(specs, _check_tensor, _to_numpy)
    shapes = builder.shapes
    if not all(shapes):
        raise ValueError("Expected non-scalar inputs")
    model, graph = _trace(model)
    n = len(specs)
    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    if placeholders and str(placeholders[-1].target).startswith("*"):
        # FX gives *cache one placeholder. Bind its constant getitems in order.
        for i, item in enumerate(placeholders.pop().users):
            if (
                item.target is not operator.getitem
                or type(item.args[1]) is not int
                or item.args[1] != i
            ):
                raise NotImplementedError("Read each *args input once in order")
            placeholders.append(item)
    if len(placeholders) != n:
        raise ValueError(
            f"Expected {len(placeholders)} example_inputs for {placeholders}, got {n}"
        )
    values = {node: i for i, node in enumerate(placeholders)}
    fresh: set[fx.Node] = set()
    mutations: list[fx.Node] = []
    constants: dict[fx.Node, int | tuple[int, ...]] = {}
    parameter = builder.parameter
    param = builder.param

    def emit(op, *inputs, at=None):
        return builder.emit(at or path, op, *inputs)

    def value(arg, *, mask=None):
        if not isinstance(arg, fx.Node):
            raise NotImplementedError(f"Expected a tensor for {mask or name}")
        if arg.op == "get_attr":
            tensor = operator.attrgetter(arg.target)(model)
            if mask and tensor.dtype != torch.bool:
                raise NotImplementedError(f"Use a boolean {mask}")
            return param(tensor, f"get_attr {arg.target}")
        i = values[arg]
        if mask and i < n and specs[i].dtype != "bool":
            raise NotImplementedError(f"Use a boolean {mask}")
        return i

    for node in graph.nodes:
        if node in values or node.op in ("get_attr", "placeholder"):
            continue
        path = node.name
        target = node.target
        if node.op == "call_module":
            path = str(target)
            target = model.get_submodule(path)
            name = f"layer {path} ({type(target).__name__})"
        elif node.op in ("call_function", "call_method"):
            name = f"layer {path} ({getattr(target, '__name__', target)})"
        elif node.op == "output":
            name = "output"
        else:
            raise NotImplementedError(
                f"Expected tensor inputs and outputs. Invalid {node.op} {path}"
                f"{_source(node.stack_trace)}"
            )
        try:
            if node.op == "output":
                result = node.args[0]
                args = result if isinstance(result, tuple) else (result,)
                if not args or not all(
                    isinstance(a, fx.Node) and a not in constants for a in args
                ):
                    raise NotImplementedError(
                        "Expected a tensor output or a flat tuple of tensors"
                    )
                outputs = tuple(map(value, args))
                for update in mutations:
                    if values[update] not in outputs:
                        raise NotImplementedError(
                            f"Return the cache updated by {update.name}{_source(update.stack_trace)}"
                        )
                return builder.finish(outputs, as_tuple=isinstance(result, tuple))
            args, kwargs = fx.map_arg(
                (node.args, node.kwargs), lambda n: constants.get(n, n)
            )
            if type(target) is nn.MultiheadAttention:
                y = _mha(target, name, emit, value, shapes, args, kwargs, parameter)
                # FX emits both getitems for tuple unpacking, including an unused one.
                for user in node.users:
                    if (
                        user.target is not operator.getitem
                        or user.args[1] not in (0, 1)
                        or (user.args[1] == 1 and user.users)
                    ):
                        raise NotImplementedError(
                            f"{name} cannot return attention weights. Use only the first output"
                        )
                    values[user] = y
                continue
            if target is getattr and args[1] == "shape":
                constants[node] = shapes[value(args[0])]
                continue
            if target == "dim":
                constants[node] = len(shapes[value(args[0])])
                continue
            if target in (
                operator.eq,
                operator.floordiv,
                operator.mul,
                operator.getitem,
            ) and all(type(a) in (int, tuple, slice) for a in args):
                constants[node] = target(*args)
                continue
            if target is torch._assert:
                condition, message = (
                    signature(torch._assert).bind(*args, **kwargs).arguments.values()
                )
                if type(condition) is not bool:
                    raise NotImplementedError("Expected a static shape assertion")
                if not condition:
                    raise ValueError(message)
                continue
            if target is operator.getitem:
                x, index = args
                y = value(x)
                if (
                    type(index) is int
                    and index == 0
                    and y < n
                    and specs[y].dtype == "int32"
                    and len(shapes[y]) == 2
                ):
                    values[node] = emit(Reshape((-1,)), y)
                    continue
                for cut in basic_index(index, shapes[y]):
                    y = emit(cut, y)
                values[node] = y
                continue
            layer, args = _call(target, args, kwargs)

            def scalar_param(val: float, label: str):
                t = torch.tensor([float(val)], dtype=torch.float32)
                if not math.isfinite(val) or not bool(torch.isfinite(t).item()):
                    raise ValueError(f"{label} must be finite float32, got {val}")
                return param(t, label)

            if layer in ("add", "mul", "sub", "div") and not all(
                isinstance(a, fx.Node) for a in args
            ):
                a, b = args
                if target in (
                    operator.iadd,
                    operator.imul,
                    operator.isub,
                    operator.itruediv,
                ) and (not isinstance(a, fx.Node) or a not in fresh):
                    raise NotImplementedError(
                        "Unsupported in-place update. It could change the input "
                        "or a value with multiple users"
                    )
                if layer == "div":
                    if not isinstance(a, fx.Node) or not _is_scalar(b):
                        raise NotImplementedError(
                            "Division only supports tensor / nonzero finite scalar"
                        )
                    if b == 0 or not math.isfinite(b):
                        raise ValueError("Division by zero or non-finite scalar")
                    y = emit("mul", value(a), scalar_param(1.0 / b, f"{name} inv"))
                elif layer == "sub":
                    if isinstance(a, fx.Node):
                        y = emit(
                            "add", value(a), scalar_param(-float(b), f"{name} rhs")
                        )
                    else:
                        y = emit(
                            "add",
                            scalar_param(float(a), f"{name} lhs"),
                            emit("neg", value(b)),
                        )
                else:
                    lhs = (
                        value(a)
                        if isinstance(a, fx.Node)
                        else scalar_param(float(a), f"{name} lhs")
                    )
                    rhs = (
                        value(b)
                        if isinstance(b, fx.Node)
                        else scalar_param(float(b), f"{name} rhs")
                    )
                    y = emit(layer, lhs, rhs)
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue

            if layer == "div":
                raise NotImplementedError(
                    "Division only supports tensor / nonzero finite scalar"
                )
            if layer == "sub":
                x_arg, y_arg = args
                if target is operator.isub and x_arg not in fresh:
                    raise NotImplementedError(
                        "Unsupported in-place update. It could change the input "
                        "or a value with multiple users"
                    )
                lhs, rhs = value(x_arg), value(y_arg)
                out_id = emit("add", lhs, emit("neg", rhs))
                if target is operator.isub and shapes[lhs] != shapes[out_id]:
                    raise ValueError("In-place update cannot broadcast its destination")
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = out_id
                continue
            if layer == "sigmoid" or type(layer) is nn.Sigmoid:
                x_id = value(args[0])
                half = scalar_param(0.5, f"{name} half")
                y = emit("mul", x_id, half)
                y = emit("tanh", y)
                y = emit("mul", y, half)
                y = emit("add", y, half)
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if type(layer) in (nn.Hardswish, nn.Hardsigmoid):
                if isinstance(layer.inplace, fx.Node):
                    raise NotImplementedError(
                        f"{name} requires a constant inplace flag"
                    )
                if layer.inplace and args[0] not in fresh:
                    raise NotImplementedError(
                        f"Unsupported {name} with inplace=True. It could change the input "
                        "or a value with multiple users"
                    )
                x_id = value(args[0])
                hsig = emit(
                    "mul",
                    emit("relu6", emit("add", x_id, scalar_param(3.0, f"{name} bias"))),
                    scalar_param(1.0 / 6.0, f"{name} inv6"),
                )
                y = emit("mul", x_id, hsig) if type(layer) is nn.Hardswish else hsig
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if type(layer) is nn.BatchNorm1d:
                if layer.training:
                    raise NotImplementedError(f"Unsupported {name} in training mode")
                mean_t = getattr(layer, "running_mean", None)
                var_t = getattr(layer, "running_var", None)
                if not layer.track_running_stats or mean_t is None or var_t is None:
                    raise ValueError(f"{name} requires running statistics")
                x_id = value(args[0])
                in_shape = shapes[x_id]
                if (
                    len(in_shape) not in (2, 3)
                    or in_shape[0] != 1
                    or in_shape[1] != layer.num_features
                ):
                    raise ValueError(
                        f"{name} expects (1, {layer.num_features}) or "
                        f"(1, {layer.num_features}, T) input, got {in_shape}"
                    )
                if not math.isfinite(layer.eps) or layer.eps < 0:
                    raise ValueError(f"{name} eps must be finite and non-negative")
                mean_a = parameter(mean_t, f"{name} running mean").astype(np.float64)
                var_a = parameter(var_t, f"{name} running variance").astype(np.float64)
                denom = var_a + float(layer.eps)
                if np.any(denom <= 0) or not np.all(np.isfinite(denom)):
                    raise ValueError(
                        f"{name} running variance + eps must be positive and finite"
                    )
                scale = 1.0 / np.sqrt(denom)
                if layer.weight is not None:
                    scale = scale * parameter(layer.weight, f"{name} weight").astype(
                        np.float64
                    )
                shift = -mean_a * scale
                if layer.bias is not None:
                    shift = shift + parameter(layer.bias, f"{name} bias").astype(
                        np.float64
                    )
                scale_f = scale.astype(np.float32)
                shift_f = shift.astype(np.float32)
                if not (np.all(np.isfinite(scale_f)) and np.all(np.isfinite(shift_f))):
                    raise ValueError(f"{name} folded scale/bias must be finite float32")
                view = (1, layer.num_features) + (1,) * (len(in_shape) - 2)
                y = emit(
                    "mul",
                    x_id,
                    param(torch.from_numpy(scale_f.reshape(view)), f"{name} scale"),
                )
                y = emit(
                    "add",
                    y,
                    param(torch.from_numpy(shift_f.reshape(view)), f"{name} shift"),
                )
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if isinstance(layer, tuple) and layer[0] == "clamp":
                lo, hi = layer[1]
                y = value(args[0])
                if lo == 0.0 and hi == 6.0:
                    y = emit("relu6", y)
                else:
                    if lo is not None:
                        if lo == 0.0:
                            y = emit("relu", y)
                        else:
                            y = emit(
                                "add",
                                emit(
                                    "relu",
                                    emit(
                                        "add", y, scalar_param(-lo, f"{name} neg_min")
                                    ),
                                ),
                                scalar_param(lo, f"{name} min"),
                            )
                    if hi is not None:
                        c_hi = scalar_param(hi, f"{name} max")
                        y = emit(
                            "add",
                            c_hi,
                            emit(
                                "neg", emit("relu", emit("add", c_hi, emit("neg", y)))
                            ),
                        )
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if type(layer) is nn.Conv1d:
                if layer.padding_mode != "zeros" or layer.dilation != (1,):
                    raise ValueError(f"{name} requires zero padding and dilation 1")
                x_id = value(args[0])
                in_shape = shapes[x_id]
                if len(in_shape) != 3 or in_shape[0] != 1:
                    raise ValueError(f"{name} expects (1, C, T) input, got {in_shape}")
                channels, remainder = divmod(layer.in_channels, layer.groups)
                if remainder:
                    raise ValueError(f"{name} groups must divide input channels")
                stride = layer.stride[0]
                kernel = layer.kernel_size[0]
                if stride < 1 or kernel < 1:
                    raise ValueError(f"{name} kernel and stride must be positive")
                if layer.padding == "valid":
                    pad_l = pad_r = 0
                elif layer.padding == "same":
                    if stride != 1:
                        raise ValueError(f"{name} padding='same' requires stride 1")
                    pad_l = (kernel - 1) // 2
                    pad_r = (kernel - 1) - pad_l
                elif isinstance(layer.padding, tuple) and len(layer.padding) == 1:
                    pad_l = pad_r = layer.padding[0]
                    if pad_l < 0:
                        raise ValueError(f"{name} padding must be non-negative")
                else:
                    raise ValueError(f"Unsupported {name} padding {layer.padding!r}")
                w_arr = parameter(layer.weight, f"{name} weight")
                expected_w = (layer.out_channels, channels, kernel)
                if w_arr.shape != expected_w:
                    raise ValueError(
                        f"Expected {name} weight shape {expected_w}, got {w_arr.shape}"
                    )
                b_arr = parameter(layer.bias, f"{name} bias")
                y = emit(Reshape((1, layer.in_channels, 1, in_shape[2])), x_id)
                y = emit(
                    Projection(
                        w_arr[:, :, None, :],
                        b_arr,
                        (1, stride),
                        (0, 0, pad_l, pad_r),
                        layer.groups,
                    ),
                    y,
                )
                y = emit(Reshape((1, layer.out_channels, -1)), y)
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if type(layer) is nn.GroupNorm or (
                isinstance(layer, tuple) and layer[0] == "f_group_norm"
            ):
                if type(layer) is nn.GroupNorm:
                    num_groups = layer.num_groups
                    eps = float(layer.eps)
                    w_node = layer.weight if layer.affine else None
                    b_node = layer.bias if layer.affine else None
                    expected_c = layer.num_channels
                else:
                    num_groups, w_arg, b_arg, eps_raw = layer[1]
                    if type(num_groups) is not int or num_groups < 1:
                        raise ValueError(f"{name} num_groups must be a positive int")
                    eps = float(eps_raw)
                    w_node = (
                        None
                        if w_arg is None
                        else (
                            operator.attrgetter(w_arg.target)(model)
                            if isinstance(w_arg, fx.Node) and w_arg.op == "get_attr"
                            else None
                        )
                    )
                    if w_arg is not None and w_node is None:
                        raise NotImplementedError(f"{name} weight must be frozen")
                    b_node = (
                        None
                        if b_arg is None
                        else (
                            operator.attrgetter(b_arg.target)(model)
                            if isinstance(b_arg, fx.Node) and b_arg.op == "get_attr"
                            else None
                        )
                    )
                    if b_arg is not None and b_node is None:
                        raise NotImplementedError(f"{name} bias must be frozen")
                    expected_c = None
                x_id = value(args[0])
                in_shape = shapes[x_id]
                if len(in_shape) < 2 or in_shape[0] != 1:
                    raise ValueError(
                        f"{name} expects (1, C, ...) input, got {in_shape}"
                    )
                c_dim = in_shape[1]
                if expected_c is not None and c_dim != expected_c:
                    raise ValueError(
                        f"{name} expects (1, {expected_c}, ...) input, got {in_shape}"
                    )
                if c_dim % num_groups:
                    raise ValueError(f"{name} num_groups must divide num_channels")
                group_width = (c_dim // num_groups) * math.prod(in_shape[2:])
                y = emit(Reshape((1, num_groups, group_width)), x_id)
                y = emit(Norm("layernorm", eps, None, None, group_width), y)
                y = emit(Reshape(in_shape), y)
                view = (1, c_dim) + (1,) * (len(in_shape) - 2)
                if w_node is not None:
                    _check_tensor(w_node, f"{name} weight")
                    if w_node.shape != (c_dim,):
                        raise ValueError(
                            f"Expected {name} weight shape {(c_dim,)}, got {tuple(w_node.shape)}"
                        )
                    y = emit(
                        "mul",
                        y,
                        param(w_node.detach().reshape(view), f"{name} weight"),
                    )
                if b_node is not None:
                    _check_tensor(b_node, f"{name} bias")
                    if b_node.shape != (c_dim,):
                        raise ValueError(
                            f"Expected {name} bias shape {(c_dim,)}, got {tuple(b_node.shape)}"
                        )
                    y = emit(
                        "add",
                        y,
                        param(b_node.detach().reshape(view), f"{name} bias"),
                    )
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if isinstance(layer, tuple) and layer[0] == "f_layer_norm":
                norm_shape, w_arg, b_arg, eps_raw = layer[1]
                if type(norm_shape) is int:
                    norm_shape = (norm_shape,)
                elif isinstance(norm_shape, (list, tuple)):
                    norm_shape = tuple(norm_shape)
                else:
                    raise NotImplementedError(
                        f"{name} normalized_shape must be constant"
                    )
                if (
                    len(norm_shape) != 1
                    or type(norm_shape[0]) is not int
                    or norm_shape[0] < 1
                ):
                    raise NotImplementedError(
                        f"{name} only supports normalizing the last axis"
                    )
                width = norm_shape[0]
                x_id = value(args[0])
                if shapes[x_id][-1] != width:
                    raise ValueError(
                        f"{name} expects last dimension {width}, got {shapes[x_id]}"
                    )
                w_arr = None
                if w_arg is not None:
                    if not (isinstance(w_arg, fx.Node) and w_arg.op == "get_attr"):
                        raise NotImplementedError(f"{name} weight must be frozen")
                    w_arr = parameter(
                        operator.attrgetter(w_arg.target)(model), f"{name} weight"
                    )
                    if w_arr.shape != (width,):
                        raise ValueError(
                            f"Expected {name} weight shape {(width,)}, got {w_arr.shape}"
                        )
                b_arr = None
                if b_arg is not None:
                    if not (isinstance(b_arg, fx.Node) and b_arg.op == "get_attr"):
                        raise NotImplementedError(f"{name} bias must be frozen")
                    b_arr = parameter(
                        operator.attrgetter(b_arg.target)(model), f"{name} bias"
                    )
                    if b_arr.shape != (width,):
                        raise ValueError(
                            f"Expected {name} bias shape {(width,)}, got {b_arr.shape}"
                        )
                y = emit(Norm("layernorm", float(eps_raw), w_arr, b_arr, width), x_id)
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if type(layer) is nn.AvgPool2d:
                if layer.ceil_mode or layer.divisor_override is not None:
                    raise NotImplementedError(
                        f"{name} requires ceil_mode=False and divisor_override=None"
                    )
                kh, kw = spatial(layer.kernel_size)
                sh, sw = (kh, kw) if layer.stride is None else spatial(layer.stride)
                ph, pw = spatial(layer.padding)
                if not layer.count_include_pad and (ph or pw):
                    raise NotImplementedError(
                        f"{name} with padding requires count_include_pad=True"
                    )
                if (
                    kh < 1
                    or kw < 1
                    or sh < 1
                    or sw < 1
                    or ph < 0
                    or pw < 0
                    or ph > kh // 2
                    or pw > kw // 2
                ):
                    raise ValueError(f"Unsupported {name} geometry")
                x_id = value(args[0])
                in_shape = shapes[x_id]
                if len(in_shape) != 4 or in_shape[0] != 1 or in_shape[1] < 1:
                    raise ValueError(
                        f"{name} expects (1, C, H, W) input, got {in_shape}"
                    )
                c_dim = in_shape[1]
                w_avg = np.full(
                    (c_dim, 1, kh, kw), np.float32(1.0 / (kh * kw)), dtype=np.float32
                )
                y = emit(
                    Projection(w_avg, None, (sh, sw), (ph, ph, pw, pw), c_dim), x_id
                )
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if type(layer) is nn.Upsample or (
                isinstance(layer, tuple) and layer[0] == "interpolate"
            ):
                if type(layer) is nn.Upsample:
                    size, scale_factor, mode, align_corners, recompute_sf, antialias = (
                        layer.size,
                        layer.scale_factor,
                        layer.mode,
                        layer.align_corners,
                        layer.recompute_scale_factor,
                        False,
                    )
                else:
                    size, scale_factor, mode, align_corners, recompute_sf, antialias = (
                        layer[1]
                    )
                if antialias:
                    raise NotImplementedError(f"{name} requires antialias=False")
                x_id = value(args[0])
                in_shape = shapes[x_id]
                if len(in_shape) == 4:
                    if mode not in ("nearest", "bilinear"):
                        raise NotImplementedError(
                            f"{name} on 4D input supports mode 'nearest' or 'bilinear', got {mode!r}"
                        )
                elif len(in_shape) == 3:
                    if mode not in ("nearest", "linear"):
                        raise NotImplementedError(
                            f"{name} on 3D input supports mode 'nearest' or 'linear', got {mode!r}"
                        )
                else:
                    raise ValueError(
                        f"{name} expects 3D (1, C, T) or 4D (1, C, H, W) input, got {in_shape}"
                    )
                if in_shape[0] != 1:
                    raise ValueError(f"{name} requires batch size 1, got {in_shape}")
                if mode == "nearest" and align_corners is not None:
                    raise ValueError(
                        f"{name} align_corners cannot be set for mode='nearest'"
                    )
                if (size is None) == (scale_factor is None):
                    raise ValueError(
                        f"{name} requires exactly one of size or scale_factor"
                    )
                n_sp = len(in_shape) - 2
                in_sp = in_shape[2:]
                if size is not None:
                    out_sp = (size,) * n_sp if type(size) is int else tuple(size)
                    if len(out_sp) != n_sp or any(
                        type(d) is not int or d < 1 for d in out_sp
                    ):
                        raise ValueError(f"Invalid {name} size {size!r}")
                else:
                    sf = (
                        (scale_factor,) * n_sp
                        if _is_scalar(scale_factor)
                        else tuple(scale_factor)
                    )
                    if len(sf) != n_sp or any(
                        not _is_scalar(s) or not math.isfinite(s) or s <= 0 for s in sf
                    ):
                        raise ValueError(
                            f"Invalid {name} scale_factor {scale_factor!r}"
                        )
                    out_sp = tuple(
                        int(math.floor(d * float(s))) for d, s in zip(in_sp, sf)
                    )
                    if any(d < 1 for d in out_sp):
                        raise ValueError(
                            f"{name} output size must be positive, got {out_sp}"
                        )
                if any(d > 2048 for d in (*in_sp, *out_sp)):
                    raise NotImplementedError(
                        f"{name} spatial dimensions must be <= 2048"
                    )
                if recompute_sf is True and scale_factor is None:
                    raise ValueError(
                        f"{name} recompute_scale_factor requires scale_factor"
                    )

                def _resize_1d(l_in: int, l_out: int, sf_axis) -> np.ndarray:
                    eye = torch.eye(l_in, dtype=torch.float32).unsqueeze(0)
                    axis_mode = "nearest" if mode == "nearest" else "linear"
                    ac = None if axis_mode == "nearest" else bool(align_corners)
                    if sf_axis is None:
                        mat = F.interpolate(
                            eye, size=l_out, mode=axis_mode, align_corners=ac
                        )
                    else:
                        mat = F.interpolate(
                            eye,
                            scale_factor=float(sf_axis),
                            mode=axis_mode,
                            align_corners=ac,
                            recompute_scale_factor=recompute_sf,
                        )
                    return mat[0].T.contiguous().numpy()

                y = x_id
                if len(in_shape) == 3:
                    if out_sp[0] != in_sp[0]:
                        sf0 = None if size is not None else sf[0]
                        y = emit(
                            Projection(_resize_1d(in_sp[0], out_sp[0], sf0), None), y
                        )
                else:
                    if out_sp[1] != in_sp[1]:
                        sf1 = None if size is not None else sf[1]
                        y = emit(
                            Projection(_resize_1d(in_sp[1], out_sp[1], sf1), None), y
                        )
                    if out_sp[0] != in_sp[0]:
                        sf0 = None if size is not None else sf[0]
                        y = emit(Permute((0, 1, 3, 2)), y)
                        y = emit(
                            Projection(_resize_1d(in_sp[0], out_sp[0], sf0), None), y
                        )
                        y = emit(Permute((0, 1, 3, 2)), y)
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if type(layer) is nn.ConvTranspose1d:
                if layer.padding_mode != "zeros" or layer.dilation != (1,):
                    raise ValueError(f"{name} requires zero padding and dilation 1")
                stride = layer.stride[0]
                kernel = layer.kernel_size[0]
                pad = layer.padding[0]
                out_pad = layer.output_padding[0]
                groups = layer.groups
                if (
                    stride < 1
                    or kernel < 1
                    or pad < 0
                    or out_pad < 0
                    or out_pad >= stride
                ):
                    raise ValueError(f"Unsupported {name} geometry")
                x_id = value(args[0])
                in_shape = shapes[x_id]
                if (
                    len(in_shape) != 3
                    or in_shape[0] != 1
                    or in_shape[1] != layer.in_channels
                ):
                    raise ValueError(
                        f"{name} expects (1, {layer.in_channels}, T) input, got {in_shape}"
                    )
                t_in = in_shape[2]
                out_len = (t_in - 1) * stride - 2 * pad + kernel + out_pad
                if out_len < 1:
                    raise ValueError(
                        f"{name} output length must be positive, got {out_len}"
                    )
                c_in_g, rem_i = divmod(layer.in_channels, groups)
                c_out_g, rem_o = divmod(layer.out_channels, groups)
                if rem_i or rem_o:
                    raise ValueError(
                        f"{name} groups must divide input and output channels"
                    )
                w_arr = parameter(layer.weight, f"{name} weight")
                expected_w = (layer.in_channels, c_out_g, kernel)
                if w_arr.shape != expected_w:
                    raise ValueError(
                        f"Expected {name} weight shape {expected_w}, got {w_arr.shape}"
                    )
                b_arr = parameter(layer.bias, f"{name} bias")
                k_max = (kernel + stride - 1) // stride
                w_poly = np.zeros(
                    (groups, stride, c_out_g, c_in_g, k_max), dtype=np.float32
                )
                w_grp = w_arr.reshape(groups, c_in_g, c_out_g, kernel)
                for r in range(stride):
                    for j in range(k_max):
                        k_idx = j * stride + r
                        if k_idx < kernel:
                            q = (k_max - 1) - j
                            w_poly[:, r, :, :, q] = np.transpose(
                                w_grp[:, :, :, k_idx], (0, 2, 1)
                            )
                w_conv = w_poly.reshape(groups * stride * c_out_g, c_in_g, 1, k_max)
                m_len = t_in + k_max - 1
                y = emit(Reshape((1, layer.in_channels, 1, t_in)), x_id)
                y = emit(
                    Projection(
                        w_conv,
                        None,
                        (1, 1),
                        (0, 0, k_max - 1, k_max - 1),
                        groups,
                    ),
                    y,
                )
                y = emit(Reshape((1, groups, stride, c_out_g, m_len)), y)
                y = emit(Permute((0, 1, 3, 4, 2)), y)
                y = emit(Reshape((1, layer.out_channels, m_len * stride)), y)
                if pad > 0 or pad + out_len < m_len * stride:
                    for cut in basic_index(
                        (slice(None), slice(None), slice(pad, pad + out_len)),
                        shapes[y],
                    ):
                        y = emit(cut, y)
                if b_arr is not None:
                    y = emit(
                        "add",
                        y,
                        param(
                            torch.from_numpy(b_arr.reshape(1, layer.out_channels, 1)),
                            f"{name} bias",
                        ),
                    )
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if isinstance(layer, tuple) and layer[0] == "f_pad":
                pad_spec, mode, pad_val = layer[1]
                if mode != "constant":
                    raise NotImplementedError(f"{name} only supports mode='constant'")
                if not isinstance(pad_spec, (tuple, list)) or len(pad_spec) % 2:
                    raise ValueError(f"{name} pad must have even length")
                if any(type(p) is not int for p in pad_spec):
                    raise ValueError(f"{name} pad widths must be ints")
                fill = 0.0 if pad_val is None else float(pad_val)
                if not math.isfinite(fill):
                    raise ValueError(f"{name} pad value must be finite")
                y = value(args[0])
                in_shape = shapes[y]
                n_axes = len(pad_spec) // 2
                if n_axes >= len(in_shape):
                    raise NotImplementedError(f"{name} cannot pad the batch axis")
                for pair_idx in range(n_axes):
                    axis = len(in_shape) - 1 - pair_idx
                    pl = pad_spec[2 * pair_idx]
                    pr = pad_spec[2 * pair_idx + 1]
                    cur_shape = shapes[y]
                    cur_len = cur_shape[axis]
                    start = -pl if pl < 0 else 0
                    stop = cur_len + pr if pr < 0 else cur_len
                    if stop <= start:
                        raise ValueError(f"{name} crop leaves empty axis {axis}")
                    if start > 0 or stop < cur_len:
                        idx = [slice(None)] * len(cur_shape)
                        idx[axis] = slice(start, stop)
                        for cut in basic_index(tuple(idx), cur_shape):
                            y = emit(cut, y)
                        cur_shape = shapes[y]
                    parts = []
                    if pl > 0:
                        ps = list(cur_shape)
                        ps[axis] = pl
                        parts.append(
                            param(
                                torch.full(ps, fill, dtype=torch.float32),
                                f"{name} pad_l_{axis}",
                            )
                        )
                    parts.append(y)
                    if pr > 0:
                        ps = list(cur_shape)
                        ps[axis] = pr
                        parts.append(
                            param(
                                torch.full(ps, fill, dtype=torch.float32),
                                f"{name} pad_r_{axis}",
                            )
                        )
                    if len(parts) > 1:
                        y = emit(Concat(axis), *parts)
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue
            if type(layer) is nn.Softmax or (
                isinstance(layer, tuple) and layer[0] == "f_softmax"
            ):
                dim = layer.dim if type(layer) is nn.Softmax else layer[1]
                x_id = value(args[0])
                in_shape = shapes[x_id]
                if dim is None:
                    raise NotImplementedError(f"{name} requires an explicit dim")
                if type(dim) is not int:
                    raise ValueError(f"{name} dim must be an int")
                if dim < 0:
                    dim += len(in_shape)
                if dim != len(in_shape) - 1:
                    raise NotImplementedError(
                        f"{name} only supports normalizing the last axis"
                    )
                s_len = in_shape[-1]
                m_rows = math.prod(in_shape[:-1])
                if m_rows < 1 or s_len < 1:
                    raise ValueError(f"{name} requires non-empty input, got {in_shape}")
                if m_rows * s_len * s_len > 1048576:
                    raise NotImplementedError(
                        f"{name} lowering exceeds size limit (M*S*S={m_rows * s_len * s_len} > 1048576)"
                    )
                q_t = param(
                    torch.ones((1, m_rows, 1, 1), dtype=torch.float32), f"{name} q"
                )
                k_t = emit(Reshape((1, m_rows, s_len, 1)), x_id)
                v_t = param(
                    torch.eye(s_len, dtype=torch.float32)
                    .reshape(1, 1, s_len, s_len)
                    .expand(1, m_rows, s_len, s_len)
                    .contiguous(),
                    f"{name} v",
                )
                y = emit(Attention(scale=1.0), q_t, k_t, v_t)
                y = emit(Reshape(in_shape), y)
                if len(node.users) == 1:
                    fresh.add(node)
                values[node] = y
                continue

            inputs = tuple(value(arg) for arg in args)
            x = args[0]
            if target in (operator.iadd, operator.imul) and x not in fresh:
                raise NotImplementedError(
                    "Unsupported in-place update. It could change the input "
                    "or a value with multiple users"
                )
            op: Operation | None
            if target in ("unsqueeze", torch.unsqueeze):
                op = unsqueeze(shapes[inputs[0]], layer)
            elif target in ("transpose", torch.transpose):
                op = transpose(shapes[inputs[0]], *layer)
            elif type(layer) is nn.Embedding:
                if layer.max_norm is not None or layer.sparse:
                    raise NotImplementedError(
                        "Embedding needs max_norm=None and sparse=False"
                    )
                inputs = (param(layer.weight, name), *inputs)
                op = "gather"
            elif target == "expand":
                dims = layer
                source = shapes[inputs[0]]
                if len(source) != len(dims) or any(
                    type(d) is not int or d not in (-1, s) for d, s in zip(dims, source)
                ):
                    raise NotImplementedError(
                        "expand must leave the shape unchanged. For GQA, use enable_gqa=True"
                    )
                op = None
            elif (
                isinstance(layer, (Concat, Update))
                and type(layer.axis) is int
                and layer.axis < 0
            ):
                op = type(layer)(layer.axis + len(shapes[inputs[0]]))
            elif type(layer) is nn.BatchNorm2d:
                pending = None
                if (
                    x.op == "call_module"
                    and type(model.get_submodule(x.target)) is nn.Conv2d
                ):
                    path, op, inputs = builder.nodes[values[x] - n]
                    pending = path, op
                op = read_batchnorm(
                    name, pending, layer, layer.training, parameter, builder.folds
                )[1]
            elif isinstance(layer, nn.Module):
                op = _layer(layer, name, x in fresh, parameter)
                if type(layer) is nn.Flatten and shapes[inputs[0]][0] != 1:
                    raise NotImplementedError("Flatten requires batch-first input")
            else:
                op = layer

            if target == "index_copy_":
                if x not in placeholders or next(iter(x.users)) is not node:
                    raise NotImplementedError(
                        "Use index_copy_ directly on an unused cache input"
                    )
                values[node] = values[x] = emit(op, *inputs)
                mutations.append(node)
                continue
            # A view can expose any other use of its backing storage.
            alias = op is None or isinstance(op, (Permute, Reshape))
            if len(node.users) == 1 and (not alias or x in fresh):
                fresh.add(node)
            values[node] = inputs[0] if op is None else emit(op, *inputs)
            if (
                target in (operator.iadd, operator.imul)
                and shapes[inputs[0]] != shapes[-1]
            ):
                raise ValueError("In-place update cannot broadcast its destination")
        except (NotImplementedError, ValueError, TypeError) as exc:
            context = ""
            if node.op != "call_module" and (stack := node.meta.get("nn_module_stack")):
                parent, kind = next(reversed(stack.values()))
                context = f" in layer {parent} ({kind.__name__})"
            message = str(exc) if name in str(exc) else f"{name}: {exc}"
            raise type(exc)(f"{message}{context}{_source(node.stack_trace)}") from exc
    raise NotImplementedError("Expected tensor output")
