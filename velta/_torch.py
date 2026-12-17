"""Trace a PyTorch module into a static value graph."""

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
        else (torch.float32,)
    )
    if tensor.dtype not in allowed:
        expected = "float32, bool, int32 or int64" if operand else "float32"
        raise ValueError(f"{name} must be {expected}, got {tensor.dtype}")
    if tensor.is_nested or tensor.layout != torch.strided:
        layout = "a nested tensor" if tensor.is_nested else tensor.layout
        raise ValueError(f"{name} must be dense, got {layout}")


def read(x: Tensor, name="input", *, operand=True) -> np.ndarray:
    _check_tensor(x, name, operand=operand)
    return _to_numpy(x, name)


def _to_numpy(x, name):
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
    F.adaptive_avg_pool2d: nn.AdaptiveAvgPool2d,
    F.relu: nn.ReLU,
    F.relu6: nn.ReLU6,
    F.silu: nn.SiLU,
    F.mish: nn.Mish,
    F.gelu: nn.GELU,
}
_BINARY = {
    operator.le: "le",
    torch.le: "le",
    "le": "le",
    operator.add: "add",
    torch.add: "add",
    "add": "add",
    operator.iadd: "add",
    operator.mul: "mul",
    torch.mul: "mul",
    operator.imul: "mul",
}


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
            raise NotImplementedError("Expected two tensors without extra arguments")
        return _BINARY[target], (input, args[0])
    if not args and not kwargs:
        if target in (torch.neg, operator.neg, "neg"):
            return "neg", (input,)
        if target in (torch.relu, "relu"):
            return "relu", (input,)
        if target in (torch.tanh, F.tanh, "tanh"):
            return "tanh", (input,)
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


def _call(target, args, kwargs):
    try:
        if target is F.scaled_dot_product_attention:
            layer, args = _sdpa(*args, **kwargs)
        elif target in ("index_copy", "index_copy_", torch.index_copy):
            layer, args = _index_copy(*args, **kwargs)
        elif target is F.embedding:
            layer, args = _embedding(*args, **kwargs)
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
    if not args or not all(isinstance(arg, fx.Node) for arg in args):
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
