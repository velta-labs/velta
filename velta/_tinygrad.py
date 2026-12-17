"""Trace tinygrad inputs through a callable or Tensor.sequential list."""

import sys
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial, partialmethod, wraps
from inspect import signature
from threading import RLock
from types import FunctionType, SimpleNamespace

import numpy as np
from tinygrad import Device, Tensor, dtypes, helpers, nn
from tinygrad.helpers import all_int

from . import _ir as ops
from . import _readers
from ._builder import GraphBuilder

_DTYPES = {dtypes.float32: "float32", dtypes.int32: "int32", dtypes.bool: "bool"}


def shape(x: Tensor, name: str, *, operand=False) -> tuple[int, ...]:
    if type(x) is not Tensor:
        raise TypeError(f"{name} must be a plain tinygrad.Tensor")
    # Device-independent constants (e.g. arange in 0.14) use the default.
    if (x.device or Device.DEFAULT) != "CPU":
        raise ValueError(f"{name} must be on CPU, got {x.device}. Set DEV=CPU.")
    if operand and x.dtype not in _DTYPES:
        raise ValueError(f"{name} must be float32, int32 or bool, got {x.dtype}")
    if not operand and x.dtype != dtypes.float32:
        raise ValueError(f"{name} must be float32, got {x.dtype}")
    dims = x.shape
    if not all_int(dims):
        raise ValueError(f"{name} must have a static shape")
    return dims


def spec(x: Tensor) -> ops.Input:
    dims = shape(x, "example input", operand=True)
    return ops.Input(_DTYPES[x.dtype], dims)


def read(x: Tensor) -> np.ndarray:
    shape(x, "input", operand=True)
    return x.numpy()


def write(x: np.ndarray) -> Tensor:
    return Tensor(x, device="CPU")


class _Trace(GraphBuilder):
    def value(self, x, name):
        if type(x) is Tensor:
            return _Value(self, x.shape, self.param(x, name), x.dtype)
        if not isinstance(x, _Value) or x._trace is not self:
            raise NotImplementedError(f"Unsupported operand for {name}")
        return x


def _location():
    frame = sys._getframe(1)
    while frame.f_back:
        root = frame.f_globals.get("__name__", "").partition(".")[0]
        if root not in ("tinygrad", "velta"):
            break
        frame = frame.f_back
    return f"{frame.f_code.co_filename}:{frame.f_lineno}"


def _training():
    # tinygrad moved its training switch in 0.14.
    return bool(getattr(helpers, "TRAINING", getattr(Tensor, "training", True)))


def _unsupported(name, location=None):
    raise NotImplementedError(f"Unsupported Tensor.{name} at {location or _location()}")


class _Symbol:
    def __getattr__(self, name, *args):
        _unsupported(name)


# Python bypasses __getattr__ for special methods.
_COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")
_ARITHMETIC = ("sub", "rsub", "truediv", "rtruediv", "pow", "matmul", "neg")
for _op in _COMPARISONS + _ARITHMETIC + ("bool", "getitem", "len", "iter"):
    setattr(_Symbol, f"__{_op}__", partialmethod(_Symbol.__getattr__, _op))


@dataclass(frozen=True, eq=False)
class _Expanded(_Symbol):
    source: "_Value"
    shape: tuple[int, ...]


def _dims(name, first, args):
    if first is None or (args and isinstance(first, (tuple, list))):
        _unsupported(name)
    return tuple(first) if isinstance(first, (tuple, list)) else (first, *args)


@dataclass(frozen=True, eq=False)
class _RMS(_Symbol):
    """Only the complete RMSNorm expression can become a plan node."""

    source: "_Value"
    stage: str
    location: str
    eps: float | None = None

    def mean(self, axis=None, keepdim=False):
        if self.stage != "square" or axis != -1 or keepdim is not True:
            _unsupported("mean")
        return _RMS(self.source, "mean", _location())

    def __add__(self, eps):
        if self.stage != "mean" or type(eps) not in (int, float):
            _unsupported("add")
        return _RMS(self.source, "add", _location(), float(eps))

    def rsqrt(self):
        if self.stage != "add":
            _unsupported("rsqrt")
        return _RMS(self.source, "rsqrt", _location(), self.eps)


@dataclass(frozen=True, eq=False)
class _Value(_Symbol):
    _trace: _Trace
    shape: tuple[int, ...]
    _index: int
    dtype: object
    _parent: "_Value | None" = None
    _path: str | None = None
    _folded: bool = False
    device = "CPU"

    @property
    def ndim(self):
        return len(self.shape)

    def _name(self, op, location=None):
        if self._path:
            return f"layer {self._path} ({op})"
        return f"Tensor.{op.lower()} at {location or _location()}"

    @property
    def _layer(self):
        i = self._index - self._trace.n
        return self._trace.nodes[i] if i >= 0 else (None, None, ())

    def _emit(self, op, *others, path=None, method=None):
        path = path or self._path or self._name(method or ops.kind(op))
        inputs = (self, *(self._trace.value(x, path) for x in others))
        index = self._trace.emit(path, op, *(x._index for x in inputs))
        dims = self._trace.shapes[index]
        dtype = getattr(dtypes, self._trace.dtypes[index])
        return _Value(self._trace, dims, index, dtype, self, self._path)

    def linear(self, weight, bias=None):
        name = self._name("Linear")
        w = self._trace.parameter(weight, f"{name} weight", transposed=True)
        return self._emit(
            ops.Projection(w, self._trace.parameter(bias, f"{name} bias"))
        )

    def conv2d(self, weight, bias=None, groups=1, stride=1, dilation=1, padding=0):
        name = self._name("Conv2d")
        dims = shape(weight, f"{name} weight")
        geometry = SimpleNamespace(
            kernel_size=dims[2:],
            groups=groups,
            stride=stride,
            dilation=dilation,
            padding=padding,
        )
        _, stride, padding = _readers.conv2d_geometry(geometry, name, torch=False)
        b = self._trace.parameter(bias, f"{name} bias")
        w = self._trace.parameter(weight, f"{name} weight")
        return self._emit(ops.Projection(w, b, stride, padding, groups))

    def _options(self, method, *args, **kwargs):
        try:
            options = signature(method).bind(self, *args, **kwargs)
        except TypeError:
            _unsupported(method.__name__)
        options.apply_defaults()
        return SimpleNamespace(**options.arguments)

    def _pool(self, method, *args, **kwargs):
        layer = self._options(method, *args, **kwargs)
        pool = _readers.read_pool(layer, self._name(method.__name__), torch=False)
        if method is Tensor.max_pool2d:
            return self._emit(pool)
        if (
            self.ndim != 4
            or pool.kernel != self.shape[2:]
            or pool.padding != (0, 0, 0, 0)
            or len(pool.stride) != 2
            or min(pool.stride) <= 0
        ):
            _unsupported("avg_pool2d")
        return self._emit("global_avg")

    max_pool2d = partialmethod(_pool, Tensor.max_pool2d)
    avg_pool2d = partialmethod(_pool, Tensor.avg_pool2d)

    def mean(self, axis=None, keepdim=False):
        if _readers.spatial(axis) != (2, 3) or type(keepdim) is not bool:
            _unsupported("mean")
        avg = self._emit("global_avg")
        return avg if keepdim else avg.flatten(1)

    def layernorm(self, axis=-1, eps=1e-5):
        if axis not in (-1, (-1,)):
            raise NotImplementedError(
                f"{self._name('LayerNorm')} must normalize only the last axis"
            )
        eps = float(eps) if type(eps) is int else eps
        return self._emit(ops.Norm("layernorm", eps, None, None))

    def square(self):
        return _RMS(self, "square", _location())

    def _binary(self, kind, x, reverse=False):
        if reverse:
            return self._trace.value(x, self._name(kind))._emit(kind, self)
        if isinstance(x, _RMS):
            if x.source is not self or x.stage != "rsqrt" or kind != "mul":
                _unsupported(kind)
            return self._emit(ops.Norm("rmsnorm", x.eps, None, None))
        return self._emit(kind, x)

    __le__ = partialmethod(_binary, "le")
    neg = __neg__ = partialmethod(_emit, "neg")
    add = __add__ = partialmethod(_binary, "add")
    mul = __mul__ = partialmethod(_binary, "mul")
    __radd__ = partialmethod(_binary, "add", reverse=True)
    __rmul__ = partialmethod(_binary, "mul", reverse=True)

    def _inplace(self, other):
        # tinygrad assigns in place, so every other reference would change too.
        raise NotImplementedError(
            f"Unsupported in-place Tensor update at {_location()}. Write x = x + y"
        )

    __iadd__ = __imul__ = _inplace

    relu = partialmethod(_emit, "relu")
    relu6 = partialmethod(_emit, "relu6")
    silu = swish = partialmethod(_emit, "silu")
    mish = partialmethod(_emit, "mish")
    tanh = partialmethod(_emit, "tanh")

    def gelu(self, *args, **kwargs):
        if (args or kwargs) and "approximate" not in signature(Tensor.gelu).parameters:
            _unsupported("gelu (approximate requires tinygrad >= 0.13)")
        opts = self._options(Tensor.gelu, *args, **kwargs)
        mode = getattr(opts, "approximate", "tanh")
        if mode not in ("none", "tanh"):
            _unsupported("gelu")
        return self._emit("gelu" if mode == "none" else "gelu_tanh")

    def reshape(self, shape=None, *args):
        return self._emit(ops.Reshape(_dims("reshape", shape, args)))

    def permute(self, order=None, *args):
        axes = _dims("permute", order, args)
        return self._emit(
            ops.Permute(
                tuple(d + self.ndim if type(d) is int and d < 0 else d for d in axes)
            )
        )

    def _movement(self, method, *axes):
        try:
            op = method(self.shape, *axes)
        except ValueError as exc:
            raise ValueError(f"{self._name(method.__name__)}: {exc}") from exc
        return self._emit(op, method=method.__name__)

    def transpose(self, dim0=1, dim1=0):
        return self._movement(_readers.transpose, dim0, dim1)

    def unsqueeze(self, dim):
        return self._movement(_readers.unsqueeze, dim)

    def __getitem__(self, index):
        if (
            type(index) is int
            and index == 0
            and self.dtype == dtypes.int32
            and self.ndim == 2
            and self._index < self._trace.n
        ):
            return self.reshape(-1)
        try:
            cuts = _readers.basic_index(index, self.shape)
            x = self
            for cut in cuts:
                x = x._emit(cut)
        except (ValueError, NotImplementedError) as exc:
            raise type(exc)(f"{self._name('getitem')}: {exc}") from exc
        return x

    def cat(self, *args, dim=0):
        if not args or type(dim) is not int:
            _unsupported("cat")
        return self._emit(
            ops.Concat(dim + self.ndim if dim < 0 else dim), *args, method="cat"
        )

    def scaled_dot_product_attention(self, *args, **kwargs):
        method = Tensor.scaled_dot_product_attention
        opts = self._options(method, *args, **kwargs)
        if opts.dropout_p != 0:
            _unsupported(method.__name__)
        mask = () if opts.attn_mask is None else (opts.attn_mask,)
        op = ops.Attention(None, opts.is_causal, opts.enable_gqa)
        return self._emit(op, opts.key, opts.value, *mask, method=method.__name__)

    def expand(self, shape=None, *args):
        dims = _dims("expand", shape, args)
        if self.dtype == dtypes.int32 and isinstance(self._layer[1], ops.Reshape):
            return _Expanded(self, dims)
        if dims != self.shape:
            _unsupported("expand")
        return self

    def scatter(self, dim, index, src, reduce=None):
        if (
            type(dim) is not int
            or reduce is not None
            or not isinstance(index, _Expanded)
        ):
            _unsupported("scatter")
        axis = dim + self.ndim if dim < 0 else dim
        vector = index.source._parent
        if (
            not isinstance(src, _Value)
            or vector.ndim != 1
            or index.shape != src.shape
            or index.source.shape
            != tuple(vector.shape[0] if d == axis else 1 for d in range(self.ndim))
        ):
            _unsupported("scatter")
        return self._emit(ops.Update(axis), vector, src, method="scatter")

    def flatten(self, start_dim=0, end_dim=-1):
        if not _readers.flattens_features(start_dim, end_dim):
            raise NotImplementedError(
                f"Unsupported {self._name('flatten')}. Use flatten(1)"
            )
        return self._emit(ops.Reshape((self.shape[0], -1)))

    def dropout(self, p=0.5):
        _readers.check_dropout(self._name("dropout"), p, _training())
        return self

    def cast(self, dtype):
        if dtype != self.dtype:
            _unsupported("cast")
        return self

    def float(self):
        return self.cast(dtypes.float32)

    def contiguous(self):
        return self

    def sequential(self, layers, *, _top=False):
        x = self
        for i, layer in enumerate(layers):
            if _top:
                x = replace(x, _path=str(i))
            x = _apply(layer, x)
        return x


_UNARY = (
    "neg",
    "relu",
    "relu6",
    "silu",
    "swish",
    "mish",
    "tanh",
    "float",
    "contiguous",
)
_OPTIONS = {
    "gelu": {"approximate"},
    "flatten": {"start_dim", "end_dim"},
    "dropout": {"p"},
}
_LAYERS = (nn.Embedding, nn.Linear, nn.Conv2d, nn.BatchNorm, nn.LayerNorm, nn.RMSNorm)


def _apply(layer, x):
    kind = type(layer)
    func = layer.func if kind is partial else layer
    if type(func) is FunctionType and func is getattr(Tensor, func.__name__, None):
        method = func.__name__
        kwargs = layer.keywords if kind is partial else {}
        valid = method in _UNARY or method in _OPTIONS
        if kind is partial:
            allowed = _OPTIONS.get(method)
            valid = allowed is not None and not layer.args and kwargs.keys() <= allowed
        if method == "flatten":
            valid = valid and _readers.flattens_features(
                kwargs.get("start_dim"), kwargs.get("end_dim", -1)
            )
        if valid:
            return getattr(x, method)(**kwargs)
        if not x._path:
            _unsupported(method)
    elif callable(layer) and (not x._path or kind in _LAYERS):
        return _call(layer, x)
    # Top-level lists reject unknown entries without calling them.
    name = getattr(func, "__name__", kind.__name__)
    raise NotImplementedError(
        f"Unsupported {x._name(name)}. Use tinygrad.nn.Linear instances, "
        "other supported layers or tensor methods"
    )


def _call(layer, x, *others):
    if x._path and type(layer) is nn.Conv2d:
        name = x._name("Conv2d")
        dims = shape(layer.weight, f"{name} weight")
        kernel, _, _ = _readers.conv2d_geometry(layer, name, torch=False)
        if dims[2:] != kernel:
            raise ValueError(
                f"{name} weight shape {dims} must be 4D with kernel {kernel}"
            )
    result = layer(x, *others)
    if isinstance(result, _RMS):
        _unsupported(result.stage, result.location)
    outputs = result if isinstance(result, tuple) else (result,)
    if not outputs or not all(
        isinstance(y, _Value) and y._trace is x._trace for y in outputs
    ):
        func = layer.func if type(layer) is partial else layer
        code = getattr(func, "__code__", getattr(func.__call__, "__code__", None))
        location = f"{code.co_filename}:{code.co_firstlineno}" if code else None
        _unsupported("return", location)
    return result


def _layer(layer, x):
    # Read the stock layers before Linear transposes a tied weight, Embedding
    # builds its one-hot expression or BatchNorm updates running statistics.
    name = x._name(type(layer).__name__)
    parameter = x._trace.parameter
    if type(layer) is nn.Embedding:
        return x._trace.value(layer.weight, name)._emit("gather", x)
    if type(layer) is nn.Linear:
        w = parameter(layer.weight, f"{name} weight")
        return x._emit(ops.Projection(w, parameter(layer.bias, f"{name} bias")))
    if type(layer) is nn.BatchNorm:
        if "calc_stats" in vars(layer):
            _unsupported("batchnorm")
        path, op, _ = x._layer
        conv = isinstance(op, ops.Projection) and op.stride and not x._folded
        pending = (path, op) if conv else None
        path, folded = _readers.read_batchnorm(
            name, pending, layer, _training(), parameter, x._trace.folds
        )
        return replace(x._parent._emit(folded, path=path), _folded=True)
    if "_norm" in vars(layer) or (
        type(layer) is nn.LayerNorm and (layer.weight is None) != (layer.bias is None)
    ):
        _unsupported(type(layer).__name__)
    return x._emit(
        _readers.read_norm(
            layer, name, type(layer).__name__.lower(), layer.eps, parameter
        )
    )


_lock = RLock()


def _redirect(stack, cls, method):
    # Calls starting on real tensors or layers never reach the stand-in.
    original = getattr(cls, method)

    @wraps(original)
    def dispatch(self, *args, **kwargs):
        x = args[0] if args else kwargs.get("idx" if cls is nn.Embedding else "x")
        if type(self) is cls and isinstance(x, _Value):
            if cls is not Tensor:
                signature(original).bind(self, *args, **kwargs)
                return _layer(self, x)
            left = x._trace.value(self, x._name(method.strip("_")))
            if method == "__getitem__":
                return left._emit("gather", x)
            return getattr(left, method)(*args, **kwargs)
        return original(self, *args, **kwargs)

    if method in vars(cls):
        stack.callback(setattr, cls, method, original)
    else:
        stack.callback(delattr, cls, method)
    setattr(cls, method, dispatch)


def capture(model, specs):
    """Trace one forward pass, keeping only values needed by the result."""
    n = len(specs)
    trace = _Trace(specs, shape, lambda x, name: x.numpy())
    inputs = [
        _Value(trace, dims, i, getattr(dtypes, dtype))
        for i, (dtype, dims) in enumerate(specs)
    ]
    x = inputs[0]
    # Serialize temporary class overrides. Other threads using real tensors
    # still call the original methods. Restore them even when tracing fails.
    with _lock, ExitStack() as stack:
        for cls in (nn.Embedding, nn.Linear, nn.BatchNorm, nn.LayerNorm, nn.RMSNorm):
            _redirect(stack, cls, "__call__")
        for method in ("__getitem__", "__le__", "add", "mul", "cat"):
            _redirect(stack, Tensor, method)
        if type(model) is list:
            output = x.sequential(model, _top=True)
        else:
            output = _apply(model, x) if n == 1 else _call(model, *inputs)
    values = output if isinstance(output, tuple) else (output,)
    return trace.finish(
        tuple(y._index for y in values), as_tuple=isinstance(output, tuple)
    )
