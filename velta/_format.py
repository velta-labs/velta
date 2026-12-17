"""Velta v1. Little-endian prefix, JSON, aligned row-major tensors, SHA-256."""

import json
import math
import struct
import sys
from hashlib import sha256
from mmap import mmap
from typing import NamedTuple, get_args

import numpy as np

from . import _ir as ops
from ._ir import Arithmetic, Input, Layer, Step

_MAGIC = b"\x89VELTA\r\n"
_PREFIX = struct.Struct("<8sIIQ")
_FREE = (*get_args(ops.Elementwise), "global_avg", "gather", "le")


def _compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _header(fields, metadata_json=None):
    text = _compact(fields)
    if metadata_json is not None:
        text = text[:-1] + ',"meta":' + metadata_json + "}"
    raw = text.encode()
    header = _PREFIX.pack(_MAGIC, 1, 0, len(raw)) + raw
    return header + bytes(-len(header) % 64)


def _bits(value):
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError as exc:
        raise ValueError("Expected a finite float32 setting") from exc


def _float(bits, name):
    if type(bits) is not int or not 0 <= bits < 2**32:
        raise ValueError(f"Invalid {name}")
    value = struct.unpack("<f", struct.pack("<I", bits))[0]
    if not math.isfinite(value):
        raise ValueError(f"Expected finite {name}")
    return value


def pack(
    arithmetic: Arithmetic,
    specs: tuple[Input, ...],
    output: int | tuple[int, ...],
    plan: tuple[Step, ...],
    input_names=None,
    output_names=None,
    metadata_json=None,
) -> bytes:
    parts: list[bytes | memoryview] = []
    tensors: list[dict] = []
    seen: dict[int, int] = {}
    pos = 0

    def blob(t, array, prefix=""):
        nonlocal pos
        padding = -pos % 64
        if padding:
            parts.append(bytes(padding))
            pos += padding
        little = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        t[prefix + "offset"] = pos
        t[prefix + "nbytes"] = little.nbytes
        parts.append(memoryview(little))
        pos += little.nbytes

    def tensor(a):
        if id(a) not in seen:
            seen[id(a)] = len(tensors)
            dtype = (
                "q4s64"
                if isinstance(a, ops.QInt4)
                else "q8"
                if isinstance(a, ops.QInt8)
                else a.dtype.str[1:]
            )
            t = {"dtype": dtype, "shape": a.shape}
            tensors.append(t)
            if isinstance(a, np.ndarray):
                blob(t, a)
            else:
                blob(t, a.codes)
                blob(t, a.scale, "scale_")
        return seen[id(a)]

    steps = []
    for step in plan:
        layer = step.op
        op = {
            "op": layer if isinstance(layer, str) else ops.kind(layer),
            "in": step.inputs,
        }
        if isinstance(layer, ops.Param):
            op["tensor"] = tensor(layer.value)
        if isinstance(layer, (ops.Projection, ops.Norm)):
            if isinstance(layer, ops.Norm):
                op["eps_bits"] = _bits(layer.eps)
            for key, a in (("weight", layer.weight), ("bias", layer.bias)):
                if a is not None:
                    op[key] = tensor(a)
        if isinstance(layer, (ops.Pool, ops.Projection)) and layer.stride is not None:
            if isinstance(layer, ops.Pool):
                op["kernel"] = layer.kernel
            op["stride"] = layer.stride
            if any(layer.padding):
                op["padding"] = layer.padding
            if isinstance(layer, ops.Projection) and layer.groups != 1:
                op["groups"] = layer.groups
        if isinstance(layer, ops.Attention):
            if layer.scale is not None:
                op["scale_bits"] = _bits(layer.scale)
            if layer.causal:
                op["causal"] = True
            if layer.gqa:
                op["gqa"] = True
        if isinstance(layer, (ops.Reshape, ops.Permute, ops.Update, ops.Concat)):
            op.update(layer._asdict())
        if isinstance(layer, ops.Slice):
            op["axis"] = layer.axis
            if isinstance(layer.item, slice):
                op.update(start=layer.item.start, stop=layer.item.stop)
            else:
                op["index"] = layer.item
        steps.append(op)
    inputs = [{"dtype": np.dtype(t).str[1:], "shape": s} for t, s in specs]
    outputs = [{"value": i} for i in ((output,) if isinstance(output, int) else output)]
    for entries, names in ((inputs, input_names), (outputs, output_names)):
        if names is not None:
            for entry, name in zip(entries, names, strict=True):
                if name is not None:
                    entry["name"] = name
    fields = dict(
        arithmetic=arithmetic,
        inputs=inputs,
        outputs=outputs,
        tensors=tensors,
        steps=steps,
    )
    if isinstance(output, tuple) and len(output) == 1:
        fields["return_tuple"] = True
    header = _header(fields, metadata_json)
    digest = sha256(header)
    for part in parts:
        digest.update(part)
    return b"".join([header, *parts, digest.digest()])


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


_MAX_NUMBER_CHARS = 64


def _invalid(token):
    raise ValueError(f"Invalid JSON number {token}")


def _parse_int(token):
    if token == "-0" or len(token) > _MAX_NUMBER_CHARS:
        _invalid(token)
    return int(token)


def _parse_float(token):
    if len(token) > _MAX_NUMBER_CHARS:
        _invalid(token)
    value = float(token)
    if not math.isfinite(value):
        _invalid(token)
    return value


def _validate_json(value, depth=1):
    if isinstance(value, str):
        value.encode()  # Reject unpaired surrogates from Unicode escapes.
    if isinstance(value, (dict, list)):
        if depth > 16:
            raise ValueError("JSON nesting exceeds 16")
        if isinstance(value, dict):
            for key in value:
                key.encode()
            value = value.values()
        for item in value:
            _validate_json(item, depth + 1)


def metadata_json(value):
    if type(value) is not dict:
        raise ValueError("Expected a metadata object")
    try:
        text = _compact(value)
        parsed = json.loads(
            text,
            object_pairs_hook=_object,
            parse_constant=_invalid,
            parse_int=_parse_int,
            parse_float=_parse_float,
        )
        _validate_json(parsed, 2)
    except RecursionError as exc:
        raise ValueError("JSON nesting exceeds 16") from exc
    return text


def _fields(text):
    # Decode one top-level member at a time to retain the exact meta span.
    decoder = json.JSONDecoder(
        object_pairs_hook=_object,
        parse_constant=_invalid,
        parse_int=_parse_int,
        parse_float=_parse_float,
    )

    def skip(i):
        while i < len(text) and text[i] in " \n\r\t":
            i += 1
        return i

    i = skip(0)
    if not text.startswith("{", i):
        raise ValueError("Expected header object")
    fields = {}
    meta = None
    while True:
        i = skip(i + 1)
        if not text.startswith('"', i):
            raise ValueError("Expected header key")
        key, i = decoder.raw_decode(text, i)
        i = skip(i)
        if key in fields or not text.startswith(":", i):
            raise ValueError("Duplicate or invalid header key")
        start = skip(i + 1)
        fields[key], i = decoder.raw_decode(text, start)
        if key == "meta":
            meta = text[start:i]
        i = skip(i)
        if not text.startswith(",", i):
            break
    if not text.startswith("}", i) or skip(i + 1) != len(text):
        raise ValueError("Trailing data or invalid header")
    _validate_json(fields)
    return fields, meta


def _keys(obj, required, optional=()):
    if (
        type(obj) is not dict
        or not set(required) <= obj.keys()
        or set(obj).difference(required, optional)
    ):
        raise ValueError(f"Expected fields {required}, optional {optional}")


def _shape(value):
    if type(value) is not list or not all(
        type(d) is int and 0 <= d <= sys.maxsize // 4 for d in value
    ):
        raise ValueError("Invalid dimensions")
    return tuple(value)


def _tensors(descriptors, payload):
    pos = 0

    def array(t, dtype, shape, prefix=""):
        nonlocal pos
        offset = t[prefix + "offset"]
        size = t[prefix + "nbytes"]
        n = math.prod(shape)
        if (
            type(offset) is not int
            or type(size) is not int
            or offset != pos + (-pos % 64)
            or size != n * np.dtype(dtype).itemsize
            or offset + size > len(payload)
            or any(payload[pos:offset])
        ):
            raise ValueError("Invalid tensor offset, length or padding")
        pos = offset + size
        values = np.frombuffer(payload, "<" + dtype, n, offset)
        if dtype == "b1" and values.view(np.uint8).max(initial=0) > 1:
            raise ValueError("Invalid bool parameter")
        native = np.require(values, dtype=dtype, requirements=["A"])
        native.flags.writeable = False
        return native.reshape(shape)

    arrays = []
    for t in descriptors:
        if type(t) is not dict:
            raise ValueError("Expected tensor descriptor")
        d = t.get("dtype")
        keys = ["dtype", "shape", "offset", "nbytes"]
        if d in ("q8", "q4s64"):
            keys.extend(["scale_offset", "scale_nbytes"])
        _keys(t, keys)
        dims = _shape(t["shape"])
        if (
            not 1 <= len(dims) <= 8
            or math.prod(v or 1 for v in dims) > sys.maxsize // 4
        ):
            raise ValueError("Invalid tensor shape")
        if d in ("f4", "i4", "u2", "b1"):
            a = array(t, d, dims)
        elif d == "q8" and len(dims) in (2, 4):
            a = ops.QInt8(array(t, "i1", dims), array(t, "f4", (dims[0],), "scale_"))
        elif d == "q4s64" and len(dims) == 2 and dims[1] > 0:
            n, k = dims
            codes = array(t, "u1", (n, (k + 1) // 2))
            scale = array(
                t, "u2", (n, (k + ops.Q4_GROUP - 1) // ops.Q4_GROUP), "scale_"
            )
            if k % 2 and np.any(codes[:, -1] & 0xF0):
                raise ValueError("Invalid q4s64 high nibble")
            if np.any((scale & 0x7F80) == 0x7F80):
                raise ValueError("Expected finite q4s64 scales")
            a = ops.QInt4(codes, scale, dims)
        else:
            raise ValueError("Invalid tensor dtype or shape")
        arrays.append(a)
    if pos != len(payload):
        raise ValueError("Unexpected parameter bytes")
    return arrays


def _step(obj, arithmetic, ref):
    if (
        type(obj) is not dict
        or type(obj.get("op")) is not str
        or type(obj.get("in")) is not list
    ):
        raise ValueError("Invalid step")
    name = obj.pop("op")
    ids = obj.pop("in")
    if any(type(i) is not int for i in ids):
        raise ValueError("Invalid inputs")
    bf = arithmetic != "float32"

    def vector(key):
        return ref(obj[key], ("f4",), 1) if key in obj else None

    if name in _FREE:
        _keys(obj, ())
        op = name
    elif name == "param":
        _keys(obj, ("tensor",))
        types = ("u2", "i4", "b1", "q8") if bf else ("f4", "i4", "b1")
        op = ops.Param(ref(obj["tensor"], types))
    elif name in ("layernorm", "rmsnorm"):
        _keys(
            obj,
            ("eps_bits",),
            ("weight", "bias") if name == "layernorm" else ("weight",),
        )
        op = ops.Norm(
            name, _float(obj["eps_bits"], "eps_bits"), vector("weight"), vector("bias")
        )
    elif name in ("linear", "conv2d", "max_pool2d"):
        padding = _shape(obj.get("padding", [0] * 4))
        stride = None if name == "linear" else _shape(obj.get("stride"))
        if len(padding) != 4 or (
            stride is not None and (len(stride) != 2 or min(stride) <= 0)
        ):
            raise ValueError("Invalid padding or stride")
        if name == "max_pool2d":
            _keys(obj, ("kernel", "stride"), ("padding",))
            op = ops.Pool(_shape(obj["kernel"]), stride, padding)
        else:
            types = ("q8",) if bf else ("f4",)
            if stride is None:
                _keys(obj, ("weight",), ("bias",))
                if arithmetic == "bf16-int4":
                    types += ("q4s64",)
            else:
                _keys(obj, ("weight", "stride"), ("bias", "padding", "groups"))
            groups = obj.get("groups", 1)
            weight = ref(obj["weight"], types, 2 if stride is None else 4)
            if (
                type(groups) is not int
                or not 0 < groups <= sys.maxsize // 4
                or (stride and min(weight.shape[2:]) <= 0)
            ):
                raise ValueError("Invalid kernel or groups")
            op = ops.Projection(weight, vector("bias"), stride, padding, groups)
    elif name == "attention":
        _keys(obj, (), ("scale_bits", "causal", "gqa"))
        scale = obj.get("scale_bits")
        op = ops.Attention(
            None if scale is None else _float(scale, "scale_bits"),
            obj.get("causal", False),
            obj.get("gqa", False),
        )
    elif name == "reshape" and type(obj.get("shape")) is list:
        _keys(obj, ("shape",))
        op = ops.Reshape(tuple(obj["shape"]))
    elif name == "permute":
        _keys(obj, ("axes",))
        op = ops.Permute(_shape(obj["axes"]))
    elif name == "slice":
        if "index" in obj:
            _keys(obj, ("axis", "index"))
            item = obj["index"]
        else:
            _keys(obj, ("axis", "start", "stop"))
            for bound in (obj["start"], obj["stop"]):
                if bound is not None and (
                    type(bound) is not int or not -(2**63) <= bound < 2**63
                ):
                    raise ValueError("Invalid slice bounds")
            item = slice(obj["start"], obj["stop"])
        op = ops.Slice(obj["axis"], item)
    elif name in ("concat", "update"):
        _keys(obj, ("axis",))
        op = (ops.Concat if name == "concat" else ops.Update)(obj["axis"])
    else:
        raise ValueError(f"Unknown operation {name}")
    return op, tuple(ids)


class Header(NamedTuple):
    data: bytes | mmap
    fields: dict
    meta: str | None
    offset: int

    @property
    def arithmetic(self) -> Arithmetic:
        return self.fields["arithmetic"]


def check_checksum(data: bytes | mmap) -> None:
    """Verify the prefix and SHA-256 trailer without parsing the header."""
    if len(data) < 56 or _PREFIX.unpack_from(data)[:3] != (_MAGIC, 1, 0):
        raise ValueError(
            "Expected a Velta program, version 1. Please recompile older programs"
        )
    if sha256(memoryview(data)[:-32]).digest() != data[-32:]:
        raise ValueError("Velta program checksum mismatch")


def read_header(data: bytes | mmap) -> Header:
    """Parse the header once so the arithmetic can select the checksum verifier."""
    if len(data) < 56 or _PREFIX.unpack_from(data)[:3] != (_MAGIC, 1, 0):
        raise ValueError(
            "Expected a Velta program, version 1. Please recompile older programs"
        )
    body = memoryview(data)[:-32]
    length = _PREFIX.unpack_from(data)[3]
    end = 24 + length
    offset = end + (-end % 64)
    if not length or offset > len(body) or any(body[end:offset]):
        raise ValueError("Invalid header length or padding")
    f, meta = _fields(data[24:end].decode())
    _keys(
        f,
        ("arithmetic", "inputs", "outputs", "tensors", "steps"),
        ("return_tuple", "meta"),
    )
    arithmetic = f["arithmetic"]
    if arithmetic not in get_args(Arithmetic) or type(f.get("meta", {})) is not dict:
        raise ValueError("Invalid arithmetic or metadata")
    return Header(data, f, meta, offset)


def unpack(data: bytes | mmap | Header, *, verify_checksum: bool = True):
    """Read parameter views. Only defer checksum verification to the native loader."""
    if isinstance(data, Header):
        header = data
        if verify_checksum:
            check_checksum(header.data)
    else:
        if verify_checksum:
            check_checksum(data)
        header = read_header(data)
    data, f, meta, offset = header
    body = memoryview(data)[:-32]
    arithmetic = header.arithmetic
    if (
        any(type(f[k]) is not list for k in ("inputs", "outputs", "steps", "tensors"))
        or not f["inputs"]
        or not f["outputs"]
    ):
        raise ValueError("Invalid program lists")
    if "return_tuple" in f and (
        len(f["outputs"]) != 1 or type(f["return_tuple"]) is not bool
    ):
        raise ValueError("Invalid return_tuple")

    def names(entries, keys):
        for item in entries:
            _keys(item, keys, ("name",))
            if "name" in item and (
                type(item["name"]) is not str
                or not item["name"]
                or "\x00" in item["name"]
            ):
                raise ValueError("Invalid name")
        result = tuple(item.get("name") for item in entries)
        return result if any(result) else None

    inputs = names(f["inputs"], ("dtype", "shape"))
    outputs = names(f["outputs"], ("value",))
    specs = []
    for item in f["inputs"]:
        if item["dtype"] not in ("f4", "i4", "b1"):
            raise ValueError("Invalid input dtype")
        specs.append(Input(np.dtype(item["dtype"]).name, _shape(item["shape"])))
    values = tuple(item["value"] for item in f["outputs"])
    if any(type(i) is not int for i in values):
        raise ValueError("Invalid output value")
    output = values if len(values) > 1 or f.get("return_tuple") else values[0]
    arrays = _tensors(f["tensors"], body[offset:])
    used = set()

    def ref(i, types, rank=None):
        if (
            type(i) is not int
            or not 0 <= i < len(arrays)
            or f["tensors"][i]["dtype"] not in types
            or (rank is not None and len(arrays[i].shape) != rank)
        ):
            raise ValueError("Invalid tensor reference")
        used.add(i)
        return arrays[i]

    layers: list[Layer] = []
    for index, obj in enumerate(f["steps"]):
        try:
            layers.append((str(index), *_step(obj, arithmetic, ref)))
        except ValueError as exc:
            raise ValueError(f"layer {index}: {exc}") from exc
    if len(used) != len(arrays):
        raise ValueError("Unreferenced tensor")
    return arithmetic, tuple(specs), output, layers, inputs, outputs, meta
