"""Independent v1 framing and shared Python/C acceptance tests."""

import json
import re
import struct
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_args
from unittest.mock import patch

import numpy as np

import velta
from bench.fuzz import cases
from tests.test_program import HEADER, PARAMS, checked
from velta import _core, _format, _gptq, _native
from velta import _layers as ops


def frame(raw, payload=b""):
    prefix = struct.pack("<8sIIQ", b"\x89VELTA\r\n", 1, 0, len(raw))
    return checked(prefix + raw + bytes(-(24 + len(raw)) % 64) + payload)


def split(data):
    end = 24 + int.from_bytes(data[16:24], "little")
    return json.loads(data[24:end]), data[(end + 63) & ~63 : -32]


class TestRegistry(unittest.TestCase):
    def test_operations(self):
        root = Path(__file__).resolve().parents[1]
        registry = (root / "runtime/ops.def").read_text()
        entries = re.findall(r'^VELTA_OP\((\w+), "(\w+)"\)$', registry, re.M)
        enums, wire = zip(*entries)
        self.assertEqual(len(entries), 26)
        self.assertEqual(len(set(wire)), 26)
        self.assertEqual(
            tuple(
                {"conv2d": "CONV", "max_pool2d": "POOL"}.get(w, w.upper()) for w in wire
            ),
            enums,
        )
        # Collect actual wire names from generated programs. Reorder keys at
        # every level, then require both readers to accept each operation.
        seen = set()
        rng = np.random.default_rng(543)
        for arithmetic in get_args(ops.Arithmetic):
            for program, _ in cases(rng, arithmetic):
                data = program.to_bytes()
                fields, payload = split(data)
                seen.update(step["op"] for step in fields["steps"])
                raw = json.dumps(fields, sort_keys=True, indent=1).encode()
                reordered = frame(raw, payload)
                if _native.available():
                    _native._Program(reordered)
                loaded = velta.load(reordered, backend="numpy")
                self.assertEqual(loaded.to_bytes(), data)
        self.assertEqual(seen, set(wire) - {"depthwise"})
        # Metal has its own unary enum. Only the LUT activation range is shared.
        metal = (root / "kernels/metal/abi.hpp").read_text()
        unary = re.findall(r"\bU_(\w+)", metal)
        self.assertEqual(
            unary,
            [*enums[enums.index("RELU") : enums.index("GELU_TANH") + 1], "LUT", "NEG"],
        )
        self.assertEqual(enums[25], "ATTENTION")


class TestFormat(unittest.TestCase):
    def reject(self, data):
        with self.assertRaises(ValueError):
            velta.load(data, backend="numpy")
        if _native.available():
            with self.assertRaises(ValueError):
                _native._Program(data)

    def test_missing_native_runtime_does_not_build(self):
        # Simulate a fresh checkout without a built library.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Makefile").touch()
            with (
                patch.object(_native, "_RUNTIME", root),
                patch.object(_native, "_PACKAGE", root),
                patch.dict("os.environ", VELTA_LIB=""),
                patch.object(_native, "_build", side_effect=AssertionError),
                self.assertRaisesRegex(RuntimeError, "make -C runtime"),
            ):
                _native._lib.__wrapped__()

    def test_checksum_verification(self):
        data = checked(HEADER + PARAMS)
        bad = data[:-1] + bytes([data[-1] ^ 1])
        with self.assertRaisesRegex(ValueError, "checksum"):
            _format.unpack(bad)
        self.assertEqual(_format.unpack(bad, verify_checksum=False)[0], "bf16-int8")
        for backend in ("numpy", None):
            with (
                self.subTest(backend=backend),
                patch.object(_native, "available", return_value=False),
                patch.object(_format, "sha256", wraps=_format.sha256) as digest,
            ):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    velta.load(bad, backend=backend)
                digest.assert_called_once_with(bad[:-32])

    def test_round_trips(self):
        rng = np.random.default_rng(781)
        for mode in get_args(ops.Arithmetic):
            for n, k in [(3, 5), (1, 64), (64, 65)]:
                with self.subTest(mode=mode, n=n, k=k):
                    x = rng.standard_normal((1, k), dtype="f4")
                    w = rng.standard_normal((n, k), dtype="f4")
                    b = rng.standard_normal(n, dtype="f4")
                    layer = ops.Projection(w, b)
                    p = _core.build(
                        [
                            ("left", layer, (0,)),
                            ("right", layer, (0,)),
                            ("sum", "add", (1, 2)),
                        ],
                        (ops.Input("float32", x.shape),),
                        mode,
                        np.asarray,
                        np.asarray,
                        output=(3,),
                    )
                    data = p.to_bytes()
                    fields, payload = split(data)
                    self.assertEqual(len(fields["tensors"]), 2)
                    self.assertTrue(fields["return_tuple"])
                    self.assertEqual((len(data) - 32 - len(payload)) % 64, 0)
                    for t in fields["tensors"]:
                        for key in ("offset", "scale_offset"):
                            if key in t:
                                self.assertEqual(t[key] % 64, 0)
                    if mode == "float32":
                        self.assertEqual(payload[: w.nbytes], w.astype("<f4").tobytes())
                    reordered = frame(
                        json.dumps(fields, sort_keys=True, indent=2).encode(), payload
                    )
                    for encoded in data, reordered:
                        if _native.available():
                            _native._Program(encoded)
                        loaded = velta.load(encoded, backend="numpy")
                        self.assertEqual(loaded.to_bytes(), data)
                        self.assertIsInstance(loaded(x), tuple)
                        np.testing.assert_array_equal(loaded(x), p(x))
                        if mode == "float32":
                            weight = loaded._plan[0].op.weight
                            self.assertTrue(weight.flags.c_contiguous)
                            self.assertTrue(
                                np.shares_memory(weight, np.frombuffer(encoded, "u1"))
                            )
                            np.testing.assert_array_equal(
                                loaded(x)[0], 2 * (x @ w.T + b)
                            )
                        if _native.available():
                            actual = loaded.run_native(x)
                            if mode == "float32":
                                np.testing.assert_allclose(
                                    actual, loaded(x), atol=2e-5, rtol=1e-5
                                )
                            else:
                                np.testing.assert_array_equal(actual, loaded(x))

    def test_annotations(self):
        source = {
            "language": ["行動", "🌍", None, True, 0.125],
            "nested": {"quote": '"\n'},
        }
        name = 'α "🚀"\\/\b\f\n\r\t'
        p = velta.load(checked(HEADER + PARAMS)).with_metadata(
            source, input_names=(name,), output_names=("δ",)
        )
        source["language"].clear()
        p.metadata["language"].clear()
        self.assertEqual(p.metadata["language"][0], "行動")
        for q in p, velta.load(p.to_bytes()), p.with_shape((1, 2, 3)):
            self.assertEqual(q.input_names, (name,))
            self.assertEqual(q.output_names, ("δ",))
            self.assertEqual(q.metadata, p.metadata)
            if _native.available():
                native, _ = _native.attach(q)
                lib, prog = native.lib, native.prog
                self.assertEqual(lib.velta_program_input_name(prog, 0), name.encode())
                self.assertEqual(lib.velta_program_output_name(prog, 0), "δ".encode())
                self.assertIsNone(lib.velta_program_output_name(prog, 1))
                self.assertEqual(
                    json.loads(lib.velta_program_metadata_json(prog)), p.metadata
                )
        for invalid in ([], {"x": float("nan")}, {"x": "\ud800"}):
            with self.assertRaises(ValueError):
                p.with_metadata(invalid)
        for names in ((), ("",), ("a\x00b",), ("x", "y"), (1,)):
            with self.assertRaises(ValueError):
                p.with_metadata(input_names=names)
        # Clearing metadata and names with None, plus all-None normalization.
        cleared = p.with_metadata(None, input_names=None, output_names=(None,))
        self.assertIsNone(cleared.metadata)
        self.assertIsNone(cleared.input_names)
        self.assertIsNone(cleared.output_names)
        # Deeply nested metadata raises ValueError (not RecursionError).
        deep = {}
        cur = deep
        for _ in range(1500):
            cur["a"] = {}
            cur = cur["a"]
        with self.assertRaises(ValueError):
            p.with_metadata(deep)

    def test_metadata_survives_calibration(self):
        x = np.ones((1, 3), "f4")
        layers = [("proj", ops.Projection(x, None), (0,))]
        p = _core.build(
            layers,
            (ops.Input("float32", x.shape),),
            "bf16-int8",
            np.asarray,
            np.asarray,
        )
        p = p.with_metadata({"key": "value"}, input_names=("x",), output_names=("y",))
        q = velta.load(_gptq.calibrate(p, layers, (x,), [(x,)]).to_bytes())
        self.assertEqual(
            (q.input_names, q.output_names, q.metadata),
            (("x",), ("y",), {"key": "value"}),
        )

    def test_raw_metadata_and_mixed_names(self):
        meta = r'{ "value" : -0.00E+2, "𝄞": ["\/", "\u0000", 123456789012345678901] }'.encode()
        raw = (
            rb' { "m\u0065ta" : '
            + meta
            + rb""", "steps":[], "tensors":[],
            "outputs":[{"value":0},{"name":"\ud834\udd1e","value":0}],
            "inputs":[{"shape":[1,2],"dtype":"f4"}], "arithmetic":"float32"} """
        )
        data = frame(raw)
        p = velta.load(data)
        self.assertEqual(p.output_names, (None, "𝄞"))
        self.assertIsNone(p.input_names)
        self.assertEqual(p.metadata, json.loads(meta))
        self.assertIn(meta, p.with_shape((1, 4)).to_bytes())
        if _native.available():
            native = _native._Program(data)
            self.assertEqual(native.lib.velta_program_metadata_json(native.prog), meta)
            self.assertIsNone(native.lib.velta_program_output_name(native.prog, 0))
            self.assertEqual(
                native.lib.velta_program_output_name(native.prog, 1), "𝄞".encode()
            )
        # Reject NUL in names, >64-char numbers, and overflowing floats in both readers.
        for bad_header in (
            rb'{"arithmetic":"float32","inputs":[{"dtype":"f4","shape":[1,2],"name":"a\u0000b"}],'
            rb'"outputs":[{"value":0}],"tensors":[],"steps":[]}',
            rb'{"arithmetic":"float32","inputs":[{"dtype":"f4","shape":[1,2]}],'
            rb'"outputs":[{"value":0}],"tensors":[],"steps":[],'
            rb'"meta":{"x":' + b"9" * 65 + rb"}}",
            rb'{"arithmetic":"float32","inputs":[{"dtype":"f4","shape":[1,2]}],'
            rb'"outputs":[{"value":0}],"tensors":[],"steps":[],'
            rb'"meta":{"x":1e400}}',
        ):
            self.reject(frame(bad_header))
        # Large metadata objects parse quickly and still reject duplicate keys.
        many = ",".join(f'"k{i}":{i}' for i in range(2000)).encode()
        big_ok = frame(
            rb'{"arithmetic":"float32","inputs":[{"dtype":"f4","shape":[1,2]}],'
            rb'"outputs":[{"value":0}],"tensors":[],"steps":[],"meta":{' + many + rb"}}"
        )
        p_big = velta.load(big_ok)
        self.assertEqual(len(p_big.metadata), 2000)
        if _native.available():
            _native._Program(big_ok)
        big_dup = frame(
            rb'{"arithmetic":"float32","inputs":[{"dtype":"f4","shape":[1,2]}],'
            rb'"outputs":[{"value":0}],"tensors":[],"steps":[],"meta":{'
            + many
            + rb',"k0":1}}'
        )
        self.reject(big_dup)

    def test_prefix_and_padding(self):
        body = HEADER + PARAMS
        end = 24 + int.from_bytes(body[16:24], "little")
        self.assertLess(end, len(HEADER))
        for i in (
            0,
            7,
            8,
            12,
            end,
            len(HEADER) - 1,
            len(HEADER) + 3,
            len(HEADER) + 127,
        ):
            with self.subTest(at=i):
                self.reject(checked(body[:i] + bytes([body[i] ^ 1]) + body[i + 1 :]))
        for length in (0, 2**64 - 1, len(body)):
            self.reject(checked(body[:16] + struct.pack("<Q", length) + body[24:]))
        self.reject(checked(body + b"\0"))

    def test_schema_and_lexical_errors(self):
        fields, payload = split(checked(HEADER + PARAMS))
        w, b = fields["tensors"]
        for change in (
            dict(extra=1),
            dict(meta=[]),
            dict(meta=None),
            dict(return_tuple=1),
            dict(outputs=[{"value": 2}] * 2, return_tuple=False),
            dict(outputs=[{"value": 2, "name": ""}]),
            dict(inputs=[fields["inputs"][0] | {"name": None}]),
            dict(steps=[fields["steps"][0], fields["steps"][1] | {"extra": 1}]),
            dict(steps=[fields["steps"][0], {"op": "depthwise", "in": [1]}]),
            dict(tensors=[b, w]),
            dict(tensors=[w, b | {"offset": 64}]),
            dict(tensors=[w | {"scale_offset": 0}, b]),
            dict(tensors=[w | {"nbytes": 4}, b]),
            dict(tensors=[w | {"scale_nbytes": 8}, b]),
            dict(tensors=[w | {"extra": 0}, b]),
            dict(steps=[{"op": "linear", "in": [0], "weight": 0}, fields["steps"][1]]),
        ):
            with self.subTest(change=change):
                self.reject(frame(json.dumps(fields | change).encode(), payload))
        raw = json.dumps(fields, separators=(",", ":")).encode()
        for invalid in (
            raw + b"null",
            raw + b"\0",
            raw.replace(b'"steps":', rb'"st\u0065ps":[],"steps":'),
            raw.replace(b'"op":"relu"', b'"op":"relu","op":"relu"'),
            raw.replace(b'"offset":0', b'"offset":0,"offset":0'),
        ):
            self.reject(frame(invalid, payload))
        for bad in (
            b"-0",
            b"01",
            b"+1",
            b"1.",
            b"1E-",
            b".2",
            b"NaN",
            b"Infinity",
            rb'"\udc00"',
            rb'"\ud800"',
            rb'"\q"',
            b'"\xc0\x80"',
            b'"\xf4\x90\x80\x80"',
        ):
            with self.subTest(bad=bad):
                self.reject(frame(b'{"meta":{"n":' + bad + b"}," + raw[1:], payload))
        for depth in (14, 15):
            nested = frame(
                b'{"meta":{"x":' + b"[" * depth + b"]" * depth + b"}," + raw[1:],
                payload,
            )
            if depth == 14:
                velta.load(nested)
                if _native.available():
                    _native._Program(nested)
            else:
                self.reject(nested)

    def test_operation_fields(self):
        base = dict(
            arithmetic="float32",
            inputs=[dict(dtype="f4", shape=[1, 2, 2, 2])],
            outputs=[dict(value=1)],
            tensors=[],
        )
        invalid_pool = base | dict(
            inputs=[dict(dtype="i4", shape=[1])],
            steps=[{"op": "max_pool2d", "in": [0], "kernel": [1, 1], "stride": [1, 1]}],
        )
        self.reject(frame(json.dumps(invalid_pool).encode()))
        for op in (
            {"op": "rmsnorm", "eps_bits": 0xBF800000},
            {"op": "layernorm", "eps_bits": 0x7FC00000},
            {"op": "layernorm", "eps_bits": 2**32},
            {"op": "attention", "scale_bits": 0x7FC00000, "in": [0] * 3},
            {"op": "attention", "scale_bits": 0xFF800000, "in": [0] * 3},
            {"op": "slice", "axis": 1, "start": 0},
            {"op": "slice", "axis": 1, "index": 0, "start": None, "stop": 1},
            {"op": "slice", "axis": 1, "index": None},
        ):
            with self.subTest(op=op):
                self.reject(
                    frame(json.dumps(base | dict(steps=[{"in": [0], **op}])).encode())
                )

    @unittest.skipUnless(_native.available(), "requires libvelta")
    def test_native_load_diagnostics(self):
        fields, payload = split(checked(HEADER + PARAMS))
        weight, bias = fields["tensors"]
        linear, relu = fields["steps"]
        no_bias = {k: v for k, v in linear.items() if k != "bias"}
        for change, message in (
            (dict(extra=1), "Invalid header fields"),
            (dict(arithmetic="unknown"), "Invalid arithmetic"),
            (dict(meta=[]), "Invalid metadata"),
            (
                dict(tensors=[weight, bias | {"dtype": "bad"}]),
                "tensor 1: invalid descriptor",
            ),
            (
                dict(tensors=[weight | {"scale_offset": 0}, bias]),
                "tensor 0: invalid offset, length or padding",
            ),
            (dict(steps=[no_bias, relu]), "tensor 1: unused"),
            (dict(inputs=[{}]), "input 0: invalid descriptor"),
            (dict(outputs=[{"value": 3}]), "output 0: invalid descriptor"),
            (
                dict(steps=[linear, relu | {"extra": 1}]),
                "step 1 (relu): invalid fields",
            ),
            (dict(steps=[linear, relu | {"in": [2]}]), "step 1: invalid inputs"),
            (
                dict(steps=[linear, relu | {"in": [0, 1]}]),
                "step 1: shape or dtype inference failed",
            ),
            (dict(outputs=[{"value": 1}]), "Arena planning failed"),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, re.escape(message)),
            ):
                _native._Program(frame(json.dumps(fields | change).encode(), payload))
        for data, message in (
            (frame(b""), "Invalid header length or padding"),
            (frame(b'{"meta":{}, "meta":{}}'), "Invalid header JSON"),
            (checked(HEADER + PARAMS + b"\0"), "Unexpected parameter bytes"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                _native._Program(data)

    @unittest.skipUnless(_native.available(), "requires libvelta")
    def test_native_accounting(self):
        data = checked(HEADER + PARAMS)
        native = _native._Program(data)
        p = velta.load(data, backend="numpy")
        for field in ("arena_bytes", "parameter_bytes"):
            with self.assertRaisesRegex(RuntimeError, field):
                _native._check(native, replace(p, **{field: 1}))

    def test_corrupt_header_and_payload_report_checksum(self):
        data = checked(HEADER + PARAMS)
        backends = ("numpy", "native") if _native.available() else ("numpy",)
        # Flip one byte in the JSON header, one in the payload padding, and one in the digest.
        positions = (30, len(HEADER) + 3, len(data) - 1)
        for pos in positions:
            bad = data[:pos] + bytes([data[pos] ^ 1]) + data[pos + 1 :]
            for backend in backends:
                with (
                    self.subTest(pos=pos, backend=backend),
                    self.assertRaisesRegex(
                        ValueError,
                        "Invalid Velta program: Velta program checksum mismatch",
                    ),
                ):
                    velta.load(bad, backend=backend)
