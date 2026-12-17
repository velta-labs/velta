"""A receiver with only NumPy can run these tests."""

import mmap
import struct
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import velta
from tests.test_dag import saved
from velta import _format

# Three aligned blobs for a dot product followed by ReLU.
HEADER = _format._header(
    dict(
        arithmetic="bf16-int8",
        inputs=[dict(dtype="f4", shape=[1, 3])],
        outputs=[dict(value=2)],
        tensors=[
            dict(
                dtype="q8",
                shape=[1, 3],
                offset=0,
                nbytes=3,
                scale_offset=64,
                scale_nbytes=4,
            ),
            dict(dtype="f4", shape=[1], offset=128, nbytes=4),
        ],
        steps=[
            {"op": "linear", "in": [0], "weight": 0, "bias": 1},
            {"op": "relu", "in": [1]},
        ],
    )
)
PARAMS = struct.pack("<3b61xf60xf", 4, -2, 1, 0.25, 0.5)


def checked(body):
    return body + sha256(body).digest()


class TestProgram(unittest.TestCase):
    def test_noncanonical_encodings(self):
        param = [[{"op": "param", "tensor": 0}, []]]
        for data in (
            saved((1, 2), [["compare", [0, 0]]]),
            checked(HEADER[:-1] + b"    \n" + PARAMS),
            saved((1, 2), param, [("b1", [1, 1], bytes([2]))]),
            saved((1, 2), param, [("b1", [1, 1], bytes([1, 7]))]),
        ):
            with self.subTest(body=data[:-32]), self.assertRaises(ValueError):
                velta.load(data)

    def test_rank_limit(self):
        """The C runtime holds at most eight axes, so Python never writes more."""
        from velta import _core
        from velta._layers import Input, Param, Reshape

        eight = (1, 2, 1, 1, 1, 1, 1, 1)
        x = np.array([1, -2], np.float32).reshape(eight)
        program = velta.load(saved(list(eight), [["relu", [0]]]))
        np.testing.assert_array_equal(program(x), np.maximum(x, 0))
        for layers, specs in (
            ([("r", "relu", (0,))], (Input("float32", (*eight, 1)),)),
            ([("r", Reshape((*eight, 1)), (0,))], (Input("float32", eight),)),
            (
                [("p", Param(np.zeros((*eight, 1), "f4")), ())],
                (Input("float32", eight),),
            ),
        ):
            with (
                self.subTest(layers=layers),
                self.assertRaisesRegex(ValueError, "8 axes"),
            ):
                _core.build(layers, specs, "float32", np.asarray, np.asarray)
        with self.assertRaisesRegex(ValueError, "8 axes"):
            program.with_shape((*eight, 1))

    def test_numpy_receiver(self):
        data = checked(HEADER + PARAMS)
        program = velta.load(data)
        self.assertEqual(program.to_bytes(), data)
        self.assertEqual(program.arithmetic, "bf16-int8")
        self.assertEqual(program.input_shape, (1, 3))
        self.assertEqual(program.output_shape, (1, 1))
        self.assertEqual((program.macs, program.parameter_bytes), (3, 11))
        # Alignment padding costs no reads. Linear moves 11+6+2 bytes, ReLU 4.
        self.assertEqual((program.peak_activation_bytes, program.bytes_moved), (8, 23))
        x = np.array([[1, 2, 4]], dtype=np.float32)
        np.testing.assert_array_equal(program(x), [[1.5]])
        np.testing.assert_array_equal(program.run_numpy(-x), [[0]])
        other = program.with_shape((1, 2, 3))
        self.assertEqual(other.input_shape, (1, 2, 3))
        self.assertEqual(other.output_shape, (1, 2, 1))
        self.assertEqual(other.macs, 6)
        np.testing.assert_array_equal(other(np.stack([x, -x], axis=1)), [[[1.5], [0]]])
        self.assertRaises(ValueError, program, x[0])
        self.assertRaises(ValueError, program, x.astype(np.float64))
        self.assertRaises(TypeError, program, x.tolist())

    def test_save_load_and_repr(self):
        data = checked(HEADER + PARAMS)
        program = velta.load(data=data)
        self.assertIs(program._backing, data)
        self.assertEqual(
            repr(program),
            "Program(bf16-int8, inputs=[(1, 3)], outputs=[(1, 1)], 0.0 MiB params, 0.0 MiB arena)",
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.velta"
            self.assertEqual(program.save(str(path)), path)
            self.assertEqual(path.read_bytes(), data)
            path.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                program.save(path)
            self.assertEqual(path.read_bytes(), b"keep")
            self.assertEqual(program.save(path, overwrite=True), path)
            for source in (path, str(path)):
                loaded = velta.load(source=source, backend="numpy")
                self.assertIsInstance(loaded._backing, mmap.mmap)
                self.assertEqual(loaded.backend, "numpy")
                self.assertEqual(loaded.to_bytes(), data)
                self.assertEqual(repr(loaded), repr(program))

    def test_mutable_sources(self):
        data = checked(HEADER + PARAMS)
        buffer = bytearray(data)
        programs = [
            velta.load(source) for source in (buffer, memoryview(buffer).toreadonly())
        ]
        buffer[:] = bytes(len(data))
        for program in programs:
            self.assertEqual(program.to_bytes(), data)
            np.testing.assert_array_equal(program(np.array([[1, 2, 4]], "f4")), [[1.5]])

    def test_rejects_corruption(self):
        data = checked(HEADER + PARAMS)
        self.assertRaises(TypeError, velta.load, list(data))
        for i in (0, 5, len(HEADER), len(data) - 1):
            damaged = bytearray(data)
            damaged[i] ^= 1
            self.assertRaises(ValueError, velta.load, bytes(damaged))
            self.assertRaises(ValueError, velta.load, damaged)
        for bad in (b"", data[:-1], data + b"x"):
            self.assertRaises(ValueError, velta.load, bad)

    def test_rechecks_the_plan_even_with_a_matching_digest(self):
        for header in (
            HEADER.replace(b"\x0a", b"\x09", 1),
            HEADER.replace(b"bf16-int8", b"undefined"),
            HEADER.replace(b"relu", b"sqrt"),
            HEADER.replace(b"[1,3]", b"[1,4]", 1),
            HEADER.replace(b'"bias":1', b'"bias":0'),
            HEADER.replace(b'"offset":128', b'"offset":127'),
        ):
            with self.subTest(header=header):
                self.assertRaises(ValueError, velta.load, checked(header + PARAMS))
        for bad in (PARAMS[:-1], PARAMS + b"x"):
            self.assertRaises(ValueError, velta.load, checked(HEADER + bad))
