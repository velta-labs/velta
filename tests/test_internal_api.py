"""Compatibility checks for consumers of the Python planner and reference."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import velta
from velta import _bf16, _core, _ir, _layers, _sim
from velta._layers import (
    Attention,
    Input,
    Norm,
    Param,
    Permute,
    Pool,
    Projection,
    QInt4,
    QInt8,
    Reshape,
    Step,
    Update,
    kind,
)


class TestInternalAPI(unittest.TestCase):
    def test_program_and_layout(self):
        self.assertTrue(callable(velta.compile))
        self.assertIs(_core.Program, velta.Program)
        self.assertIs(_core.load, velta.load)
        self.assertIs(_core.load_file, velta.load_file)
        x = np.array([[-1, 2]], "f4")
        spec = Input("float32", x.shape)
        op = Projection(np.eye(2, dtype="f4"), None)
        layers = [("p", op, (0,)), ("r", "relu", (1,))]
        p = _core.build(layers, (spec,), "bf16-int8", np.asarray, np.asarray)
        data = p.to_bytes()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.velta"
            path.write_bytes(data)
            for program in (
                p,
                velta.load(data, backend="numpy"),
                velta.load_file(path, backend="numpy"),
            ):
                self.assertIsInstance(program, velta.Program)
                self.assertEqual(program.arithmetic, "bf16-int8")
                self.assertEqual(program.input_shapes, (x.shape,))
                self.assertEqual(program.input_dtypes, ("float32",))
                self.assertEqual(program.output_shape, x.shape)
                self.assertEqual(program.output_shapes, (x.shape,))
                self.assertEqual(program.macs, 4)
                self.assertEqual(program.aliases, {})
                self.assertEqual(program._specs, (spec,) * 3)
                self.assertEqual(program._output, 2)
                self.assertEqual(program._outputs, (2,))
                self.assertIsInstance(program._plan[0], Step)
                self.assertIsInstance(program._plan[0].op.weight, QInt8)
                roots, end = _core._lifetimes(program._plan, program._last_use)
                self.assertEqual(
                    _sim.layout(roots, [4] * 3, end, 1, [2] * 3),
                    (program._offsets, program.arena_bytes),
                )
                self.assertEqual(program.to_bytes(), data)
                for run in (program.run_numpy, program.simulate):
                    np.testing.assert_array_equal(run(x), [[0, 2]])

    def test_ir(self):
        for cls in (
            Attention,
            Input,
            Norm,
            Param,
            Permute,
            Pool,
            Projection,
            QInt8,
            QInt4,
            Reshape,
            Step,
            Update,
        ):
            self.assertIs(getattr(_ir, cls.__name__), cls)
        for op, name in (
            (Attention(), "attention"),
            (Param(np.ones(1)), "param"),
            (Permute((0, 1)), "permute"),
            (Pool((2, 2), (1, 1), (0,) * 4), "max_pool2d"),
            (Update(1), "update"),
        ):
            self.assertEqual(kind(op), name)
        view = Reshape((1, -1))
        self.assertTrue(_layers.is_view(view))
        self.assertFalse(_layers.is_view(view, (0,)))
        self.assertEqual(_core.infer("view", view, ((1, 2, 3),)), (view, (1, 6)))

    def test_bf16(self):
        x = np.array([[-1, 1]], "f4")
        bits = _bf16.encode(x)
        np.testing.assert_array_equal(_bf16.decode(bits), x)
        np.testing.assert_array_equal(_bf16.dot(x, x.T), [[2]])
        np.testing.assert_array_equal(_bf16.seqsum(x), [[0]])
        np.testing.assert_array_equal(_bf16.mean(x), [[0]])
        np.testing.assert_array_equal(
            _bf16.norm(Norm("layernorm", 0.0, None, None), x), x
        )
        np.testing.assert_array_equal(
            _bf16.lookup("relu", bits), _bf16.table("relu")[bits]
        )
        self.assertIsInstance(_bf16.quantize(x), QInt8)
        self.assertIsInstance(_bf16.quantize_int4(x), QInt4)
