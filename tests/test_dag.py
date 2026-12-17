"""Branched version 1 programs need only NumPy."""

import unittest
from hashlib import sha256

import numpy as np

import velta
from velta import _format


def saved(shape, steps, params=(), arithmetic="float32"):
    """Construct v1 fixtures independently of the planner and parameter freezer."""
    tensors = []
    payload = bytearray()
    for dtype, dims, *blobs in params:
        t = dict(dtype=dtype, shape=dims)
        for prefix, raw in zip(("", "scale_"), blobs):
            payload.extend(bytes(-len(payload) % 64))
            t[prefix + "offset"] = len(payload)
            t[prefix + "nbytes"] = len(raw)
            payload.extend(raw)
        tensors.append(t)
    wire = []
    for op, ids in steps:
        attrs = {"op": op} if isinstance(op, str) else op
        wire.append({"op": attrs["op"], "in": ids, **attrs})
    header = _format._header(
        dict(
            arithmetic=arithmetic,
            inputs=[dict(dtype="f4", shape=shape)],
            outputs=[dict(value=len(steps))],
            tensors=tensors,
            steps=wire,
        )
    )
    body = header + payload
    return body + sha256(body).digest()


class TestDag(unittest.TestCase):
    def test_rejects_old_programs(self):
        for version in (2, 3):
            body = b"VELTA" + bytes([version]) + b'["float32",[1,4],[["relu",[0]]]]'
            body += b" " * ((-len(body) - 1) % 4) + b"\n"
            with (
                self.subTest(version=version),
                self.assertRaisesRegex(ValueError, "(?i)recompile"),
            ):
                velta.load(body + sha256(body).digest())

    def test_pooling(self):
        pool = {"op": "max_pool2d", "kernel": [2, 2], "stride": [2, 2]}
        steps = [
            [pool, [0]],
            ["global_avg", [1]],
            [{"op": "reshape", "shape": [1, -1]}, [2]],
        ]
        x = np.arange(24, dtype="f4").reshape(1, 2, 2, 6)
        data = saved(x.shape, steps)
        program = velta.load(data)
        self.assertEqual(program.to_bytes(), data)
        # Max reads 24 and writes 6. The mean reuses input space for 2
        # outputs. Flatten is a view. Peak is the first 30 floats.
        self.assertEqual((program.macs, program.parameter_bytes), (0, 0))
        self.assertEqual(program.bytes_moved, (24 + 6 + 6 + 2) * 4)
        self.assertEqual(program.peak_activation_bytes, 30 * 4)
        self.assertEqual(program.arena_bytes, 30 * 4)
        np.testing.assert_array_equal(program(x), [[9, 21]])
        np.testing.assert_array_equal(program.simulate(x), program.run_numpy(x))
        # With one padded pixel on every side the output is larger (3 x 7).
        wide = pool | {"stride": [1, 1], "padding": [1, 1, 1, 1]}
        expanded = velta.load(saved(x.shape, [[wide, [0]]]))
        self.assertEqual(expanded.output_shape, (1, 2, 3, 7))
        for bad in (
            {"op": "avg"},
            {"extra": 1},
            {"stride": [0, 1]},
            {"stride": [2**31, 1]},
            {"padding": [0, 0, 0, 2]},
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "layer 0"):
                velta.load(saved(x.shape, [[pool | bad, [0]]]))

    def test_global_avg_uses_contiguous_order(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((1, 7, 5, 3)).astype("f4").transpose(0, 3, 1, 2)
        program = velta.load(saved(x.shape, [["global_avg", [0]]]))
        expected = x.copy().mean(axis=(2, 3), keepdims=True)
        np.testing.assert_array_equal(program(x), expected)
        np.testing.assert_array_equal(program.simulate(x), expected)

    def test_bf16_pooling(self):
        # Each mean is a BF16 tie. The reshape reads a rounded intermediate.
        x = np.array([[128, 129], [129, 130], [-128, -129], [-129, -130]], "f4")
        steps = [["global_avg", [0]], [{"op": "reshape", "shape": [1, -1]}, [1]]]
        data = saved((1, 4, 1, 2), steps, arithmetic="bf16-int8")
        program = velta.load(data)
        self.assertEqual(program.to_bytes(), data)
        for run in (program, program.simulate):
            np.testing.assert_array_equal(
                run(x.reshape(program.input_shape)).ravel(), [128, 130, -128, -130]
            )

    def test_float_branches(self):
        a = np.array([[1, 2, 3], [2, 0, -1]], dtype="<f4")
        b = np.array([[0, -1, 0], [-1, 2, 1]], dtype="<f4")
        params = [("f4", w.shape, w.tobytes()) for w in (a, b)]
        x = np.array([[1, -2, 3]], dtype=np.float32)
        left, right = x @ a.T, x @ b.T
        for op, expected in (
            ("add", np.maximum(left + right, 0)),
            ("mul", left * right),
        ):
            steps = [[{"op": "linear", "weight": i}, [0]] for i in range(2)] + [
                [op, [1, 2]]
            ]
            if op == "add":
                steps.append(["relu", [3]])
            data = saved(x.shape, steps, params)
            program = velta.load(data)
            self.assertEqual(program.to_bytes(), data)
            np.testing.assert_array_equal(program(x), expected)
            other = program.with_shape((1, 1, 3))
            for i in (0, 1):
                self.assertIs(other._plan[i].op.weight, program._plan[i].op.weight)
            np.testing.assert_array_equal(other(x[None]), expected[None])
            with self.assertRaisesRegex(ValueError, "layer 0 .*expects 3"):
                program.with_shape((1, 4))

    def test_join_rechecks_both_shapes(self):
        steps = [[{"op": "reshape", "shape": [1, -1]}, [0]], ["add", [0, 1]]]
        program = velta.load(saved((1, 3), steps))
        x = np.ones((1, 3), dtype=np.float32)
        result = program(x)
        self.assertFalse(np.shares_memory(x, result))
        np.testing.assert_array_equal(result, x + x)
        # Both add operands refer to one buffer. Both reads still count.
        self.assertEqual(program.peak_activation_bytes, x.nbytes)
        self.assertEqual(program.bytes_moved, 3 * x.nbytes)
        self.assertEqual(program.simulate(x).tobytes(), result.tobytes())
        with self.assertRaisesRegex(ValueError, "layer 1 .*broadcast"):
            program.with_shape((1, 2, 3))
        with self.assertRaisesRegex(ValueError, "layer 1 .*broadcast"):
            velta.load(saved((1, 2, 3), steps))

    def test_invalid_values_and_arity(self):
        for steps, error in (
            ([["relu", [0]], ["relu", [0]]], "layer 0 .*unused"),
            ([["relu", [2]], ["relu", [0]]], "layer 0 .*input"),
            ([["relu", [1]]], "layer 0 .*input"),
            ([["relu", [-1]]], "layer 0 .*input"),
            ([["relu", [0, 0]]], "layer 0 .*one input"),
            ([["add", [0]]], "layer 0 .*two inputs"),
            ([["mul", []]], "layer 0 .*two inputs"),
        ):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, error):
                velta.load(saved((1, 2), steps))

    def test_malformed_header(self):
        for inputs in (0, "0", [False], [0.0], ["0"]):
            with (
                self.subTest(inputs=inputs),
                self.assertRaisesRegex(ValueError, "layer 0"),
            ):
                velta.load(saved((1, 2), [["relu", inputs]]))
        for op in (
            {"weight": 0, "extra": 0},
            {"weight": True},
            {"bias": 0},
        ):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "layer 0"):
                velta.load(
                    saved(
                        (1, 2),
                        [[{"op": "linear", **op}, [0]]],
                        [("f4", [1, 2], bytes(8))],
                    )
                )

    def test_conv_and_norm(self):
        conv = {
            "op": "conv2d",
            "weight": 0,
            "stride": [1, 1],
            "padding": [1, 0, 0, 1],
            "groups": 2,
        }
        norm = {"op": "layernorm", "eps_bits": 981668463, "weight": 1, "bias": 2}
        params = np.array([2, -1, 1, 2, 3, 0, 1, -1], dtype="<f4").tobytes()
        data = saved(
            (1, 2, 1, 2),
            [[conv, [0]], [norm, [1]]],
            [
                ("f4", [2, 1, 1, 1], params[:8]),
                ("f4", [3], params[8:20]),
                ("f4", [3], params[20:]),
            ],
        )
        program = velta.load(data)
        self.assertEqual(program.to_bytes(), data)
        self.assertEqual(program.output_shape, (1, 2, 2, 3))
        self.assertEqual(
            (
                program.macs,
                program.parameter_bytes,
                program.peak_activation_bytes,
                program.bytes_moved,
            ),
            (12, 32, 96, 192),
        )
        with self.assertRaisesRegex(ValueError, "layer 1"):
            program.with_shape((1, 2, 1, 3))

    def test_invalid_conv_and_norm(self):
        params = [("f4", [1, 1, 1, 1], bytes(4))]
        conv = {"op": "conv2d", "weight": 0, "stride": [1, 1]}
        for bad in (
            {"padding": [0, 0]},
            {"padding": [0, -1, 0, 0]},
            {"padding": [0, True, 0, 0]},
            {"groups": True},
            {"groups": 0},
            {"extra": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                velta.load(saved((1, 1, 1, 1), [[conv | bad, [0]]], params))
        with self.assertRaisesRegex(ValueError, "output channels"):
            velta.load(saved((1, 2, 1, 1), [[conv | {"groups": 2}, [0]]], params))
        norm = {"op": "rmsnorm", "eps_bits": 925353388}
        for bad in (
            {"features": 4},
            {"op": "other"},
            {"eps_bits": 0xBF800000},
            {"eps_bits": 0x7FC00000},
            {"eps_bits": False},
            {"extra": 0},
            {"weight": 1},
            {"bias": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                params = (
                    [("f4", [3], bytes(12))] if "bias" in bad or "weight" in bad else []
                )
                velta.load(saved((1, 3), [[norm | bad, [0]]], params))
        self.assertRaises(
            ValueError, velta.load, saved((1, 3), [[{"op": "rmsnorm"}, [0]]])
        )


class TestPrune(unittest.TestCase):
    def test_keeps_only_what_the_output_reads(self):
        from velta._layers import prune_outputs

        nodes = [
            ("a", "relu", (0,)),  # value 1, unused
            ("b", "tanh", (0,)),  # value 2
            ("c", "silu", (2,)),  # value 3, unused
            ("d", "add", (2, 0)),  # value 4
            ("e", "relu", (4,)),  # value 5, the output
        ]
        self.assertEqual(
            prune_outputs(nodes, (5,), 1)[0],
            [("b", "tanh", (0,)), ("d", "add", (1, 0)), ("e", "relu", (2,))],
        )
        self.assertEqual(prune_outputs(nodes, (0,), 1)[0], [])
        self.assertEqual(prune_outputs(nodes, (2,), 1)[0], [("b", "tanh", (0,))])
