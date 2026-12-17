"""Deterministic flight recording, cross-hardware replay, and policy audit."""

import json
import subprocess
import sys
import unittest
import zlib
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

import velta
from bench._gate import build
from velta import _layers as ops
from velta import _native


def _sample_program(arithmetic="bf16-int8", seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, 4, 16), dtype=np.float32)
    w1 = rng.standard_normal((32, 16), dtype=np.float32) * 0.25
    b1 = rng.standard_normal(32, dtype=np.float32) * 0.1
    w2 = rng.standard_normal((8, 32), dtype=np.float32) * 0.25
    b2 = rng.standard_normal(8, dtype=np.float32) * 0.1
    nodes = [
        (ops.Projection(w1, b1), (0,)),
        ("silu", (1,)),
        (ops.Projection(w2, b2), (2,)),
    ]
    return build(arithmetic, (x,), nodes)


class TestFlightRecorderAndAudit(unittest.TestCase):
    def test_latency_excludes_hashing_and_compression(self):
        prog = _sample_program()
        rec = velta.FlightRecorder(prog, deadline_ms=1)
        x = np.ones((1, 4, 16), dtype=np.float32)
        events = []

        def clock():
            events.append("timer")
            return len(events) * 100

        def record(name, fn):
            def wrapped(*args, **kwargs):
                events.append(name)
                return fn(*args, **kwargs)

            return wrapped

        with (
            patch("velta._flight.perf_counter_ns", clock),
            patch.object(
                velta.Program, "__call__", record("infer", velta.Program.__call__)
            ),
            patch("velta._flight.sha256", record("hash", sha256)),
            patch("velta._flight.zlib.compress", record("compress", zlib.compress)),
        ):
            rec(x)
        self.assertEqual(events, ["timer", "infer", "timer", "hash", "compress"])
        self.assertEqual(rec._records[0][2], 200)
        self.assertEqual(rec.deadline_misses, 0)

    def test_replay_rejects_empty_log_and_loaded_program_overrides(self):
        prog = velta.load(_sample_program().to_bytes(), backend="numpy")
        rec = velta.FlightRecorder(prog)
        with TemporaryDirectory() as tmp:
            log = rec.save(Path(tmp) / "flight.vrec")
            with self.assertRaisesRegex(
                ValueError, "Flight log contains no tick records"
            ):
                velta.replay(log, prog)
            rec(np.zeros((1, 4, 16), dtype=np.float32))
            rec.save(log, overwrite=True)
            self.assertTrue(velta.replay(log, prog)["passed"])
            for override in (
                dict(device="cpu"),
                dict(mode="exact"),
                dict(threads=0),
                dict(backend="numpy"),
            ):
                with (
                    self.subTest(override=override),
                    self.assertRaisesRegex(
                        ValueError,
                        "Cannot pass execution overrides when replaying against an already-loaded Program",
                    ),
                ):
                    velta.replay(log, prog, **override)

    def test_replay_bounds_compressed_inputs(self):
        prog = _sample_program()
        x = np.zeros((1, 4, 16), dtype=np.float32)
        valid = zlib.compress(x.tobytes())
        payloads = {
            "oversized": zlib.compress(bytes(1024 * 1024)),
            "undersized": zlib.compress(b""),
            "truncated": valid[:-1],
            "trailing": valid + valid,
            "corrupt": b"invalid",
        }
        with TemporaryDirectory() as tmp:
            for name, payload in payloads.items():
                with self.subTest(name=name):
                    rec = velta.FlightRecorder(prog)
                    with patch("velta._flight.zlib.compress", return_value=payload):
                        rec(x)
                    log = rec.save(Path(tmp) / f"{name}.vrec")
                    decoder = Mock(wraps=zlib.decompressobj())
                    with (
                        patch("velta._flight.zlib.decompressobj", return_value=decoder),
                        self.assertRaisesRegex(ValueError, "Invalid compressed"),
                    ):
                        velta.replay(log, prog)
                    decoder.decompress.assert_called_once_with(payload, x.nbytes + 1)

    @patch.object(_native, "available", lambda: False)
    def test_audit_without_native(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.velta"
            for device in ("cuda", "metal"):
                with (
                    self.subTest(device=device),
                    self.assertRaisesRegex(RuntimeError, device.upper()),
                ):
                    velta.audit(path, device=device)
            _sample_program().save(path)
            for limit in (None, 0.0):
                with self.subTest(max_drift=limit):
                    report = velta.audit(path, max_drift=limit, samples=1, warmup=0)
                    self.assertEqual(report["executed_backend"], "numpy")
                    self.assertEqual(report["executed_device"], "cpu")
                    self.assertIsNone(report["fast_vs_exact_max_abs_drift"])
                    self.assertIsNone(report["fast_vs_exact_rms_drift"])
                    self.assertIsNone(report["fast_timing"])
                    self.assertEqual(report["passed"], limit is None)
                    if limit is not None:
                        self.assertIn(
                            "fast mode unavailable; cannot verify max_drift",
                            report["reasons"],
                        )

    def test_audit_fast_execution_failure(self):
        def load(path, **options):
            if options["mode"] == "fast":
                raise RuntimeError("fast mode unavailable")
            return velta.load_file(path, **options)

        if not _native.available():
            self.skipTest("needs native exact mode")
        with TemporaryDirectory() as tmp, patch("velta._flight.load_file", load):
            path = Path(tmp) / "policy.velta"
            _sample_program().save(path)
            report = velta.audit(path, max_drift=1.0, samples=1, warmup=0)
            self.assertFalse(report["passed"])
            self.assertIn(
                "fast mode unavailable; cannot verify max_drift", report["reasons"]
            )
            self.assertIsNone(report["fast_vs_exact_max_abs_drift"])
            self.assertIsNone(report["fast_vs_exact_rms_drift"])

    def test_ring_buffer_save_and_cross_backend_replay(self):
        prog = _sample_program("bf16-int8", seed=1)
        rng = np.random.default_rng(42)
        with TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "policy.velta"
            log_path = Path(tmp) / "flight.vrec"
            prog.save(model_path)

            np_prog = velta.load_file(model_path, backend="numpy", mode="exact")
            rec = velta.FlightRecorder(np_prog, max_records=3, compress=True)
            for _ in range(5):
                x = rng.standard_normal((1, 4, 16), dtype=np.float32)
                out = rec(x)
                self.assertEqual(out.shape, (1, 4, 8))
            self.assertEqual(len(rec), 3)
            rec.save(log_path)
            with self.assertRaises(FileExistsError):
                rec.save(log_path)
            rec.save(log_path, overwrite=True)

            # Replay on NumPy exact: 100% bit-exact match.
            rep_np = velta.replay(log_path, model_path, backend="numpy", mode="exact")
            self.assertTrue(rep_np["passed"])
            self.assertEqual(rep_np["ticks"], 3)
            self.assertEqual(rep_np["matched_ticks"], 3)

            # Cross-backend replay on native CPU exact (0-ULP bit-identical).
            if _native.available():
                rep_nat = velta.replay(
                    log_path, model_path, backend="native", device="cpu", mode="exact"
                )
                self.assertTrue(rep_nat["passed"])
                self.assertEqual(rep_nat["matched_ticks"], 3)

    def test_uncompressed_and_tamper_detection(self):
        prog_a = _sample_program("bf16-int8", seed=2)
        prog_b = _sample_program("bf16-int8", seed=3)
        x = np.ones((1, 4, 16), dtype=np.float32)
        with TemporaryDirectory() as tmp:
            path_a = Path(tmp) / "a.velta"
            path_b = Path(tmp) / "b.velta"
            log_path = Path(tmp) / "a.vrec"
            prog_a.save(path_a)
            prog_b.save(path_b)

            loaded_a = velta.load_file(path_a, backend="numpy")
            rec = velta.FlightRecorder(loaded_a, compress=False, deadline_ms=1000.0)
            rec(x)
            rec.save(log_path)

            # Wrong model rejects cleanly via model SHA-256.
            with self.assertRaisesRegex(ValueError, "Model SHA-256 mismatch"):
                velta.replay(log_path, path_b, backend="numpy")

            # Corrupted byte in flight log rejects via trailing SHA-256.
            corrupted = bytearray(log_path.read_bytes())
            corrupted[-1] ^= 0xFF
            bad_log = Path(tmp) / "bad.vrec"
            bad_log.write_bytes(bytes(corrupted))
            with self.assertRaisesRegex(ValueError, "SHA-256 checksum mismatch"):
                velta.replay(bad_log, path_a, backend="numpy")

    def test_audit_api_and_cli(self):
        prog = _sample_program("bf16-int8", seed=4)
        with TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "policy.velta"
            log_path = Path(tmp) / "flight.vrec"
            audit_json = Path(tmp) / "audit.json"
            replay_json = Path(tmp) / "replay.json"
            prog.save(model_path)

            cert = velta.audit(model_path, samples=3, warmup=1)
            self.assertTrue(cert["passed"])
            self.assertEqual(cert["executed_device"], "cpu")
            self.assertEqual(
                cert["executed_backend"], "native" if _native.available() else "numpy"
            )
            if _native.available():
                self.assertIsNotNone(cert["fast_vs_exact_max_abs_drift"])
                self.assertIsNotNone(cert["fast_vs_exact_rms_drift"])
            self.assertEqual(cert["exact_non_finite"], 0)
            self.assertEqual(cert["fast_non_finite"], 0)
            self.assertGreater(cert["exact_timing"]["median_ms"], 0.0)

            # CLI audit pass + JSON output
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "velta",
                    "audit",
                    str(model_path),
                    "--samples",
                    "3",
                    "--warmup",
                    "1",
                    *(["--max-drift", "1.0"] if _native.available() else []),
                    "--json",
                    str(audit_json),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("audit: PASS", res.stdout)
            saved = json.loads(audit_json.read_text())
            self.assertTrue(saved["passed"])

            # Invalid max_drift values (NaN, Inf, negative) are rejected cleanly.
            for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
                with self.assertRaisesRegex(ValueError, "max_drift"):
                    velta.audit(model_path, samples=1, warmup=0, max_drift=bad)

            for bad_arg in ("nan", "inf", "-1.0"):
                bad_cli = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "velta",
                        "audit",
                        str(model_path),
                        "--samples",
                        "1",
                        "--warmup",
                        "0",
                        "--max-drift",
                        bad_arg,
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(bad_cli.returncode, 2, bad_cli.stderr)
                self.assertIn("max_drift", bad_cli.stderr)

            # CLI audit fail (exit code 1) when an output is non-finite.
            nan_inputs = Path(tmp) / "nan_inputs.npz"
            np.savez(nan_inputs, np.full((1, 4, 16), np.nan, dtype=np.float32))
            fail = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "velta",
                    "audit",
                    str(model_path),
                    "--inputs",
                    str(nan_inputs),
                    "--samples",
                    "1",
                    "--warmup",
                    "0",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(fail.returncode, 1)
            self.assertIn("audit: FAIL", fail.stdout)

            # CLI replay pass + JSON output
            loaded = velta.load_file(model_path, backend="numpy")
            rec = velta.FlightRecorder(loaded)
            rec(np.zeros((1, 4, 16), dtype=np.float32))
            rec.save(log_path)
            rep = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "velta",
                    "replay",
                    str(log_path),
                    str(model_path),
                    "--mode",
                    "exact",
                    "--json",
                    str(replay_json),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rep.returncode, 0, rep.stderr)
            self.assertIn("replay: PASS", rep.stdout)
            self.assertTrue(json.loads(replay_json.read_text())["passed"])
