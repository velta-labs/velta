"""Deterministic flight recording, cross-hardware replay, and policy audit."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
                    "--max-drift",
                    "1.0",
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

            # CLI audit fail when max-drift is impossibly negative
            fail = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "velta",
                    "audit",
                    str(model_path),
                    "--samples",
                    "2",
                    "--warmup",
                    "0",
                    "--max-drift",
                    "-1.0",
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
