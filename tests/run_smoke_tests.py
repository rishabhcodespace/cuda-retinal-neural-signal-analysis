#!/usr/bin/env python3
"""GPU integration smoke tests. Requires a successfully built CUDA executable and GPU."""

from __future__ import annotations

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def run(args: list[str], expect_success: bool) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, text=True, capture_output=True)
    if expect_success and result.returncode != 0:
        raise AssertionError(f"command failed ({result.returncode}): {' '.join(args)}\n{result.stderr}")
    if not expect_success and result.returncode == 0:
        raise AssertionError(f"invalid command unexpectedly passed: {' '.join(args)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    binary = str(args.binary.resolve())

    with tempfile.TemporaryDirectory(prefix="retinal-cuda-smoke-") as temp:
        root = Path(temp)
        output = root / "synthetic-run"
        run([binary, "--generate-synthetic", "--output-dir", str(output),
             "--num-signals", "100", "--samples-per-signal", "512",
             "--sample-rate", "1000", "--baseline-samples", "32",
             "--smoothing-window", "9", "--seed", "42", "--benchmark"], True)

        required = {
            "processed_signals.csv", "signal_features.csv", "benchmark.csv",
            "execution_summary.txt", "power_spectrum.csv", "comparison.csv",
        }
        missing = required - {p.name for p in output.iterdir()}
        if missing:
            raise AssertionError(f"missing required run outputs: {sorted(missing)}")
        raw = np.loadtxt(output / "synthetic_input.csv", delimiter=",", ndmin=2)
        processed = np.loadtxt(output / "processed_signals.csv", delimiter=",", ndmin=2)
        if raw.shape != (100, 512) or processed.shape != raw.shape:
            raise AssertionError(f"unexpected signal dimensions: {raw.shape}, {processed.shape}")
        if not np.isfinite(raw).all() or not np.isfinite(processed).all():
            raise AssertionError("input or processed signal contains non-finite values")
        with (output / "signal_features.csv").open(newline="", encoding="utf-8") as handle:
            features = list(csv.DictReader(handle))
        if len(features) != 100 or any(row["data_origin"] != "synthetic" for row in features):
            raise AssertionError("feature row count or synthetic label is incorrect")
        with (output / "synthetic_truth.csv").open(newline="", encoding="utf-8") as handle:
            expected_rows = list(csv.DictReader(handle))
        expected = np.array([float(row["expected_dominant_frequency_hz"]) for row in expected_rows])
        observed = np.array([float(row["dominant_frequency_hz"]) for row in features])
        if not np.allclose(expected, observed, rtol=0.0, atol=max(1000 / 512 * 1e-4, 1000 * 1e-6, 1e-5)):
            raise AssertionError("dominant frequencies do not match synthetic components")
        spectrum_rows = sum(1 for _ in (output / "power_spectrum.csv").open(encoding="utf-8")) - 1
        if spectrum_rows != 100 * (512 // 2 + 1):
            raise AssertionError(f"unexpected spectrum row count: {spectrum_rows}")
        comparison_rows = list(csv.DictReader((output / "comparison.csv").open(encoding="utf-8")))
        if not comparison_rows or any(row["status"] != "PASS" for row in comparison_rows):
            raise AssertionError("CPU/GPU comparison did not pass")
        print("PASS: 100 x 512 CUDA smoke workload, finite outputs, row counts, CPU/GPU tolerances, and known frequencies")

        bad_inputs = {
            "inconsistent.csv": "1,2,3\n4,5\n",
            "malformed.csv": "1,2\n3,nope\n",
            "nan.csv": "1,2\n3,nan\n",
            "infinity.csv": "1,2\n3,inf\n",
        }
        for name, contents in bad_inputs.items():
            path = root / name
            path.write_text(contents, encoding="utf-8")
            failed = run([binary, "--input", str(path), "--output-dir", str(root / name)], False)
            if "error:" not in failed.stderr:
                raise AssertionError(f"{name}: missing useful error message")
        print("PASS: inconsistent, malformed, NaN, and infinity CSV inputs are rejected")


if __name__ == "__main__":
    main()
