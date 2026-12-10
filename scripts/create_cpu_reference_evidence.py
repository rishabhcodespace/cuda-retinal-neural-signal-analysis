#!/usr/bin/env python3
"""Create an explicitly CPU-only synthetic preview when CUDA cannot be run."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from generate_dataset import make_synthetic_signals


def cpu_reference(raw: np.ndarray, sample_rate: float, baseline_samples: int,
                  smoothing_window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = raw.shape[1]
    baseline = raw[:, :baseline_samples].mean(axis=1, dtype=np.float64)
    corrected = raw.astype(np.float64) - baseline[:, None]
    radius = smoothing_window // 2
    prefix = np.concatenate(
        (np.zeros((raw.shape[0], 1)), np.cumsum(corrected, axis=1, dtype=np.float64)), axis=1
    )
    indices = np.arange(n)
    first = np.maximum(0, indices - radius)
    last = np.minimum(n, indices + radius + 1)
    processed = ((prefix[:, last] - prefix[:, first]) / (last - first)).astype(np.float32)

    transformed = np.fft.rfft(processed.astype(np.float64), axis=1)
    power = np.abs(transformed) ** 2 / n**2
    if n % 2 == 0:
        power[:, 1:-1] *= 2.0
    else:
        power[:, 1:] *= 2.0
    dominant_bins = 1 + np.argmax(power[:, 1:], axis=1)
    features = np.column_stack(
        (
            baseline,
            np.sqrt(np.mean(processed.astype(np.float64) ** 2, axis=1)),
            np.max(np.abs(processed), axis=1),
            dominant_bins * sample_rate / n,
        )
    )
    return processed, features, power


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-signals", type=int, default=256)
    parser.add_argument("--samples-per-signal", type=int, default=4096)
    parser.add_argument("--sample-rate", type=float, default=1000.0)
    parser.add_argument("--baseline-samples", type=int, default=64)
    parser.add_argument("--smoothing-window", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reason", default="CUDA Toolkit/nvcc unavailable; no Colab runtime found")
    args = parser.parse_args()
    if args.num_signals < 1 or args.samples_per_signal < 16:
        raise SystemExit("num-signals must be positive and samples-per-signal must be at least 16")
    if not np.isfinite(args.sample_rate) or args.sample_rate <= 0:
        raise SystemExit("sample-rate must be finite and positive")
    if not 1 <= args.baseline_samples <= args.samples_per_signal:
        raise SystemExit("baseline-samples must be in [1, samples-per-signal]")
    if args.smoothing_window < 1 or args.smoothing_window % 2 == 0:
        raise SystemExit("smoothing-window must be a positive odd integer")

    raw, truth = make_synthetic_signals(
        args.num_signals, args.samples_per_signal, args.sample_rate, args.seed
    )
    start = time.perf_counter()
    processed, features, power = cpu_reference(
        raw, args.sample_rate, args.baseline_samples, args.smoothing_window
    )
    cpu_ms = (time.perf_counter() - start) * 1000.0
    frequency_tolerance = max(
        args.sample_rate / args.samples_per_signal * 1e-4,
        args.sample_rate * 1e-6,
        1e-5,
    )
    frequency_error = np.abs(truth - features[:, 3])
    frequency_pass = bool(np.all(frequency_error <= frequency_tolerance))

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "synthetic_input.csv", raw, delimiter=",", fmt="%.9g")
    with (out / "synthetic_truth.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("data_origin", "signal_id", "expected_dominant_frequency_hz"))
        writer.writerows(("synthetic", i, f"{frequency:.9g}") for i, frequency in enumerate(truth))
    np.savetxt(out / "cpu_reference_processed.csv", processed, delimiter=",", fmt="%.9g")
    with (out / "cpu_reference_features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("data_origin", "signal_id", "baseline_estimate", "rms_amplitude",
                         "max_abs_amplitude", "dominant_frequency_hz"))
        for i, row in enumerate(features):
            writer.writerow(("synthetic_cpu_reference_preview", i, *[f"{x:.12g}" for x in row]))
    with (out / "cpu_reference_power_spectrum.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("data_origin", "signal_id", "bin_index", "frequency_hz", "normalized_power"))
        bins = power.shape[1]
        for signal_id in range(args.num_signals):
            for bin_id in range(bins):
                writer.writerow(("synthetic_cpu_reference_preview", signal_id, bin_id,
                                 bin_id * args.sample_rate / args.samples_per_signal,
                                 f"{power[signal_id, bin_id]:.12g}"))

    config = {
        "data_origin": "synthetic; not biological recordings",
        "execution_mode": "NumPy CPU-reference preview only; CUDA not run",
        "num_signals": args.num_signals,
        "samples_per_signal": args.samples_per_signal,
        "sample_rate_hz": args.sample_rate,
        "amplitude_units": "arbitrary units",
        "baseline_samples": args.baseline_samples,
        "smoothing_window": args.smoothing_window,
        "seed": args.seed,
        "cuda_execution": "NOT_RUN",
    }
    (out / "dataset_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with (out / "cpu_gpu_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("data_origin", "comparison", "max_absolute_error", "max_relative_error", "status", "details"))
        writer.writerow(("synthetic_cpu_reference_preview", "NumPy CPU reference vs CUDA", "", "", "NOT_RUN", args.reason))
    with (out / "synthetic_frequency_check.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("data_origin", "check", "max_absolute_error_hz", "tolerance_hz", "status", "details"))
        writer.writerow(("synthetic_cpu_reference_preview", "CPU reference vs synthetic truth", f"{frequency_error.max():.12g}",
                         f"{frequency_tolerance:.12g}", "PASS" if frequency_pass else "FAIL",
                         "CPU-only known-frequency check; not GPU validation"))
    with (out / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("data_origin", "measurement", "mean_ms", "min_ms", "max_ms", "samples", "status", "details"))
        writer.writerow(("synthetic_cpu_reference_preview", "numpy_cpu_reference", f"{cpu_ms:.9f}", f"{cpu_ms:.9f}", f"{cpu_ms:.9f}", 1,
                         "MEASURED", "single actual NumPy CPU-reference pass"))
        writer.writerow(("synthetic_cpu_reference_preview", "cuda_end_to_end", "", "", "", 0,
                         "NOT_RUN", args.reason))
    with (out / "execution_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(
            "CUDA-Accelerated Batch Analysis of Retinal Neural Signals\n"
            "execution_status=CPU_REFERENCE_PREVIEW_ONLY\n"
            "cuda_pipeline_executed=false\n"
            f"cuda_reason={args.reason}\n"
            "data_origin=synthetic; not biological recordings\n"
            f"num_signals={args.num_signals}\n"
            f"samples_per_signal={args.samples_per_signal}\n"
            f"sample_rate_hz={args.sample_rate}\n"
            "amplitude_units=arbitrary units\n"
            f"baseline_samples={args.baseline_samples}\n"
            f"smoothing_window={args.smoothing_window}\n"
            f"numpy_cpu_reference_ms={cpu_ms:.9f}\n"
            f"synthetic_frequency_check={'PASS' if frequency_pass else 'FAIL'}\n"
            "cpu_gpu_comparison=NOT_RUN\n"
            "gpu_benchmark=NOT_RUN\n"
            "note=This CPU preview is evidence only and is not substituted for a CUDA run.\n"
        )
    print(f"CPU reference preview only: {args.num_signals} x {args.samples_per_signal}")
    print(f"Measured NumPy reference time: {cpu_ms:.6f} ms")
    print(f"Synthetic CPU frequency check: {'PASS' if frequency_pass else 'FAIL'}")
    print("CUDA execution and CPU/GPU comparison: NOT RUN")
    print(f"Evidence directory: {out.resolve()}")
    if not frequency_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
