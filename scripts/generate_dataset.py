#!/usr/bin/env python3
"""Generate deterministic synthetic signals (not biological recordings)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def make_synthetic_signals(num_signals: int, samples_per_signal: int,
                           sample_rate_hz: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n = samples_per_signal
    max_bin = n // 2 - 1
    low_band = max(1, max_bin // 8)
    high_shift = max(1, max_bin // 8)
    rng = np.random.default_rng(seed)
    sample = np.arange(n, dtype=np.float64) / n
    signals = np.empty((num_signals, n), dtype=np.float32)
    truth = np.empty(num_signals, dtype=np.float64)
    for signal_id in range(num_signals):
        bin1 = 1 + (signal_id * 13) % low_band
        bin2 = min(max_bin, bin1 + high_shift)
        phase1, phase2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
        offset = 1.25 + 0.10 * (signal_id % 9)
        signals[signal_id] = (
            offset
            + np.sin(2.0 * np.pi * bin1 * sample + phase1)
            + 0.35 * np.sin(2.0 * np.pi * bin2 * sample + phase2)
            + rng.normal(0.0, 0.12, size=n)
        ).astype(np.float32)
        truth[signal_id] = bin1 * sample_rate_hz / n
    return signals, truth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-signals", type=int, default=256)
    parser.add_argument("--samples-per-signal", type=int, default=4096)
    parser.add_argument("--sample-rate", type=float, default=1000.0, help="Hz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-samples", type=int, default=64)
    parser.add_argument("--smoothing-window", type=int, default=9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_signals < 1 or args.samples_per_signal < 16:
        raise SystemExit("num-signals must be positive and samples-per-signal must be at least 16")
    if not np.isfinite(args.sample_rate) or args.sample_rate <= 0:
        raise SystemExit("sample-rate must be finite and positive")
    if args.baseline_samples < 1 or args.baseline_samples > args.samples_per_signal:
        raise SystemExit("baseline-samples must be in [1, samples-per-signal]")
    if args.smoothing_window < 1 or args.smoothing_window % 2 == 0:
        raise SystemExit("smoothing-window must be a positive odd integer")

    signals, truth = make_synthetic_signals(
        args.num_signals, args.samples_per_signal, args.sample_rate, args.seed
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output_dir / "synthetic_input.csv", signals, delimiter=",", fmt="%.9g")
    with (args.output_dir / "synthetic_truth.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("data_origin", "signal_id", "expected_dominant_frequency_hz"))
        writer.writerows(("synthetic", i, f"{frequency:.9g}") for i, frequency in enumerate(truth))
    config = {
        "data_origin": "synthetic; generated for software validation, not biological recordings",
        "num_signals": args.num_signals,
        "samples_per_signal": args.samples_per_signal,
        "sample_rate_hz": args.sample_rate,
        "amplitude_units": "arbitrary units",
        "baseline_samples": args.baseline_samples,
        "smoothing_window": args.smoothing_window,
        "seed": args.seed,
        "components": "two bin-aligned sinusoids, an offset, and Gaussian noise (sigma 0.12 AU)",
    }
    (args.output_dir / "dataset_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated synthetic signals: {signals.shape[0]} x {signals.shape[1]}")
    print(f"Sample rate: {args.sample_rate:g} Hz; amplitude: arbitrary units; seed: {args.seed}")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
