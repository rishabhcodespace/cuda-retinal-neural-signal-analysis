#!/usr/bin/env python3
"""Validate recorded CPU-only preview shapes, finite values, labels, and plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, required=True)
    parser.add_argument("--plots-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.preview_dir / "dataset_config.json").read_text(encoding="utf-8"))
    expected_shape = (config["num_signals"], config["samples_per_signal"])
    raw = np.loadtxt(args.preview_dir / "synthetic_input.csv", delimiter=",", ndmin=2)
    processed = np.loadtxt(args.preview_dir / "cpu_reference_processed.csv", delimiter=",", ndmin=2)
    if raw.shape != expected_shape or processed.shape != expected_shape:
        raise AssertionError(f"expected CPU preview matrices {expected_shape}, found {raw.shape}, {processed.shape}")
    if not np.isfinite(raw).all() or not np.isfinite(processed).all():
        raise AssertionError("CPU preview input/processed matrix has non-finite values")

    with (args.preview_dir / "cpu_reference_features.csv").open(newline="", encoding="utf-8") as handle:
        features = list(csv.DictReader(handle))
    if len(features) != expected_shape[0] or any(
        row["data_origin"] != "synthetic_cpu_reference_preview" for row in features
    ):
        raise AssertionError("CPU preview feature count or synthetic label is incorrect")
    feature_values = np.array(
        [[float(row[key]) for key in ("baseline_estimate", "rms_amplitude", "max_abs_amplitude", "dominant_frequency_hz")]
         for row in features]
    )
    if not np.isfinite(feature_values).all():
        raise AssertionError("CPU preview feature values are non-finite")

    spectrum_count = 0
    with (args.preview_dir / "cpu_reference_power_spectrum.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["data_origin"] != "synthetic_cpu_reference_preview":
                raise AssertionError("spectrum row is missing the synthetic CPU preview label")
            if not np.isfinite(float(row["frequency_hz"])) or not np.isfinite(float(row["normalized_power"])):
                raise AssertionError("CPU preview spectrum has non-finite values")
            spectrum_count += 1
    expected_spectrum_count = expected_shape[0] * (expected_shape[1] // 2 + 1)
    if spectrum_count != expected_spectrum_count:
        raise AssertionError(f"expected {expected_spectrum_count} spectrum rows, found {spectrum_count}")

    plot_names = (
        "raw_vs_processed.png", "power_spectrum.png",
        "dominant_frequency_summary.png", "cpu_vs_gpu_timing.png",
    )
    missing = [name for name in plot_names if not (args.plots_dir / name).is_file() or
               (args.plots_dir / name).stat().st_size == 0]
    if missing:
        raise AssertionError(f"missing/empty plots: {missing}")
    summary = (args.preview_dir / "execution_summary.txt").read_text(encoding="utf-8")
    if "cuda_pipeline_executed=false" not in summary or "cpu_gpu_comparison=NOT_RUN" not in summary:
        raise AssertionError("CPU-only status is not clearly recorded")
    print(f"PASS: CPU preview dimensions {expected_shape[0]} x {expected_shape[1]}; finite values")
    print(f"PASS: {len(features)} labeled feature rows; {spectrum_count} finite spectrum rows")
    print(f"PASS: all {len(plot_names)} plots exist; CUDA and CPU/GPU comparison remain NOT_RUN")


if __name__ == "__main__":
    main()
