#!/usr/bin/env python3
"""Compare actual CUDA CSV outputs with an independent NumPy CPU reference."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_matrix(path: Path) -> np.ndarray:
    values = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    if values.ndim != 2 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected a non-empty finite numeric matrix")
    return values


def summarize(name: str, reference: np.ndarray, actual: np.ndarray,
              abs_tol: float, rel_tol: float) -> dict[str, object]:
    if reference.shape != actual.shape:
        raise ValueError(f"{name}: shape mismatch {reference.shape} vs {actual.shape}")
    difference = np.abs(reference - actual)
    relative = difference / np.maximum(np.abs(reference), 1e-12)
    passed = bool(np.all(difference <= abs_tol + rel_tol * np.abs(reference)))
    return {
        "field": name,
        "max_absolute_error": float(np.max(difference)),
        "max_relative_error": float(np.max(relative)),
        "absolute_tolerance": abs_tol,
        "relative_tolerance": rel_tol,
        "status": "PASS" if passed else "FAIL",
    }


def reference_pipeline(raw: np.ndarray, baseline_samples: int, smoothing_window: int,
                       sample_rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    baseline = raw[:, :baseline_samples].mean(axis=1, keepdims=True)
    corrected = raw - baseline
    radius = smoothing_window // 2
    processed = np.empty_like(corrected)
    for row in range(corrected.shape[0]):
        prefix = np.concatenate(([0.0], np.cumsum(corrected[row], dtype=np.float64)))
        indices = np.arange(corrected.shape[1])
        first = np.maximum(0, indices - radius)
        last_exclusive = np.minimum(corrected.shape[1], indices + radius + 1)
        processed[row] = (prefix[last_exclusive] - prefix[first]) / (last_exclusive - first)
    transformed = np.fft.rfft(processed, axis=1)
    power = np.abs(transformed) ** 2 / processed.shape[1] ** 2
    if power.shape[1] > 2:
        power[:, 1:-1 if processed.shape[1] % 2 == 0 else None] *= 2.0
    elif processed.shape[1] % 2 != 0 and power.shape[1] > 1:
        power[:, 1:] *= 2.0
    dominant_bins = 1 + np.argmax(power[:, 1:], axis=1)
    features = np.column_stack(
        (
            baseline[:, 0],
            np.sqrt(np.mean(processed**2, axis=1)),
            np.max(np.abs(processed), axis=1),
            dominant_bins * sample_rate / processed.shape[1],
        )
    )
    return processed, features, power


def read_features(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: no feature rows")
    matrix = np.array(
        [
            [float(row[k]) for k in (
                "baseline_estimate", "rms_amplitude", "max_abs_amplitude", "dominant_frequency_hz"
            )]
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.isfinite(matrix).all():
        raise ValueError(f"{path}: feature output contains non-finite values")
    return matrix


def read_spectrum(path: Path, signals: int, bins: int) -> np.ndarray:
    result = np.empty((signals, bins), dtype=np.float64)
    seen = np.zeros((signals, bins), dtype=bool)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            signal_id = int(row["signal_id"])
            bin_id = int(row["bin_index"])
            result[signal_id, bin_id] = float(row["normalized_power"])
            seen[signal_id, bin_id] = True
    if not seen.all() or not np.isfinite(result).all():
        raise ValueError(f"{path}: missing or non-finite spectrum values")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="raw numeric input CSV")
    parser.add_argument("--processed", type=Path, required=True, help="actual CUDA processed_signals.csv")
    parser.add_argument("--features", type=Path, required=True, help="actual CUDA signal_features.csv")
    parser.add_argument("--spectrum", type=Path, required=True, help="actual CUDA power_spectrum.csv")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sample-rate", type=float, required=True)
    parser.add_argument("--baseline-samples", type=int, required=True)
    parser.add_argument("--smoothing-window", type=int, required=True)
    parser.add_argument("--truth", type=Path, help="synthetic known frequencies CSV")
    args = parser.parse_args()

    raw = load_matrix(args.input)
    if args.smoothing_window < 1 or args.smoothing_window % 2 == 0:
        raise SystemExit("smoothing-window must be a positive odd integer")
    if args.baseline_samples < 1 or args.baseline_samples > raw.shape[1]:
        raise SystemExit("baseline-samples must be in [1, input sample count]")
    processed_ref, features_ref, power_ref = reference_pipeline(
        raw, args.baseline_samples, args.smoothing_window, args.sample_rate
    )
    processed_gpu = load_matrix(args.processed)
    features_gpu = read_features(args.features)
    power_gpu = read_spectrum(args.spectrum, raw.shape[0], raw.shape[1] // 2 + 1)

    results = [
        summarize("processed_samples", processed_ref, processed_gpu, 1e-4, 5e-4),
        summarize("baseline_estimate_rms_max_dominant_frequency", features_ref, features_gpu, 1e-5, 1e-4),
        summarize("power_spectrum", power_ref, power_gpu, 2e-6, 1e-3),
    ]
    if args.truth:
        with args.truth.open(newline="", encoding="utf-8") as handle:
            truth = np.array(
                [float(row["expected_dominant_frequency_hz"]) for row in csv.DictReader(handle)],
                dtype=np.float64,
            )
        if truth.shape != (raw.shape[0],) or not np.isfinite(truth).all():
            raise ValueError("synthetic truth row count or values are invalid")
        errors = np.abs(truth - features_gpu[:, 3])
        bin_width = args.sample_rate / raw.shape[1]
        tolerance = max(bin_width * 1e-4, args.sample_rate * 1e-6, 1e-5)
        passed = bool(np.all(errors <= tolerance))
        results.append({
            "field": "synthetic_known_dominant_frequency_hz",
            "max_absolute_error": float(np.max(errors)),
            "max_relative_error": float(np.max(errors / np.maximum(np.abs(truth), 1e-12))),
            "absolute_tolerance": tolerance,
            "relative_tolerance": 0.0,
            "status": "PASS" if passed else "FAIL",
        })

    origin = "synthetic" if args.truth else "provided_input"
    for row in results:
        row["data_origin"] = origin

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("data_origin", "field", "max_absolute_error", "max_relative_error",
                        "absolute_tolerance", "relative_tolerance", "status"),
        )
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(f"{row['field']}: {row['status']} max_abs={row['max_absolute_error']:.6g} "
              f"max_rel={row['max_relative_error']:.6g}")
    if any(row["status"] != "PASS" for row in results):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
