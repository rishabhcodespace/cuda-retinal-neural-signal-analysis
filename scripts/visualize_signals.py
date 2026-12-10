#!/usr/bin/env python3
"""Plot signal, spectrum, dominant frequency, and measured timing CSV outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_matrix(path: Path) -> np.ndarray:
    values = np.loadtxt(path, delimiter=",", ndmin=2)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite values")
    return values


def load_features(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row.get("signal_id", str(i)) for i, row in enumerate(rows)]
    frequencies = np.array([float(row["dominant_frequency_hz"]) for row in rows])
    return ids, frequencies


def load_spectrum(path: Path, signal_id: int) -> tuple[np.ndarray, np.ndarray]:
    frequencies: list[float] = []
    powers: list[float] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["signal_id"]) == signal_id:
                frequencies.append(float(row["frequency_hz"]))
                powers.append(float(row["normalized_power"]))
    if not frequencies or not np.isfinite(frequencies).all() or not np.isfinite(powers).all():
        raise ValueError(f"{path}: no finite spectrum rows for signal {signal_id}")
    return np.asarray(frequencies), np.asarray(powers)


def load_benchmark(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = row.get("mean_ms", "")
            if value and row.get("status", "MEASURED") == "MEASURED":
                values[row["measurement"]] = float(value)
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True,
                        help="processed matrix; use a filename that labels CPU-only previews clearly")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-label", default="synthetic retinal neural signal test data")
    parser.add_argument("--signal-id", type=int, default=0)
    parser.add_argument("--sample-rate", type=float, required=True)
    parser.add_argument("--gpu-status", default="measured", choices=("measured", "not-run"))
    args = parser.parse_args()

    raw = load_matrix(args.input)
    processed = load_matrix(args.processed)
    if raw.shape != processed.shape:
        raise SystemExit(f"raw/processed shape mismatch: {raw.shape} vs {processed.shape}")
    if not 0 <= args.signal_id < raw.shape[0]:
        raise SystemExit("signal-id outside input matrix")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    time_axis = np.arange(raw.shape[1]) / args.sample_rate

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(time_axis, raw[args.signal_id], label="Raw synthetic input", lw=1.0, alpha=0.75)
    ax.plot(time_axis, processed[args.signal_id], label="CPU reference preview" if args.gpu_status == "not-run" else "CUDA processed", lw=1.0)
    ax.set(xlabel="Time (s)", ylabel="Amplitude (arbitrary units)",
           title=f"{args.data_label.capitalize()} - signal {args.signal_id}: raw vs processed")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "raw_vs_processed.png", dpi=160)
    plt.close(fig)

    frequency, power = load_spectrum(args.spectrum, args.signal_id)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    non_dc = frequency > 0.0
    ax.plot(frequency[non_dc], power[non_dc], lw=1.1)
    ax.set(xlabel="Frequency (Hz)", ylabel="One-sided normalized power (AU²)",
           title=f"{args.data_label.capitalize()} - signal {args.signal_id} power spectrum (DC omitted)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "power_spectrum.png", dpi=160)
    plt.close(fig)

    signal_ids, dominant = load_features(args.features)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.scatter(np.arange(len(dominant)), dominant, s=14, alpha=0.75)
    ax.set(xlabel="Signal ID", ylabel="Dominant frequency (Hz)",
           title=f"{args.data_label.capitalize()} dominant frequency per signal")
    ax.grid(alpha=0.2)
    if args.gpu_status == "not-run":
        ax.text(0.99, 0.98, "CPU reference preview; CUDA was not run", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color="darkred")
    fig.tight_layout()
    fig.savefig(args.output_dir / "dominant_frequency_summary.png", dpi=160)
    plt.close(fig)

    timings = load_benchmark(args.benchmark)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cpu_keys = [key for key in timings if key.startswith("cpu_reference") or key.startswith("numpy_cpu_reference")]
    gpu_keys = [key for key in timings if key.startswith("gpu_end_to_end")]
    labels = ["CPU reference" if "cpu_reference" in key else "CUDA end-to-end"
              for key in cpu_keys + gpu_keys]
    values = [timings[key] for key in cpu_keys + gpu_keys]
    if args.gpu_status == "not-run" or not gpu_keys:
        if cpu_keys:
            ax.bar([0], [timings[cpu_keys[0]]], color="#3a78b4")
        ax.text(0.5, 0.85, "CUDA timing not run", transform=ax.transAxes,
                ha="center", color="darkred", fontsize=11)
        ax.set_xticks([0], ["CPU reference\n(CUDA not run)"])
    elif values:
        ax.bar(labels, values, color=["#3a78b4" if "CPU" in label else "#d27b2d" for label in labels])
    ax.set(ylabel="Measured wall time (ms)",
           title=f"Measured pipeline timing - {args.data_label}")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "cpu_vs_gpu_timing.png", dpi=160)
    plt.close(fig)
    print(f"Plots saved to {args.output_dir.resolve()} (data label: {args.data_label})")


if __name__ == "__main__":
    main()
