# CUDA-Accelerated Batch Analysis of Retinal Neural Signals

This project demonstrates a batched GPU signal-processing pipeline for the Coursera **CUDA at Scale Independent Project** assignment. The code is structured so that a reviewer can inspect the host CSV/CLI layer, CPU reference, CUDA kernels, cuFFT call, validation reports, and run artifacts separately.

## Motivation

Batching many same-length signals lets simple per-sample operations run in parallel and lets cuFFT transform a batch in one plan. Retinal neural signals provide the assignment's motivating domain; the included data are synthetic software tests and make no biological or clinical claim.

## Data and disclosure

The included generator creates **synthetic test signals only**. They are not retinal recordings, patient data, or biological measurements. Each generated signal contains two bin-aligned sinusoids with different amplitudes, a baseline offset, and seeded Gaussian noise. The default seed is `42`; generation is repeatable within each implementation. The Python and C++ generators use different random-number libraries, so their byte-for-byte outputs are not promised to match.

The default sample rate is **1000 Hz** and synthetic amplitude is measured in **arbitrary units (AU)**. For an input with `N` samples, frequency bin `k` maps to `k × sample_rate_hz / N`.

AI assistance was used to draft and review this project. The generated test data are explicitly labeled synthetic throughout the dataset configuration, feature output, summaries, plots, and evidence. No output should be interpreted as biological evidence.

## Pipeline

1. **Baseline correction:** one CUDA block handles one signal. Threads reduce the mean of the first `baseline_samples`, save that estimate, and subtract it from every sample in the signal.
2. **Smoothing:** one CUDA thread computes one moving-average output. The window must be a positive odd integer. At either edge, the average uses only samples that exist; it does not pad or wrap the signal.
3. **Frequency analysis:** cuFFT executes a batched real-to-complex transform (`cufftPlan1d` with `CUFFT_R2C`). The pipeline writes a one-sided normalized power spectrum: `|X[k]|² / N²`, doubled for bins other than DC and (for even `N`) Nyquist. This normalization makes the sum of one-sided powers equal the mean-square signal, up to floating-point error. Dominant-frequency search excludes DC.
4. **Features:** CUDA computes RMS amplitude, maximum absolute amplitude, the dominant non-DC frequency, and the initial-window baseline estimate for each signal. RMS and maximum amplitude are computed on the baseline-corrected, smoothed signal. The baseline estimate is calculated from the raw input before correction.

The implementation is split between `src/main.cpp` and `src/csv_io.cpp` for CLI, CSV validation, and outputs; `src/cpu_reference.cpp` for CPU calculations; `src/signal_kernels.cu` for CUDA kernels, CUDA memory/events, and cuFFT; and `src/synthetic.cpp` for seeded test data. CUDA and cuFFT calls are checked. Device buffers, events, and the cuFFT plan use scope-bound cleanup.

## Input CSV

Input CSV files have **no header**. Each row is one signal and each comma-separated column is a sample. All rows must have the same number of samples. Empty cells, malformed tokens, NaN, infinity, empty rows, and inconsistent row lengths are rejected with a line/column diagnostic. Amplitude units are supplied by the data owner; the example generator uses arbitrary units.

## Build

The CUDA build requires an NVIDIA CUDA Toolkit with `nvcc`, CUDA runtime headers/libraries, and cuFFT, plus a compatible host C++ compiler. The Makefile uses C++17 and links cuFFT with `-lcufft`.

```bash
make build
```

Python visualization and validation scripts require only NumPy and Matplotlib:

```bash
python3 -m pip install -r requirements.txt
```

## Run

Run the default workload (256 signals × 4096 samples) with synthetic data and benchmarking:

```bash
./run.sh
```

The equivalent explicit command is:

```bash
./build/retinal_analysis \
  --generate-synthetic \
  --output-dir artifacts/full_run \
  --num-signals 256 \
  --samples-per-signal 4096 \
  --sample-rate 1000 \
  --baseline-samples 64 \
  --smoothing-window 9 \
  --device 0 \
  --seed 42 \
  --benchmark
```

To process a CSV instead, replace `--generate-synthetic` with `--input path/to/signals.csv`. When `--input` is selected, the row and column counts are inferred; optional dimension flags validate those counts. `--seed` is allowed only with synthetic generation. Use `--help` for the full option list. A smaller synthetic workload is suitable for smoke testing, for example `--num-signals 100 --samples-per-signal 512`.

### CLI options

| Option | Meaning | Default |
|---|---|---:|
| `--input PATH` | Headerless numeric CSV input | none |
| `--output-dir PATH` | Run output directory | `run_output` |
| `--generate-synthetic` | Generate labeled synthetic signals | off |
| `--num-signals N` | Number of rows/signals | 256 |
| `--samples-per-signal N` | Samples in each signal | 4096 |
| `--sample-rate HZ` | Sample rate in Hz | 1000 |
| `--baseline-samples N` | Initial samples for mean baseline | 64 |
| `--smoothing-window N` | Positive odd moving-average width | 9 |
| `--device ID` | CUDA device ID | 0 |
| `--seed N` | Synthetic-data seed | 42 |
| `--benchmark` | Warm up and measure three CPU/GPU repetitions | off |

## Outputs

Every successful CUDA run writes:

- `processed_signals.csv`: one row per signal and one numeric column per processed sample, with no header.
- `signal_features.csv`: baseline, RMS, maximum absolute amplitude, dominant frequency, signal ID, and data-origin label.
- `power_spectrum.csv`: long-form rows containing data origin, signal ID, bin index, frequency in Hz, and normalized power.
- `benchmark.csv`: measured CPU reference, CUDA end-to-end, and CUDA-event times with a data-origin label. With `--benchmark`, reported means use three measurements after warm-up. No speedup is asserted by the program.
- `execution_summary.txt`: configuration, actual CUDA device name/ID, comparison status, timing samples, and frequency/power definitions.
- `comparison.csv`: maximum absolute and relative CPU/GPU differences and the tolerances used.
- `dataset_config.json`; synthetic runs also write `synthetic_input.csv` and `synthetic_truth.csv`.

`make test` runs a 100 × 512 CUDA smoke workload, checks output dimensions and finite values, compares CPU/GPU results, verifies synthetic frequencies, and exercises malformed CSV rejection. It requires a successfully built CUDA executable and a working NVIDIA GPU. The CPU-only Python helper checks can run separately with `python3 -m unittest discover -s tests -p 'test_*.py'`; those checks do not validate CUDA.

For plots from a completed CUDA run:

```bash
python3 scripts/visualize_signals.py \
  --input artifacts/full_run/synthetic_input.csv \
  --processed artifacts/full_run/processed_signals.csv \
  --features artifacts/full_run/signal_features.csv \
  --spectrum artifacts/full_run/power_spectrum.csv \
  --benchmark artifacts/full_run/benchmark.csv \
  --output-dir artifacts/full_run/plots \
  --sample-rate 1000 --data-label synthetic --gpu-status measured
```

The four plots are raw versus processed signals, a power spectrum, dominant frequency by signal, and measured CPU/CUDA timings. The spectrum CSV retains DC; the plot omits DC so the nonzero-frequency content is visible. `scripts/compare_results.py` independently recomputes the reference path with NumPy and checks processed samples, features, spectrum, and (when supplied) known synthetic frequencies.

If CUDA cannot be run, the explicitly CPU-only evidence preview can be generated with:

```bash
python3 scripts/create_cpu_reference_evidence.py \
  --output-dir artifacts/evidence/examples/full_cpu_reference \
  --num-signals 256 --samples-per-signal 4096 \
  --sample-rate 1000 --baseline-samples 64 \
  --smoothing-window 9 --seed 42
```

It writes files prefixed or labeled `cpu_reference`, marks CUDA execution and CPU/GPU comparison as `NOT_RUN`, and does not write `processed_signals.csv` as if CUDA had executed.

Package the recorded evidence as a normal ZIP file with:

```bash
python3 scripts/package_evidence.py
```

## Validation tolerances

The executable compares its C++ CPU reference with the actual CUDA output. For an element with CPU value `r` and GPU value `g`, a metric passes when `|g-r| ≤ absolute_tolerance + relative_tolerance × |r|`. The current limits are: processed values `1e-4 + 5e-4|r|`; normalized power `2e-6 + 1e-3|r|`; baseline `1e-5 + 1e-5|r|`; RMS and maximum absolute amplitude `1e-5 + 1e-4|r|`; and dominant frequency absolute tolerance `max(1e-4 × bin_width, 1e-6 × sample_rate_hz)`. Synthetic truth checks use `max(1e-5 Hz, 1e-6 × sample_rate_hz)` to account for single-precision GPU frequency arithmetic.

The CPU FFT reference uses a radix-2 FFT for power-of-two lengths. Other lengths use a direct DFT and can be substantially slower. Device arithmetic uses single precision; CPU transforms use double-precision intermediate arithmetic. Correctness is reported as passing only when the actual run's comparisons pass.

## Benchmark interpretation

CPU wall time measures the complete C++ reference calculation. CUDA end-to-end wall time includes allocation, cuFFT-plan setup, host/device transfers, kernels, cuFFT, and result copies. CUDA-event time covers queued transfers and GPU work between the recorded events. These timings are reported separately because they measure different scopes. The code does not convert them into a general speedup claim.

## Limitations

These signals are simplified synthetic inputs for software validation; the pipeline is not clinically validated and must not be used for diagnosis. No sensor calibration, missing-data interpolation, artifact rejection, or biological interpretation is implemented. Frequency resolution is `sample_rate_hz / samples_per_signal`. The direct DFT fallback for non-power-of-two CPU reference lengths is slow. CUDA hardware, driver, compiler, and toolkit compatibility affect actual execution and must be recorded with each run.

## Current host evidence

The checked host has an NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB) and NVIDIA driver 610.91. `nvcc` and `CUDA_PATH` are absent; no CUDA Toolkit or cuFFT files were found in the checked standard locations, and the installed PyTorch build is CPU-only. No signed-in Colab runtime was available in the browser inventory. Therefore this checkout contains the CUDA implementation but **no verified CUDA compilation, GPU execution, or GPU timing result**. The contents of `artifacts/evidence/` are marked CPU-reference-only where applicable; they are not substitutes for the requested CUDA run.

## AI assistance

AI assistance was used to draft and review source, scripts, documentation, and validation logic. All benchmark and correctness statements in this repository must be based on actual execution logs. The present local evidence is explicitly limited to the CPU reference because this host could not compile the CUDA project.
