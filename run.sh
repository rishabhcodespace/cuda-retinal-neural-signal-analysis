#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
make build
if [[ $# -eq 0 ]]; then
  exec ./build/retinal_analysis \
    --generate-synthetic \
    --output-dir artifacts/full_run \
    --num-signals 256 \
    --samples-per-signal 4096 \
    --sample-rate 1000 \
    --baseline-samples 64 \
    --smoothing-window 9 \
    --seed 42 \
    --device 0 \
    --benchmark
fi
exec ./build/retinal_analysis "$@"
