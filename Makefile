NVCC ?= nvcc

ifeq ($(OS),Windows_NT)
  MKDIR_BUILD = if not exist build mkdir build
  REMOVE_BUILD = if exist build rmdir /s /q build
  REMOVE_RUN = if exist artifacts\full_run rmdir /s /q artifacts\full_run
  CUDA_TARGET = build/retinal_analysis.exe
  RUN_BINARY = build/retinal_analysis.exe
  PYTHON ?= python
  NVCCFLAGS ?= -std=c++17 -O3 -lineinfo -Iinclude -Xcompiler=/W4
else
  MKDIR_BUILD = mkdir -p build
  REMOVE_BUILD = rm -rf build
  REMOVE_RUN = rm -rf artifacts/full_run
  CUDA_TARGET = build/retinal_analysis
  RUN_BINARY = ./build/retinal_analysis
  PYTHON ?= python3
  NVCCFLAGS ?= -std=c++17 -O3 -lineinfo -Iinclude -Xcompiler=-Wall,-Wextra
endif

CUDA_SOURCES = src/main.cpp src/csv_io.cpp src/cpu_reference.cpp src/synthetic.cpp src/signal_kernels.cu
.PHONY: all build run test host-preview clean

all: build

build: $(CUDA_TARGET)

$(CUDA_TARGET): $(CUDA_SOURCES) include/retina/types.hpp include/retina/cpu_reference.hpp include/retina/csv_io.hpp include/retina/gpu_pipeline.hpp include/retina/synthetic.hpp
	@$(MKDIR_BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_SOURCES) -lcufft -o $@

run: build
	$(RUN_BINARY) --generate-synthetic --output-dir artifacts/full_run --num-signals 256 --samples-per-signal 4096 --sample-rate 1000 --baseline-samples 64 --smoothing-window 9 --seed 42 --device 0 --benchmark

test: build
	$(PYTHON) tests/run_smoke_tests.py --binary $(RUN_BINARY)

host-preview:
	$(PYTHON) scripts/create_cpu_reference_evidence.py --output-dir artifacts/evidence/examples/full_cpu_reference

clean:
	-$(REMOVE_BUILD)
	-$(REMOVE_RUN)
