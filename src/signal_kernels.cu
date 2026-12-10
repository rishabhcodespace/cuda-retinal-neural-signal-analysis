#include "retina/gpu_pipeline.hpp"

#include <cuda_runtime.h>
#include <cufft.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace retina {
namespace {

constexpr int kBlockSize = 256;

struct DeviceFeatures {
    float baseline;
    float rms;
    float max_abs;
    float dominant_frequency_hz;
};

[[noreturn]] void throw_cuda(cudaError_t status, const char* expression,
                             const char* file, int line) {
    throw std::runtime_error(std::string("CUDA error at ") + file + ":" +
                             std::to_string(line) + " while calling " + expression +
                             ": " + cudaGetErrorString(status));
}

[[noreturn]] void throw_cufft(cufftResult status, const char* expression,
                              const char* file, int line) {
    throw std::runtime_error(std::string("cuFFT error at ") + file + ":" +
                             std::to_string(line) + " while calling " + expression +
                             ": status " + std::to_string(static_cast<int>(status)));
}

#define CUDA_CHECK(expression)                                                        \
    do {                                                                              \
        const cudaError_t status_ = (expression);                                     \
        if (status_ != cudaSuccess) throw_cuda(status_, #expression, __FILE__, __LINE__); \
    } while (false)

#define CUFFT_CHECK(expression)                                                        \
    do {                                                                               \
        const cufftResult status_ = (expression);                                      \
        if (status_ != CUFFT_SUCCESS) throw_cufft(status_, #expression, __FILE__, __LINE__); \
    } while (false)

void report_cleanup_error(const char* operation, cudaError_t status) noexcept {
    if (status != cudaSuccess) {
        std::cerr << "cleanup warning: " << operation << " failed: "
                  << cudaGetErrorString(status) << '\n';
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : pointer_(nullptr) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (pointer_ != nullptr) report_cleanup_error("cudaFree", cudaFree(pointer_));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const noexcept { return pointer_; }

private:
    T* pointer_;
};

class CufftPlan {
public:
    CufftPlan(int length, int batch) : plan_(0) {
        CUFFT_CHECK(cufftPlan1d(&plan_, length, CUFFT_R2C, batch));
    }
    ~CufftPlan() {
        if (plan_ != 0) {
            const cufftResult status = cufftDestroy(plan_);
            if (status != CUFFT_SUCCESS) {
                std::cerr << "cleanup warning: cufftDestroy failed with status "
                          << static_cast<int>(status) << '\n';
            }
        }
    }
    CufftPlan(const CufftPlan&) = delete;
    CufftPlan& operator=(const CufftPlan&) = delete;
    cufftHandle get() const noexcept { return plan_; }

private:
    cufftHandle plan_;
};

class CudaEvent {
public:
    CudaEvent() : event_(nullptr) { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() {
        if (event_ != nullptr) report_cleanup_error("cudaEventDestroy", cudaEventDestroy(event_));
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_;
};

__global__ void baseline_correct_kernel(float* signals, float* baselines,
                                        int samples, int baseline_samples) {
    const int signal = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = signal * samples;
    __shared__ float partial[kBlockSize];

    float sum = 0.0f;
    for (int i = tid; i < baseline_samples; i += blockDim.x) sum += signals[row + i];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }

    const float baseline = partial[0] / static_cast<float>(baseline_samples);
    if (tid == 0) baselines[signal] = baseline;
    for (int i = tid; i < samples; i += blockDim.x) signals[row + i] -= baseline;
}

__global__ void moving_average_kernel(const float* input, float* output,
                                      int num_signals, int samples, int window) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = num_signals * samples;
    if (index >= total) return;

    const int sample = index % samples;
    const int radius = window / 2;
    const int first = sample > radius ? sample - radius : 0;
    const int last = (radius >= samples - 1 - sample) ? samples - 1 : sample + radius;
    float sum = 0.0f;
    for (int i = first; i <= last; ++i) sum += input[index - sample + i];
    output[index] = sum / static_cast<float>(last - first + 1);
}

__global__ void normalized_power_kernel(const cufftComplex* transformed,
                                        float* power, int num_signals,
                                        int samples, int bins) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = num_signals * bins;
    if (index >= total) return;
    const int bin = index % bins;
    const bool nyquist = ((samples % 2) == 0) && (bin == samples / 2);
    const float factor = (bin == 0 || nyquist) ? 1.0f : 2.0f;
    const cufftComplex value = transformed[index];
    const float magnitude_squared = value.x * value.x + value.y * value.y;
    const float scale = 1.0f / (static_cast<float>(samples) * static_cast<float>(samples));
    power[index] = magnitude_squared * scale * factor;
}

__global__ void feature_kernel(const float* signals, const float* baselines,
                               const float* power, DeviceFeatures* features,
                               int num_signals, int samples, int bins,
                               float sample_rate_hz) {
    const int signal = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = signal * samples;
    __shared__ float sum_squares[kBlockSize];
    __shared__ float maximum[kBlockSize];

    float sum = 0.0f;
    float local_max = 0.0f;
    for (int i = tid; i < samples; i += blockDim.x) {
        const float value = signals[row + i];
        sum += value * value;
        const float absolute_value = fabsf(value);
        if (absolute_value > local_max) local_max = absolute_value;
    }
    sum_squares[tid] = sum;
    maximum[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sum_squares[tid] += sum_squares[tid + stride];
            if (maximum[tid + stride] > maximum[tid]) maximum[tid] = maximum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float best_power = -1.0f;
        int best_bin = 1;
        for (int bin = 1; bin < bins; ++bin) {
            const float candidate = power[signal * bins + bin];
            if (candidate > best_power) {
                best_power = candidate;
                best_bin = bin;
            }
        }
        features[signal] = {baselines[signal], sqrtf(sum_squares[0] / samples),
                            maximum[0], static_cast<float>(best_bin) * sample_rate_hz / samples};
    }
}

}  // namespace

GpuResult run_gpu_pipeline(const std::vector<float>& input,
                           const PipelineConfig& config) {
    using Clock = std::chrono::steady_clock;
    const auto wall_start = Clock::now();

    CUDA_CHECK(cudaSetDevice(config.device_id));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, config.device_id));

    const std::size_t n = config.samples_per_signal;
    const std::size_t signals = config.num_signals;
    const std::size_t total = signals * n;
    const std::size_t bins = n / 2 + 1;
    const int int_samples = static_cast<int>(n);
    const int int_signals = static_cast<int>(signals);
    const int int_bins = static_cast<int>(bins);

    DeviceBuffer<float> d_signals(total);
    DeviceBuffer<float> d_baselines(signals);
    DeviceBuffer<float> d_processed(total);
    DeviceBuffer<cufftComplex> d_transformed(signals * bins);
    DeviceBuffer<float> d_power(signals * bins);
    DeviceBuffer<DeviceFeatures> d_features(signals);
    CufftPlan plan(int_samples, int_signals);
    CudaEvent start_event;
    CudaEvent stop_event;

    std::vector<float> processed(total);
    std::vector<float> baselines(signals);
    std::vector<float> power(signals * bins);
    std::vector<DeviceFeatures> device_features(signals);

    CUDA_CHECK(cudaEventRecord(start_event.get(), 0));
    CUDA_CHECK(cudaMemcpyAsync(d_signals.get(), input.data(), total * sizeof(float),
                               cudaMemcpyHostToDevice, 0));

    baseline_correct_kernel<<<static_cast<unsigned int>(signals), kBlockSize>>>(
        d_signals.get(), d_baselines.get(), int_samples,
        static_cast<int>(config.baseline_samples));
    CUDA_CHECK(cudaGetLastError());

    const std::size_t total_uints = total;
    const unsigned int smoothing_blocks = static_cast<unsigned int>(
        (total_uints + kBlockSize - 1) / kBlockSize);
    moving_average_kernel<<<smoothing_blocks, kBlockSize>>>(
        d_signals.get(), d_processed.get(), int_signals, int_samples, config.smoothing_window);
    CUDA_CHECK(cudaGetLastError());

    CUFFT_CHECK(cufftExecR2C(plan.get(), d_processed.get(), d_transformed.get()));
    normalized_power_kernel<<<static_cast<unsigned int>(
                                  (signals * bins + kBlockSize - 1) / kBlockSize),
                              kBlockSize>>>(d_transformed.get(), d_power.get(),
                                            int_signals, int_samples, int_bins);
    CUDA_CHECK(cudaGetLastError());

    feature_kernel<<<static_cast<unsigned int>(signals), kBlockSize>>>(
        d_processed.get(), d_baselines.get(), d_power.get(), d_features.get(),
        int_signals, int_samples, int_bins, static_cast<float>(config.sample_rate_hz));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(processed.data(), d_processed.get(), total * sizeof(float),
                               cudaMemcpyDeviceToHost, 0));
    CUDA_CHECK(cudaMemcpyAsync(baselines.data(), d_baselines.get(), signals * sizeof(float),
                               cudaMemcpyDeviceToHost, 0));
    CUDA_CHECK(cudaMemcpyAsync(power.data(), d_power.get(), signals * bins * sizeof(float),
                               cudaMemcpyDeviceToHost, 0));
    CUDA_CHECK(cudaMemcpyAsync(device_features.data(), d_features.get(),
                               signals * sizeof(DeviceFeatures), cudaMemcpyDeviceToHost, 0));
    CUDA_CHECK(cudaEventRecord(stop_event.get(), 0));
    CUDA_CHECK(cudaEventSynchronize(stop_event.get()));
    CUDA_CHECK(cudaDeviceSynchronize());

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_event.get(), stop_event.get()));

    GpuResult result;
    result.processed = std::move(processed);
    result.power_spectrum = std::move(power);
    result.features.resize(signals);
    for (std::size_t i = 0; i < signals; ++i) {
        result.features[i] = {device_features[i].baseline,
                              device_features[i].rms,
                              device_features[i].max_abs,
                              device_features[i].dominant_frequency_hz};
    }
    result.cuda_event_ms = elapsed_ms;
    result.device_name = properties.name;
    result.device_id = config.device_id;
    result.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count();
    return result;
}

}  // namespace retina
