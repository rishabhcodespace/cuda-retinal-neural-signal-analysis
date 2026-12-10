#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace retina {

struct PipelineConfig {
    std::size_t num_signals = 256;
    std::size_t samples_per_signal = 4096;
    double sample_rate_hz = 1000.0;
    std::size_t baseline_samples = 64;
    int smoothing_window = 9;
    int device_id = 0;
    std::uint64_t seed = 42;
};

struct SignalFeatures {
    double baseline_estimate = 0.0;
    double rms_amplitude = 0.0;
    double max_abs_amplitude = 0.0;
    double dominant_frequency_hz = 0.0;
};

struct ReferenceResult {
    std::vector<float> processed;
    std::vector<SignalFeatures> features;
    std::vector<float> power_spectrum;
    double wall_ms = 0.0;
};

struct GpuResult {
    std::vector<float> processed;
    std::vector<SignalFeatures> features;
    std::vector<float> power_spectrum;
    double wall_ms = 0.0;
    double cuda_event_ms = 0.0;
    std::string device_name;
    int device_id = 0;
};

struct ErrorStats {
    std::string field;
    double max_absolute_error = 0.0;
    double max_relative_error = 0.0;
    double absolute_tolerance = 0.0;
    double relative_tolerance = 0.0;
    bool passed = false;
};

}  // namespace retina
