#include "retina/synthetic.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace retina {

std::vector<float> make_synthetic_signals(const PipelineConfig& config,
                                          std::vector<double>& expected_dominant_hz) {
    if (config.samples_per_signal < 16) {
        throw std::runtime_error("synthetic generation requires at least 16 samples per signal");
    }
    const std::size_t n = config.samples_per_signal;
    const std::size_t max_bin = n / 2 - 1;
    if (max_bin < 2) {
        throw std::runtime_error("synthetic generation needs at least two non-DC frequency bins");
    }

    constexpr double pi = 3.1415926535897932384626433832795;
    std::mt19937_64 rng(config.seed);
    std::normal_distribution<double> noise(0.0, 0.12);
    std::vector<float> signals(config.num_signals * n);
    expected_dominant_hz.resize(config.num_signals);

    const std::size_t low_band = std::max<std::size_t>(1, max_bin / 8);
    const std::size_t high_shift = std::max<std::size_t>(1, max_bin / 8);
    for (std::size_t signal = 0; signal < config.num_signals; ++signal) {
        const std::size_t bin1 = 1 + (signal * 13) % low_band;
        const std::size_t bin2 = std::min(max_bin, bin1 + high_shift);
        const double phase1 = std::uniform_real_distribution<double>(0.0, 2.0 * pi)(rng);
        const double phase2 = std::uniform_real_distribution<double>(0.0, 2.0 * pi)(rng);
        const double offset = 1.25 + 0.10 * static_cast<double>(signal % 9);
        expected_dominant_hz[signal] = static_cast<double>(bin1) * config.sample_rate_hz / n;

        for (std::size_t sample = 0; sample < n; ++sample) {
            const double position = static_cast<double>(sample);
            const double t = position / static_cast<double>(n);
            const double value = offset + std::sin(2.0 * pi * bin1 * t + phase1) +
                                 0.35 * std::sin(2.0 * pi * bin2 * t + phase2) + noise(rng);
            signals[signal * n + sample] = static_cast<float>(value);
        }
    }
    return signals;
}

}  // namespace retina
