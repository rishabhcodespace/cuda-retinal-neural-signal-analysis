#include "retina/cpu_reference.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace retina {
namespace {

void fft_radix2(std::vector<std::complex<double>>& data) {
    const std::size_t n = data.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(data[i], data[j]);
    }

    constexpr double pi = 3.1415926535897932384626433832795;
    for (std::size_t length = 2; length <= n; length <<= 1) {
        const double angle = -2.0 * pi / static_cast<double>(length);
        const std::complex<double> root(std::cos(angle), std::sin(angle));
        for (std::size_t start = 0; start < n; start += length) {
            std::complex<double> factor(1.0, 0.0);
            const std::size_t half = length / 2;
            for (std::size_t offset = 0; offset < half; ++offset) {
                const auto even = data[start + offset];
                const auto odd = data[start + offset + half] * factor;
                data[start + offset] = even + odd;
                data[start + offset + half] = even - odd;
                factor *= root;
            }
        }
        if (length == n) break;  // Avoid shifting the largest supported size past its limit.
    }
}

std::vector<std::complex<double>> transform_real(const float* values, std::size_t n) {
    std::vector<std::complex<double>> spectrum(n);
    if ((n & (n - 1)) == 0) {
        for (std::size_t i = 0; i < n; ++i) spectrum[i] = {values[i], 0.0};
        fft_radix2(spectrum);
        return spectrum;
    }

    // A direct DFT keeps the reference correct for arbitrary lengths. Power-of-two
    // workloads (including both documented runs) use the O(N log N) path above.
    constexpr double pi = 3.1415926535897932384626433832795;
    for (std::size_t k = 0; k < n; ++k) {
        double real = 0.0;
        double imag = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double angle = -2.0 * pi * static_cast<double>(k) * static_cast<double>(i) /
                                 static_cast<double>(n);
            real += static_cast<double>(values[i]) * std::cos(angle);
            imag += static_cast<double>(values[i]) * std::sin(angle);
        }
        spectrum[k] = {real, imag};
    }
    return spectrum;
}

}  // namespace

ReferenceResult run_cpu_reference(const std::vector<float>& input,
                                  const PipelineConfig& config) {
    const auto start = std::chrono::steady_clock::now();
    const std::size_t n = config.samples_per_signal;
    const std::size_t signals = config.num_signals;
    const std::size_t bins = n / 2 + 1;
    if (input.size() != signals * n) {
        throw std::runtime_error("CPU reference input size does not match configured dimensions");
    }

    ReferenceResult result;
    result.processed.resize(input.size());
    result.features.resize(signals);
    result.power_spectrum.resize(signals * bins);
    const int radius = config.smoothing_window / 2;

    for (std::size_t signal = 0; signal < signals; ++signal) {
        const std::size_t offset = signal * n;
        double baseline = 0.0;
        for (std::size_t i = 0; i < config.baseline_samples; ++i) {
            baseline += input[offset + i];
        }
        baseline /= static_cast<double>(config.baseline_samples);

        std::vector<float> corrected(n);
        for (std::size_t i = 0; i < n; ++i) {
            corrected[i] = static_cast<float>(static_cast<double>(input[offset + i]) - baseline);
        }
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t first = i > static_cast<std::size_t>(radius)
                                          ? i - static_cast<std::size_t>(radius)
                                          : 0;
            const std::size_t last = std::min(n - 1, i + static_cast<std::size_t>(radius));
            double sum = 0.0;
            for (std::size_t j = first; j <= last; ++j) sum += corrected[j];
            result.processed[offset + i] = static_cast<float>(sum / static_cast<double>(last - first + 1));
        }

        double squares = 0.0;
        double maximum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double value = result.processed[offset + i];
            squares += value * value;
            maximum = std::max(maximum, std::abs(value));
        }

        const auto transformed = transform_real(result.processed.data() + offset, n);
        double dominant_power = -1.0;
        std::size_t dominant_bin = 1;
        const double n_squared = static_cast<double>(n) * static_cast<double>(n);
        for (std::size_t bin = 0; bin < bins; ++bin) {
            const double magnitude_squared = std::norm(transformed[bin]);
            const bool nyquist = (n % 2 == 0) && (bin == n / 2);
            const double one_sided_scale = (bin == 0 || nyquist) ? 1.0 : 2.0;
            const double normalized_power = magnitude_squared / n_squared * one_sided_scale;
            result.power_spectrum[signal * bins + bin] = static_cast<float>(normalized_power);
            if (bin > 0 && normalized_power > dominant_power) {
                dominant_power = normalized_power;
                dominant_bin = bin;
            }
        }

        result.features[signal] = {
            baseline,
            std::sqrt(squares / static_cast<double>(n)),
            maximum,
            static_cast<double>(dominant_bin) * config.sample_rate_hz / static_cast<double>(n),
        };
    }

    result.wall_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count();
    return result;
}

}  // namespace retina
