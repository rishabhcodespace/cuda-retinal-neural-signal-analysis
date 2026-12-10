#pragma once

#include "retina/types.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace retina {

std::vector<float> read_signal_csv(const std::filesystem::path& path,
                                   std::size_t& num_signals,
                                   std::size_t& samples_per_signal);

void write_matrix_csv(const std::filesystem::path& path,
                      const std::vector<float>& values,
                      std::size_t rows,
                      std::size_t columns);
void write_features_csv(const std::filesystem::path& path,
                        const std::vector<SignalFeatures>& features,
                        const std::string& data_origin);
void write_spectrum_csv(const std::filesystem::path& path,
                        const std::vector<float>& power,
                        std::size_t num_signals,
                        std::size_t samples_per_signal,
                        double sample_rate_hz,
                        const std::string& data_origin);
void write_truth_csv(const std::filesystem::path& path,
                     const std::vector<double>& expected_frequencies_hz);
void write_comparison_csv(const std::filesystem::path& path,
                          const std::vector<ErrorStats>& stats,
                          const std::string& data_origin);

}  // namespace retina
