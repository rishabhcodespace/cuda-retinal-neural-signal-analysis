#include "retina/csv_io.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace retina {
namespace {

std::string trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::ofstream open_output(const std::filesystem::path& path) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    if (!out) {
        throw std::runtime_error("cannot open output file: " + path.string());
    }
    out << std::setprecision(9);
    return out;
}

}  // namespace

std::vector<float> read_signal_csv(const std::filesystem::path& path,
                                   std::size_t& num_signals,
                                   std::size_t& samples_per_signal) {
    std::ifstream in(path);
    in.imbue(std::locale::classic());
    if (!in) {
        throw std::runtime_error("cannot open input CSV: " + path.string());
    }

    std::vector<float> values;
    std::string line;
    std::size_t line_number = 0;
    num_signals = 0;
    samples_per_signal = 0;
    while (std::getline(in, line)) {
        ++line_number;
        if (trim(line).empty()) {
            throw std::runtime_error("CSV line " + std::to_string(line_number) +
                                     " is empty; each row must contain samples");
        }

        std::size_t row_columns = 0;
        std::size_t start = 0;
        while (true) {
            const auto comma = line.find(',', start);
            const auto end = comma == std::string::npos ? line.size() : comma;
            const std::string token = trim(line.substr(start, end - start));
            if (token.empty()) {
                throw std::runtime_error("CSV line " + std::to_string(line_number) +
                                         ", column " + std::to_string(row_columns + 1) +
                                         " is empty");
            }

            std::size_t consumed = 0;
            double parsed = 0.0;
            try {
                parsed = std::stod(token, &consumed);
            } catch (const std::exception&) {
                throw std::runtime_error("malformed number at CSV line " +
                                         std::to_string(line_number) + ", column " +
                                         std::to_string(row_columns + 1) + ": '" + token + "'");
            }
            if (consumed != token.size() || !std::isfinite(parsed)) {
                throw std::runtime_error("invalid finite number at CSV line " +
                                         std::to_string(line_number) + ", column " +
                                         std::to_string(row_columns + 1) + ": '" + token + "'");
            }
            if (std::abs(parsed) > static_cast<double>(std::numeric_limits<float>::max())) {
                throw std::runtime_error("number is outside float range at CSV line " +
                                         std::to_string(line_number) + ", column " +
                                         std::to_string(row_columns + 1));
            }
            values.push_back(static_cast<float>(parsed));
            ++row_columns;
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }

        if (num_signals == 0) {
            samples_per_signal = row_columns;
        } else if (row_columns != samples_per_signal) {
            throw std::runtime_error("inconsistent row length at CSV line " +
                                     std::to_string(line_number) + ": expected " +
                                     std::to_string(samples_per_signal) + " samples, found " +
                                     std::to_string(row_columns));
        }
        ++num_signals;
    }

    if (in.bad()) {
        throw std::runtime_error("I/O error while reading input CSV: " + path.string());
    }
    if (num_signals == 0 || samples_per_signal == 0) {
        throw std::runtime_error("input CSV contains no signal samples: " + path.string());
    }
    return values;
}

void write_matrix_csv(const std::filesystem::path& path,
                      const std::vector<float>& values,
                      std::size_t rows,
                      std::size_t columns) {
    if (values.size() != rows * columns) {
        throw std::runtime_error("matrix shape does not match output values");
    }
    auto out = open_output(path);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            if (column != 0) out << ',';
            out << values[row * columns + column];
        }
        out << '\n';
    }
    if (!out) throw std::runtime_error("failed writing output file: " + path.string());
}

void write_features_csv(const std::filesystem::path& path,
                        const std::vector<SignalFeatures>& features,
                        const std::string& data_origin) {
    auto out = open_output(path);
    out << "data_origin,signal_id,baseline_estimate,rms_amplitude,max_abs_amplitude,dominant_frequency_hz\n";
    for (std::size_t i = 0; i < features.size(); ++i) {
        const auto& f = features[i];
        out << data_origin << ',' << i << ',' << f.baseline_estimate << ',' << f.rms_amplitude
            << ',' << f.max_abs_amplitude << ',' << f.dominant_frequency_hz << '\n';
    }
    if (!out) throw std::runtime_error("failed writing output file: " + path.string());
}

void write_spectrum_csv(const std::filesystem::path& path,
                        const std::vector<float>& power,
                        std::size_t num_signals,
                        std::size_t samples_per_signal,
                        double sample_rate_hz,
                        const std::string& data_origin) {
    const std::size_t bins = samples_per_signal / 2 + 1;
    if (power.size() != num_signals * bins) {
        throw std::runtime_error("spectrum shape does not match output values");
    }
    auto out = open_output(path);
    out << "data_origin,signal_id,bin_index,frequency_hz,normalized_power\n";
    for (std::size_t signal = 0; signal < num_signals; ++signal) {
        for (std::size_t bin = 0; bin < bins; ++bin) {
            out << data_origin << ',' << signal << ',' << bin << ','
                << (static_cast<double>(bin) * sample_rate_hz / samples_per_signal) << ','
                << power[signal * bins + bin] << '\n';
        }
    }
    if (!out) throw std::runtime_error("failed writing output file: " + path.string());
}

void write_truth_csv(const std::filesystem::path& path,
                     const std::vector<double>& expected_frequencies_hz) {
    auto out = open_output(path);
    out << "data_origin,signal_id,expected_dominant_frequency_hz\n";
    for (std::size_t i = 0; i < expected_frequencies_hz.size(); ++i) {
        out << "synthetic," << i << ',' << expected_frequencies_hz[i] << '\n';
    }
    if (!out) throw std::runtime_error("failed writing output file: " + path.string());
}

void write_comparison_csv(const std::filesystem::path& path,
                          const std::vector<ErrorStats>& stats,
                          const std::string& data_origin) {
    auto out = open_output(path);
    out << "data_origin,field,max_absolute_error,max_relative_error,absolute_tolerance,relative_tolerance,status\n";
    for (const auto& item : stats) {
        out << data_origin << ',' << item.field << ',' << item.max_absolute_error << ',' << item.max_relative_error << ','
            << item.absolute_tolerance << ',' << item.relative_tolerance << ','
            << (item.passed ? "PASS" : "FAIL") << '\n';
    }
    if (!out) throw std::runtime_error("failed writing output file: " + path.string());
}

}  // namespace retina
