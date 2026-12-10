#include "retina/cpu_reference.hpp"
#include "retina/csv_io.hpp"
#include "retina/gpu_pipeline.hpp"
#include "retina/synthetic.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Arguments {
    retina::PipelineConfig config;
    std::filesystem::path input_path;
    std::filesystem::path output_dir = "run_output";
    bool generate_synthetic = false;
    bool benchmark = false;
    bool help = false;
    bool num_signals_set = false;
    bool samples_set = false;
    bool seed_set = false;
};

void print_help(std::ostream& out) {
    out << "CUDA-Accelerated Batch Analysis of Retinal Neural Signals\n\n"
        << "Usage:\n"
        << "  retinal_analysis --generate-synthetic [options]\n"
        << "  retinal_analysis --input FILE.csv [options]\n\n"
        << "Options:\n"
        << "  --input PATH               Numeric CSV; one signal per row, one sample per column\n"
        << "  --output-dir PATH          Destination for run outputs (default: run_output)\n"
        << "  --generate-synthetic       Generate deterministic synthetic signals\n"
        << "  --num-signals N            Number of signals (default: 256)\n"
        << "  --samples-per-signal N     Samples per signal (default: 4096)\n"
        << "  --sample-rate HZ           Sampling rate in Hz (default: 1000)\n"
        << "  --baseline-samples N       Initial samples used for baseline mean (default: 64)\n"
        << "  --smoothing-window N       Positive odd moving-average width (default: 9)\n"
        << "  --device ID                CUDA device ID (default: 0)\n"
        << "  --seed N                   Synthetic generator seed (default: 42)\n"
        << "  --benchmark                Measure a warm-up plus three CPU/GPU repetitions\n"
        << "  --help                     Show this help\n\n"
        << "Input values must be finite numbers. Rows must have identical lengths.\n";
}

std::string require_value(int& index, int argc, char** argv, const std::string& option) {
    if (index + 1 >= argc) throw std::runtime_error("missing value for " + option);
    return argv[++index];
}

std::size_t parse_size(const std::string& value, const std::string& option, bool allow_zero = false) {
    if (value.empty() || value.front() == '-') throw std::runtime_error("invalid value for " + option + ": " + value);
    std::size_t consumed = 0;
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(value, &consumed, 10);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid integer for " + option + ": " + value);
    }
    if (consumed != value.size() || (!allow_zero && parsed == 0) ||
        parsed > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("out-of-range value for " + option + ": " + value);
    }
    return static_cast<std::size_t>(parsed);
}

int parse_int(const std::string& value, const std::string& option, bool allow_zero = false) {
    std::size_t consumed = 0;
    long long parsed = 0;
    try {
        parsed = std::stoll(value, &consumed, 10);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid integer for " + option + ": " + value);
    }
    if (consumed != value.size() || parsed < (allow_zero ? 0 : 1) ||
        parsed > std::numeric_limits<int>::max()) {
        throw std::runtime_error("out-of-range value for " + option + ": " + value);
    }
    return static_cast<int>(parsed);
}

double parse_positive_double(const std::string& value, const std::string& option) {
    std::size_t consumed = 0;
    double parsed = 0.0;
    try {
        parsed = std::stod(value, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid number for " + option + ": " + value);
    }
    if (consumed != value.size() || !std::isfinite(parsed) || parsed <= 0.0 ||
        parsed > std::numeric_limits<float>::max()) {
        throw std::runtime_error("out-of-range value for " + option + ": " + value);
    }
    return parsed;
}

Arguments parse_arguments(int argc, char** argv) {
    Arguments args;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--help" || option == "-h") {
            args.help = true;
        } else if (option == "--input") {
            args.input_path = require_value(i, argc, argv, option);
        } else if (option == "--output-dir") {
            args.output_dir = require_value(i, argc, argv, option);
        } else if (option == "--generate-synthetic") {
            args.generate_synthetic = true;
        } else if (option == "--num-signals") {
            args.config.num_signals = parse_size(require_value(i, argc, argv, option), option);
            args.num_signals_set = true;
        } else if (option == "--samples-per-signal") {
            args.config.samples_per_signal = parse_size(require_value(i, argc, argv, option), option);
            args.samples_set = true;
        } else if (option == "--sample-rate") {
            args.config.sample_rate_hz = parse_positive_double(require_value(i, argc, argv, option), option);
        } else if (option == "--baseline-samples") {
            args.config.baseline_samples = parse_size(require_value(i, argc, argv, option), option);
        } else if (option == "--smoothing-window") {
            args.config.smoothing_window = parse_int(require_value(i, argc, argv, option), option);
        } else if (option == "--device") {
            args.config.device_id = parse_int(require_value(i, argc, argv, option), option, true);
        } else if (option == "--seed") {
            args.config.seed = parse_size(require_value(i, argc, argv, option), option, true);
            args.seed_set = true;
        } else if (option == "--benchmark") {
            args.benchmark = true;
        } else {
            throw std::runtime_error("unknown option: " + option + " (use --help)");
        }
    }
    return args;
}

void validate_config(const Arguments& args) {
    const auto& config = args.config;
    if (config.num_signals == 0 || config.samples_per_signal < 2) {
        throw std::runtime_error("num-signals must be positive and samples-per-signal must be at least 2");
    }
    if (config.num_signals > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        config.samples_per_signal > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        config.num_signals > static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                                 config.samples_per_signal) {
        throw std::runtime_error("configured tensor is too large for CUDA kernel indexing");
    }
    if (config.baseline_samples == 0 || config.baseline_samples > config.samples_per_signal) {
        throw std::runtime_error("baseline-samples must be in [1, samples-per-signal]");
    }
    if (config.smoothing_window <= 0 || config.smoothing_window % 2 == 0) {
        throw std::runtime_error("smoothing-window must be a positive odd integer");
    }
    if (!std::isfinite(config.sample_rate_hz) || config.sample_rate_hz <= 0.0) {
        throw std::runtime_error("sample-rate must be a finite positive value");
    }
    if (args.generate_synthetic && config.samples_per_signal < 16) {
        throw std::runtime_error("synthetic generation requires samples-per-signal >= 16");
    }
}

template <typename Reference, typename Actual>
retina::ErrorStats compare_values(const std::string& name,
                                  const std::vector<Reference>& reference,
                                  const std::vector<Actual>& actual,
                                  double absolute_tolerance,
                                  double relative_tolerance) {
    if (reference.size() != actual.size() || reference.empty()) {
        throw std::runtime_error("comparison vector shape mismatch for " + name);
    }
    retina::ErrorStats stats{name, 0.0, 0.0, absolute_tolerance, relative_tolerance, true};
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double expected = static_cast<double>(reference[i]);
        const double observed = static_cast<double>(actual[i]);
        const double absolute = std::abs(expected - observed);
        const double relative = absolute / std::max(std::abs(expected), 1.0e-12);
        stats.max_absolute_error = std::max(stats.max_absolute_error, absolute);
        stats.max_relative_error = std::max(stats.max_relative_error, relative);
        if (!std::isfinite(expected) || !std::isfinite(observed) ||
            absolute > absolute_tolerance + relative_tolerance * std::abs(expected)) {
            stats.passed = false;
        }
    }
    return stats;
}

template <typename Getter>
std::vector<double> feature_values(const std::vector<retina::SignalFeatures>& features,
                                   Getter getter) {
    std::vector<double> values;
    values.reserve(features.size());
    for (const auto& item : features) values.push_back(getter(item));
    return values;
}

std::vector<retina::ErrorStats> compare_results(const retina::ReferenceResult& reference,
                                               const retina::GpuResult& gpu,
                                               const retina::PipelineConfig& config) {
    std::vector<retina::ErrorStats> stats;
    stats.push_back(compare_values("processed_samples", reference.processed, gpu.processed, 1.0e-4, 5.0e-4));
    stats.push_back(compare_values("power_spectrum", reference.power_spectrum, gpu.power_spectrum, 2.0e-6, 1.0e-3));
    stats.push_back(compare_values("baseline_estimate",
                                   feature_values(reference.features, [](const auto& f) { return f.baseline_estimate; }),
                                   feature_values(gpu.features, [](const auto& f) { return f.baseline_estimate; }),
                                   1.0e-5, 1.0e-5));
    stats.push_back(compare_values("rms_amplitude",
                                   feature_values(reference.features, [](const auto& f) { return f.rms_amplitude; }),
                                   feature_values(gpu.features, [](const auto& f) { return f.rms_amplitude; }),
                                   1.0e-5, 1.0e-4));
    stats.push_back(compare_values("maximum_absolute_amplitude",
                                   feature_values(reference.features, [](const auto& f) { return f.max_abs_amplitude; }),
                                   feature_values(gpu.features, [](const auto& f) { return f.max_abs_amplitude; }),
                                   1.0e-5, 1.0e-4));
    const double bin_width = config.sample_rate_hz / static_cast<double>(config.samples_per_signal);
    stats.push_back(compare_values("dominant_frequency_hz",
                                   feature_values(reference.features, [](const auto& f) { return f.dominant_frequency_hz; }),
                                   feature_values(gpu.features, [](const auto& f) { return f.dominant_frequency_hz; }),
                                   std::max(bin_width * 1.0e-4, config.sample_rate_hz * 1.0e-6), 0.0));
    return stats;
}

std::vector<retina::ErrorStats> verify_known_frequencies(
    const std::vector<double>& expected,
    const std::vector<retina::SignalFeatures>& actual,
    double sample_rate_hz) {
    std::vector<double> observed;
    observed.reserve(actual.size());
    for (const auto& feature : actual) observed.push_back(feature.dominant_frequency_hz);
    return {compare_values("synthetic_known_dominant_frequency_hz", expected, observed,
                           std::max(1.0e-5, sample_rate_hz * 1.0e-6), 0.0)};
}

void write_config_json(const std::filesystem::path& path, const retina::PipelineConfig& config,
                       const std::string& origin) {
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out << std::setprecision(12)
        << "{\n  \"data_origin\": \"" << origin << "\",\n"
        << "  \"num_signals\": " << config.num_signals << ",\n"
        << "  \"samples_per_signal\": " << config.samples_per_signal << ",\n"
        << "  \"sample_rate_hz\": " << config.sample_rate_hz << ",\n"
        << "  \"amplitude_units\": \""
        << (origin == "synthetic" ? "arbitrary units" : "unspecified input units") << "\",\n"
        << "  \"baseline_samples\": " << config.baseline_samples << ",\n"
        << "  \"smoothing_window\": " << config.smoothing_window << ",\n"
        << "  \"device_id\": " << config.device_id << ",\n"
        << "  \"seed\": " << config.seed << "\n}\n";
    if (!out) throw std::runtime_error("failed writing dataset configuration: " + path.string());
}

struct TimingSummary {
    std::string name;
    double mean = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    std::size_t samples = 0;
};

TimingSummary summarize_timings(const std::string& name, std::vector<double> samples) {
    if (samples.empty()) throw std::runtime_error("cannot summarize an empty timing series");
    TimingSummary summary;
    summary.name = name;
    summary.samples = samples.size();
    summary.mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    const auto bounds = std::minmax_element(samples.begin(), samples.end());
    summary.minimum = *bounds.first;
    summary.maximum = *bounds.second;
    return summary;
}

void write_benchmark_csv(const std::filesystem::path& path,
                         const std::vector<TimingSummary>& timings,
                         bool benchmark_mode,
                         const std::string& data_origin) {
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out << std::setprecision(9)
        << "data_origin,measurement,mean_ms,min_ms,max_ms,samples,mode,status\n";
    for (const auto& row : timings) {
        out << data_origin << ',' << row.name << ',' << row.mean << ',' << row.minimum << ',' << row.maximum << ','
            << row.samples << ',' << (benchmark_mode ? "benchmark" : "single_run") << ",MEASURED\n";
    }
    if (!out) throw std::runtime_error("failed writing benchmark CSV: " + path.string());
}

void write_summary(const std::filesystem::path& path, const Arguments& args,
                   const retina::GpuResult& gpu, const std::vector<retina::ErrorStats>& comparisons,
                   const std::vector<retina::ErrorStats>& known_frequency_stats,
                   const std::vector<TimingSummary>& timings, const std::string& origin) {
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out << std::setprecision(9)
        << "CUDA-Accelerated Batch Analysis of Retinal Neural Signals\n"
        << "execution_status=CUDA pipeline executed\n"
        << "data_origin=" << origin << "\n"
        << "num_signals=" << args.config.num_signals << "\n"
        << "samples_per_signal=" << args.config.samples_per_signal << "\n"
        << "sample_rate_hz=" << args.config.sample_rate_hz << "\n"
        << "amplitude_units=" << (origin == "synthetic" ? "arbitrary units" : "unspecified input units") << "\n"
        << "baseline_samples=" << args.config.baseline_samples << "\n"
        << "smoothing_window=" << args.config.smoothing_window << "\n"
        << "device_id=" << gpu.device_id << "\n"
        << "device_name=" << gpu.device_name << "\n"
        << "dominant_frequency_excludes_dc=true\n"
        << "cpu_gpu_comparison=";
    bool comparison_passed = true;
    for (const auto& item : comparisons) comparison_passed = comparison_passed && item.passed;
    out << (comparison_passed ? "PASS" : "FAIL") << "\n";
    if (!known_frequency_stats.empty()) {
        out << "synthetic_known_frequency_verification="
            << (known_frequency_stats.front().passed ? "PASS" : "FAIL") << "\n";
    } else {
        out << "synthetic_known_frequency_verification=NOT_APPLICABLE (provided input)\n";
    }
    for (const auto& item : comparisons) {
        out << "comparison." << item.field << ".max_absolute_error=" << item.max_absolute_error << "\n"
            << "comparison." << item.field << ".max_relative_error=" << item.max_relative_error << "\n"
            << "comparison." << item.field << ".status=" << (item.passed ? "PASS" : "FAIL") << "\n";
    }
    for (const auto& row : timings) {
        out << "timing." << row.name << ".mean_ms=" << row.mean << "\n"
            << "timing." << row.name << ".samples=" << row.samples << "\n";
    }
    out << "notes=Only measured CPU/GPU timings are recorded; no unmeasured speedup is claimed.\n"
        << "power_spectrum_normalization=one-sided power, |X[k]|^2/N^2, doubled except DC and Nyquist\n"
        << "frequency_bin_mapping=frequency_hz = bin_index * sample_rate_hz / samples_per_signal\n";
    if (!out) throw std::runtime_error("failed writing execution summary: " + path.string());
}

void require_finite_outputs(const retina::GpuResult& gpu) {
    for (std::size_t i = 0; i < gpu.processed.size(); ++i) {
        if (!std::isfinite(gpu.processed[i])) throw std::runtime_error("GPU produced a non-finite processed sample");
    }
    for (const auto& value : gpu.features) {
        if (!std::isfinite(value.baseline_estimate) || !std::isfinite(value.rms_amplitude) ||
            !std::isfinite(value.max_abs_amplitude) || !std::isfinite(value.dominant_frequency_hz)) {
            throw std::runtime_error("GPU produced a non-finite feature value");
        }
    }
    for (const auto value : gpu.power_spectrum) {
        if (!std::isfinite(value)) throw std::runtime_error("GPU produced a non-finite power value");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Arguments args = parse_arguments(argc, argv);
        if (args.help) {
            print_help(std::cout);
            return 0;
        }
        if (args.generate_synthetic == !args.input_path.empty()) {
            throw std::runtime_error("choose exactly one of --generate-synthetic or --input");
        }
        if (args.seed_set && !args.generate_synthetic) {
            throw std::runtime_error("--seed can only be used with --generate-synthetic");
        }

        std::vector<float> input;
        std::vector<double> expected_frequencies;
        if (args.generate_synthetic) {
            validate_config(args);
            input = retina::make_synthetic_signals(args.config, expected_frequencies);
        } else {
            std::size_t file_signals = 0;
            std::size_t file_samples = 0;
            input = retina::read_signal_csv(args.input_path, file_signals, file_samples);
            if (args.num_signals_set && args.config.num_signals != file_signals) {
                throw std::runtime_error("--num-signals does not match input CSV row count");
            }
            if (args.samples_set && args.config.samples_per_signal != file_samples) {
                throw std::runtime_error("--samples-per-signal does not match input CSV column count");
            }
            args.config.num_signals = file_signals;
            args.config.samples_per_signal = file_samples;
            validate_config(args);
        }

        std::filesystem::create_directories(args.output_dir);
        const std::string origin = args.generate_synthetic ? "synthetic" : "provided_input";
        if (args.generate_synthetic) {
            retina::write_matrix_csv(args.output_dir / "synthetic_input.csv", input,
                                     args.config.num_signals, args.config.samples_per_signal);
            retina::write_truth_csv(args.output_dir / "synthetic_truth.csv", expected_frequencies);
        }
        write_config_json(args.output_dir / "dataset_config.json", args.config, origin);

        const retina::ReferenceResult reference = retina::run_cpu_reference(input, args.config);
        const retina::GpuResult gpu = retina::run_gpu_pipeline(input, args.config);
        require_finite_outputs(gpu);

        std::vector<retina::ErrorStats> comparisons = compare_results(reference, gpu, args.config);
        std::vector<retina::ErrorStats> known_frequency_stats;
        if (args.generate_synthetic) {
            known_frequency_stats = verify_known_frequencies(expected_frequencies, gpu.features,
                                                             args.config.sample_rate_hz);
        }

        std::vector<double> cpu_times;
        std::vector<double> gpu_times;
        std::vector<double> event_times;
        const std::size_t measured_repeats = args.benchmark ? 3 : 1;
        if (!args.benchmark) {
            cpu_times.push_back(reference.wall_ms);
            gpu_times.push_back(gpu.wall_ms);
            event_times.push_back(gpu.cuda_event_ms);
        } else {
            // The first CPU/GPU results above act as warm-up executions. These three
            // subsequent complete pipeline invocations are the reported measurements.
            (void)retina::run_cpu_reference(input, args.config);
            (void)retina::run_gpu_pipeline(input, args.config);
            for (std::size_t i = 0; i < measured_repeats; ++i) {
                cpu_times.push_back(retina::run_cpu_reference(input, args.config).wall_ms);
                const auto repeated_gpu = retina::run_gpu_pipeline(input, args.config);
                gpu_times.push_back(repeated_gpu.wall_ms);
                event_times.push_back(repeated_gpu.cuda_event_ms);
            }
        }

        const std::vector<TimingSummary> timings = {
            summarize_timings("cpu_reference_end_to_end", cpu_times),
            summarize_timings("gpu_end_to_end", gpu_times),
            summarize_timings("gpu_cuda_event", event_times),
        };

        retina::write_matrix_csv(args.output_dir / "processed_signals.csv", gpu.processed,
                                 args.config.num_signals, args.config.samples_per_signal);
        retina::write_features_csv(args.output_dir / "signal_features.csv", gpu.features, origin);
        retina::write_spectrum_csv(args.output_dir / "power_spectrum.csv", gpu.power_spectrum,
                                   args.config.num_signals, args.config.samples_per_signal,
                                   args.config.sample_rate_hz, origin);
        retina::write_comparison_csv(args.output_dir / "comparison.csv", comparisons, origin);
        write_benchmark_csv(args.output_dir / "benchmark.csv", timings, args.benchmark, origin);
        write_summary(args.output_dir / "execution_summary.txt", args, gpu, comparisons,
                      known_frequency_stats, timings, origin);

        bool passed = true;
        for (const auto& item : comparisons) passed = passed && item.passed;
        for (const auto& item : known_frequency_stats) passed = passed && item.passed;
        std::cout << "data_origin=" << origin << "\n"
                  << "signals=" << args.config.num_signals << " samples_per_signal="
                  << args.config.samples_per_signal << "\n"
                  << "device=" << gpu.device_name << " (id " << gpu.device_id << ")\n"
                  << "cpu_gpu_comparison=" << (passed ? "PASS" : "FAIL") << "\n"
                  << "outputs=" << std::filesystem::absolute(args.output_dir).string() << "\n";
        return passed ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\nUse --help for usage.\n";
        return 1;
    }
}
