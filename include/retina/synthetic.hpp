#pragma once

#include "retina/types.hpp"

namespace retina {

std::vector<float> make_synthetic_signals(const PipelineConfig& config,
                                          std::vector<double>& expected_dominant_hz);

}  // namespace retina
