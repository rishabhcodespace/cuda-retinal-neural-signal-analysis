#pragma once

#include "retina/types.hpp"

namespace retina {

ReferenceResult run_cpu_reference(const std::vector<float>& input,
                                  const PipelineConfig& config);

}  // namespace retina
