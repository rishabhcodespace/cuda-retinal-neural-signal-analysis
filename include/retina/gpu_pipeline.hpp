#pragma once

#include "retina/types.hpp"

namespace retina {

GpuResult run_gpu_pipeline(const std::vector<float>& input,
                           const PipelineConfig& config);

}  // namespace retina
