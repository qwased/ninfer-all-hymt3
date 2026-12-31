#pragma once

// N2 HYV3 D=2048 plain norm -> GGUF q8_1 fusion probe. Enabled only by
// NINFER_HYV3_NORM_Q8_PROBE; leaves model wiring untouched.

#include <cuda_runtime.h>

int ninfer_norm_q8_probe(const float* norm_weight, float eps, cudaStream_t stream);
