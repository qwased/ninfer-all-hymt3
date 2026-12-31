#pragma once

// N1 BF16 row-reuse coverage probe for HYV3. Enabled only by
// NINFER_HYV3_BF16_ROWS_PROBE; leaves product dispatch and profiles untouched.

#include <cuda_runtime.h>

namespace ninfer::models::hyv3 {
struct Parameters;
}

int ninfer_bf16_rows_probe(const ninfer::models::hyv3::Parameters& parameters,
                           cudaStream_t stream);
