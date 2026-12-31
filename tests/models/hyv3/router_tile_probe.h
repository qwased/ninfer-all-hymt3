#pragma once

#include <cuda_runtime.h>

// Temporary candidate-7 probe (2026-12-29): router tile8 vs tile4 and prefill
// multi-expert/x-reuse variants. Reads the artifact's real router weights; never
// touches product paths. Enabled only by NINFER_HYV3_ROUTER_TILE_PROBE.
int ninfer_router_tile_probe(const float* router, cudaStream_t stream);
