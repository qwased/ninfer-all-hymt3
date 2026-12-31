#pragma once

#include <cuda_runtime.h>

// Temporary candidate-8 probe (2026-12-29): fuses the MoE ffn_residual write with the
// next layer's D=2048 input RMSNorm. Enabled only by NINFER_HYV3_RESIDUAL_RMSNORM_PROBE.
int ninfer_residual_rmsnorm_probe(const float* norm_weight, float eps, cudaStream_t stream);
