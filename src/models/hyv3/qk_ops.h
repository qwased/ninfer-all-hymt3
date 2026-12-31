#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::models::hyv3 {

// The per-head D128 RMSNorm of the query and key projections and the full-head split-half RoPE
// that follows them, in one launch. q is BF16 [128,32,tokens,1], k BF16 [128,4,tokens,1], both norm
// weights FP32 [128], positions I32 [tokens] with one axis, and normalized_q/normalized_k the
// projected rows in place of the separate outputs. Every normed row is the BF16 row ops::rmsnorm
// leaves in normalized_q/normalized_k and every rotated row is what a following ops::rope reads
// and writes there, so the three launches collapse without changing a byte. theta is the angle
// table's operand, as it is for ops::rope: the fixed 1e7 table when it holds that value, powf
// otherwise.
void prepare_qk_rows(const Tensor& positions, float epsilon, float theta, const Tensor& q,
                     const Tensor& k, const Tensor& q_norm, const Tensor& k_norm,
                     Tensor& normalized_q, Tensor& normalized_k, cudaStream_t stream);

} // namespace ninfer::models::hyv3