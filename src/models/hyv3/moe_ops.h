#pragma once
#include "core/tensor.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <string_view>

namespace ninfer::models::hyv3 {
// The route key and the schedule name the router's kernel dispatch asks the device profile for.
// src/runtime/engine/device_profiles.json names the same key in its compiled table, and
// tests/models/hyv3/test_executor.cpp binds the two: it requires that entry's bands to use these
// constants, then asks device_route_schedule() with them. A renamed key or schedule on either side
// therefore fails that test instead of silently leaving the router on the compiled kernel. The
// binding holds while moe_ops.cu keeps no literal of its own: a literal written back at the
// dispatch agrees with both sides and passes.
inline constexpr std::string_view kRouterRouteKey     = "hyv3_router/bf16/2048x128";
inline constexpr std::string_view kRouterTileSchedule = "tile4";
// logits FP32 [128,tokens], bias FP32 [128], output IDs/weights [8,tokens].
// Rank by sigmoid(logit) + bias, ties to lower IDs. Normalize the unbiased selected
// probabilities and multiply by router_scaling. An all-zero selected row stays zero.
// A decode call (tokens <= 12) with a non-null `routing` (gguf::moe_routing_bytes(128, 8*tokens))
// runs one fused kernel that also groups the pairs by expert, and returns true; that workspace then
// answers gguf::moe_sorted_routes for vector consumers only (matrix tiles are not written).
// Otherwise only the route kernel runs and the caller must
// moe_sort_routes the ids; returns false.
bool route_moe(const Tensor& logits, const Tensor& selection_bias, std::int32_t top_k,
               float router_scaling, Tensor& ids, Tensor& weights, void* routing,
               cudaStream_t stream);
// FP32 router matrix [hidden,experts], BF16 activations [hidden,tokens].
void router_logits(const Tensor& input, const Tensor& router, Tensor& logits, cudaStream_t stream);
// The down product's quantized activation straight from the gate/up matrix product's FP32 rows:
// pair p's gate and up lie 2*width and +width apart (moe_matrix_product writes out[p * rows]).
// One pass (gguf::quantize_moe_glu_activation) produces the bytes of
// gguf::quantize_moe_matrix_activation over a BF16 middle plane, which is never written; the
// gate/up product's rounding to BF16 is applied once per value, before quantization.
// `activation` holds gguf::moe_matrix_activation_bytes(width, pairs).
void expert_middle_activation(ops::gguf::GgmlType down_type, const ops::gguf::MoeRouting& routing,
                              const float* gate_up, std::int32_t width, std::int32_t pairs,
                              void* activation, cudaStream_t stream);
// The exact fixed-point expert sum, shared FP32 output, and BF16 residual.
void ffn_residual(const void* routed_fixed, const Tensor& shared, Tensor& residual,
                  cudaStream_t stream);
} // namespace ninfer::models::hyv3
