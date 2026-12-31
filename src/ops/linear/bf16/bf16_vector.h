#pragma once

// The GEMV form of the runtime-shape BF16 route (bf16_general.cu) for several products of one
// activation in one launch.

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

// Whether the runtime-shape route runs x [K,T] against `weight` in its GEMV form: T up to 16, K a
// multiple of 8, x and the weight 16-byte aligned.
[[nodiscard]] bool bf16_general_vector(const Tensor& x, const Weight& weight);

// Whether the route runs every width 1..columns of `weight` in that form given an aligned x.
[[nodiscard]] bool bf16_general_vector_columns(const Weight& weight, std::int32_t columns);

// A BF16 weight and the first row it writes in a contiguous BF16 or FP32 output.
struct Bf16VectorProduct {
    const Weight* weight = nullptr;
    Tensor* out          = nullptr;
    std::int32_t row     = 0;
};

// Each launch computes up to four GEMV products of x. The row interval of each output
// receives the bits of the same product in a standalone launch.
void bf16_general_vector_together(const Tensor& x, std::span<const Bf16VectorProduct> products,
                                  cudaStream_t stream);

// Test-visible witness of the row-reuse kernels, counted independently on each thread. A count
// advances only after CUDA accepts that kernel's launch; fallback launches never count. Capturing
// a graph counts its captured launch, while replaying it adds nothing on the host.
enum class Bf16Fp32RowsKernel { Down, Pair, Bf16Down };
[[nodiscard]] std::uint64_t bf16_fp32_rows_launch_count(Bf16Fp32RowsKernel kernel) noexcept;
void reset_bf16_fp32_rows_launch_counts() noexcept;

} // namespace ninfer::ops::detail
