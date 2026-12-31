// The former launch site of the runtime-shape GEMV at twelve columns, for bitwise comparison in
// the BF16 Linear test. Test-only; the product path never calls this reference.
#include "ops/linear/bf16/bf16_general.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::test {

void launch_bf16_gemv_12_fp32_reference(const void* x, const void* weight, void* out,
                                        std::int32_t n, std::int32_t k, cudaStream_t stream) {
    ops::detail::bf16_general_gemv_kernel<12, float><<<(n + 7) / 8, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight),
        static_cast<float*>(out), n, k);
}

} // namespace ninfer::test
