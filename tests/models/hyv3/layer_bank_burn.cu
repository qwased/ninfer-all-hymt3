#include "layer_bank_burn.h"

#include <cstdint>

namespace {

__global__ void layer_bank_burn_kernel(const uint4* __restrict__ data, std::size_t count,
                                       unsigned long long* sink) {
    const std::size_t tid    = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    std::uint32_t acc        = 0;
    for (std::size_t i = tid; i < count; i += stride) {
        const uint4 value = data[i];
        acc ^= value.x ^ value.y ^ value.z ^ value.w;
    }
    if (acc == 0xDEADBEEFu) { atomicAdd(sink, 1ULL); }
}

} // namespace

void ninfer_layer_bank_burn(const void* data, std::size_t bytes, void* sink, cudaStream_t stream) {
    layer_bank_burn_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint4*>(data), bytes / 16,
                                                     static_cast<unsigned long long*>(sink));
}
