#include "core/paged_kv_storage.h"
#include "ops/kv_cache/int8_g64_codec.cuh"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
constexpr int D = 128;
constexpr int Heads = 4;
constexpr int Pages = 3;
constexpr int Rows = Pages * Heads * 64;

__global__ void encode(const float* input, float* rotated, std::int8_t* codes, __half* scales,
                       float* decoded) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const int off = row % 64;
    const int head = (row / 64) % Heads;
    const int page = row / (64 * Heads);
    float x[4];
    for (int c = 0; c < 4; ++c) { x[c] = input[row * D + lane + 32 * c]; }
    ninfer::ops::normalized_hadamard_d128_inplace(x, lane);
    for (int c = 0; c < 4; ++c) { rotated[row * D + lane + 32 * c] = x[c]; }
    for (int g = 0; g < 2; ++g) {
        float a = fmaxf(fabsf(x[g * 2]), fabsf(x[g * 2 + 1]));
        for (int s = 16; s; s >>= 1) { a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, s)); }
        const auto p = ninfer::ops::kv_cache_int8_quant_params(a);
        const auto si = ninfer::ops::kv_cache_int8_d128_scale_index(page, head, g, off, Heads);
        if (lane == 0) { scales[si] = p.scale; }
        for (int c = g * 2; c < g * 2 + 2; ++c) {
            const int d = lane + 32 * c;
            const auto ci = ninfer::ops::kv_cache_int8_d128_code_index(page, head, d, off, Heads);
            const auto q = ninfer::ops::kv_cache_int8_quant_code(x[c], p.inverse_scale);
            codes[ci] = q;
            decoded[row * D + d] = static_cast<float>(q) * __half2float(p.scale);
        }
    }
}

void cuda_check(cudaError_t error) {
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

// Direct dense Sylvester matrix product in FP64, independent of the production butterflies.
std::array<double, D> oracle(const float* input) {
    std::array<double, D> y{};
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            unsigned bits = static_cast<unsigned>(i & j);
            int parity = 0;
            while (bits) { parity ^= bits & 1; bits >>= 1; }
            y[i] += (parity ? -1.0 : 1.0) * input[j];
        }
        y[i] /= std::sqrt(static_cast<double>(D));
    }
    return y;
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    std::vector<float> input(Rows * D), rotated(Rows * D), decoded(Rows * D);
    // Integer inputs make every butterfly addition exact. This isolates scale/code semantics
    // from otherwise permissible FP32 summation error at a quantization tie.
    for (int r = 0; r < Rows; ++r) {
        for (int d = 0; d < D; ++d) {
            input[r * D + d] = r == 0 ? 0.0f : static_cast<float>((r * 37 + d * 19) % 257 - 128);
        }
    }
    float *di, *dr, *dd;
    std::int8_t* dc;
    __half* ds;
    cuda_check(cudaMalloc(&di, input.size() * sizeof(float)));
    cuda_check(cudaMalloc(&dr, input.size() * sizeof(float)));
    cuda_check(cudaMalloc(&dd, input.size() * sizeof(float)));
    cuda_check(cudaMalloc(&dc, Rows * D));
    cuda_check(cudaMalloc(&ds, Rows * 2 * sizeof(__half)));
    cuda_check(cudaMemcpy(di, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    encode<<<Rows, 32>>>(di, dr, dc, ds, dd);
    cuda_check(cudaGetLastError());
    cuda_check(cudaDeviceSynchronize());
    std::vector<std::int8_t> codes(Rows * D);
    std::vector<__half> scales(Rows * 2);
    cuda_check(cudaMemcpy(rotated.data(), dr, input.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cuda_check(cudaMemcpy(decoded.data(), dd, input.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cuda_check(cudaMemcpy(codes.data(), dc, codes.size(), cudaMemcpyDeviceToHost));
    cuda_check(cudaMemcpy(scales.data(), ds, scales.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    int failures = 0;
    for (int r = 0; r < Rows; ++r) {
        const auto expected = oracle(input.data() + r * D);
        const int off = r % 64, head = (r / 64) % Heads, page = r / (64 * Heads);
        for (int g = 0; g < 2; ++g) {
            float absmax = 0;
            for (int d = g * 64; d < (g + 1) * 64; ++d) {
                absmax = std::fmax(absmax, std::fabs(static_cast<float>(expected[d])));
            }
            const __half scale = __float2half_rn(absmax / 127.0f);
            const float sf = __half2float(scale);
            const int si = ((page * Heads + head) * 64 + off) * 2 + g;
            if (__half_as_ushort(scale) != __half_as_ushort(scales[si])) { ++failures; }
            for (int d = g * 64; d < (g + 1) * 64; ++d) {
                const int ci = ((page * Heads + head) * 64 + off) * D + d;
                const float v = static_cast<float>(expected[d]);
                const int q = sf == 0 ? 0 : std::max(-127, std::min(127, static_cast<int>(std::nearbyint(v * (1.0f / sf)))));
                if (std::fabs(rotated[r * D + d] - v) > 0.0002f || codes[ci] != q ||
                    decoded[r * D + d] != static_cast<float>(q) * sf) { ++failures; }
            }
        }
    }
    cuda_check(cudaFree(di)); cuda_check(cudaFree(dr)); cuda_check(cudaFree(dd));
    cuda_check(cudaFree(dc)); cuda_check(cudaFree(ds));
    const auto layout = ninfer::paged_kv_storage_layout(ninfer::KvCacheStorage::Int8Group64, D);
    if (layout.physical_bytes_per_token_head() != 264) { ++failures; }
    std::cout << "D128 H128/G64 codec failures " << failures << '\n';
    return failures ? 1 : 0;
}
