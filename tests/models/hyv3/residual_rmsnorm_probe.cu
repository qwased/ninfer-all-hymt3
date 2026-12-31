#include "residual_rmsnorm_probe.h"

#include "layer_bank_burn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kHidden    = 2048;
constexpr int kBlock     = 512;
constexpr int kPairsRow  = kHidden / 2;
constexpr float kInvD     = 1.0F / 2048.0F;
constexpr int kMaxTokens = 2048;

void cuda_check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

void upload_to_device(void* dst, const void* src, std::size_t bytes, cudaStream_t stream,
                      const char* what) {
    cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), what);
    cuda_check(cudaStreamSynchronize(stream), what);
}

struct DeviceBufferLike {
    void* data;
    std::size_t bytes;
};

__device__ __forceinline__ float warp_reduce_sum_32(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { x += __shfl_down_sync(0xffffffffU, x, offset); }
    return x;
}

// Exact copy of ops::block_reduce_sum<512>.
__device__ __forceinline__ float block_reduce_sum_512(float x, float* sums) {
    constexpr int kWarps = kBlock / 32;
    x = warp_reduce_sum_32(x);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();
    x = threadIdx.x < kWarps ? sums[lane] : 0.0F;
    if (warp == 0) { x = warp_reduce_sum_32(x); }
    return x;
}

// Exact copy of models::hyv3::residual_kernel.
__global__ void residual_kernel_ref(const unsigned long long* __restrict__ fixed,
                                    const float* __restrict__ shared, std::int64_t count,
                                    __nv_bfloat16* __restrict__ residual) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float routed = float(static_cast<long long>(fixed[i])) * 0x1p-32F;
        residual[i] = __float2bfloat16_rn(__bfloat162float(residual[i]) + (routed + shared[i]));
    }
}

// Exact copy of ops::rmsnorm_d2048_bf16x2_kernel<Plain, float> (production D=2048 route).
__global__ void rmsnorm_ref_kernel(const __nv_bfloat162* __restrict__ x,
                                   const float2* __restrict__ weight,
                                   __nv_bfloat162* __restrict__ out, std::int64_t rows, float eps) {
    constexpr int kPairsPerRow = 1024;
    const std::int64_t row     = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = static_cast<int>(threadIdx.x);
    const int pair1             = pair0 + kBlock;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    const float local_sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    __shared__ float warp_sums[kBlock / 32];
    __shared__ float inv_shared;
    const float sum = block_reduce_sum_512(local_sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum * kInvD + eps); }
    __syncthreads();
    const float inv = inv_shared;
    const float2 w0 = weight[pair0];
    const float2 w1 = weight[pair1];
    out[row_base + pair0] = __floats2bfloat162_rn(x0.x * inv * w0.x, x0.y * inv * w0.y);
    out[row_base + pair1] = __floats2bfloat162_rn(x1.x * inv * w1.x, x1.y * inv * w1.y);
}

__device__ __forceinline__ __nv_bfloat16 residual_value(const unsigned long long* fixed,
                                                        const float* shared,
                                                        const __nv_bfloat16* residual,
                                                        std::int64_t index) {
    const float routed = float(static_cast<long long>(fixed[index])) * 0x1p-32F;
    return __float2bfloat16_rn(__bfloat162float(residual[index]) + (routed + shared[index]));
}

// Fused residual write + next-layer RMSNorm. The residual bytes written here are the exact
// scalar sequence of residual_kernel_ref; the RMSNorm reads those BF16 bytes back from
// registers and repeats rmsnorm_ref_kernel's reduction and epilogue.
__global__ void fused_kernel(const unsigned long long* __restrict__ fixed,
                             const float* __restrict__ shared,
                             const __nv_bfloat16* __restrict__ residual_in,
                             __nv_bfloat16* __restrict__ residual_out,
                             const float2* __restrict__ weight, __nv_bfloat162* __restrict__ norm_out,
                             std::int64_t rows, float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const std::int64_t scalar_base = row * kHidden;
    const std::int64_t pair_base   = row * kPairsRow;
    const int pair0                = static_cast<int>(threadIdx.x);
    const int pair1                = pair0 + kBlock;
    const int e0                   = 2 * pair0;
    const int e1                   = 2 * pair1;

    const __nv_bfloat16 r00 = residual_value(fixed, shared, residual_in, scalar_base + e0);
    const __nv_bfloat16 r01 = residual_value(fixed, shared, residual_in, scalar_base + e0 + 1);
    const __nv_bfloat16 r10 = residual_value(fixed, shared, residual_in, scalar_base + e1);
    const __nv_bfloat16 r11 = residual_value(fixed, shared, residual_in, scalar_base + e1 + 1);
    const __nv_bfloat162 value0 = __halves2bfloat162(r00, r01);
    const __nv_bfloat162 value1 = __halves2bfloat162(r10, r11);
    // Store the residual bytes every later consumer reads (linear_add, final copy).
    auto* residual_pairs = reinterpret_cast<__nv_bfloat162*>(residual_out);
    residual_pairs[pair_base + pair0] = value0;
    residual_pairs[pair_base + pair1] = value1;

    const float2 x0       = __bfloat1622float2(value0);
    const float2 x1       = __bfloat1622float2(value1);
    const float local_sum = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    __shared__ float warp_sums[kBlock / 32];
    __shared__ float inv_shared;
    const float sum = block_reduce_sum_512(local_sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum * kInvD + eps); }
    __syncthreads();
    const float inv = inv_shared;
    const float2 w0 = weight[pair0];
    const float2 w1 = weight[pair1];
    norm_out[pair_base + pair0] = __floats2bfloat162_rn(x0.x * inv * w0.x, x0.y * inv * w0.y);
    norm_out[pair_base + pair1] = __floats2bfloat162_rn(x1.x * inv * w1.x, x1.y * inv * w1.y);
}

float bf16_to_float_host(__nv_bfloat16 value) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t fp32 = static_cast<std::uint32_t>(bits) << 16;
    float out                = 0.0F;
    std::memcpy(&out, &fp32, sizeof(out));
    return out;
}

double norm_oracle_rel_l2(const std::vector<__nv_bfloat16>& residual,
                          const std::vector<float>& weight, const std::vector<__nv_bfloat16>& norm,
                          int tokens, int token, float eps) {
    double l2_err = 0.0, l2_ref = 0.0;
    double sum = 0.0;
    for (int i = 0; i < kHidden; ++i) {
        const double v = bf16_to_float_host(residual[std::size_t(token) * kHidden + i]);
        sum += v * v;
    }
    const double inv = 1.0 / std::sqrt(sum / kHidden + eps);
    for (int i = 0; i < kHidden; ++i) {
        const double v = bf16_to_float_host(residual[std::size_t(token) * kHidden + i]);
        const double reference = v * inv * static_cast<double>(weight[i]);
        const double got = bf16_to_float_host(norm[std::size_t(token) * kHidden + i]);
        const double err = got - reference;
        l2_err += err * err;
        l2_ref += reference * reference;
    }
    return std::sqrt(l2_err / std::max(l2_ref, 1e-30));
}

double measure_two_kernels(const unsigned long long* fixed, const float* shared,
                           __nv_bfloat16* residual, __nv_bfloat162* norm, const float2* weight,
                           int tokens, const DeviceBufferLike& burn_src,
                           const DeviceBufferLike& burn_dst, cudaStream_t stream) {
    constexpr int kRepeats = 16;
    for (int pass = 0; pass < 4; ++pass) {
        ninfer_layer_bank_burn(burn_src.data, burn_src.bytes, burn_dst.data, stream);
    }
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda_check(cudaEventCreate(&start), "probe event create");
    cuda_check(cudaEventCreate(&stop), "probe event create");
    cuda_check(cudaEventRecord(start, stream), "probe record");
    const auto count = std::int64_t(kHidden) * tokens;
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        residual_kernel_ref<<<(count + 255) / 256, 256, 0, stream>>>(
            fixed, shared, count, residual);
        rmsnorm_ref_kernel<<<tokens, kBlock, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(residual), weight,
            reinterpret_cast<__nv_bfloat162*>(norm), tokens, 1e-6F);
    }
    cuda_check(cudaEventRecord(stop, stream), "probe record");
    cuda_check(cudaEventSynchronize(stop), "probe sync");
    float ms = 0;
    cuda_check(cudaEventElapsedTime(&ms, start, stop), "probe elapsed");
    cuda_check(cudaEventDestroy(start), "probe destroy");
    cuda_check(cudaEventDestroy(stop), "probe destroy");
    return static_cast<double>(ms) * 1000.0 / kRepeats;
}

double measure_fused(const unsigned long long* fixed, const float* shared,
                     const __nv_bfloat16* residual_in, __nv_bfloat16* residual_out,
                     __nv_bfloat162* norm, const float2* weight, int tokens,
                     const DeviceBufferLike& burn_src, const DeviceBufferLike& burn_dst,
                     cudaStream_t stream) {
    constexpr int kRepeats = 16;
    for (int pass = 0; pass < 4; ++pass) {
        ninfer_layer_bank_burn(burn_src.data, burn_src.bytes, burn_dst.data, stream);
    }
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda_check(cudaEventCreate(&start), "probe event create");
    cuda_check(cudaEventCreate(&stop), "probe event create");
    cuda_check(cudaEventRecord(start, stream), "probe record");
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        fused_kernel<<<tokens, kBlock, 0, stream>>>(fixed, shared, residual_in, residual_out,
                                                   weight, norm, tokens, 1e-6F);
    }
    cuda_check(cudaEventRecord(stop, stream), "probe record");
    cuda_check(cudaEventSynchronize(stop), "probe sync");
    float ms = 0;
    cuda_check(cudaEventElapsedTime(&ms, start, stop), "probe elapsed");
    cuda_check(cudaEventDestroy(start), "probe destroy");
    cuda_check(cudaEventDestroy(stop), "probe destroy");
    return static_cast<double>(ms) * 1000.0 / kRepeats;
}

struct Stats {
    double p10 = 0, median = 0, p90 = 0, min = 0, max = 0;
};

Stats stats(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto pick = [&](double q) {
        const double k = (values.size() - 1) * q;
        const auto f   = static_cast<std::size_t>(k);
        return f + 1 >= values.size() ? values[f]
                                      : values[f] + (values[f + 1] - values[f]) * (k - f);
    };
    return {pick(0.10), pick(0.50), pick(0.90), values.front(), values.back()};
}

} // namespace

int ninfer_residual_rmsnorm_probe(const float* norm_weight, float eps, cudaStream_t stream) {
    std::printf("== HYV3 residual + input RMSNorm probe (candidate 8) ==\n");
    std::vector<unsigned long long> host_fixed(std::size_t(kHidden) * kMaxTokens);
    std::vector<float> host_shared(host_fixed.size()), host_weight(kHidden);
    std::vector<__nv_bfloat16> host_residual(host_fixed.size());
    std::mt19937 generator(20261229U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<double> uniform(-3.0, 3.0);
    for (std::size_t i = 0; i < host_fixed.size(); ++i) {
        host_fixed[i]  = static_cast<unsigned long long>(
            static_cast<long long>(std::llround(uniform(generator) * 4294967296.0)));
        host_shared[i] = normal(generator);
        host_residual[i] = __float2bfloat16_rn(normal(generator));
    }
    cuda_check(cudaMemcpy(host_weight.data(), norm_weight, kHidden * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "probe copy weight");

    unsigned long long* device_fixed = nullptr;
    float* device_shared             = nullptr;
    float* device_weight             = nullptr;
    __nv_bfloat16* device_residual   = nullptr;
    __nv_bfloat16* device_ref_res    = nullptr;
    __nv_bfloat16* device_fused_res  = nullptr;
    __nv_bfloat162* device_norm      = nullptr;
    __nv_bfloat162* device_fused_norm = nullptr;
    const std::size_t elements = host_fixed.size();
    cuda_check(cudaMalloc(&device_fixed, elements * sizeof(unsigned long long)), "probe fixed");
    cuda_check(cudaMalloc(&device_shared, elements * sizeof(float)), "probe shared");
    cuda_check(cudaMalloc(&device_weight, kHidden * sizeof(float)), "probe weight");
    cuda_check(cudaMalloc(&device_residual, elements * sizeof(__nv_bfloat16)), "probe residual");
    cuda_check(cudaMalloc(&device_ref_res, elements * sizeof(__nv_bfloat16)), "probe ref residual");
    cuda_check(cudaMalloc(&device_fused_res, elements * sizeof(__nv_bfloat16)), "probe residual out");
    cuda_check(cudaMalloc(&device_norm, elements * sizeof(__nv_bfloat16)), "probe norm");
    cuda_check(cudaMalloc(&device_fused_norm, elements * sizeof(__nv_bfloat16)), "probe norm out");
    cuda_check(cudaMemcpyAsync(device_fixed, host_fixed.data(),
                               elements * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                               stream),
               "probe upload fixed");
    cuda_check(cudaStreamSynchronize(stream), "probe upload fixed");
    upload_to_device(device_shared, host_shared.data(), elements * sizeof(float), stream,
                     "probe upload shared");
    upload_to_device(device_weight, host_weight.data(), kHidden * sizeof(float), stream,
                     "probe upload weight");
    upload_to_device(device_residual, host_residual.data(), elements * sizeof(__nv_bfloat16),
                     stream, "probe upload residual");
    DeviceBufferLike burn_src{nullptr, std::size_t(256) << 20};
    DeviceBufferLike burn_dst{nullptr, std::size_t(256) << 20};
    cuda_check(cudaMalloc(&burn_src.data, burn_src.bytes), "probe burn");
    cuda_check(cudaMalloc(&burn_dst.data, burn_dst.bytes), "probe burn");
    cuda_check(cudaMemset(burn_src.data, 0x3c, burn_src.bytes), "probe burn");
    cuda_check(cudaMemset(burn_dst.data, 0, burn_dst.bytes), "probe burn");

    int failures = 0;
    const bool quick = std::getenv("NINFER_HYV3_RESIDUAL_QUICK") != nullptr;
    std::vector<int> widths;
    if (quick) {
        widths = {805};
    } else {
        for (int t = 1; t <= 12; ++t) { widths.push_back(t); }
        for (int t : {805, 1239, 1433, 2048}) { widths.push_back(t); }
    }
    for (int tokens : widths) {
        const auto count = std::int64_t(kHidden) * tokens;
        cuda_check(cudaMemcpyAsync(device_residual, host_residual.data(),
                                   std::size_t(count) * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, stream),
                   "probe upload residual");
        cuda_check(cudaStreamSynchronize(stream), "probe upload residual");
        residual_kernel_ref<<<(count + 255) / 256, 256, 0, stream>>>(
            device_fixed, device_shared, count, device_residual);
        cuda_check(cudaMemcpyAsync(device_ref_res, device_residual,
                                   std::size_t(count) * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream),
                   "probe copy ref residual");
        rmsnorm_ref_kernel<<<tokens, kBlock, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(device_residual),
            reinterpret_cast<const float2*>(device_weight),
            reinterpret_cast<__nv_bfloat162*>(device_norm), tokens, eps);
        cuda_check(cudaStreamSynchronize(stream), "probe reference sync");
        cuda_check(cudaDeviceSynchronize(), "probe reference device sync");
        cuda_check(cudaMemcpyAsync(device_residual, host_residual.data(),
                                   std::size_t(count) * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, stream),
                   "probe upload residual");
        cuda_check(cudaStreamSynchronize(stream), "probe upload residual");
        fused_kernel<<<tokens, kBlock, 0, stream>>>(
            device_fixed, device_shared, device_residual, device_fused_res,
            reinterpret_cast<const float2*>(device_weight), device_fused_norm, tokens, eps);
        cuda_check(cudaGetLastError(), "probe fused launch");
        cuda_check(cudaDeviceSynchronize(), "probe fused sync");
        std::vector<__nv_bfloat16> ref(count), res(count), ref_res(count), got(count);
        cuda_check(cudaMemcpy(ref.data(), device_norm, std::size_t(count) * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost),
                   "probe read ref");
        cuda_check(cudaMemcpy(res.data(), device_fused_res,
                              std::size_t(count) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                   "probe read residual");
        cuda_check(cudaMemcpy(ref_res.data(), device_ref_res,
                              std::size_t(count) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                   "probe read ref residual");
        cuda_check(cudaMemcpy(got.data(), device_fused_norm,
                              std::size_t(count) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                   "probe read norm");
        std::vector<__nv_bfloat16> expected_res(host_residual.begin(),
                                                host_residual.begin() + count);
        // Exact scalar reference for the residual bytes.
        for (std::int64_t i = 0; i < count; ++i) {
            const float routed = float(static_cast<long long>(host_fixed[i])) * 0x1p-32F;
            expected_res[i]    = __float2bfloat16_rn(bf16_to_float_host(host_residual[i]) +
                                                  (routed + host_shared[i]));
        }
        const bool residual_equal =
            std::memcmp(expected_res.data(), res.data(),
                        std::size_t(count) * sizeof(__nv_bfloat16)) == 0;
        const bool ref_residual_equal =
            std::memcmp(expected_res.data(), ref_res.data(),
                        std::size_t(count) * sizeof(__nv_bfloat16)) == 0;
        const bool norm_equal =
            std::memcmp(ref.data(), got.data(), std::size_t(count) * sizeof(__nv_bfloat16)) == 0;
        if (!residual_equal || !norm_equal) {
            ++failures;
            std::size_t residual_diffs = 0, ref_diffs = 0;
            std::size_t first_diff = res.size();
            for (std::size_t i = 0; i < res.size(); ++i) {
                if (std::memcmp(&expected_res[i], &res[i], sizeof(__nv_bfloat16)) != 0) {
                    if (first_diff == res.size()) { first_diff = i; }
                    ++residual_diffs;
                }
                if (std::memcmp(&expected_res[i], &ref_res[i], sizeof(__nv_bfloat16)) != 0) {
                    ++ref_diffs;
                }
            }
            std::printf("[FAIL] T=%d residual_bytes=%s(ref %zu diffs, fused %zu diffs) norm_bytes=%s",
                        tokens, ref_residual_equal ? "OK" : "DIFF", ref_diffs, residual_diffs,
                        norm_equal ? "OK" : "DIFF");
            if (first_diff < res.size()) {
                std::printf(" first=%zu row=%zu col=%zu exp=%04x ref=%04x fused=%04x", first_diff,
                            first_diff / kHidden, first_diff % kHidden,
                            *reinterpret_cast<const std::uint16_t*>(&expected_res[first_diff]),
                            *reinterpret_cast<const std::uint16_t*>(&ref_res[first_diff]),
                            *reinterpret_cast<const std::uint16_t*>(&res[first_diff]));
                for (std::size_t j = 0; j < expected_res.size(); ++j) {
                    if (std::memcmp(&expected_res[j], &res[first_diff], sizeof(__nv_bfloat16)) == 0) {
                        std::printf(" fused_value_matches_expected_at=%zu offset=%+lld", j,
                                    static_cast<long long>(j) - static_cast<long long>(first_diff));
                        break;
                    }
                }
            }
            std::printf("\n");
        }
        if (tokens == 7 || tokens == 12 || tokens == 2048) {
            const double rel = norm_oracle_rel_l2(ref_res, host_weight, ref, tokens, 0, eps);
            std::printf("[oracle] T=%d norm rel_l2=%.3e %s\n", tokens, rel,
                        rel < 1e-2 ? "OK" : "FAIL");
            if (rel >= 1e-2) { ++failures; }
        }
    }

    std::printf("-- fused residual+RMSNorm vs two kernels (cold L2, 25 AB/BA rounds) --\n");
    if (quick) { std::printf("quick mode: skip timing\n"); }
    if (!quick) for (int tokens : widths) {
        std::vector<double> baseline, fused;
        for (int round = 0; round < 25; ++round) {
            const bool reverse = (round & 1) != 0;
            cuda_check(cudaMemcpyAsync(device_residual, host_residual.data(),
                                       std::size_t(kHidden) * tokens * sizeof(__nv_bfloat16),
                                       cudaMemcpyHostToDevice, stream),
                       "probe upload residual");
            cuda_check(cudaStreamSynchronize(stream), "probe upload residual");
            if (!reverse) {
                baseline.push_back(measure_two_kernels(device_fixed, device_shared,
                                                       device_residual, device_norm,
                                                       reinterpret_cast<const float2*>(device_weight),
                                                       tokens, burn_src, burn_dst, stream));
                fused.push_back(measure_fused(device_fixed, device_shared, device_residual,
                                              device_fused_res, device_fused_norm,
                                              reinterpret_cast<const float2*>(device_weight), tokens,
                                              burn_src, burn_dst, stream));
            } else {
                fused.push_back(measure_fused(device_fixed, device_shared, device_residual,
                                              device_fused_res, device_fused_norm,
                                              reinterpret_cast<const float2*>(device_weight), tokens,
                                              burn_src, burn_dst, stream));
                baseline.push_back(measure_two_kernels(device_fixed, device_shared,
                                                       device_residual, device_norm,
                                                       reinterpret_cast<const float2*>(device_weight),
                                                       tokens, burn_src, burn_dst, stream));
            }
        }
        std::vector<double> delta;
        int wins = 0;
        for (std::size_t i = 0; i < baseline.size(); ++i) {
            delta.push_back((fused[i] - baseline[i]) / baseline[i] * 100.0);
            if (fused[i] < baseline[i]) { ++wins; }
        }
        const auto b = stats(baseline), f = stats(fused), d = stats(delta);
        std::printf("[time] T=%d two %.2f us | fused %.2f us | delta p10 %+.1f%% p50 %+.1f%% "
                    "p90 %+.1f%% min %+.1f%% max %+.1f%% wins %d/25\n",
                    tokens, b.median, f.median, d.p10, d.median, d.p90, d.min, d.max, wins);
    }
    cuda_check(cudaFree(device_fused_norm), "probe free");
    cuda_check(cudaFree(device_norm), "probe free");
    cuda_check(cudaFree(device_fused_res), "probe free");
    cuda_check(cudaFree(device_ref_res), "probe free");
    cuda_check(cudaFree(device_residual), "probe free");
    cuda_check(cudaFree(device_weight), "probe free");
    cuda_check(cudaFree(device_shared), "probe free");
    cuda_check(cudaFree(device_fixed), "probe free");
    cuda_check(cudaFree(burn_dst.data), "probe free");
    cuda_check(cudaFree(burn_src.data), "probe free");
    return failures;
}
