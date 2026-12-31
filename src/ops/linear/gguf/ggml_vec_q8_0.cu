// The vector products (and Volta's matrix product) for one block type, in their own unit so they
// build in parallel with the others.
#include "ggml_bridge_vec.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::gguf::detail {
namespace vec {

// Single-pass Q8_0 multi-job kernel for K=2048 at 9..12 columns (sm_80+). Pre-decoding both 32-value
// slices of each row holds the weights in registers across all T columns in one pass instead of
// running the generic wide loop's second group pass over the weights (128 -> ~71 regs), while
// preserving the generic kernel's per-column lane reduction order and vec_store epilogue bit for bit.
template <int T>
__launch_bounds__(kVecWarps * 32) __global__ void q8_singlepass_k2048_kernel(VecJobs p) {
    constexpr int K  = 2048;
    constexpr int S  = K / 32;
    constexpr int BB = Decoder<GGML_TYPE_Q8_0>::kBlockBytes;
    const int b      = int(blockIdx.x);
    int j            = 0;
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i < p.count && b >= p.first[i]) { j = i; }
    }
    VecArgs job = p.job[0];
    int first = p.first[0], last = p.first[1];
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i == j) {
            job   = p.job[i];
            first = p.first[i];
            last  = p.first[i + 1];
        }
    }
    const int block  = b - first;
    const int blocks = last - first;
    if (job.prefetch) { prefetch_first_rows<false, 1>(job, block); }
    ninfer::pdl::arch_enter();

    const int warp = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    for (int r0 = block * kVecWarps + warp; r0 < job.rows; r0 += blocks * kVecWarps) {
        const std::uint8_t* wptr = job.weight + std::int64_t(r0) * job.row_bytes;
        Slice sl0, sl1;
        AlignedQ8::decode(wptr + std::int64_t(lane) * BB, 0, nullptr, sl0);
        AlignedQ8::decode(wptr + std::int64_t(lane + 32) * BB, 0, nullptr, sl1);

        float sums[T] = {};
#pragma unroll
        for (int col = 0; col < T; ++col) {
            const int off0  = col * S + lane;
            const float d0  = __half2float(__ldg(&job.ds[off0]).x);
            const auto* xp0 = reinterpret_cast<const int4*>(job.qs + 32 * off0);
            const int4 x00  = __ldg(xp0), x01 = __ldg(xp0 + 1);
            const int a0[8] = {x00.x, x00.y, x00.z, x00.w, x01.x, x01.y, x01.z, x01.w};
            sums[col] += cpu_product(sl0.f[0], d0, dot4(sl0.w + 4, a0 + 4, dot4(sl0.w, a0, 0)));
        }
#pragma unroll
        for (int col = 0; col < T; ++col) {
            const int off1  = col * S + lane + 32;
            const float d1  = __half2float(__ldg(&job.ds[off1]).x);
            const auto* xp1 = reinterpret_cast<const int4*>(job.qs + 32 * off1);
            const int4 x10  = __ldg(xp1), x11 = __ldg(xp1 + 1);
            const int a1[8] = {x10.x, x10.y, x10.z, x10.w, x11.x, x11.y, x11.z, x11.w};
            sums[col] += cpu_product(sl1.f[0], d1, dot4(sl1.w + 4, a1 + 4, dot4(sl1.w, a1, 0)));
        }
#pragma unroll
        for (int col = 0; col < T; ++col) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sums[col] += __shfl_xor_sync(0xffffffffu, sums[col], o);
            }
            if (lane == 0) { vec_store(job.out, r0, col, sums[col]); }
        }
    }
}

template <int T>
void launch_q8_singlepass_k2048(const VecJobs& args, cudaStream_t stream) {
    static const int resident = [] {
        int blocks = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, q8_singlepass_k2048_kernel<T>,
                                                            kVecWarps * 32, 0),
              "q8 singlepass occupancy");
        return std::max(blocks, 1);
    }();
    constexpr int per_block = kVecWarps;
    const int cap           = resident * device_facts().sm_count;
    const int budget        = kVecJobsBlocksPerSm * device_facts().sm_count;
    const bool prefetch     = prefetch_dependent(stream);
    for (int begin = 0; begin < args.count;) {
        int end   = begin + 1;
        int total = (args.job[begin].rows + per_block - 1) / per_block;
        while (end < args.count) {
            const int more = (args.job[end].rows + per_block - 1) / per_block;
            if (total + more > budget) { break; }
            total += more;
            ++end;
        }
        VecJobs part{};
        part.count    = end - begin;
        part.first[0] = 0;
        for (int i = 0; i < part.count; ++i) {
            part.job[i]          = args.job[begin + i];
            part.job[i].prefetch = prefetch;
            const int want       = (part.job[i].rows + per_block - 1) / per_block;
            const int blocks =
                total <= cap ? want : std::max(1, int(std::int64_t(want) * cap / total));
            part.first[i + 1] = part.first[i] + blocks;
        }
        ninfer::pdl::launch_arch(part.first[part.count], kVecWarps * 32, 0, stream,
                                 q8_singlepass_k2048_kernel<T>, part);
        check(cudaGetLastError(), "q8 singlepass launch");
        begin = end;
    }
}

inline bool q8_singlepass_k2048_eligible(const VecJobs& args, int columns, bool fused) {
    if (fused || columns < 9 || columns > 12 || args.job[0].k != 2048 ||
        device_facts().cc < 800) {
        return false;
    }
    for (int i = 0; i < args.count; ++i) {
        const VecArgs& job = args.job[i];
        if ((reinterpret_cast<std::uintptr_t>(job.weight) & 1) != 0 || (job.row_bytes & 1) != 0 ||
            (reinterpret_cast<std::uintptr_t>(job.qs) & 15) != 0 ||
            (reinterpret_cast<std::uintptr_t>(job.ds) & 3) != 0) {
            return false;
        }
    }
    return true;
}

} // namespace vec

// Specialize before NINFER_GGUF_VECTOR_INSTANCE so only this unit recompiles while shared headers
// and every other block type's explicit instantiations remain unchanged.
template <>
void vec_launch<GGML_TYPE_Q8_0>(const VecJobs& args, int columns, bool fused, cudaStream_t stream) {
    using D = vec::Decoder<GGML_TYPE_Q8_0>;
    if (args.count < 1 || args.count > kMaxVecJobs || (fused && args.count != 1)) {
        throw std::invalid_argument("gguf vector product: 1..4 products, one when fused");
    }
    for (int i = 0; i < args.count; ++i) {
        const VecArgs& job = args.job[i];
        if (job.k % D::kBlockElems != 0 || job.row_bytes % D::kBlockBytes != 0 ||
            job.row_bytes < std::int64_t(job.k / D::kBlockElems) * D::kBlockBytes ||
            job.rows <= 0 || job.k != args.job[0].k || job.row_bytes != args.job[0].row_bytes) {
            throw std::invalid_argument("gguf vector product: unsupported geometry");
        }
    }
    if (vec::q8_singlepass_k2048_eligible(args, columns, fused)) {
        switch (columns) {
        case 9: return vec::launch_q8_singlepass_k2048<9>(args, stream);
        case 10: return vec::launch_q8_singlepass_k2048<10>(args, stream);
        case 11: return vec::launch_q8_singlepass_k2048<11>(args, stream);
        case 12: return vec::launch_q8_singlepass_k2048<12>(args, stream);
        default: break;
        }
    }
    if (args.count > 1) {
        vec::jobs_columns<GGML_TYPE_Q8_0, false>(args, columns, stream);
    } else if (fused) {
        vec::launch_columns<GGML_TYPE_Q8_0, true, false>(args.job[0], columns, stream);
    } else {
        vec::launch_columns<GGML_TYPE_Q8_0, false, false>(args.job[0], columns, stream);
    }
}

} // namespace ninfer::ops::gguf::detail

NINFER_GGUF_VECTOR_INSTANCE(GGML_TYPE_Q8_0);
NINFER_GGUF_SM70_MATRIX_INSTANCE(GGML_TYPE_Q8_0);
