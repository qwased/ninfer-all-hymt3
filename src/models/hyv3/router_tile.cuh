#pragma once

// The router logits of several tokens share one expert's FP32 weight block. Each of the
// 128 threads sums the same 16 k values (tid + step * 128) as the one-column kernel and
// reduces them with the same stride-halving tree, so every column keeps its bits.
//
// Measured on an RTX 5070 Ti at 300 W, seven paired samples a width, on the router as a decode
// step runs it (the logits launch and the top-8 selection): tile-4 gains 16.2% at the median at
// 31 columns but loses up to 23.7% of that width's samples; from 32 columns even its worst sample
// wins (7.8%, median 19.6%), 64 columns gain 50.2% and 805 to 2048 columns 66-67%. The device
// profile therefore selects it from 32 columns, the measured crossover.
//
// The geometry below is the router's contract, not a default: router_logits rejects every other
// hidden width, expert count and token count before it dispatches here (moe_ops.cu), so the
// 2048-value rows, the 128 experts, the 16 steps and the block shape stay constants.
//
// Included from the anonymous namespace of moe_ops.cu.

template <int Columns>
__global__ void logits_tile_kernel(const __nv_bfloat16* __restrict__ x,
                                   const float* __restrict__ router, int tokens,
                                   float* __restrict__ out) {
    static_assert(Columns == 1 || Columns == 2 || Columns == 4);
    const int expert = blockIdx.x, first = blockIdx.y * Columns;
    const int tid = threadIdx.x;
    float partial[Columns]{};
    // A partial tile may read its final valid row more than once. All threads
    // reach the barrier, and each warp writes only its own valid column.
    int row[Columns];
#pragma unroll
    for (int i = 0; i < Columns; ++i) { row[i] = min(first + i, tokens - 1) * 2048; }
#pragma unroll
    for (int step = 0; step < 16; ++step) {
        const int k   = tid + step * 128;
        const float w = router[expert * 2048 + k];
#pragma unroll
        for (int i = 0; i < Columns; ++i) {
            partial[i] = fmaf(__bfloat162float(x[row[i] + k]), w, partial[i]);
        }
    }
    __shared__ float sums[Columns][128];
#pragma unroll
    for (int i = 0; i < Columns; ++i) { sums[i][tid] = partial[i]; }
    __syncthreads();
    const int column = tid / 32, lane = tid % 32;
    if (column < Columns && first + column < tokens) {
        const auto* s = sums[column];
        float sum = (s[lane] + s[lane + 64]) + (s[lane + 32] + s[lane + 96]);
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffffU, sum, offset);
        }
        if (lane == 0) { out[expert + (first + column) * 128] = sum; }
    }
}

template <int Columns>
void launch_logits_tile(const Tensor& input, const Tensor& router, Tensor& logits,
                        cudaStream_t stream) {
    const int tokens = input.ne[1];
    const dim3 grid(128, (tokens + Columns - 1) / Columns);
    logits_tile_kernel<Columns><<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input.data), static_cast<const float*>(router.data),
        tokens, static_cast<float*>(logits.data));
}
