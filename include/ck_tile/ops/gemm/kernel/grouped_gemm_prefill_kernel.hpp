// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_prefill.hpp"

namespace ck_tile {

// One CTA per output tile. The per-group pointers and strides come from the
// existing device argument ABI; groups need not share one contiguous allocation.
template <bool VectorEpilogue = false, int TileOrder = 1,
          int TileSize = 256, int NumWaves = 8>
__global__ __launch_bounds__(NumWaves * 64) void grouped_gemm_prefill_kernel(
    const GemmTransKernelArg* args)
{
#if defined(__gfx936__)
    using P = GemmPipelineAgBgCrPrefill<VectorEpilogue, TileSize, NumWaves>;
    __shared__ __align__(16) char smem[P::SmemBytes];
    const auto& p = args[blockIdx.y].group_karg;
    const int mt = p.M / P::BlockM, nt = p.N / P::BlockN;
    const int mb = (TileOrder == 0 ? blockIdx.x % mt : blockIdx.x / nt) * P::BlockM;
    const int nb = (TileOrder == 0 ? blockIdx.x / mt : blockIdx.x % nt) * P::BlockN;
    P::Run(static_cast<const bf16_t*>(p.as_ptr[0]) + size_t(mb) * p.stride_As[0],
           static_cast<const bf16_t*>(p.bs_ptr[0]),
           static_cast<bf16_t*>(p.e_ptr) + size_t(mb) * p.stride_E,
           P::BlockM, p.N, p.K, p.stride_As[0], p.stride_Bs[0], p.stride_E, nb, smem);
#else
    (void)args;
#endif
}

// Full-tile BF16 NT entry, gfx936 only. The selected configuration uses direct
// BF16 stores and visits N tiles first; TileOrder=0 is an M-first control.
// Performance validation covers M >= 2048 and K=512/768/1024, not longer K.
// TileSize=128 and NumWaves=4/8 are explicit experiments; the default is 256/8.
//
// The host dimensions must match every device descriptor. The caller provides
// independent A[M,K], B[N,K], C[M,N] groups with alpha=1, beta=0, k_batch=1,
// no input/output aliasing, 16-byte-aligned A/B, lda/ldb >= K divisible by eight,
// and BF16-aligned C with ldc >= N. Physical input spans M*lda*2 and N*ldb*2
// (including final-row stride padding) must be strictly below 2 GiB. These
// pointer/stride promises cannot be checked without reading the device args.
// Existing descriptor block_start/block_end fields are ignored: this entry
// constructs its own full-tile grid. Groups need not be contiguous in memory.
// VectorEpilogue uses vector stores when C is 16-byte aligned and ldc is a
// multiple of eight, with a scalar fallback otherwise.
template <bool VectorEpilogue = false, int TileOrder = 1,
          int TileSize = 256, int NumWaves = 8>
CK_TILE_HOST hipError_t launch_grouped_gemm_prefill(const GemmTransKernelArg* args,
                                                  int groups, int m, int n, int k,
                                                  hipStream_t stream = nullptr)
{
    static_assert(TileOrder == 0 || TileOrder == 1);
    using P = GemmPipelineAgBgCrPrefill<VectorEpilogue, TileSize, NumWaves>;
    if(args == nullptr || groups <= 0 || m <= 0 || n <= 0 || k < 64 ||
       m % P::BlockM != 0 || n % P::BlockN != 0 || k % 32 != 0)
        return hipErrorInvalidValue;
    // Reject impossible packed spans as well; padded spans remain a caller
    // promise because the actual strides live in the device descriptors.
    if(uint64_t(m) * uint64_t(k) * 2 >= 0x80000000u ||
       uint64_t(n) * uint64_t(k) * 2 >= 0x80000000u)
        return hipErrorInvalidValue;
    const uint64_t tiles = (uint64_t(m) / P::BlockM) * (uint64_t(n) / P::BlockN);
    if(tiles > 0x7fffffffu || groups > 65535) return hipErrorInvalidValue;
    grouped_gemm_prefill_kernel<VectorEpilogue, TileOrder, TileSize, NumWaves>
        <<<dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(groups)),
           dim3(P::BlockSize), 0, stream>>>(args);
    return hipGetLastError();
}

} // namespace ck_tile
