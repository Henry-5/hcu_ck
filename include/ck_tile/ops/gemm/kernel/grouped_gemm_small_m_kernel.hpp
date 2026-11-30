// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_small_m.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_small_m_policy.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_small_m_dma.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_small_m_stripe.hpp"

namespace ck_tile {

struct GroupedGemmSmallMConfig
{
    index_t m;
    index_t n;
    index_t k;
    index_t waves;
    bool prefetch_after_store = false;
    // Zero for the original private-wave pipeline; nonzero for cooperative LDS.
    index_t m_waves    = 0;
    index_t n_waves    = 0;
    index_t lds_stages = 0;
    bool direct_to_lds = false;
    bool striped = false;
    SmallMStripePolicy stripe_policy = SmallMStripePolicy::Standard;
};

// Uniform BF16 NT groups, gfx936 only. Selection is deterministic and does not
// benchmark or inspect device memory. M=64 has dedicated prefetch/tile rules;
// M=128/256 use cooperative or stripe staging;
// other M>32 cases retain 32-row tiles.
CK_TILE_HOST GroupedGemmSmallMConfig select_grouped_gemm_small_m_config(index_t groups,
                                                                        index_t m,
                                                                        index_t n,
                                                                        index_t k)
{
    constexpr uint64_t compute_units = 80;
    const auto rounds = [](uint64_t blocks) { return (blocks + compute_units - 1) / compute_units; };
    if(m == 128 || m == 256)
    {
        const uint64_t blocks256 = uint64_t(groups) * ((uint64_t(n) + 255) / 256);
        const uint64_t blocks128 = uint64_t(groups) * ((uint64_t(n) + 127) / 128);
        if(k > 4096)
        {
            // All waves share a 32 KiB B panel per stage. The narrower N tile
            // doubles stage K and halves the output work per CTA.
            if(m == 128)
                return {32, 128, 128, 4, false, 4, 1, 2, false, true};
            if(rounds(blocks128) < 2 * rounds(blocks256))
                return {32, 128, 128, 8, false, 8, 1, 2, false, true};

            // The packed pitch estimates the B access pattern. The kernel
            // derives the descriptor and all addresses from the actual ldb.
            const uint32_t pitch = uint32_t(k) * 2;
            auto policy = SmallMStripePolicy::Standard;
            if((pitch & (pitch - 1)) != 0)
                policy = pitch % 4096 == 0 ? SmallMStripePolicy::FactorBStride
                                           : SmallMStripePolicy::DeferA;
            return {32, 256, 64, 8, false, 8, 1, 2, false, true, policy};
        }
        const GroupedGemmSmallMConfig four{64, 64, 64, 4, false, 2, 2, 2};
        const GroupedGemmSmallMConfig eight{64, 64, 32, 8, false, 2, 4, 2};
        const GroupedGemmSmallMConfig sixteen{64, 64, 32, 16, false, 4, 4, 2};
        if(m == 128)
        {
            const bool fewer_rounds  = 4 * rounds(blocks128) > 7 * rounds(blocks256);
            const bool wider_tile    = blocks256 <= 160 || k <= 512;
            return fewer_rounds && wider_tile ? eight : four;
        }
        const uint64_t r16 = rounds(blocks256), r8 = rounds(2 * blocks256);
        const bool power_of_two_k = (k & (k - 1)) == 0;
        // The smaller M block reloads B. Account for that cost on irregular K.
        const bool smaller_block = power_of_two_k && k >= 1024 ? 2 * r16 > r8 : 10 * r16 > 6 * r8;
        if(smaller_block)
            return k >= 1024 && !power_of_two_k && r16 == 2 && r8 == 3 ? four : eight;
        return sixteen;
    }
    if(m <= 16)
    {
        const uint64_t weight_bytes = uint64_t(groups) * n * k * 2;
        return weight_bytes < 32 * 1024 * 1024 ? GroupedGemmSmallMConfig{16, 32, 128, 1}
                                               : GroupedGemmSmallMConfig{16, 16, 256, 1};
    }
    // Keep the original mapping when there are too few columns to populate
    // the GPU with the wider M tile, or too little K work to hide prefetch.
    if(m == 64 && uint64_t(groups) * n >= 6144 && k >= 512)
    {
        const uint64_t columns = uint64_t(groups) * n;
        // Small grids and short reductions favor a complete 64-row wave tile.
        if(k <= 768 && columns <= 16384)
            return columns <= 8192 ? GroupedGemmSmallMConfig{64, 32, 64, 4, true}
                                   : GroupedGemmSmallMConfig{64, 64, 64, 4, true};
        if(k <= 512)
            return {32, 64, 64, 1};
        // A shorter K stage limits padding work on non-128-aligned reductions.
        if(k >= 1024 && k % 128 != 0)
            return {64, 64, 64, 2};
        if(k <= 2048 && columns <= 6144)
            return {64, 32, 64, 4, true};
        // Four DMA waves cover 128 columns per CTA. Keep register staging on
        // short reductions and on grids too small to fill four 80-CU rounds.
        const uint64_t dma_blocks = 2 * uint64_t(groups) * ((uint64_t(n) + 127) / 128);
        if(k >= 2048 && k <= 4096 && dma_blocks >= 4 * compute_units)
            return {32, 32, 128, 4, false, 0, 0, 0, true};
        // Two waves reduce LDS/block from 64 KiB to 32 KiB. Longer reductions
        // retain four waves; both end the current payload before prefetch.
        return k <= 4096 ? GroupedGemmSmallMConfig{32, 32, 128, 2, true}
                         : GroupedGemmSmallMConfig{32, 32, 128, 4, true};
    }
    if(m > 32)
        return k <= 1024 ? GroupedGemmSmallMConfig{32, 64, 64, 1}
                         : GroupedGemmSmallMConfig{32, 32, 128, 4};
    if(uint64_t(groups) * n <= 12288)
        return {32, 16, 128, 1, false, 0, 0, 0, true};
    if(groups <= 8 && n >= 4096 && k >= 4096)
        return {32, 16, 128, 2, false, 0, 0, 0, true};
    return {32, 32, 128, 4};
}

template <index_t M, index_t N, index_t K, index_t Waves, bool PrefetchAfterStore = false, bool DirectToLds = false>
__global__ __launch_bounds__(Waves *
                             64) void grouped_gemm_small_m_kernel(const GemmTransKernelArg* args)
{
#if defined(__gfx936__)
    const auto& p  = args[blockIdx.y].group_karg;
    using Pipeline = std::conditional_t<DirectToLds, GemmPipelineAgBgCrSmallMDma<M, N, K>,
                                   GemmPipelineAgBgCrSmallM<M, N, K, PrefetchAfterStore>>;
    __shared__ __align__(16) char smem[Waves * Pipeline::SmemBytes];
    const index_t wave    = threadIdx.x / 64;
    const index_t m_tiles = (p.M + M - 1) / M;
    const index_t m_base  = (blockIdx.x % m_tiles) * M;
    const index_t m_valid = p.M - m_base < M ? p.M - m_base : M;
    const index_t n_base  = ((blockIdx.x / m_tiles) * Waves + wave) * N;
    if(n_base >= p.N)
        return;
    const auto* a   = static_cast<const bf16_t*>(p.as_ptr[0]) + size_t(m_base) * p.stride_As[0];
    const auto* b   = static_cast<const bf16_t*>(p.bs_ptr[0]);
    auto* c         = static_cast<bf16_t*>(p.e_ptr) + size_t(m_base) * p.stride_E;
    char* wave_smem = smem + wave * Pipeline::SmemBytes;
    if(p.K % K == 0)
        Pipeline::template Run<true>(a,
                                     b,
                                     c,
                                     m_valid,
                                     p.N,
                                     p.K,
                                     p.stride_As[0],
                                     p.stride_Bs[0],
                                     p.stride_E,
                                     n_base,
                                     wave_smem);
    else
        Pipeline::template Run<false>(a,
                                      b,
                                      c,
                                      m_valid,
                                      p.N,
                                      p.K,
                                      p.stride_As[0],
                                      p.stride_Bs[0],
                                      p.stride_E,
                                      n_base,
                                      wave_smem);
#else
    (void)args;
#endif
}

template <index_t M, index_t N, index_t K, index_t Waves, bool PrefetchAfterStore = false, bool DirectToLds = false>
CK_TILE_HOST void launch_grouped_gemm_small_m_config(
    const GemmTransKernelArg* args, index_t groups, index_t m, index_t n, hipStream_t stream)
{
    const index_t tiles = ((m + M - 1) / M) * ((n + Waves * N - 1) / (Waves * N));
    grouped_gemm_small_m_kernel<M, N, K, Waves, PrefetchAfterStore, DirectToLds>
        <<<dim3(tiles, groups), dim3(Waves * 64), 0, stream>>>(args);
}

template <int M, int N, int K, int WM, int WN, int Slots, bool Cache = true,
          bool SingleBarrier = false, unsigned VirtualCacheMask = 0, bool BufferOutput = false>
__global__
__launch_bounds__(WM* WN *
                  64) void grouped_gemm_small_m_cooperative_kernel(const GemmTransKernelArg* args)
{
#if defined(__gfx936__)
    using P            = GemmPipelineAgBgCrSmallM<M, N, K>;
    constexpr int Smem = (WM * M + WN * N) * K * 2 * Slots;
    static_assert(Smem <= 65536);
    static_assert(WM * WN * 64 <= 1024);
    static_assert(16 * N * 2 * WM * WN <= Smem, "epilogue must fit the K-ring storage");
    __shared__ __align__(16) char smem[Smem];
    const auto& p = args[blockIdx.y].group_karg;
    const int mt  = (p.M + M * WM - 1) / (M * WM);
    const int mb  = (blockIdx.x % mt) * M * WM;
    const int nb  = (blockIdx.x / mt) * N * WN;
    const int mv  = min(p.M - mb, M * WM);
    const auto* a = static_cast<const bf16_t*>(p.as_ptr[0]) + size_t(mb) * p.stride_As[0];
    const auto* b = static_cast<const bf16_t*>(p.bs_ptr[0]);
    auto* c       = static_cast<bf16_t*>(p.e_ptr) + size_t(mb) * p.stride_E;
    if(p.K % K == 0)
        P::template RunCooperative<WM, WN, Slots, Cache, true, SingleBarrier, VirtualCacheMask, BufferOutput>(
            a, b, c, mv, p.N, p.K, p.stride_As[0], p.stride_Bs[0], p.stride_E, nb, smem);
    else
        P::template RunCooperative<WM, WN, Slots, Cache, false, SingleBarrier, VirtualCacheMask, BufferOutput>(
            a, b, c, mv, p.N, p.K, p.stride_As[0], p.stride_Bs[0], p.stride_E, nb, smem);
#else
    (void)args;
#endif
}
template <int M, int N, int K, int WM, int WN, int Slots, bool Cache = true,
          bool SingleBarrier = false, unsigned VirtualCacheMask = 0, bool BufferOutput = false>
CK_TILE_HOST void launch_grouped_gemm_small_m_cooperative(
    const GemmTransKernelArg* args, int groups, int m, int n, hipStream_t stream)
{
    const int tiles = ((m + M * WM - 1) / (M * WM)) * ((n + N * WN - 1) / (N * WN));
    grouped_gemm_small_m_cooperative_kernel<M, N, K, WM, WN, Slots, Cache,
                                              SingleBarrier, VirtualCacheMask, BufferOutput>
        <<<dim3(tiles, groups), dim3(WM * WN * 64), 0, stream>>>(args);
}

template <bool SingleBarrier, unsigned VirtualCacheMask, bool BufferOutput>
CK_TILE_HOST void launch_grouped_gemm_small_m_cooperative_selected(
    const GemmTransKernelArg* args, int groups, int m, int n,
    const GroupedGemmSmallMConfig& cfg, hipStream_t stream)
{
    if(cfg.waves == 4)
        launch_grouped_gemm_small_m_cooperative<64,64,64,2,2,2,true,
            SingleBarrier,VirtualCacheMask,BufferOutput>(args,groups,m,n,stream);
    else if(cfg.waves == 8)
        launch_grouped_gemm_small_m_cooperative<64,64,32,2,4,2,true,
            SingleBarrier,VirtualCacheMask,BufferOutput>(args,groups,m,n,stream);
    else
        launch_grouped_gemm_small_m_cooperative<64,64,32,4,4,2,true,
            SingleBarrier,VirtualCacheMask,BufferOutput>(args,groups,m,n,stream);
}

template <bool BufferOutput>
CK_TILE_HOST void launch_grouped_gemm_small_m_cooperative_policy(
    const GemmTransKernelArg* args, int groups, int m, int n, int k,
    const GroupedGemmSmallMConfig& cfg, hipStream_t stream)
{
    const uint64_t bm = uint64_t(cfg.m) * cfg.m_waves;
    const uint64_t bn = uint64_t(cfg.n) * cfg.n_waves;
    const uint64_t ctas = uint64_t(groups) * ((uint64_t(m)+bm-1)/bm) *
                                             ((uint64_t(n)+bn-1)/bn);
    // Select one compiled kernel on the host. Real per-group padded strides
    // remain in descriptors; they never get replaced by this packed estimate.
    const auto policy = select_grouped_gemm_small_m_cooperative_policy(
        m,k,cfg.waves,k,k,ctas,80);
    if(policy.use_original)
        launch_grouped_gemm_small_m_cooperative_selected<false,0,BufferOutput>(
            args,groups,m,n,cfg,stream);
    else if(policy.single_barrier)
        launch_grouped_gemm_small_m_cooperative_selected<true,3,BufferOutput>(
            args,groups,m,n,cfg,stream);
    else if(policy.virtual_cache_mask == 1)
        launch_grouped_gemm_small_m_cooperative_selected<false,1,BufferOutput>(
            args,groups,m,n,cfg,stream);
    else if(policy.virtual_cache_mask == 2)
        launch_grouped_gemm_small_m_cooperative_selected<false,2,BufferOutput>(
            args,groups,m,n,cfg,stream);
    else
        launch_grouped_gemm_small_m_cooperative_selected<false,3,BufferOutput>(
            args,groups,m,n,cfg,stream);
}

// The caller establishes gfx936/BF16/NT and common M/N/K for all descriptors.
template <int Waves, bool FactorPitch, int StageK = 64,
          SmallMStripePolicy Policy = SmallMStripePolicy::Standard>
__global__ __launch_bounds__(Waves * 64)
void grouped_gemm_small_m_stripe_kernel(const ck_tile::GemmTransKernelArg* args)
{
#if defined(__gfx936__)
    using P = GemmPipelineAgBgCrSmallMStripe<Waves, true, true, StageK, Policy>;
    __shared__ __align__(16) char smem[P::SmemBytes];
    const auto& p = args[blockIdx.y].group_karg;
    constexpr int BlockM = 32 * Waves;
    const int mt = (p.M + BlockM - 1) / BlockM;
    const int mb = (blockIdx.x % mt) * BlockM;
    const int nb = (blockIdx.x / mt) * P::BlockN;
    const int mv = ck_tile::min(p.M - mb, BlockM);
    const auto* a = static_cast<const ck_tile::bf16_t*>(p.as_ptr[0]) + size_t(mb) * p.stride_As[0];
    const auto* b = static_cast<const ck_tile::bf16_t*>(p.bs_ptr[0]);
    auto* c = static_cast<ck_tile::bf16_t*>(p.e_ptr) + size_t(mb) * p.stride_E;
    if(p.K % StageK == 0)
        P::template Run<true>(a, b, c, mv, p.N, p.K, p.stride_As[0], p.stride_Bs[0], p.stride_E, nb, smem);
    else
        P::template Run<false>(a, b, c, mv, p.N, p.K, p.stride_As[0], p.stride_Bs[0], p.stride_E, nb, smem);
#else
    (void)args;
#endif
}
template <int Waves, bool FactorPitch, int StageK = 64,
          SmallMStripePolicy Policy = SmallMStripePolicy::Standard>
CK_TILE_HOST void launch_grouped_gemm_small_m_stripe(const ck_tile::GemmTransKernelArg* args, int g, int m, int n, hipStream_t stream)
{
    using P = GemmPipelineAgBgCrSmallMStripe<Waves, true, true, StageK, Policy>;
    const int tiles = ((m + 32 * Waves - 1) / (32 * Waves)) * ((n + P::BlockN - 1) / P::BlockN);
    grouped_gemm_small_m_stripe_kernel<Waves, FactorPitch, StageK, Policy><<<dim3(tiles, g), dim3(Waves * 64), 0, stream>>>(args);
}

// Descriptors use existing GemmTransKernelArg storage; block_start/end are
// ignored. A/B must be aligned to 16 bytes, with positive lda/ldb >= K and
// divisible by eight. Require positive ldc >= N and each group's physical
// A/B descriptor spans M*lda*2 and N*ldb*2 below 2 GiB, including final-row
// padding. No split-K or workspace.
// Host parameters are validated here; device descriptors are caller-owned.
CK_TILE_HOST hipError_t launch_grouped_gemm_small_m(const GemmTransKernelArg* args,
                                                    index_t groups,
                                                    index_t m,
                                                    index_t n,
                                                    index_t k,
                                                    hipStream_t stream = nullptr)
{
    if(args == nullptr || groups <= 0 || groups > 65535 || m <= 0 || m > 256 || n <= 0 || k <= 0 ||
       k % 8 != 0 || uint64_t(n) * k * 2 >= (1ull << 31) || uint64_t(m) * k * 2 >= (1ull << 31))
        return hipErrorInvalidValue;
    const auto cfg = select_grouped_gemm_small_m_config(groups, m, n, k);
    if(cfg.striped)
    {
        if(cfg.waves == 4)
            launch_grouped_gemm_small_m_stripe<4, true, 128>(args, groups, m, n, stream);
        else if(cfg.k == 128)
            launch_grouped_gemm_small_m_stripe<8, true, 128>(args, groups, m, n, stream);
        else if(cfg.stripe_policy == SmallMStripePolicy::DeferA)
            launch_grouped_gemm_small_m_stripe<8, true, 64, SmallMStripePolicy::DeferA>(
                args, groups, m, n, stream);
        else if(cfg.stripe_policy == SmallMStripePolicy::FactorBStride)
            launch_grouped_gemm_small_m_stripe<8, true, 64, SmallMStripePolicy::FactorBStride>(
                args, groups, m, n, stream);
        else
            launch_grouped_gemm_small_m_stripe<8, true>(args, groups, m, n, stream);
        return hipGetLastError();
    }
    if(cfg.m_waves != 0)
    {
        launch_grouped_gemm_small_m_cooperative_policy<true>(
            args, groups, m, n, k, cfg, stream);
        return hipGetLastError();
    }
    if(cfg.direct_to_lds)
    {
        if(cfg.waves == 4)
            launch_grouped_gemm_small_m_config<32,32,128,4,false,true>(args,groups,m,n,stream);
        else if(cfg.waves == 2)
            launch_grouped_gemm_small_m_config<32,16,128,2,false,true>(args,groups,m,n,stream);
        else
            launch_grouped_gemm_small_m_config<32,16,128,1,false,true>(args,groups,m,n,stream);
        return hipGetLastError();
    }
    if(cfg.prefetch_after_store)
    {
        if(cfg.m == 64 && cfg.n == 64)
            launch_grouped_gemm_small_m_config<64, 64, 64, 4, true>(args, groups, m, n, stream);
        else if(cfg.m == 64)
            launch_grouped_gemm_small_m_config<64, 32, 64, 4, true>(args, groups, m, n, stream);
        else if(cfg.waves == 2)
            launch_grouped_gemm_small_m_config<32, 32, 128, 2, true>(args, groups, m, n, stream);
        else
            launch_grouped_gemm_small_m_config<32, 32, 128, 4, true>(args, groups, m, n, stream);
    }
    else if(cfg.m == 64)
        launch_grouped_gemm_small_m_config<64, 64, 64, 2>(args, groups, m, n, stream);
    else if(cfg.m == 16 && cfg.k == 256)
        launch_grouped_gemm_small_m_config<16, 16, 256, 1>(args, groups, m, n, stream);
    else if(cfg.m == 16)
        launch_grouped_gemm_small_m_config<16, 32, 128, 1>(args, groups, m, n, stream);
    else if(cfg.k == 64)
        launch_grouped_gemm_small_m_config<32, 64, 64, 1>(args, groups, m, n, stream);
    else if(cfg.n == 32)
        launch_grouped_gemm_small_m_config<32, 32, 128, 4>(args, groups, m, n, stream);
    else if(cfg.waves == 2)
        launch_grouped_gemm_small_m_config<32, 16, 128, 2>(args, groups, m, n, stream);
    else
        launch_grouped_gemm_small_m_config<32, 16, 128, 1>(args, groups, m, n, stream);
    return hipGetLastError();
}

} // namespace ck_tile
