// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technologies Co., Ltd.
//
// Epilogue for the WASP (warp-specialized producer / consumer) NT pipeline.
//
// A consumer wave owns 256x32 outputs or 128x32 in a tail quadrant. MMAC gives each lane four BF16
// destinations four columns apart. Stage completed M16 stripes into a private
// 64x32 slab and reload them as contiguous eight-element output vectors.
// The first A slot holds one 4 KiB slab per consumer, for either tile size.
// The pipeline synchronizes slot reuse; all epilogue waits are wave local.
#pragma once

#include "ck_tile/core.hpp"

#if defined(CK_TILE_GROUPED_GEMM_WASP_DEBUG_RECORD)
// Debug only: what each CTA's consumer waves actually saw when they reached the
// epilogue. Answers "did this CTA run at all" and "what origin/size did it
// think it had", which reasoning cannot settle. 5 slots per CTA.
//   [0] epilogue entries   [1] block_org[0]   [2] M   [3] N   [4] ldd
// static: internal linkage, so -Wmissing-variable-declarations (part of
// -Weverything) stays quiet and each TU that opts in gets its own copy.
//   per CTA: [0] reached  [1] block_org[0]  [2] M  [3] N  [4] ldd
//            [5] calculated origin offset  [6] p_data_ low  [7] d_ptr low
//            [8] col_base                 [9] consumer_id
__device__ static int g_wasp_dbg[128 * 10];
// One slot per (CTA, wave): a plain store, so it cannot lose the increment that
// a shared counter or a shared OR would.
__device__ static int g_wasp_dbg_waves[128 * 16];
#endif

#if defined(CK_TILE_GROUPED_GEMM_WASP_EPI_CYCLE_COUNT)
__device__ static uint64_t g_wasp_epi_cycles[1024 * 16 * 9];
#endif

template <typename AccDataType_, typename ODataType_, typename Pipeline_>
struct GroupedGemmWaspStoreEpilogue
{
    using AccDataType = ck_tile::remove_cvref_t<AccDataType_>;
    using ODataType   = ck_tile::remove_cvref_t<ODataType_>;
    using DsDataType  = ck_tile::tuple<>;
    using DsLayout    = ck_tile::tuple<>;

    // The pipeline owns the WARP SPLIT; the epilogue only needs the count so
    // that it can filter the consumer waves.
    using Pipeline = ck_tile::remove_cvref_t<Pipeline_>;

    using AccTile = typename Pipeline::AccTile;

    static constexpr ck_tile::index_t NumDTensor = 0;
    static constexpr ck_tile::memory_operation_enum MemoryOperation =
        ck_tile::memory_operation_enum::set;

    // v1 ships 2-byte output only (bf16/fp16 share this path). fp32 output uses
    // a different geometry entirely (EpiGeomF32/EpiPassF32) and is not
    // ported yet.
    static_assert(sizeof(ODataType) == 2, "WASP epilogue v1 is 2-byte output only");

    // ------------------------------------------------------------------
    // Geometry, mirroring EpiCoalescePC<WARP_N=32>.
    // ------------------------------------------------------------------
    static constexpr ck_tile::index_t kWaveM = Pipeline::BlockGemmShape::kM;
    static constexpr ck_tile::index_t kWaveN = 32;    // columns per consumer wave

    static constexpr int kChunkRows = 64;
    static constexpr int kEpiElemsPerLane = 8;
    static constexpr int kColsPerRow = kWaveN / kEpiElemsPerLane;
    static constexpr int kRowsPerPass = 64 / kColsPerRow;
    static constexpr int kPasses = kChunkRows / kRowsPerPass;
    static constexpr int kSubN = kWaveN / 16;
    static constexpr int kStripesPerChunk = kChunkRows / 16;
    static constexpr int kLdsRowBytes = kWaveN * sizeof(ODataType);
    static constexpr int kLdsVectorBytes = 8;
    static constexpr int kSlabBytesPerWave = kChunkRows * kLdsRowBytes;
    static_assert(kColsPerRow == 4 && kPasses == 4 && AccTile::kNIters == kSubN);
    static_assert(AccTile::kMIters * 16 == kWaveM && kWaveM % kChunkRows == 0);
    static_assert(kSlabBytesPerWave * Pipeline::kNumConsumerWaves <= Pipeline::kAStageBytes);

    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetVectorSizeC()
    {
        return kEpiElemsPerLane;
    }

    template <ck_tile::index_t I>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t
    GetVectorSizeD(ck_tile::number<I>)
    {
        return 1;
    }

    // Reuse the pipeline's LDS buffer; the framework takes the max of the two.
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize() { return 0; }

#if defined(CK_TILE_GROUPED_GEMM_WASP_NO_BOUNDS_CHECK)
    // Debug switch: store without any M/N masking. Used to tell "the second
    // m-tile is not processed at all" apart from "the bounds check rejects every
    // row of it". Safe for the shapes the test drives, because the rejected rows
    // are still inside the allocated output buffer.
    static constexpr bool kBoundsCheck = false;
#else
    static constexpr bool kBoundsCheck = true;
#endif

    // One 16 B lane payload: two 8 B halves, or eight elements.
    union EpiVec8
    {
        int64_t    q[2];
        int32_t    d[4];
        ODataType  e[kEpiElemsPerLane];
    };

    CK_TILE_DEVICE static uint16_t FloatToBf16RneNonNan(float value)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
        const uint32_t bits    = ck_tile::bit_cast<uint32_t>(value);
        const uint32_t rounded = bits + 0x7fffU + ((bits >> 16) & 1U);
        return static_cast<uint16_t>(rounded >> 16);
#else
        return ck_tile::bit_cast<uint16_t>(
            ck_tile::type_convert<ck_tile::bf16_t>(value));
#endif
    }

    // In each 16-row microtile, consecutive 8 B vectors occupy separate
    // columns. XOR vector bits into the row so the b16 writes and b64 reads
    // distribute lanes across the LDS banks.
    CK_TILE_DEVICE static int LdsOffset(int row, int col)
    {
        const int vector = col / 4;
        const int permuted_row = (row & 15) ^ ((vector & 6) << 1);
        return (row / 16) * (16 * kLdsRowBytes) + vector * (16 * kLdsVectorBytes) +
               permuted_row * kLdsVectorBytes + (col & 3) * sizeof(ODataType);
    }

    template <bool UseBuffer>
    CK_TILE_DEVICE static void DrainChunk(const char* slab, ODataType* d_ptr,
                                          int ldd, int rows, int cols, int row_base,
                                          int col_base, int lane)
    {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const int lane_row = lane / kColsPerRow;
        const int lane_col = (lane % kColsPerRow) * kEpiElemsPerLane;
        EpiVec8 values[kPasses];
        ck_tile::static_for<0, kPasses, 1>{}([&](auto pass) {
            ck_tile::static_for<0, 2, 1>{}([&](auto q) {
                const auto* ptr = slab + LdsOffset(pass.value * kRowsPerPass + lane_row,
                                                   lane_col + q.value * 4);
                uint64_t pair;
                ck_tile::smem_load<8>{}(pair, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr)), 0);
                values[pass.value].q[q.value] = static_cast<int64_t>(pair);
            });
        });
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        const uint64_t span = (uint64_t(kChunkRows - 1) * ldd + kWaveN) * sizeof(ODataType);
        if(UseBuffer && rows - row_base >= kChunkRows && cols - col_base >= kWaveN && span <= UINT32_MAX)
        {
            auto* base = d_ptr + ck_tile::long_index_t(row_base) * ldd + col_base;
            const auto resource = ck_tile::make_wave_buffer_resource(base, static_cast<uint32_t>(span));
            const uint32_t offset = (lane_row * uint32_t(ldd) + lane_col) * sizeof(ODataType);
            const uint32_t step = kRowsPerPass * uint32_t(ldd) * sizeof(ODataType);
#pragma unroll
            for(int pass = 0; pass < kPasses; ++pass)
            {
                const auto data = ck_tile::bit_cast<ck_tile::int32x4_t>(values[pass]);
                asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen"
                             :: "v"(data), "v"(offset), "s"(resource), "s"(pass * step)
                             : "memory");
            }
        }
        else
        {
            // The WASP NT contract requires full N tiles. M may end within a chunk.
            ck_tile::static_for<0, kPasses, 1>{}([&](auto pass) {
                const int row = row_base + pass.value * kRowsPerPass + lane_row;
                if(!kBoundsCheck || row < rows)
                    *reinterpret_cast<EpiVec8*>(d_ptr + ck_tile::long_index_t(row) * ldd +
                                                col_base + lane_col) = values[pass.value];
            });
        }
    }

    template <bool UseBuffer>
    struct ChunkStore
    {
        ODataType* dst;
        int ldd, rows, cols, row_base, col_base;
        void* smem;
#if defined(CK_TILE_GROUPED_GEMM_WASP_EPI_CYCLE_COUNT)
        mutable uint64_t chunk_start = 0;
#endif

        template <ck_tile::index_t M>
        CK_TILE_DEVICE void operator()(ck_tile::number<M>, int consumer, const AccTile& acc) const
        {
            const int lane = ck_tile::get_lane_id();
            char* slab = static_cast<char*>(smem) + consumer * kSlabBytesPerWave;
            constexpr int stripe = M % kStripesPerChunk;
            constexpr int chunk = M / kStripesPerChunk;
#if defined(CK_TILE_GROUPED_GEMM_WASP_EPI_CYCLE_COUNT)
            if constexpr(stripe == 0)
                asm volatile("s_memtime %0" : "=s"(chunk_start) :: "memory");
#endif
            const int row = stripe * 16 + (lane & 15);
            ck_tile::static_for<0, kSubN, 1>{}([&](auto n) {
                ck_tile::static_for<0, 4, 1>{}([&](auto c) {
                    const int col = n.value * 16 + 4 * c.value + (lane >> 4);
                    const auto value = acc.v[M * kSubN + n.value][c.value];
                    auto* out = reinterpret_cast<ODataType*>(slab + LdsOffset(row, col));
                    if constexpr(std::is_same_v<ODataType, ck_tile::bf16_t>)
                        *out = ck_tile::bit_cast<ODataType>(FloatToBf16RneNonNan(value));
                    else
                        *out = ck_tile::type_convert<ODataType>(value);
                });
            });
            if constexpr(stripe + 1 == kStripesPerChunk)
            {
#if defined(CK_TILE_GROUPED_GEMM_WASP_EPI_CYCLE_COUNT)
                uint64_t issued, end;
                asm volatile("s_memtime %0" : "=s"(issued) :: "memory");
#endif
                DrainChunk<UseBuffer>(slab, dst, ldd, rows, cols, row_base + chunk * kChunkRows,
                           col_base + consumer * kWaveN, lane);
#if defined(CK_TILE_GROUPED_GEMM_WASP_EPI_CYCLE_COUNT)
                asm volatile("s_memtime %0" : "=s"(end) :: "memory");
                const auto cta = ck_tile::get_block_id();
                const int idx = (cta * 16 + ck_tile::get_warp_id()) * 9;
                if(cta < 1024 && lane == 0)
                {
                    g_wasp_epi_cycles[idx + 2 * chunk] = issued - chunk_start;
                    g_wasp_epi_cycles[idx + 2 * chunk + 1] = end - issued;
                }
                if constexpr(M + 1 == AccTile::kMIters)
                {
                    uint64_t drained;
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_memtime %0" : "=s"(drained) :: "memory");
                    if(cta < 1024 && lane == 0)
                        g_wasp_epi_cycles[idx + 8] = drained - end;
                }
#endif
            }
        }
    };

    // The paired tail consumes slot 1 and stages output in slot 0. A missing
    // common K (heterogeneous groups) or an odd stage count uses post-K stores.
    // Keep the K512 post-K schedule. Full chunks use the buffer store in both schedules.
    template <typename Launch>
    CK_TILE_HOST static auto LaunchWithStoreSchedule(int k, const Launch& launch)
    {
        if(!Pipeline::HasPairedStages(k))
            return launch(ck_tile::null_type{}, std::false_type{});
        if(k == 512)
            return launch(ck_tile::null_type{}, std::true_type{});
        return launch(ChunkStore<true>{}, std::true_type{});
    }


    // Entry point. Called by GroupedGemmKernel on EVERY wave of the workgroup
    // (grouped_gemm_kernel.hpp:943-947, no role guard there), so the filter is
    // ours. Contains no workgroup barrier on purpose.
    // ------------------------------------------------------------------
#if defined(CK_TILE_GROUPED_GEMM_WASP_DIRECT_STORE)
    // ------------------------------------------------------------------
    // Debug path: store the accumulator straight to DRAM with no LDS staging.
    // 128 scalar stores per lane, i.e. deliberately slow -- but it answers the
    // one question that bisects this port: is the ACCUMULATOR itself right?
    // Same failure pattern as the staged path  -> the compute is wrong.
    // Pattern disappears                        -> the staging is wrong.
    // Not for production; no coalescing, no XOR swizzle.
    // ------------------------------------------------------------------
    template <typename OWindow, typename AccTile_, typename DWindow>
    CK_TILE_DEVICE void operator()(OWindow& o_window,
                                   const AccTile_& acc_tile,
                                   const DWindow&,
                                   void* = nullptr) const
    {
        const ck_tile::index_t wid = ck_tile::get_warp_id();
        if(wid < Pipeline::kNumProducerWaves)
        {
            return;
        }
        const ck_tile::index_t consumer_id = wid - Pipeline::kNumProducerWaves;
        const ck_tile::index_t lane        = ck_tile::get_lane_id();

        auto o_view        = o_window.get_bottom_tensor_view();
        const auto& o_desc = o_view.get_tensor_descriptor();
        const auto block_org = o_window.get_window_origin();

        // Raw base, no window origin: see the staged path for why adding it
        // again double counts the tile's row offset.
        auto* d_ptr = o_view.get_buffer_view().p_data_;
        const ck_tile::index_t ldd = o_desc.calculate_offset(ck_tile::make_multi_index(1, 0)) -
                                     o_desc.calculate_offset(ck_tile::make_multi_index(0, 0));
        [[maybe_unused]] const ck_tile::index_t M = o_desc.get_lengths()[ck_tile::number<0>{}];
        [[maybe_unused]] const ck_tile::index_t N = o_desc.get_lengths()[ck_tile::number<1>{}];

        const ck_tile::index_t row_in_tile = lane & 15;
        const ck_tile::index_t col_quad    = lane >> 4;
        const ck_tile::index_t col_base    = block_org[1] + consumer_id * kWaveN;

#pragma unroll
        for(int m = 0; m < static_cast<int>(AccTile::kMIters); ++m)
        {
            const ck_tile::index_t row = block_org[0] + m * 16 + row_in_tile;
            if constexpr(kBoundsCheck)
            {
                if(row >= M)
                {
                    continue;
                }
            }
#pragma unroll
            for(int n = 0; n < static_cast<int>(AccTile::kNIters); ++n)
            {
#pragma unroll
                for(int c = 0; c < 4; ++c)
                {
                    const ck_tile::index_t col = col_base + n * 16 + 4 * c + col_quad;
                    if(!kBoundsCheck || col < N)
                    {
                        d_ptr[row * ldd + col] = ck_tile::type_convert<ODataType>(
                            acc_tile.v[m * static_cast<int>(AccTile::kNIters) + n][c]);
                    }
                }
            }
        }
    }
#else
    template <typename OWindow, typename AccTile_, typename DWindow>
    CK_TILE_DEVICE void operator()(OWindow& o_window,
                                   const AccTile_& acc_tile,
                                   const DWindow&,
                                   void* p_smem = nullptr) const
    {
        const ck_tile::index_t wid = ck_tile::get_warp_id();
        if(wid < Pipeline::kNumProducerWaves)
        {
            return;   // producer waves own no output
        }
        // Only used by the DEBUG_RECORD block below; store_raw recomputes its
        // own. Keep for that diagnostic without tripping -Wunused otherwise.
        [[maybe_unused]] const ck_tile::index_t consumer_id =
            wid - Pipeline::kNumProducerWaves;
        [[maybe_unused]] const ck_tile::index_t lane = ck_tile::get_lane_id();

        auto o_view           = o_window.get_bottom_tensor_view();
        const auto& o_desc    = o_view.get_tensor_descriptor();
        const auto block_org  = o_window.get_window_origin();

        // d_ptr is deliberately the RAW tensor base, WITHOUT the window origin:
        // row_global and col_global below are already GLOBAL (they start at
        // block_org), so adding the origin again double counts it. That is
        // invisible for the first tile (origin 0) and pushes every store of
        // every later tile out of the buffer -- which then looks like "the
        // second m-tile was never written".
        auto* d_ptr = o_view.get_buffer_view().p_data_;
        const ck_tile::index_t ldd = o_desc.calculate_offset(ck_tile::make_multi_index(1, 0)) -
                                     o_desc.calculate_offset(ck_tile::make_multi_index(0, 0));
        const ck_tile::index_t M = o_desc.get_lengths()[ck_tile::number<0>{}];
        const ck_tile::index_t N = o_desc.get_lengths()[ck_tile::number<1>{}];

#if defined(CK_TILE_GROUPED_GEMM_WASP_DEBUG_RECORD)
        {
            const int cta = static_cast<int>(ck_tile::get_block_id());
            if(lane == 0 && cta >= 0 && cta < 128)
            {
                const auto p_data_low = static_cast<int>(
                    reinterpret_cast<uintptr_t>(o_view.get_buffer_view().p_data_) & 0xFFFFFFFFu);
                const auto d_ptr_low = static_cast<int>(
                    reinterpret_cast<uintptr_t>(d_ptr) & 0xFFFFFFFFu);
                g_wasp_dbg_waves[cta * 16 + static_cast<int>(wid)] = 1;
                g_wasp_dbg[cta * 10 + 0] = 1;
                g_wasp_dbg[cta * 10 + 1] = static_cast<int>(block_org[0]);
                g_wasp_dbg[cta * 10 + 2] = static_cast<int>(M);
                g_wasp_dbg[cta * 10 + 3] = static_cast<int>(N);
                g_wasp_dbg[cta * 10 + 4] = static_cast<int>(ldd);
                g_wasp_dbg[cta * 10 + 5] = static_cast<int>(
                    o_desc.calculate_offset(ck_tile::make_multi_index(block_org[0], block_org[1])));
                g_wasp_dbg[cta * 10 + 6] = p_data_low;
                g_wasp_dbg[cta * 10 + 7] = d_ptr_low;
                g_wasp_dbg[cta * 10 + 8] = static_cast<int>(block_org[1]);
                g_wasp_dbg[cta * 10 + 9] = static_cast<int>(consumer_id);
                // Proof of life: can this CTA's epilogue reach its own output
                // region at all? If the host does not see 777 here, the global
                // store itself is being lost, and no amount of bound/offset
                // reasoning matters.
                d_ptr[0] = ck_tile::type_convert<ODataType>(777.0F);
            }
        }
#endif

        store_raw(d_ptr, ldd, M, N, block_org[0], block_org[1], acc_tile, p_smem);
    }

    // Raw-pointer store core: the staged writeback fed by SCALARS instead of an
    // output tile window. `d_ptr` is the RAW tensor base (NO tile origin folded
    // in) -- row/col below are global and already start at row_base/col_base, so
    // adding the origin again would double-count it. row_base/col_base are the
    // tile's global row/col origin (block_org[0]/[1]). The grouped kernel's
    // RunGemmWasp path calls this directly with kargs-derived scalars, so no
    // output tile-window object is built or kept live.
    //
    // The role filter lives HERE (not only in the window
    // operator() above): RunGemmWasp calls store_raw directly on EVERY wave of
    // the workgroup, so producer waves (wid < kNumProducerWaves) must be dropped
    // here, exactly as the window path drops them before extracting the window.
#endif   // CK_TILE_GROUPED_GEMM_WASP_DIRECT_STORE

    CK_TILE_DEVICE static void store_raw(ODataType* d_ptr,
                                         ck_tile::index_t ldd,
                                         ck_tile::index_t M,
                                         ck_tile::index_t N,
                                         ck_tile::index_t row_base,
                                         ck_tile::index_t col_base,
                                         const AccTile& acc_tile,
                                         void* p_smem)
    {
        const ck_tile::index_t wid = ck_tile::get_warp_id();
        if(wid < Pipeline::kNumProducerWaves)
        {
            return;   // producer waves own no output
        }
        const ck_tile::index_t consumer_id = wid - Pipeline::kNumProducerWaves;
        const ChunkStore<true> store{d_ptr, ldd, M, N, row_base, col_base, p_smem};
        ck_tile::static_for<0, AccTile::kMIters, 1>{}([&](auto m) { store(m, consumer_id, acc_tile); });
    }
};
