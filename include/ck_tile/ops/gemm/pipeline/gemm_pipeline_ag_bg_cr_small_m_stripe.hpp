// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_small_m.hpp"

namespace ck_tile {
enum class SmallMStripePolicy { Standard, DeferA, FactorBStride };

// Long-K SmallM stripe: each wave owns 32 disjoint M rows and all BlockN columns.
// A is loaded directly into MMAC registers once; B is cooperatively DMA-loaded
// into two 32 KiB LDS slots. Each compute chunk reads eight B vectors per lane.
template <int Waves, bool VirtualA, bool Transpose, int StageK = 64,
          SmallMStripePolicy Policy = SmallMStripePolicy::Standard>
struct GemmPipelineAgBgCrSmallMStripe
{
    using Helper = GemmPipelineAgBgCrSmallM<32, 64, StageK>;
    using Dword4 = typename Helper::Dword4;
    using Payload = typename Helper::Payload;
    using Acc = typename Helper::Acc;
    static_assert(StageK == 64 || StageK == 128);
    static constexpr int WaveM = 32, BlockN = StageK == 64 ? 256 : 128;
    static constexpr int MR = WaveM / 16, NR = BlockN / 16, KR = StageK / 32;
    static constexpr int ChunkNR = 8 / KR;
    static constexpr int OutputNR = 4; // 16x64 epilogue slab per wave
    static_assert(NR / ChunkNR == 4);
    static constexpr int StageBytes = BlockN * StageK * 2;
    static constexpr int SharedLoads = StageBytes / (Waves * 1024);
    static constexpr int Loads = SharedLoads + MR * KR;
    static constexpr int SmemBytes = 2 * StageBytes;
    static_assert(Waves == 4 || Waves == 8);
    static_assert(Waves * 16 * 64 * 2 <= SmemBytes);
    struct DirectStage { Payload a[MR][KR]; };
    struct BChunk { Payload b[ChunkNR][KR]; };
    struct Addresses
    {
        uint32_t a[MR][KR], b[SharedLoads];
        uint32_t acol[KR], bcol[SharedLoads], lds_wave;
    };

    template <int Count>
    CK_TILE_DEVICE static void WaitVmem()
    {
        static_assert(Count >= 0 && Count <= 63);
        __builtin_amdgcn_s_waitcnt(0x0f70 | (Count & 15) | ((Count & 48) << 10));
    }
    CK_TILE_DEVICE static void WaitLds()
    {
        __builtin_amdgcn_s_waitcnt(0xc07f);
    }
    CK_TILE_DEVICE static void Publish()
    {
        WaitLds();
        __builtin_amdgcn_s_barrier();
    }
    CK_TILE_DEVICE static Dword4 StripeResource(const void* p, int stride, int rows)
    {
        auto r = Helper::template CooperativeResource<true>(p, stride, rows);
        if constexpr(VirtualA)
        {
            const uint32_t bytes = uint32_t(stride) * 2;
            if(bytes >= 64 && !(bytes <= 0x3fff && (bytes & (bytes - 1)) == 0))
            {
                const uint32_t divisor = bytes & (uint32_t(0) - bytes);
                const uint32_t virtual_bytes = divisor < 8192 ? divisor : 8192;
                r[1] = int32_t((uint32_t(r[1]) & 0x8000ffffu) |
                               (virtual_bytes << 16) | (1u << 30));
            }
        }
        return r;
    }
    template <bool Aligned>
    CK_TILE_DEVICE static Addresses MakeAddresses(int M, int N, int lda, int ldb, int nbase)
    {
        const int wave = threadIdx.x / 64, lane = threadIdx.x & 63;
        Addresses v;
        v.lds_wave = __builtin_amdgcn_readfirstlane(wave * 1024);
        static_for<0, KR, 1>{}([&](auto q) {
            const int acol = (lane >> 4) * 8 + q * 32;
            if constexpr(!Aligned) v.acol[q] = acol;
            static_for<0, MR, 1>{}([&](auto m) {
                const int row = wave * WaveM + m * 16 + (lane & 15);
                uint32_t offset = row < M ? (row * lda + acol) * 2 : 0x80000000u;
                asm volatile("" : "+v"(offset));
                v.a[m][q] = offset;
            });
        });
        static_for<0, SharedLoads, 1>{}([&](auto i) {
            const int panel = i * Waves + wave;
            constexpr int vectors_per_row = StageK / 8;
            const int vector = panel * 64 + lane;
            const int row = vector / vectors_per_row;
            const int col = ((vector % vectors_per_row) ^ (row % vectors_per_row)) * 8;
            uint32_t offset = nbase + row < N ? ((nbase + row) * ldb + col) * 2 : 0x80000000u;
            asm volatile("" : "+v"(offset));
            v.b[i] = offset;
            if constexpr(!Aligned) v.bcol[i] = col;
        });
        return v;
    }
    template <bool Aligned, bool LoadB = true, bool LoadA = true>
    CK_TILE_DEVICE static void Fetch(DirectStage& a, Dword4 ar, Dword4 br, int K,
                                      int k, uint32_t base, const Addresses& v)
    {
        if constexpr(LoadB)
        {
            static_for<0, SharedLoads, 1>{}([&](auto i) {
                const uint32_t offset = Aligned || k + v.bcol[i] < uint32_t(K) ? v.b[i] : 0x80000000u;
                Helper::LoadToLds(base + v.lds_wave + i * Waves * 1024, offset, br, k * 2);
            });
        }
        if constexpr(LoadA)
        {
            static_for<0, MR, 1>{}([&](auto m) {
                static_for<0, KR, 1>{}([&](auto q) {
                    const uint32_t offset = Aligned || k + v.acol[q] < uint32_t(K) ? v.a[m][q] : 0x80000000u;
                    a.a[m][q].words = llvm_amdgcn_raw_buffer_load_i32x4(ar, offset, k * 2, 0);
                });
            });
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    template <int Chunk>
    CK_TILE_DEVICE static void ReadB(BChunk& b, const char* smem)
    {
        const int lane = threadIdx.x & 63;
        static_for<0, ChunkNR, 1>{}([&](auto n) {
            const int row = Chunk * ChunkNR * 16 + n * 16 + (lane & 15);
            static_for<0, KR, 1>{}([&](auto q) {
                b.b[n][q].words = *reinterpret_cast<const Dword4*>(smem +
                    Helper::LdsOffset(row, (lane >> 4) + q * 4));
            });
        });
        __builtin_amdgcn_sched_barrier(0);
    }
    template <int Chunk>
    CK_TILE_DEVICE static void Compute(const DirectStage& a, const BChunk& b, Acc (&c)[MR][NR])
    {
#if defined(__gfx936__)
        static_for<0, KR, 1>{}([&](auto q) {
            static_for<0, 2, 1>{}([&](auto h) {
                static_for<0, MR, 1>{}([&](auto m) {
                    static_for<0, ChunkNR, 1>{}([&](auto n) {
                        if constexpr(Transpose)
                            c[m][Chunk * ChunkNR + n] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                                b.b[n][q].half[h], a.a[m][q].half[h], c[m][Chunk * ChunkNR + n]);
                        else
                            c[m][Chunk * ChunkNR + n] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                                a.a[m][q].half[h], b.b[n][q].half[h], c[m][Chunk * ChunkNR + n]);
                    });
                });
            });
        });
        __builtin_amdgcn_sched_barrier(0);
#else
        (void)a;
        (void)b;
        (void)c;
#endif
    }
    template <class Prefetch>
    CK_TILE_DEVICE static void Consume(const DirectStage& a, Acc (&c)[MR][NR], const char* smem,
                                       Prefetch prefetch)
    {
        BChunk b[2];
        ReadB<0>(b[0], smem);
        static_for<1, 4, 1>{}([&](auto chunk) {
            ReadB<chunk.value>(b[chunk.value % 2], smem);
            if constexpr(chunk.value == 2)
                prefetch();
            // Both stage shapes issue eight LDS reads per chunk.
            __builtin_amdgcn_s_waitcnt(0xc87f);
            Compute<chunk.value - 1>(a, b[(chunk.value - 1) % 2], c);
        });
        WaitLds();
        Compute<3>(a, b[1], c);
    }
    template <bool Aligned>
    CK_TILE_DEVICE static void Run(const bf16_t* a, const bf16_t* b, bf16_t* out,
                                     int M, int N, int K, int lda, int ldb, int ldc,
                                     int nbase, char* smem)
    {
        const auto ar = StripeResource(a, lda, M);
        const auto br = (Policy == SmallMStripePolicy::FactorBStride && ldb % 32 == 0)
                            ? StripeResource(b, ldb, N)
                            : Helper::template CooperativeResource<true>(b, ldb, N);
        const auto v = MakeAddresses<Aligned>(M, N, lda, ldb, nbase);
        const uint32_t base = uint32_t(reinterpret_cast<uintptr_t>(smem));
        const int stages = (K + StageK - 1) / StageK;
        DirectStage direct[2];
        Acc c[MR][NR]{};
        Fetch<Aligned>(direct[0], ar, br, K, 0, base, v);
        if(stages > 1) Fetch<Aligned>(direct[1], ar, br, K, StageK, base + StageBytes, v);
        // Prime stage zero while the other slot may still be in flight.
        if(stages > 1) WaitVmem<Loads>();
        else WaitVmem<0>();
        Publish();
        const auto no_prefetch = [] {};
        Consume(direct[0], c, smem, no_prefetch);
        int t = 1;
        for(; t + 2 < K / StageK; t += 2)
        {
            static_for<0, 2, 1>{}([&](auto u) {
                constexpr int current = (u.value + 1) % 2, future = u.value;
                WaitVmem<0>();
                Publish();
                // Delay next-stage A until the third LDS chunk of current B has been requested.
                constexpr bool delay_a = Policy == SmallMStripePolicy::DeferA;
                const int next_k = (t + u + 1) * StageK;
                const auto dst = base + future * StageBytes;
                Fetch<true, true, !delay_a>(direct[future], ar, br, K, next_k, dst, v);
                Consume(direct[current], c, smem + current * StageBytes, [&] {
                    if constexpr(delay_a)
                        Fetch<true, false, true>(direct[future], ar, br, K, next_k, dst, v);
                });
            });
        }
        for(; t < stages; t += 2)
        {
            static_for<0, 2, 1>{}([&](auto u) {
                constexpr int current = (u.value + 1) % 2, future = u.value;
                const int stage = t + u;
                if(stage < stages)
                {
                    WaitVmem<0>();
                    Publish();
                    if(stage + 1 < stages)
                        Fetch<Aligned>(direct[future], ar, br, K, (stage + 1) * StageK,
                                       base + future * StageBytes, v);
                    Consume(direct[current], c, smem + current * StageBytes, no_prefetch);
                }
            });
        }
        // No input DMA remains. All waves finish reading B before output reuse.
        Publish();
        const int wave = threadIdx.x / 64, lane = threadIdx.x & 63;
        char* epi = smem + wave * 16 * 64 * 2;
        // Same raw-buffer descriptor and conservative guard as reviewed cooperative output.
        // Full N tile + aligned base/row stride proves every packed 16-byte store is valid.
        // Full CTA M extent also makes every row valid, allowing one uniform fast branch.
        const uint64_t output_span = uint64_t(M) * uint64_t(ldc) * 2;
        const bool use_buffer = output_span <= 0x7fffffffu &&
            (reinterpret_cast<uintptr_t>(out) & 15) == 0 && (ldc & 7) == 0 &&
            uint64_t(nbase) + uint64_t(BlockN) <= uint64_t(N);
        const uint64_t output_address = reinterpret_cast<uintptr_t>(out);
        const Dword4 output_resource{int32_t(output_address), int32_t(output_address >> 32),
            int32_t(output_span <= 0x7fffffffu ? output_span : 0), 0x00020000};
        const auto emit = [&](auto full_buffer) {
        static_for<0, MR, 1>{}([&](auto m) {
            static_for<0, NR / OutputNR, 1>{}([&](auto chunk) {
                // Each wave reuses only its own 16x64 slab between chunks.
                WaitLds();
                static_for<0, OutputNR, 1>{}([&](auto n) {
                    static_for<0, 4, 1>{}([&](auto j) {
                        const int row = Transpose ? (lane >> 4) + j * 4 : lane & 15;
                        const int col = n * 16 + (Transpose ? lane & 15 : (lane >> 4) + j * 4);
                        uint16_t value;
                        if constexpr(CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT ==
                                     CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
                            value = Helper::FastBf16(c[m][chunk * OutputNR + n][j.value]);
                        else
                            value = bit_cast<uint16_t>(type_convert<bf16_t>(
                                c[m][chunk * OutputNR + n][j.value]));
                        *reinterpret_cast<uint16_t*>(epi + Helper::OutputOffset(row, col)) = value;
                    });
                });
                WaitLds();
                static_for<0, 2, 1>{}([&](auto q) {
                    const int vector = q * 64 + lane;
                    const int row = vector / 8, col = (vector % 8) * 8;
                    Payload pack;
                    pack.words = *reinterpret_cast<const Dword4*>(epi + Helper::OutputOffset(row, col));
                    const int out_row = wave * WaveM + m * 16 + row;
                    const int out_col = nbase + chunk * 64 + col;
                    if constexpr(decltype(full_buffer)::value)
                    {
                        const uint32_t offset = (uint32_t(out_row) * uint32_t(ldc) +
                                                 uint32_t(out_col)) * 2;
                        llvm_amdgcn_raw_buffer_store_i32x4(pack.words, output_resource,
                                                           offset, 0, 0);
                    }
                    else if(out_row < M && out_col < N)
                    {
                        if(use_buffer)
                        {
                            const uint32_t offset = (uint32_t(out_row) * uint32_t(ldc) +
                                                     uint32_t(out_col)) * 2;
                            llvm_amdgcn_raw_buffer_store_i32x4(pack.words, output_resource,
                                                               offset, 0, 0);
                        }
                        else
                        {
                            auto* dest = out + size_t(out_row) * ldc + out_col;
                            if((reinterpret_cast<uintptr_t>(dest) & 15) == 0 && out_col + 8 <= N)
                                __builtin_memcpy(__builtin_assume_aligned(dest, 16),
                                                 &pack.words, sizeof(pack.words));
                            else
                                static_for<0, 8, 1>{}([&](auto x) {
                                    if(out_col + x < N)
                                        reinterpret_cast<uint16_t*>(dest)[x] = pack.half[x / 4][x % 4];
                                });
                        }
                    }
                });
                __builtin_amdgcn_sched_barrier(0);
            });
        });
        };
        if(use_buffer && M == Waves * WaveM) emit(std::true_type{});
        else emit(std::false_type{});
    }
};
}
