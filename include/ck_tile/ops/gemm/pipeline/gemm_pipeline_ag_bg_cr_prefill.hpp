// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_small_m.hpp"

namespace ck_tile {

// gfx936 BF16 NT prefill pipeline. All waves load both operands and compute.
// By default, eight waves own 64x128 output tiles within a 256x256 CTA.
// The MMAC operand order is B first, making neighboring output lanes cover N.
// VectorEpilogue is an optional LDS transpose/store control; the default writes
// converted BF16 values directly from accumulators using buffer_store_short
// when the C descriptor fits below 2 GiB, retaining a global-store fallback.
//
// Run contract (checked by the caller, not by this device entry):
// - BlockSize threads; smem provides SmemBytes aligned to at least 16 bytes.
// - M == BlockM. A/out already point at this CTA's M origin. n_base >= 0 is a
//   multiple of BlockN, N >= n_base + BlockN, K >= 64, K divisible by 32.
// - Logical A[M,K] and B[N,K] both have contiguous K. A/B are 16-byte aligned;
//   lda/ldb count BF16 elements, are at least K, and are divisible by eight.
// - M*lda*2 and N*ldb*2, including each final row's stride padding, are both
//   strictly below 2 GiB, as required by the raw input buffer descriptors.
// - out is BF16-aligned, ldc >= N, and the complete BlockM x BlockN tile is
//   valid. C = A*B^T with alpha=1, beta=0, no split-K and no input/output alias.
//   A 16-byte-aligned out and ldc divisible by eight enable vector stores in
//   VectorEpilogue; otherwise its existing scalar store fallback is retained.
//
// In the default configuration each LDS slot has A[256,32] plus B[256,32]:
// 32 KiB per slot and 64 KiB in total. Each of two register operand banks
// holds 4 A and 8 B fragments of 16 bytes per lane: 192 bytes / 48 VGPR per
// bank, 384 bytes / 96 VGPR total. Accumulators use 128 further VGPR per lane.
//
// The two-step K loop preloads the next register bank, then issues MMACs
// from the current bank. A full LDS wait makes the next bank ready. When t+2
// exists, VM count zero and a CTA barrier publish it and release every read
// of t+1; only then may the t+3 refill overwrite t+1's LDS slot. The Full
// steady steps remove branches only when that refill is known to exist.
//
// There are no dummy transfers. The final two steps have no new stage to
// publish or slot to overwrite, so they only drain the last operand read
// locally. All real global reads retired at the preceding publication
// barrier. For T=K/32==2, the prologue already published both stages and
// there is no refill; the same argument applies. Direct output never reuses
// LDS and needs no final CTA barrier. VectorEpilogue reuses LDS across waves
// and therefore retains its full drain/barrier before writing the slab.
// Total CTA barriers: T for direct output, T+1 for VectorEpilogue.
// TileSize=128 is an experimental occupancy control. Eight waves use 32x64
// wave tiles; four waves use 64x64 wave tiles. Both retain the K32 ring and
// use 32 KiB LDS. The default remains the measured 256x256 / eight-wave path.
template <bool VectorEpilogue = false, int TileSize = 256, int NumWaves = 8>
struct GemmPipelineAgBgCrPrefill
{
    static_assert((TileSize == 256 && NumWaves == 8) ||
                  (TileSize == 128 && (NumWaves == 4 || NumWaves == 8)));
    static_assert(!VectorEpilogue || TileSize == 256,
                  "The vector epilogue is only supported for the original tile");
    static constexpr index_t BlockM    = TileSize;
    static constexpr index_t BlockN    = TileSize;
    static constexpr index_t Waves     = NumWaves;
    static constexpr index_t BlockSize = Waves * 64;
    static constexpr index_t KPerStage = 32;
    static constexpr index_t WaveM     = BlockM / (Waves / 2);
    static constexpr index_t WaveN     = BlockN / 2;
    static constexpr index_t MFragments = WaveM / 16;
    static constexpr index_t NFragments = WaveN / 16;
    static constexpr index_t LoadRounds = BlockM / (Waves * 16);
    static constexpr index_t LoadBytes  = Waves * 1024;
    static constexpr index_t ABytes     = BlockM * KPerStage * 2;
    static constexpr index_t StageBytes = (BlockM + BlockN) * KPerStage * 2;
    static constexpr index_t SmemBytes = 2 * StageBytes;

    using Resource = int32_t __attribute__((ext_vector_type(4)));
    using Operand  = uint16_t __attribute__((ext_vector_type(4)));
    using Fragment = uint16_t __attribute__((ext_vector_type(8)));
    using Acc      = float __attribute__((ext_vector_type(4)));
    using Helpers  = GemmPipelineAgBgCrSmallM<64, 64, 32>;

    struct Operands
    {
        Fragment a[2][MFragments];
        Fragment b[2][NFragments];
    };
    struct Accumulators
    {
        Acc c[MFragments][NFragments];
    };
    struct Addresses
    {
        Resource ar, br;
        uint32_t a_offset[LoadRounds], b_offset[LoadRounds];
        uint32_t a_read, b_read;
        uint32_t a_lds, b_lds;
        int stages;
    };

    template <int Count>
    CK_TILE_DEVICE static void WaitVmem()
    {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(%0)" :: "n"(Count) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
    CK_TILE_DEVICE static void WaitLds()
    {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
    CK_TILE_DEVICE static void Barrier()
    {
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_barrier" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
    }

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winline-asm"
    CK_TILE_DEVICE static void Dma(uint32_t lds,
                                   uint32_t offset,
                                   Resource resource,
                                   uint32_t k_bytes)
    {
        const uint32_t uniform_k = __builtin_amdgcn_readfirstlane(k_bytes);
        asm volatile("s_mov_b32 m0, %0\n\t"
                     "buffer_load_dwordx4 %1, %2, %3 offen lds\n"
                     :: "s"(lds), "v"(offset), "s"(resource), "s"(uniform_k)
                     : "memory", "m0");
    }
#pragma clang diagnostic pop

    template <int Slot>
    CK_TILE_DEVICE static void Fetch(const Addresses& s, int stage)
    {
        static_for<0, LoadRounds, 1>{}([&](auto i) {
            Dma(s.a_lds + Slot * StageBytes + i * LoadBytes,
                s.a_offset[i], s.ar, uint32_t(stage * 64));
            Dma(s.b_lds + Slot * StageBytes + i * LoadBytes,
                s.b_offset[i], s.br, uint32_t(stage * 64));
        });
    }

    template <int Offset>
    CK_TILE_DEVICE static Fragment ReadB128(uint32_t base)
    {
        Fragment value;
        asm volatile("ds_read_b128 %0, %1 offset:%2"
                     : "=v"(value) : "v"(base), "n"(Offset) : "memory");
        return value;
    }
    template <int Slot, int Bank>
    CK_TILE_DEVICE static void Read(const Addresses& s, Operands& operands)
    {
        static_for<0, MFragments, 1>{}([&](auto m) {
            operands.a[Bank][m] = ReadB128<Slot * StageBytes + m.value * 1024>(s.a_read);
        });
        static_for<0, NFragments, 1>{}([&](auto n) {
            operands.b[Bank][n] = ReadB128<Slot * StageBytes + n.value * 1024>(s.b_read);
        });
    }

    template <int Half>
    CK_TILE_DEVICE static Operand HalfOperand(Fragment value)
    {
        return __builtin_shufflevector(value, value,
                                      Half * 4, Half * 4 + 1,
                                      Half * 4 + 2, Half * 4 + 3);
    }
    template <int Bank, bool First>
    CK_TILE_DEVICE static void Compute(const Operands& operands, Accumulators& accumulators)
    {
#if defined(__gfx936__)
        Acc zero{};
        if constexpr(First)
            asm volatile("" : "+v"(zero));
        // Each lane owns eight contiguous K values. Two K16 MMAC reductions
        // consume their low/high four values, with identical A/B K ordering.
        static_for<0, 2, 1>{}([&](auto half) {
            static_for<0, MFragments, 1>{}([&](auto m) {
                static_for<0, NFragments, 1>{}([&](auto n) {
                    const auto initial = First && half.value == 0 ? zero : accumulators.c[m][n];
                    const Operand av = HalfOperand<half.value>(operands.a[Bank][m]);
                    const Operand bv = HalfOperand<half.value>(operands.b[Bank][n]);
                    accumulators.c[m][n] = __builtin_hcu_mmac_f32_16x16x16_bf16(bv, av, initial);
                });
            });
        });
        __builtin_amdgcn_sched_barrier(0);
#else
        (void)operands;
        (void)accumulators;
#endif
    }

    template <int Position, bool First = false, bool Full = false>
    CK_TILE_DEVICE static void Step(const Addresses& s,
                                    Operands& operands,
                                    Accumulators& accumulators,
                                    int stage)
    {
        constexpr int bank = Position % 2;
        // Full is used only when t+3 exists. All four conditions then fold
        // away, preserving the original steady-state issue order.
        if(Full || stage + 1 < s.stages)
            Read<(Position + 1) % 2, (Position + 1) % 2>(s, operands);
        Compute<bank, First>(operands, accumulators);
        if(Full || stage + 1 < s.stages)
            WaitLds();
        // Publish t+2 and release all reads of t+1 only when another stage
        // exists to publish. If t+3 exists, its refill follows this barrier.
        if(Full || stage + 2 < s.stages)
        {
            WaitVmem<0>();
            Barrier();
        }
        if(Full || stage + 3 < s.stages)
            Fetch<(Position + 3) % 2>(s, stage + 3);
    }

    CK_TILE_DEVICE static void Loop(const Addresses& s,
                                    Operands& operands,
                                    Accumulators& accumulators)
    {
        Step<0, true>(s, operands, accumulators, 0);
        if(s.stages > 1)
            Step<1>(s, operands, accumulators, 1);
        int stage = 2;
#pragma unroll 1
        for(; stage + 4 < s.stages; stage += 2)
        {
            Step<0, false, true>(s, operands, accumulators, stage);
            Step<1, false, true>(s, operands, accumulators, stage + 1);
        }
        // At most four stages remain after the full two-step loop.
        static_for<0, 4, 1>{}([&](auto tail) {
            if(stage + tail < s.stages)
                Step<tail.value % 2>(s, operands, accumulators, stage + tail);
        });
    }

    CK_TILE_DEVICE static uint16_t Convert(float value)
    {
        if constexpr(CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT == CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
            return Helpers::FastBf16NanClass(value);
        else
            return bit_cast<uint16_t>(type_convert<bf16_t>(value));
    }
    CK_TILE_DEVICE static int OutputOffset(int row, int col)
    {
        return row * 256 + (((col / 8) ^ (row & 15)) * 16) + (col % 8) * 2;
    }
    template <int Offset>
    CK_TILE_DEVICE static void StoreShort(Resource resource, uint32_t vaddr,
                                          uint32_t soffset, uint32_t value)
    {
        asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4"
            :: "v"(value), "v"(vaddr), "s"(resource), "s"(soffset),
               "n"(Offset) : "memory");
    }
    CK_TILE_DEVICE static void Store(const Accumulators& accumulators,
                                     bf16_t* out,
                                     int M,
                                     int N,
                                     int ldc,
                                     int n_base,
                                     char* smem)
    {
        const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
        const int wave_m = (wave / 2) * WaveM, wave_n = (wave % 2) * WaveN;
        if constexpr(VectorEpilogue)
        {
            // This epilogue reuses LDS across waves: wait until every wave
            // has completed its last input read before touching those bytes.
            WaitVmem<0>();
            WaitLds();
            Barrier();
            char* epi = smem + wave * 4096;
            static_for<0, 4, 1>{}([&](auto m) {
                static_for<0, 8, 1>{}([&](auto n) {
                    static_for<0, 4, 1>{}([&](auto j) {
                        const int row = (lane >> 4) + j * 4;
                        const int col = n * 16 + (lane & 15);
                        *reinterpret_cast<uint16_t*>(epi + OutputOffset(row, col)) =
                            Convert(accumulators.c[m][n][j.value]);
                    });
                });
                WaitLds();
                // All four b128 reads complete before any store consumes the
                // inline-asm values; lanes own contiguous 16-byte row runs.
                Resource packed[4];
                static_for<0, 4, 1>{}([&](auto q) {
                    const int vector = q * 64 + lane;
                    const int row = vector / 16, col = (vector % 16) * 8;
                    const uint32_t address = uint32_t(reinterpret_cast<uintptr_t>(epi)) +
                                             uint32_t(OutputOffset(row, col));
                    Resource value;
                    asm volatile("ds_read_b128 %0, %1" : "=v"(value)
                                 : "v"(address) : "memory");
                    packed[q] = value;
                });
                WaitLds();
                static_for<0, 4, 1>{}([&](auto q) {
                    const int vector = q * 64 + lane;
                    const int row = wave_m + m * 16 + vector / 16;
                    const int col = n_base + wave_n + (vector % 16) * 8;
                    if(row < M && col + 8 <= N)
                    {
                        auto* destination = out + size_t(row) * ldc + col;
                        if((reinterpret_cast<uintptr_t>(destination) & 15) == 0)
                            __builtin_memcpy(__builtin_assume_aligned(destination, 16),
                                             &packed[q], sizeof(Resource));
                        else
                        {
                            const auto values = bit_cast<ext_vector_t<uint16_t, 8>>(packed[q]);
                            static_for<0, 8, 1>{}([&](auto element) {
                                reinterpret_cast<uint16_t*>(destination)[element] = values[element.value];
                            });
                        }
                    }
                });
                __builtin_amdgcn_sched_barrier(0);
            });
        }
        else
        {
            // All real global loads retired at the last publication barrier.
            // The final operand bank was drained by the preceding step, and
            // direct stores do not reuse LDS. No final CTA barrier is needed.
            const uint64_t span = uint64_t(M) * uint64_t(ldc) * 2;
            if(M == BlockM && n_base + BlockN <= N && span < 0x80000000u)
            {
                const uint64_t address = reinterpret_cast<uint64_t>(out);
                const Resource resource{int32_t(address), int32_t(address >> 32),
                                        int32_t(span), 0x00020000};
                const uint32_t vaddr = uint32_t(((wave_m + (lane >> 4)) * ldc +
                    n_base + wave_n + (lane & 15)) * 2);
                static_for<0, MFragments, 1>{}([&](auto m) {
                    static_for<0, 4, 1>{}([&](auto j) {
                        const uint32_t soffset = __builtin_amdgcn_readfirstlane(
                            uint32_t((m * 16 + j * 4) * ldc * 2));
                        static_for<0, NFragments, 1>{}([&](auto n) {
                            const uint32_t value = Convert(accumulators.c[m][n][j.value]);
                            StoreShort<n.value * 32>(resource, vaddr, soffset, value);
                        });
                    });
                });
                return;
            }
            static_for<0, MFragments, 1>{}([&](auto m) {
                static_for<0, NFragments, 1>{}([&](auto n) {
                    static_for<0, 4, 1>{}([&](auto j) {
                        const int row = wave_m + m * 16 +
                                        ((lane >> 4) + j * 4);
                        const int col = n_base + wave_n + n * 16 +
                                        (lane & 15);
                        if(row < M && col < N)
                            reinterpret_cast<uint16_t*>(out)[size_t(row) * ldc + col] =
                                Convert(accumulators.c[m][n][j.value]);
                    });
                });
            });
        }
    }

    CK_TILE_DEVICE static void Run(const bf16_t* a,
                                   const bf16_t* b,
                                   bf16_t* out,
                                   index_t M,
                                   index_t N,
                                   index_t K,
                                   index_t lda,
                                   index_t ldb,
                                   index_t ldc,
                                   index_t n_base,
                                   char* smem)
    {
        const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const int lane = threadIdx.x % 64;
        Addresses s;
        s.ar = Helpers::template CooperativeResource<true, true>(a, lda, M);
        s.br = Helpers::template CooperativeResource<true, true>(b, ldb, N);
        // Four consecutive lanes cover one K32 row. The physical LDS write
        // remains lane-linear; XOR selects the matching global K subvector.
        static_for<0, LoadRounds, 1>{}([&](auto i) {
            const int load_row = i * (Waves * 16) + wave * 16 + (lane >> 2);
            const int k_vector = (lane & 3) ^ (load_row & 3);
            uint32_t a_offset = load_row < M
                ? uint32_t(load_row * lda * 2 + k_vector * 16) : 0x80000000u;
            uint32_t b_offset = uint32_t((n_base + load_row) * ldb * 2 + k_vector * 16);
            asm volatile("" : "+v"(a_offset), "+v"(b_offset));
            s.a_offset[i] = a_offset;
            s.b_offset[i] = b_offset;
        });
        const uint32_t base = __builtin_amdgcn_readfirstlane(
            uint32_t(reinterpret_cast<uintptr_t>(smem)));
        const uint32_t du = uint32_t(((lane >> 4) ^ (lane & 3)) * 16);
        s.a_read = base + uint32_t(((wave / 2) * WaveM + (lane & 15)) * 64) + du;
        s.b_read = base + ABytes + uint32_t(((wave % 2) * WaveN + (lane & 15)) * 64) + du;
        s.a_lds = base + __builtin_amdgcn_readfirstlane(uint32_t(wave * 1024));
        s.b_lds = s.a_lds + ABytes;
        s.stages = __builtin_amdgcn_readfirstlane(K / 32);
        Operands operands;
        Accumulators accumulators;

        static_for<0, 2, 1>{}([&](auto slot) { Fetch<slot.value>(s, slot); });
        // Publish both 0/1, read bank 0, and free slot 0 before priming DMA2.
        WaitVmem<0>();
        Barrier();
        Read<0, 0>(s, operands);
        WaitLds();
        Barrier();
        if(s.stages > 2)
            Fetch<0>(s, 2);
        Loop(s, operands, accumulators);
        Store(accumulators, out, M, N, ldc, n_base, smem);
    }
};

} // namespace ck_tile
