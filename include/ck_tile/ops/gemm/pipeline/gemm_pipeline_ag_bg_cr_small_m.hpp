// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

enum class SmallMPrivateLoadPolicy
{
    Register,
    DirectToLds,
};

// BF16 NT small-M pipeline for gfx936. Each wave owns a 16/32/64-row tile.
// Both load policies use one private XOR-swizzled LDS slab and the same K
// loop/output path. Register loads prefetch into VGPRs before storing to LDS;
// DirectToLds loads first retire this wave's current LDS reads, then prefetch
// directly into the slab. Waves do not share the slab or use CTA barriers.
// LLVM tracks register-load dependencies; direct LDS loads explicitly wait
// in the VMEM domain. The drained slab also rearranges BF16 vector output.
//
// Contract: positive dimensions, K and A/B row strides divisible by eight,
// 16-byte aligned inputs, at most MPerWave valid rows per invocation. K tails
// are masked in eight-element vectors; N and M tails are masked independently.
// Accumulation is FP32; the output is BF16 with alpha=1, beta=0.
template <index_t M_, index_t N_ = 16, index_t K_ = 128, bool PrefetchAfterStore_ = false>
struct GemmPipelineAgBgCrSmallM
{
    static constexpr index_t MPerWave  = M_;
    static constexpr index_t NPerWave  = N_;
    static constexpr index_t KPerStage = K_;
    static_assert(M_ == 16 || M_ == 32 || M_ == 64);
    static_assert(N_ == 16 || N_ == 32 || N_ == 64);
    static_assert(K_ == 32 || K_ == 64 || K_ == 128 || K_ == 256);
    static constexpr index_t MR        = M_ / 16;
    static constexpr index_t NR        = N_ / 16;
    static constexpr index_t KR        = K_ / 32;
    static constexpr index_t SmemBytes = (M_ + N_) * K_ * 2;
    using Dword4                       = int32_t __attribute__((ext_vector_type(4)));
    using Operand                      = uint16_t __attribute__((ext_vector_type(4)));
    using Acc                          = float __attribute__((ext_vector_type(4)));
    union alignas(16) Payload
    {
        Dword4 words;
        Operand half[2];
    };
    struct Stage
    {
        Payload a[MR][KR];
        Payload b[NR][KR];
    };

    CK_TILE_DEVICE static Dword4 RawResource(const void* p, index_t stride, index_t rows)
    {
        const uint64_t addr = reinterpret_cast<uint64_t>(p);
        return Dword4{int32_t(addr), int32_t(addr >> 32), int32_t(rows * stride * 2), 0x00020000};
    }

    template <bool Aligned>
    CK_TILE_DEVICE static void Fetch(Stage& stage,
                                     Dword4 ar,
                                     Dword4 br,
                                     index_t M,
                                     index_t N,
                                     index_t K,
                                     index_t lda,
                                     index_t ldb,
                                     index_t n_base,
                                     index_t k,
                                     index_t lane)
    {
        static_for<0, KR, 1>{}([&](auto q) {
            const index_t row  = (q * 64 + lane) / (K_ / 8);
            const index_t col  = ((q * 64 + lane) % (K_ / 8)) * 8;
            const bool k_valid = Aligned || k + col < K;
            static_for<0, MR, 1>{}([&](auto m) {
                const index_t r       = m * 16 + row;
                const uint32_t offset = (r < M && k_valid) ? (r * lda + col) * 2 : 0x80000000u;
                stage.a[m][q].words   = llvm_amdgcn_raw_buffer_load_i32x4(ar, offset, k * 2, 0);
            });
            static_for<0, NR, 1>{}([&](auto n) {
                const index_t r       = n_base + n * 16 + row;
                const uint32_t offset = (r < N && k_valid) ? (r * ldb + col) * 2 : 0x80000000u;
                stage.b[n][q].words   = llvm_amdgcn_raw_buffer_load_i32x4(br, offset, k * 2, 0);
            });
        });
    }

    CK_TILE_DEVICE static index_t LdsOffset(index_t row, index_t vector_col)
    {
        return row * K_ * 2 + ((vector_col ^ (row & (K_ / 8 - 1))) * 16);
    }

    CK_TILE_DEVICE static void
    Consume(const Stage& stage, Acc (&c)[MR][NR], char* smem, index_t lane)
    {
        static_for<0, KR, 1>{}([&](auto q) {
            const index_t row = (q * 64 + lane) / (K_ / 8);
            const index_t col = (q * 64 + lane) % (K_ / 8);
            static_for<0, MR, 1>{}([&](auto m) {
                *reinterpret_cast<Dword4*>(smem + LdsOffset(m * 16 + row, col)) =
                    stage.a[m][q].words;
            });
            static_for<0, NR, 1>{}([&](auto n) {
                *reinterpret_cast<Dword4*>(smem + M_ * K_ * 2 + LdsOffset(n * 16 + row, col)) =
                    stage.b[n][q].words;
            });
        });
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, KR, 1>{}([&](auto q) {
            Payload av[MR], bv[NR];
            static_for<0, MR, 1>{}([&](auto m) {
                av[m].words = *reinterpret_cast<const Dword4*>(
                    smem + LdsOffset(m * 16 + (lane & 15), (lane >> 4) + q * 4));
            });
            static_for<0, NR, 1>{}([&](auto n) {
                bv[n].words = *reinterpret_cast<const Dword4*>(
                    smem + M_ * K_ * 2 + LdsOffset(n * 16 + (lane & 15), (lane >> 4) + q * 4));
            });
            static_for<0, 2, 1>{}([&](auto h) {
                static_for<0, MR, 1>{}([&](auto m) {
                    static_for<0, NR, 1>{}([&](auto n) {
#if defined(__gfx936__)
                        c[m][n] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                            av[m].half[h], bv[n].half[h], c[m][n]);
#else
                        (void)c;
                        (void)m;
                        (void)n;
                        (void)h;
#endif
                    });
                });
            });
        });
        __builtin_amdgcn_sched_barrier(0);
    }

    // End the current global-load payload's lifetime before fetching the next
    // stage. The M=64 variants trade a shorter prefetch lead for fewer live
    // VGPRs. Existing specializations keep the original Consume ordering.
    CK_TILE_DEVICE static void StoreStage(const Stage& stage, char* smem, index_t lane)
    {
        static_for<0, KR, 1>{}([&](auto q) {
            const index_t row = (q * 64 + lane) / (K_ / 8);
            const index_t col = (q * 64 + lane) % (K_ / 8);
            static_for<0, MR, 1>{}([&](auto m) {
                *reinterpret_cast<Dword4*>(smem + LdsOffset(m * 16 + row, col)) =
                    stage.a[m][q].words;
            });
            static_for<0, NR, 1>{}([&](auto n) {
                *reinterpret_cast<Dword4*>(smem + M_ * K_ * 2 + LdsOffset(n * 16 + row, col)) =
                    stage.b[n][q].words;
            });
        });
    }

    CK_TILE_DEVICE static void ComputeStage(Acc (&c)[MR][NR], char* smem, index_t lane)
    {
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, KR, 1>{}([&](auto q) {
            Payload av[MR], bv[NR];
            static_for<0, MR, 1>{}([&](auto m) {
                av[m].words = *reinterpret_cast<const Dword4*>(
                    smem + LdsOffset(m * 16 + (lane & 15), (lane >> 4) + q * 4));
            });
            static_for<0, NR, 1>{}([&](auto n) {
                bv[n].words = *reinterpret_cast<const Dword4*>(
                    smem + M_ * K_ * 2 + LdsOffset(n * 16 + (lane & 15), (lane >> 4) + q * 4));
            });
            static_for<0, 2, 1>{}([&](auto h) {
                static_for<0, MR, 1>{}([&](auto m) {
                    static_for<0, NR, 1>{}([&](auto n) {
#if defined(__gfx936__)
                        c[m][n] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                            av[m].half[h], bv[n].half[h], c[m][n]);
#else
                        (void)c;
                        (void)m;
                        (void)n;
                        (void)h;
#endif
                    });
                });
            });
        });
        __builtin_amdgcn_sched_barrier(0);
    }

    // Direct-to-LDS explicitly writes the reserved m0 register. Keep that
    // clobber visible to LLVM while allowing this intentional hardware use.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winline-asm"
    CK_TILE_DEVICE static void DmaPrivate(
        uint32_t dest, uint32_t offset, Dword4 r, uint32_t k)
    {
        asm volatile("s_mov_b32 m0, %0\n\t"
                     "buffer_load_dwordx4 %1, %2, %3 offen lds\n"
                     :: "s"(dest), "v"(offset), "s"(r), "s"(k)
                     : "memory", "m0");
    }
#pragma clang diagnostic pop

    template <int Repeats, bool Aligned>
    CK_TILE_DEVICE static void FetchDmaOperand(
        Dword4 r, int rows, int K, int stride, int row_base, int k, int lane,
        uint32_t lds_base)
    {
        static_for<0, KR, 1>{}([&](auto q) {
            const int linear = q * 64 + lane;
            const int load_row = linear / (K_ / 8);
            const int linear_col = linear % (K_ / 8);
            static_for<0, Repeats, 1>{}([&](auto rep) {
                const int row = rep * 16 + load_row;
                const int vector_col = linear_col ^ (row & (K_ / 8 - 1));
                const int col = vector_col * 8;
                const int global_row = row_base + row;
                const uint32_t offset = global_row < rows && (Aligned || k + col < K)
                    ? (global_row * stride + col) * 2 : 0x80000000u;
                const uint32_t dest = lds_base + rep * 16 * K_ * 2 + q * 1024;
                DmaPrivate(dest, offset, r, k * 2);
            });
        });
    }

    template <bool Aligned, bool DirectToLds>
    CK_TILE_DEVICE static void FetchPrivate(
        Stage& stage, Dword4 ar, Dword4 br, int M, int N, int K, int lda, int ldb,
        int nbase, int k, int lane, uint32_t lds_base)
    {
        if constexpr(DirectToLds)
        {
            FetchDmaOperand<MR, Aligned>(ar, M, K, lda, 0, k, lane, lds_base);
            FetchDmaOperand<NR, Aligned>(br, N, K, ldb, nbase, k, lane,
                                         lds_base + M_ * K_ * 2);
        }
        else
            Fetch<Aligned>(stage, ar, br, M, N, K, lda, ldb, nbase, k, lane);
    }

    CK_TILE_DEVICE static void MaterializeDma(Stage& operands, char* smem, int lane)
    {
        // Direct GM->LDS loads complete in VMEM, not the LGKM counter domain.
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, KR, 1>{}([&](auto q) {
            static_for<0, MR, 1>{}([&](auto m) {
                operands.a[m][q].words = *reinterpret_cast<const Dword4*>(
                    smem + LdsOffset(m * 16 + (lane & 15), (lane >> 4) + q * 4));
            });
        });
        static_for<0, KR, 1>{}([&](auto q) {
            static_for<0, NR, 1>{}([&](auto n) {
                operands.b[n][q].words = *reinterpret_cast<const Dword4*>(
                    smem + M_ * K_ * 2 + LdsOffset(n * 16 + (lane & 15), (lane >> 4) + q * 4));
            });
        });
        // Retire this wave's LDS reads before the next DMA overwrites the slab.
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
    }

    template <bool Aligned,
              SmallMPrivateLoadPolicy LoadPolicy = SmallMPrivateLoadPolicy::Register>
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
        constexpr bool DirectToLds = LoadPolicy == SmallMPrivateLoadPolicy::DirectToLds;
        static_assert(!DirectToLds || !PrefetchAfterStore_);
        const index_t lane = threadIdx.x & 63;
        const auto ar      = RawResource(a, lda, M);
        const auto br      = RawResource(b, ldb, N);
        uint32_t lds_base = 0;
        if constexpr(DirectToLds)
            lds_base = __builtin_amdgcn_readfirstlane(
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem)));
        Stage current;
        Acc c[MR][NR]{};
        FetchPrivate<Aligned, DirectToLds>(current, ar, br, M, N, K, lda, ldb, n_base, 0, lane, lds_base);
        for(index_t k = K_; k < K; k += K_)
        {
            Stage operands, next;
            // Only the staging operation differs. DMA must finish reading the
            // sole LDS slab before prefetching into it; register loads can
            // prefetch before the current payload is stored to that slab.
            if constexpr(DirectToLds)
                MaterializeDma(operands, smem, lane);
            else if constexpr(PrefetchAfterStore_)
                StoreStage(current, smem, lane);

            if constexpr(PrefetchAfterStore_)
                FetchPrivate<Aligned, DirectToLds>(current, ar, br, M, N, K, lda, ldb, n_base, k, lane, lds_base);
            else
                FetchPrivate<Aligned, DirectToLds>(next, ar, br, M, N, K, lda, ldb, n_base, k, lane, lds_base);

            if constexpr(DirectToLds)
                ComputeRegisters(operands, c);
            else if constexpr(PrefetchAfterStore_)
                ComputeStage(c, smem, lane);
            else
                Consume(current, c, smem, lane);

            if constexpr(!DirectToLds && !PrefetchAfterStore_)
                current = next;
        }
        if constexpr(DirectToLds)
        {
            Stage operands;
            MaterializeDma(operands, smem, lane);
            ComputeRegisters(operands, c);
        }
        else if constexpr(PrefetchAfterStore_)
        {
            StoreStage(current, smem, lane);
            ComputeStage(c, smem, lane);
        }
        else
            Consume(current, c, smem, lane);
        static_assert(M_ * N_ * 2 <= SmemBytes);
        // Every wave owns its input slab exclusively. The final input reads
        // are complete before that same storage becomes the output slab.
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        static_for<0, MR, 1>{}([&](auto m) {
            const int row = m * 16 + (lane & 15);
            static_for<0, NR, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    const int col = n * 16 + (lane >> 4) + j * 4;
                    // Preserve non-default framework rounding policies.
                    uint16_t value;
                    if constexpr(CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT ==
                                 CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
                        value = FastBf16(c[m][n][j.value]);
                    else
                        value = bit_cast<uint16_t>(type_convert<bf16_t>(c[m][n][j.value]));
                    *reinterpret_cast<uint16_t*>(smem + OutputOffset(row, col)) = value;
                });
            });
        });
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, (M_ * N_ + 511) / 512, 1>{}([&](auto q) {
            const int vector = q * 64 + lane;
            const int row = vector / (N_ / 8), col = (vector % (N_ / 8)) * 8;
            if(row < M_)
            {
                Payload pack;
                pack.words = *reinterpret_cast<const Dword4*>(
                    smem + OutputOffset(row, col));
                const int out_col = n_base + col;
                if(row < M && out_col < N)
                {
                    auto* dest = out + size_t(row) * ldc + out_col;
                    if((reinterpret_cast<uintptr_t>(dest) & 15) == 0 && out_col + 8 <= N)
                        __builtin_memcpy(__builtin_assume_aligned(dest, 16),
                                         &pack.words, sizeof(pack.words));
                    else
                        static_for<0, 8, 1>{}([&](auto x) {
                            if(out_col + x < N)
                                reinterpret_cast<uint16_t*>(dest)[x] =
                                    pack.half[x.value / 4][x.value % 4];
                        });
                }
            }
        });
    }

    // M=128/256 cooperative path: all waves load and compute. Private Run above
    // shares its K loop and vector output across register and direct-LDS load policies.
    // All cooperative global loads use OFFEN-only raw-buffer addressing. The
    // full physical row displacement stays in vaddr; this descriptor stride
    // controls L1 cache-bank rotation without becoming an address multiplier.
    // CACHE_SWIZZLE (word1 bit30) is distinct from SWIZZLE_ENABLE (bit31).
    template <bool CacheSwizzle, bool VirtualCachePitch = false>
    CK_TILE_DEVICE static Dword4 CooperativeResource(const void* p,
                                                     index_t stride,
                                                     index_t rows)
    {
        Dword4 r = RawResource(p, stride, rows);
        if constexpr(CacheSwizzle)
        {
            const uint32_t bytes = uint32_t(stride) * sizeof(bf16_t);
            const bool physical = bytes >= 64 && bytes <= 0x3fff &&
                                  (bytes & (bytes - 1)) == 0;
            if(physical)
                r[1] |= int32_t((bytes << 16) | (1u << 30));
            if constexpr(VirtualCachePitch)
            {
                if(bytes >= 64 && !physical)
                {
                    const uint32_t clipped = bytes < 8192 ? bytes : 8192;
                    const uint32_t pitch = uint32_t(1) << (31 - __builtin_clz(clipped));
                    r[1] = int32_t((uint32_t(r[1]) & 0x8000ffffu) |
                                   (pitch << 16) | (1u << 30));
                }
            }
        }
        return r;
    }

    CK_TILE_DEVICE static void ComputeRegisters(const Stage& stage, Acc (&c)[MR][NR])
    {
#if defined(__gfx936__)
        static_for<0, KR, 1>{}([&](auto q) {
            static_for<0, 2, 1>{}([&](auto h) {
                static_for<0, MR, 1>{}([&](auto m) {
                    static_for<0, NR, 1>{}([&](auto n) {
                        c[m][n] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                            stage.a[m][q].half[h], stage.b[n][q].half[h], c[m][n]);
                    });
                });
            });
        });
        __builtin_amdgcn_sched_barrier(0);
#else
        (void)stage;
        (void)c;
#endif
    }

    CK_TILE_DEVICE static void ComputeFirstRegisters(const Stage& stage, Acc (&c)[MR][NR])
    {
#if defined(__gfx936__)
        // One four-float zero operand serves every accumulator's first MMAC.
        // Keep a single vector storage identity through the first K16 sweep.
        Acc zero{};
        asm volatile("" : "+v"(zero));
        static_for<0, KR, 1>{}([&](auto q) {
            static_for<0, 2, 1>{}([&](auto h) {
                static_for<0, MR, 1>{}([&](auto m) {
                    static_for<0, NR, 1>{}([&](auto n) {
                        if constexpr(q.value == 0 && h.value == 0)
                            c[m][n] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                                stage.a[m][q].half[h], stage.b[n][q].half[h], zero);
                        else
                            c[m][n] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                                stage.a[m][q].half[h], stage.b[n][q].half[h], c[m][n]);
                    });
                });
            });
        });
        __builtin_amdgcn_sched_barrier(0);
#else
        (void)stage;
        (void)c;
#endif
    }

    CK_TILE_DEVICE static uint16_t FastBf16(float value)
    {
        const uint32_t bits    = bit_cast<uint32_t>(value);
        const uint32_t rounded = bits + 0x7fffU + ((bits >> 16) & 1U);
        const uint32_t special = bits | ((bits & 0xffffU) ? 0x10000U : 0U);
        uint64_t mask;
        uint32_t result;
        asm("v_cmp_eq_u32 %0, %2, %3\n\t"
            "v_cndmask_b32 %1, %4, %5, %0"
            : "=&s"(mask), "=v"(result)
            : "v"(bits & 0x7f800000U), "s"(0x7f800000U), "v"(rounded), "v"(special));
        return uint16_t(result >> 16);
    }
    // STANDARD conversion only. NaN class bits preserve the existing payload
    // folding; infinities also retain their high bits through integer RNE.
    CK_TILE_DEVICE static uint16_t FastBf16NanClass(float value)
    {
        const uint32_t bits    = bit_cast<uint32_t>(value);
        const uint32_t rounded = bits + 0x7fffU + ((bits >> 16) & 1U);
        const uint32_t special = bits | ((bits & 0xffffU) ? 0x10000U : 0U);
        uint64_t mask;
        uint32_t result;
        asm("v_cmp_class_f32 %0, %2, 3\n\t"
            "v_cndmask_b32 %1, %3, %4, %0"
            : "=&s"(mask), "=v"(result)
            : "v"(value), "v"(rounded), "v"(special));
        return uint16_t(result >> 16);
    }
    CK_TILE_DEVICE static index_t OutputOffset(index_t row, index_t col)
    {
        return row * N_ * 2 + ((col / 8) ^ (row & (N_ / 8 - 1))) * 16 + (col % 8) * 2;
    }
    CK_TILE_DEVICE static void LoadToLds(uint32_t dest, uint32_t offset, Dword4 r, uint32_t k)
    {
        asm volatile("s_mov_b32 m0, %0\n\t"
                     "buffer_load_dwordx4 %1, %2, %3 offen lds\n" ::"s"(dest),
                     "v"(offset),
                     "s"(r),
                     "s"(k)
                     : "memory");
    }
    CK_TILE_DEVICE static void PublishLds()
    {
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
    template <int Count>
    CK_TILE_DEVICE static void WaitVmem()
    {
        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(Count) : "memory");
    }


    template <int WM, int WN>
    struct FetchAddresses
    {
        static constexpr int Waves = WM * WN;
        static constexpr int ALoads = M_ * WM * K_ * 2 / (Waves * 1024);
        static constexpr int BLoads = N_ * WN * K_ * 2 / (Waves * 1024);
        static_assert(M_ * WM * K_ * 2 % (Waves * 1024) == 0 &&
                      N_ * WN * K_ * 2 % (Waves * 1024) == 0);
        uint32_t a[ALoads], b[BLoads];
        uint32_t a_col[ALoads], b_col[BLoads];
        uint32_t lds_wave;
    };

    template <int WM, int WN, bool Aligned>
    CK_TILE_DEVICE static FetchAddresses<WM, WN> MakeFetchAddresses(
        int M, int N, int lda, int ldb, int n_base)
    {
        FetchAddresses<WM, WN> v;
        const int wave = threadIdx.x / 64, lane = threadIdx.x & 63;
        v.lds_wave = __builtin_amdgcn_readfirstlane(wave * 1024);
        static_for<0, FetchAddresses<WM, WN>::ALoads, 1>{}([&](auto i) {
            const int panel = i * WM * WN + wave;
            const int row = (panel * 64 + lane) / (K_ / 8);
            const int col = (((panel * 64 + lane) % (K_ / 8)) ^ (row & (K_ / 8 - 1))) * 8;
            uint32_t offset = row < M ? (row * lda + col) * 2 : 0x80000000u;
            // Make loop-invariant vaddr opaque, preventing cheap-expression rematerialization.
            asm volatile("" : "+v"(offset));
            v.a[i] = offset;
            if constexpr(!Aligned) v.a_col[i] = col;
        });
        static_for<0, FetchAddresses<WM, WN>::BLoads, 1>{}([&](auto i) {
            const int panel = i * WM * WN + wave;
            const int row = (panel * 64 + lane) / (K_ / 8);
            const int col = (((panel * 64 + lane) % (K_ / 8)) ^ (row & (K_ / 8 - 1))) * 8;
            uint32_t offset = n_base + row < N ? ((n_base + row) * ldb + col) * 2 : 0x80000000u;
            asm volatile("" : "+v"(offset));
            v.b[i] = offset;
            if constexpr(!Aligned) v.b_col[i] = col;
        });
        return v;
    }
    template <int WM, int WN, bool Aligned>
    CK_TILE_DEVICE static void FetchCooperative(
        Dword4 ar, Dword4 br, int /*M*/, int /*N*/, int K, int /*lda*/, int /*ldb*/,
        int /*n_base*/, int k, uint32_t lds_base, const FetchAddresses<WM, WN>& v)
    {
        static_for<0, FetchAddresses<WM, WN>::ALoads, 1>{}([&](auto i) {
            const uint32_t offset = Aligned || k + v.a_col[i] < uint32_t(K) ? v.a[i] : 0x80000000u;
            LoadToLds(lds_base + v.lds_wave + i * WM * WN * 1024, offset, ar, k * 2);
        });
        static_for<0, FetchAddresses<WM, WN>::BLoads, 1>{}([&](auto i) {
            const uint32_t offset = Aligned || k + v.b_col[i] < uint32_t(K) ? v.b[i] : 0x80000000u;
            LoadToLds(lds_base + v.lds_wave + WM * M_ * K_ * 2 + i * WM * WN * 1024, offset, br, k * 2);
        });
    }
    template <int WM, int WN>
    CK_TILE_DEVICE static void ReadCooperative(Stage& stage, char* smem)
    {
        const int wave = threadIdx.x / 64, lane = threadIdx.x & 63;
        const int am = (wave / WN) * M_, bn = (wave % WN) * N_;
        static_for<0, KR, 1>{}([&](auto q) {
            static_for<0, MR, 1>{}([&](auto m) {
                stage.a[m][q].words = *reinterpret_cast<const Dword4*>(
                    smem + LdsOffset(am + m * 16 + (lane & 15), (lane >> 4) + q * 4));
            });
            static_for<0, NR, 1>{}([&](auto n) {
                stage.b[n][q].words = *reinterpret_cast<const Dword4*>(
                    smem + WM * M_ * K_ * 2 +
                    LdsOffset(bn + n * 16 + (lane & 15), (lane >> 4) + q * 4));
            });
        });
    }
    template <int WM, int WN, int Slots, bool CacheSwizzle, bool Aligned,
              bool SingleBarrier = false, unsigned VirtualCacheMask = 0,
              bool BufferOutput = false>
    CK_TILE_DEVICE static void RunCooperative(const bf16_t* a,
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
        static_assert(VirtualCacheMask <= 3);
        constexpr bool FastFull = SingleBarrier && WM == 4 && WN == 4 && BufferOutput;
        constexpr int StageBytes = (WM * M_ + WN * N_) * K_ * 2;
        constexpr int Loads      = (WM * M_ + WN * N_) * K_ * 2 / (WM * WN * 1024);
        const auto ar = CooperativeResource<CacheSwizzle, (VirtualCacheMask & 1) != 0>(a, lda, M);
        const auto br = CooperativeResource<CacheSwizzle, (VirtualCacheMask & 2) != 0>(b, ldb, N);
        const index_t stages     = (K + K_ - 1) / K_;
        const uint32_t base      = uint32_t(reinterpret_cast<uintptr_t>(smem));
        Acc c[MR][NR]{};
        const auto addresses = MakeFetchAddresses<WM, WN, Aligned>(M, N, lda, ldb, n_base);
        if constexpr(!SingleBarrier)
        {
            static_for<0, Slots, 1>{}([&](auto slot) {
                if(slot < stages)
                    FetchCooperative<WM, WN, Aligned>(
                        ar, br, M, N, K, lda, ldb, n_base, slot * K_, base + slot * StageBytes, addresses);
            });
            static_assert(Slots % 2 == 0);
            Stage operands[2];
            if(stages >= Slots)
                WaitVmem<(Slots - 1) * Loads>();
            static_for<0, Slots - 1, 1>{}([&](auto count) {
                if(stages == count + 1)
                    WaitVmem<count * Loads>();
            });
            PublishLds();
            ReadCooperative<WM, WN>(operands[0], smem);
            PublishLds();
            if(Slots < stages)
                FetchCooperative<WM, WN, Aligned>(ar, br, M, N, K, lda, ldb, n_base, Slots * K_, base, addresses);
            int t                 = 0;
            const int full_stages = K / K_;
            for(; t + 2 * Slots < full_stages; t += Slots)
            {
                static_for<0, Slots, 1>{}([&](auto slot) {
                    constexpr int next_slot = (slot + 1) % Slots;
                    constexpr int cur = slot % 2, next = (slot + 1) % 2;
                    WaitVmem<(Slots - 1) * Loads>();
                    PublishLds();
                    ReadCooperative<WM, WN>(operands[next], smem + next_slot * StageBytes);
                    ComputeRegisters(operands[cur], c);
                    PublishLds();
                    FetchCooperative<WM, WN, true>(ar,
                                                   br,
                                                   M,
                                                   N,
                                                   K,
                                                   lda,
                                                   ldb,
                                                   n_base,
                                                   (t + slot + 1 + Slots) * K_,
                                                   base + next_slot * StageBytes, addresses);
                });
        }
        for(; t < stages; t += Slots)
        {
            static_for<0, Slots, 1>{}([&](auto slot) {
                constexpr int next_slot = (slot + 1) % Slots;
                constexpr int cur = slot % 2, next = (slot + 1) % 2;
                const int stage = t + slot;
                if(stage < stages)
                {
                    const int remaining = stages - stage - 2;
                    if(stage + 1 < stages)
                    {
                        if(remaining >= Slots - 1)
                            WaitVmem<(Slots - 1) * Loads>();
                        static_for<0, Slots - 1, 1>{}([&](auto count) {
                            if(remaining == count)
                                WaitVmem<count * Loads>();
                        });
                        PublishLds();
                        ReadCooperative<WM, WN>(operands[next], smem + next_slot * StageBytes);
                    }
                    ComputeRegisters(operands[cur], c);
                    if(stage + 1 < stages)
                    {
                        PublishLds();
                        if(stage + 1 + Slots < stages)
                            FetchCooperative<WM, WN, Aligned>(ar,
                                                              br,
                                                              M,
                                                              N,
                                                              K,
                                                              lda,
                                                              ldb,
                                                              n_base,
                                                              (stage + 1 + Slots) * K_,
                                                              base + next_slot * StageBytes, addresses);
                    }
                }
            });
        }

        }
        else
        {

            static_assert(Slots == 2);
            FetchCooperative<WM, WN, Aligned>(ar, br, M, N, K, lda, ldb, n_base, 0, base, addresses);
            if(stages > 1)
                FetchCooperative<WM, WN, Aligned>(ar, br, M, N, K, lda, ldb, n_base, K_, base + StageBytes, addresses);
            if(stages > 1) WaitVmem<Loads>();
            else WaitVmem<0>();
            PublishLds();
            Stage operands[2];
            ReadCooperative<WM, WN>(operands[0], smem);
            int stage = 0;
            if constexpr(FastFull)
            {
                static_assert(WM == 4 && WN == 4 && M_ == 64 && N_ == 64 && K_ == 32);
                // Peel exactly two parity steps; the original even-stage steady
                // loop and tail remain unchanged below. Stage zero always exists
                // under the public positive-K contract and defines every acc.
                static_for<0,2,1>{}([&](auto slot) {
                    constexpr int next = 1 - slot;
                    const auto step = [&]() {
                        if(slot + 1 < stages)
                        {
                            WaitVmem<0>();
                            PublishLds();
                            if(slot + 2 < stages)
                                FetchCooperative<WM, WN, Aligned>(ar, br, M, N, K, lda, ldb, n_base,
                                    (slot + 2) * K_, base + slot * StageBytes, addresses);
                            ReadCooperative<WM, WN>(operands[next], smem + next * StageBytes);
                        }
                        if constexpr(slot.value == 0) ComputeFirstRegisters(operands[slot], c);
                        else ComputeRegisters(operands[slot], c);
                    };
                    if constexpr(slot.value == 0) step();
                    else if(slot < stages) step();
                });
                stage = 2;
            }
            for(; stage + 3 < K / K_; stage += 2)
            {
                static_for<0, 2, 1>{}([&](auto slot) {
                    constexpr int next = 1 - slot;
                    // Read(current) precedes lgkmcnt(0); next DMA precedes vmcnt(0).
                    // This barrier simultaneously frees current slot and publishes next.
                    WaitVmem<0>();
                    PublishLds();
                    FetchCooperative<WM, WN, true>(ar, br, M, N, K, lda, ldb, n_base,
                        (stage + slot + 2) * K_, base + slot * StageBytes, addresses);
                    ReadCooperative<WM, WN>(operands[next], smem + next * StageBytes);
                    ComputeRegisters(operands[slot], c);
                });
        }
        for(; stage < stages; stage += 2)
        {
            static_for<0, 2, 1>{}([&](auto slot) {
                constexpr int next = 1 - slot;
                const int t = stage + slot;
                if(t < stages)
                {
                    if(t + 1 < stages)
                    {
                        WaitVmem<0>();
                        PublishLds();
                        if(t + 2 < stages)
                            FetchCooperative<WM, WN, Aligned>(ar, br, M, N, K, lda, ldb, n_base,
                                (t + 2) * K_, base + slot * StageBytes, addresses);
                        ReadCooperative<WM, WN>(operands[next], smem + next * StageBytes);
                    }
                    ComputeRegisters(operands[slot], c);
                }
            });
        }

        }
        const int wave = threadIdx.x / 64, lane = threadIdx.x & 63;
        // The K ring is drained. Reuse its storage as one private 16xN output slab per wave.
        PublishLds();
        char* epi = smem + wave * 16 * N_ * 2;
        // Raw-buffer output is used only for an aligned complete column tile
        // whose full row-strided byte span fits the conservative 31-bit range.
        // Large spans, unaligned row strides and N tails keep the original global path.
        const uint64_t output_span = uint64_t(M) * uint64_t(ldc) * 2;
        const bool use_buffer = BufferOutput && output_span <= 0x7fffffffu &&
            (reinterpret_cast<uintptr_t>(out) & 15) == 0 && (ldc & 7) == 0 &&
            uint64_t(n_base) + uint64_t(WN * N_) <= uint64_t(N);
        const uint64_t output_address = reinterpret_cast<uintptr_t>(out);
        const Dword4 output_resource{int32_t(output_address), int32_t(output_address >> 32),
            int32_t(output_span <= 0x7fffffffu ? output_span : 0), 0x00020000};
        // This measured epilogue specialization applies only to the W16
        // single-barrier buffer-output configuration. Other kernels retain
        // their original output schedule and conversion helper.
        // Complete aligned CTAs need no per-vector M/N predicates.
        const auto epilogue = [&](auto full_buffer) {
        static_for<0, MR, 1>{}([&](auto m) {
            static_for<0, NR, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    const int row = lane & 15, col = n * 16 + (lane >> 4) + j * 4;
                    uint16_t value;
                    if constexpr(CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT ==
                                 CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
                    {
                        if constexpr(FastFull)
                            value = FastBf16NanClass(c[m][n][j.value]);
                        else
                            value = FastBf16(c[m][n][j.value]);
                    }
                    else
                        value = bit_cast<uint16_t>(type_convert<bf16_t>(c[m][n][j.value]));
                    *reinterpret_cast<uint16_t*>(epi + OutputOffset(row, col)) = value;
                });
            });
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            static_for<0, N_ / 32, 1>{}([&](auto q) {
                const int vector = q * 64 + lane;
                const int row = vector / (N_ / 8), col = (vector % (N_ / 8)) * 8;
                Payload pack;
                pack.words        = *reinterpret_cast<const Dword4*>(epi + OutputOffset(row, col));
                const int out_row = (wave / WN) * M_ + m * 16 + row;
                const int out_col = n_base + (wave % WN) * N_ + col;
                if constexpr(decltype(full_buffer)::value)
                {
                    const uint32_t offset = (uint32_t(out_row) * uint32_t(ldc) +
                                             uint32_t(out_col)) * 2;
                    llvm_amdgcn_raw_buffer_store_i32x4(pack.words, output_resource, offset, 0, 0);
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
        };
        if constexpr(FastFull)
        {
            if(use_buffer && M == WM * M_) epilogue(std::true_type{});
            else epilogue(std::false_type{});
        }
        else epilogue(std::false_type{});

    }
};

} // namespace ck_tile
