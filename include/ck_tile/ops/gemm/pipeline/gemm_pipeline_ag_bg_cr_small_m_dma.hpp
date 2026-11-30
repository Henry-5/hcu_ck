// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_small_m.hpp"

namespace ck_tile {
// Compatibility name; the private-wave pipeline owns the sole Run and epilogue.
template <int M, int N, int K>
struct GemmPipelineAgBgCrSmallMDma : GemmPipelineAgBgCrSmallM<M, N, K>
{
    using Base = GemmPipelineAgBgCrSmallM<M, N, K>;
    template <bool Aligned>
    CK_TILE_DEVICE static void Run(const bf16_t* a, const bf16_t* b, bf16_t* out,
                                  int m, int n, int k, int lda, int ldb, int ldc,
                                  int nbase, char* smem)
    {
        Base::template Run<Aligned, SmallMPrivateLoadPolicy::DirectToLds>(
            a, b, out, m, n, k, lda, ldb, ldc, nbase, smem);
    }
};
} // namespace ck_tile
