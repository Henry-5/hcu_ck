// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include "ck_tile/core.hpp"

namespace ck_tile {
// Cache/scheduling policy for the existing cooperative tile configurations.
// Host dispatch estimates cache behavior from packed K. Actual descriptor
// strides still determine all physical addresses; padded-stride performance
// is not assumed to match the packed tuning cases.
struct GroupedGemmSmallMCooperativePolicy
{
    bool use_original;
    bool single_barrier;
    unsigned virtual_cache_mask; // bit0=A, bit1=B
};

CK_TILE_HOST_DEVICE constexpr bool small_m_physical_cache_pitch(uint32_t bytes)
{
    return bytes >= 64 && bytes <= 0x3fff && (bytes & (bytes - 1)) == 0;
}

CK_TILE_HOST_DEVICE constexpr GroupedGemmSmallMCooperativePolicy select_grouped_gemm_small_m_cooperative_policy(
    int whole_m, int k, int waves, int lda, int ldb, uint64_t total_ctas,
    unsigned compute_units = 80)
{
    // Element strides describe the pitch used by the performance model.
    // The caller guarantees rows*stride*2 < 2 GiB and stride >= K.
    const uint32_t a_bytes = uint32_t(lda) * 2;
    const uint32_t b_bytes = uint32_t(ldb) * 2;
    const bool native_cache = small_m_physical_cache_pitch(a_bytes) &&
                              small_m_physical_cache_pitch(b_bytes);
    if(whole_m == 128)
    {
        // 4/5-CU and two-round cutoffs are measured conservative heuristics,
        // not a hardware crossover law. Reconfirm on a different CU count.
        if(native_cache && k >= 1024 && total_ctas * 5 >= compute_units * 4)
            return {false, true, 3};
        if(waves == 4)
            return native_cache ? GroupedGemmSmallMCooperativePolicy{true, false, 0}
                                : GroupedGemmSmallMCooperativePolicy{false, false, 2};
        if(native_cache)
            return {false, false, 1};
        return total_ctas <= uint64_t(2) * compute_units
                   ? GroupedGemmSmallMCooperativePolicy{false, false, 3}
                   : GroupedGemmSmallMCooperativePolicy{true, false, 0};
    }
    if(whole_m == 256)
    {
        if(waves == 4)
            return {false, false, 2};
        if(waves == 8)
            return {false, false, native_cache ? 1u : 3u};
        if(k >= 512 && (native_cache || (a_bytes <= 4096 && b_bytes <= 4096)))
            return {false, true, 3};
        return {false, false, 1};
    }
    return {true, false, 0};
}
} // namespace ck_tile
