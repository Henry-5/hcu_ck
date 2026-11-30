// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/gemm/grouped_gemm_wasp_traversal.hpp"

#include <algorithm>

int main()
{
    using ck_tile::make_grouped_gemm_wasp_traversal;
    constexpr ck_tile::GroupedGemmWaspShape shape{4096, 6144, 2048};
    constexpr auto band = make_grouped_gemm_wasp_traversal(8, shape);
    constexpr auto packet = make_grouped_gemm_wasp_traversal(16, shape);
    constexpr auto fallback = make_grouped_gemm_wasp_traversal(5, shape);
    static_assert(band.m_fast && band.snake && band.group_m == 8);
    constexpr auto turn = band.tile_at(8 * 24, 16, 24);
    static_assert(turn.m == 8 && turn.n == 23);
    static_assert(!packet.m_fast && !packet.snake && packet.group_m == 16 && packet.group_n == 5);
    static_assert(fallback.m_fast && !fallback.snake);
    static_assert(make_grouped_gemm_wasp_traversal(8, {}).group_m == 0);
    static_assert(make_grouped_gemm_wasp_traversal(8, {256, 6144, 2048}).group_m == 0);

    using ck_tile::grouped_gemm_wasp_early_b_loads;
    static_assert(grouped_gemm_wasp_early_b_loads(8, {2048, 4096, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(12, {4096, 6144, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(64, {2048, 4096, 8192}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(8, {4096, 4096, 8192}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(8, {4096, 4096, 6656}) == 2);
    static_assert(grouped_gemm_wasp_early_b_loads(8, {4096, 4096, 7680}) == 2);
    static_assert(grouped_gemm_wasp_early_b_loads(8, {4096, 4096, 7168}) == 0);
    static_assert(grouped_gemm_wasp_early_b_loads(32, {8192, 4096, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(16, {8192, 4096, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(24, {8192, 4096, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(12, {8192, 4096, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(8, {16384, 4096, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(12, {16384, 4096, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(24, {4096, 6144, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(12, {8192, 6144, 7168}) == 1);
    static_assert(grouped_gemm_wasp_early_b_loads(8, {8192, 4096, 7168}) == 0);
    static_assert(grouped_gemm_wasp_early_b_loads(128, {2048, 4096, 8192}) == 0);
    static_assert(grouped_gemm_wasp_early_b_loads(8, {}) == 0);

    using ck_tile::grouped_gemm_wasp_main_tiles;
    using ck_tile::grouped_gemm_wasp_short_n_fast;
    static_assert(grouped_gemm_wasp_short_n_fast(4, {2048, 2048, 768}));
    static_assert(!grouped_gemm_wasp_short_n_fast(8, {2048, 2048, 768}));
    static_assert(!grouped_gemm_wasp_short_n_fast(4, {2048, 2048, 512}));
    static_assert(!grouped_gemm_wasp_short_n_fast(4, {4096, 2048, 768}));
    static_assert(!grouped_gemm_wasp_short_n_fast(4, {2048, 4096, 768}));
    using ck_tile::grouped_gemm_wasp_tail_tuned;
    static_assert(grouped_gemm_wasp_tail_tuned(4, {16384, 1536, 2048}));
    static_assert(grouped_gemm_wasp_tail_tuned(4, {8192, 3072, 4096}));
    static_assert(!grouped_gemm_wasp_tail_tuned(8, {8192, 3072, 4096}));
    static_assert(!grouped_gemm_wasp_tail_tuned(4, {}));
    static_assert(grouped_gemm_wasp_main_tiles(1536, 80) == 1520);
    static_assert(grouped_gemm_wasp_main_tiles(1536, 64) == 1536);
    static_assert(grouped_gemm_wasp_main_tiles(1536, 0) == 1536);
    static_assert(grouped_gemm_wasp_main_tiles(16, 80) == 16);
    static_assert(grouped_gemm_wasp_main_tiles(101, 80) == 101);
    // Start inside one GEMM and verify all four quadrants on either side
    // of a group boundary, including a partial 2D traversal packet.
    constexpr ck_tile::GroupedGemmWaspTileRange tail{19 * 24 - 1, 19, 24};
    for(int block = 0; block < 12; ++block)
    {
        const int parent = tail.first_parent + block / 4;
        const auto pos = packet.tile_at(parent % (19 * 24), 19, 24);
        const auto child = tail.origin<128>(block, packet);
        const auto whole = tail.origin<256>(block / 4, packet);
        if(child.group != parent / (19 * 24) || whole.group != child.group ||
           whole.row != pos.m * 256 || whole.col != pos.n * 256 ||
           child.row != whole.row + (block % 4 / 2) * 128 ||
           child.col != whole.col + (block % 2) * 128)
            return 1;
    }

    // The outer M strip and the inner N packet both end in a partial group.
    int id = 0;
    for(int m0 = 0; m0 < 19; m0 += 16)
        for(int n0 = 0; n0 < 24; n0 += 5)
            for(int m = m0; m < std::min(m0 + 16, 19); ++m)
                for(int n = n0; n < std::min(n0 + 5, 24); ++n)
                {
                    const auto tile = packet.tile_at(id++, 19, 24);
                    if(tile.m != m || tile.n != n)
                        return 1;
                }
    return 0;
}
