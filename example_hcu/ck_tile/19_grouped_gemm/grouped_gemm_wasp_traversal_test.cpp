// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/gemm/grouped_gemm_wasp_traversal.hpp"

#include <algorithm>

int main()
{
    using ck_tile::make_grouped_gemm_wasp_traversal;
    constexpr auto m_linear = make_grouped_gemm_wasp_traversal(4, {2048, 3072, 512});
    static_assert(m_linear.m_fast && !m_linear.snake && m_linear.group_m == 8 &&
                  m_linear.group_n == 1);
    // Both extents round up to 12 tiles, so N wins the tie even though M < N.
    constexpr auto n_linear = make_grouped_gemm_wasp_traversal(4, {3071, 3072, 512});
    static_assert(!n_linear.m_fast && !n_linear.snake && n_linear.group_m == 1 &&
                  n_linear.group_n == 12);

    constexpr auto m_band = make_grouped_gemm_wasp_traversal(16, {4096, 6144, 2048});
    static_assert(m_band.m_fast && m_band.snake && m_band.group_m == 8 && m_band.group_n == 8);
    constexpr auto m_turn = m_band.tile_at(8 * 8, 16, 24);
    static_assert(m_turn.m == 8 && m_turn.n == 7);
    // The first extra N element starts a thirteenth tile. The last band has width 5.
    constexpr auto n_band = make_grouped_gemm_wasp_traversal(4, {3328, 3073, 512});
    static_assert(!n_band.m_fast && n_band.snake && n_band.group_m == 8 && n_band.group_n == 8);
    constexpr auto n_turn = n_band.tile_at(8 * 8, 13, 13);
    constexpr auto last   = n_band.tile_at(13 * 13 - 1, 13, 13);
    static_assert(n_turn.m == 7 && n_turn.n == 8 && last.m == 8 && last.n == 12);
    constexpr auto long_k = make_grouped_gemm_wasp_traversal(8, {16384, 4096, 7168});
    static_assert(!long_k.m_fast && long_k.snake && long_k.group_m == 16 && long_k.group_n == 10);
    constexpr auto first_turn = long_k.tile_at(160, 64, 16);
    static_assert(first_turn.m == 15 && first_turn.n == 10);
    constexpr auto next_strip = long_k.tile_at(256, 64, 16);
    static_assert(next_strip.m == 16 && next_strip.n == 0);
    constexpr auto medium_band = make_grouped_gemm_wasp_traversal(8, {8192, 4096, 7168});
    static_assert(!medium_band.m_fast && medium_band.snake && medium_band.group_m == 32 &&
                  medium_band.group_n == 8);
    constexpr auto capped = make_grouped_gemm_wasp_traversal(8, {40 * 256, 16 * 256, 6144});
    static_assert(capped.group_m == 32 && capped.group_n == 8);
    constexpr auto next_band = capped.tile_at(32 * 16, 40, 16);
    static_assert(next_band.m == 32 && next_band.n == 0);
    static_assert(make_grouped_gemm_wasp_traversal(12, {8192, 4096, 7168}).group_m == 8);
    static_assert(make_grouped_gemm_wasp_traversal(8, {16384, 4096, 4096}).group_m == 8);
    // At 13 N tiles both axes of the final 16x10 packet are partial.
    constexpr auto edge_band = make_grouped_gemm_wasp_traversal(8, {52 * 256, 13 * 256, 6144});
    static_assert(edge_band.group_m == 16 && edge_band.group_n == 10);
    constexpr auto edge_last = edge_band.tile_at(52 * 13 - 1, 52, 13);
    static_assert(edge_last.m == 48 && edge_last.n == 12);
    static_assert(make_grouped_gemm_wasp_traversal(8, {17408, 4352, 7168}).group_m == 8);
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
    using ck_tile::grouped_gemm_wasp_full_n_fast;
    static_assert(grouped_gemm_wasp_full_n_fast(4, {2048, 2048, 768}));
    static_assert(!grouped_gemm_wasp_full_n_fast(8, {2048, 2048, 768}));
    static_assert(!grouped_gemm_wasp_full_n_fast(4, {2048, 2048, 512}));
    static_assert(!grouped_gemm_wasp_full_n_fast(4, {4096, 2048, 768}));
    static_assert(!grouped_gemm_wasp_full_n_fast(4, {2048, 4096, 768}));
    static_assert(grouped_gemm_wasp_full_n_fast(8, {16384, 1536, 2048}));
    static_assert(grouped_gemm_wasp_full_n_fast(4, {16384, 1536, 2048}));
    static_assert(!grouped_gemm_wasp_full_n_fast(16, {16384, 1536, 2048}));
    static_assert(!grouped_gemm_wasp_full_n_fast(4, {16383, 1536, 2048}));
    using ck_tile::grouped_gemm_wasp_full_grid_column;
    static_assert(grouped_gemm_wasp_full_grid_column(0, 1, 8) == 2);
    static_assert(grouped_gemm_wasp_full_grid_column(7, 3, 8) == 1);
    static_assert(grouped_gemm_wasp_full_grid_column(4, 3, 6) == 4);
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
    constexpr ck_tile::GroupedGemmWaspTraversal packet{16, 5, false, false};
    constexpr ck_tile::GroupedGemmWaspTileRange tail{19 * 24 - 1, 19, 24};
    for(int block = 0; block < 12; ++block)
    {
        const int parent = tail.first_parent + block / 4;
        const auto pos = packet.tile_at(parent % (19 * 24), 19, 24);
        const auto linear = tail.linear_origin<128>(block);
        if(linear.group != parent / (19 * 24) ||
           linear.row != ((parent / 24) % 19) * 256 + (block % 4) / 2 * 128 ||
           linear.col != (parent % 24) * 256 + (block % 2) * 128)
            return 1;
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
