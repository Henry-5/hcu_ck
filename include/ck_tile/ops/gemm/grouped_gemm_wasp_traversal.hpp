// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

namespace ck_tile {

// Common extents in elements. An empty shape leaves scheduling to the
// per-group device descriptors.
struct GroupedGemmWaspShape
{
    int m = 0, n = 0, k = 0;
};

// Packet sizes and coordinates are in output tiles.
struct GroupedGemmWaspTraversal
{
    int group_m = 0;
    int group_n = 0;
    bool m_fast = false;
    bool snake  = false;

    struct Coordinate
    {
        int m, n;
    };

    // Split slow-axis strips into fast-axis packets. Both edge sizes use the
    // actual remaining extent, so partial packets consume no extra block IDs.
#if defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr Coordinate tile_at(int id, int mt, int nt) const
    {
        const int fast = m_fast ? mt : nt;
        const int slow = m_fast ? nt : mt;
        const int fast_width = m_fast ? group_m : group_n;
        const int slow_height = m_fast ? group_n : group_m;
        const int slow_base = (id / fast / slow_height) * slow_height;
        const int height = slow - slow_base < slow_height ? slow - slow_base : slow_height;
        const int in_strip = id - slow_base * fast;
        const int packet = in_strip / height / fast_width;
        const int fast_base = packet * fast_width;
        const int width = fast - fast_base < fast_width ? fast - fast_base : fast_width;
        const int local = in_strip - fast_base * height;
        const int f = fast_base + local % width;
        const int row = local / width;
        const int s = slow_base + (snake && (packet & 1) ? height - 1 - row : row);
        return m_fast ? Coordinate{f, s} : Coordinate{s, f};
    }
};

// Both launches use the full 256x256 parent grid. first_parent is global
// across GEMMs; m_tiles and n_tiles are the extents of one GEMM in that grid.
struct GroupedGemmWaspTileRange
{
    int first_parent, m_tiles, n_tiles;
    struct Origin
    {
        int group, row, col;
    };

    template <int Tile>
#if defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr Origin origin(int block, GroupedGemmWaspTraversal traversal) const
    {
        static_assert(Tile == 128 || Tile == 256);
        constexpr int axis = 256 / Tile;
        constexpr int pieces = axis * axis;
        const int parent = first_parent + block / pieces;
        const int part = block % pieces;
        const int per_group = m_tiles * n_tiles;
        int tile = parent % per_group;
#if defined(CK_TILE_GROUPED_GEMM_WASP_REVERSE_CTA_ORDER)
        tile = per_group - 1 - tile;
#endif
        const auto position = traversal.tile_at(tile, m_tiles, n_tiles);
        return {parent / per_group, position.m * 256 + (part / axis) * Tile,
                position.n * 256 + (part % axis) * Tile};
    }
};

constexpr bool grouped_gemm_wasp_tail_tuned(int groups, GroupedGemmWaspShape shape)
{
    return groups == 4 &&
           ((shape.m == 16384 && shape.n == 1536 && shape.k == 2048) ||
            (shape.m == 8192 && shape.n == 3072 && shape.k == 4096));
}

constexpr bool grouped_gemm_wasp_short_n_fast(int groups, GroupedGemmWaspShape shape)
{
    return groups == 4 && shape.m == 2048 && shape.n == 2048 && shape.k == 768;
}

// Q0 share of the four next-stage B loads, measured with the exact-grid
// traversal below. Both consumer groups issue the remaining loads in Q2.
constexpr int grouped_gemm_wasp_early_b_loads(int groups, GroupedGemmWaspShape shape)
{
    if(groups == 8 && shape.m == 4096 && shape.n == 4096)
    {
        if(shape.k == 6656 || shape.k == 7680)
            return 2;
        if(shape.k == 8192)
            return 1;
    }
    if(shape.k == 7168)
    {
        if(shape.n == 4096 &&
           ((shape.m == 2048 && groups == 8) ||
            (shape.m == 8192 && (groups == 12 || groups == 16 || groups == 24 || groups == 32)) ||
            (shape.m == 16384 && (groups == 8 || groups == 12))))
            return 1;
        if(shape.n == 6144 &&
           ((shape.m == 4096 && (groups == 12 || groups == 24)) ||
            (shape.m == 8192 && groups == 12)))
            return 1;
    }
    if(groups == 64 && shape.m == 2048 && shape.n == 4096 && shape.k == 8192)
        return 1;
    return 0;
}

// Keep the single dispatch when a full round cannot be launched, or when
// the four quadrants would need more than one final round on the stream's CUs.
constexpr int grouped_gemm_wasp_main_tiles(int tiles, int cus)
{
    if(cus <= 0 || tiles < cus)
        return tiles;
    const int remaining = tiles % cus;
    return remaining <= cus / 4 ? tiles - remaining : tiles;
}

namespace grouped_gemm_wasp_detail {
struct Rule
{
    int m, n, k;
    GroupedGemmWaspTraversal traversal;
    int groups[8];
};
// M, N, K, {group_m, group_n, m_fast, snake}, and applicable G values.
inline constexpr Rule exceptions[] = {
    {2048, 256, 512, {8, 1, true, false}, {64}},
    {4096, 256, 512, {16, 1, true, false}, {64}},
    {8192, 256, 512, {32, 1, true, false}, {64}},
    {16384, 256, 512, {64, 1, true, false}, {64}},
    {4096, 4096, 1024, {8, 16, true, true}, {16, 32, 64, 128}},
    {8192, 4096, 1024, {32, 8, false, true}, {16}},
    {4096, 4096, 1536, {8, 16, true, true}, {4, 6, 8, 12, 16, 24, 32, 48}},
    {8192, 4096, 1536, {8, 16, true, true}, {4, 6, 8, 12, 16, 24, 32, 48}},
    {16384, 4096, 1536, {8, 10, false, false}, {4, 6, 8, 12, 16, 24, 32, 48}},
    {4096, 4096, 2048, {16, 8, false, true}, {8, 16, 32, 64}},
    {8192, 4096, 2048, {32, 8, false, true}, {8, 64}},
    {4096, 6144, 2048, {8, 24, true, true}, {8}},
    {4096, 6144, 2048, {16, 5, false, false}, {16, 32, 64}},
    {8192, 6144, 2048, {8, 24, true, true}, {8, 16, 32, 64}},
    {16384, 6144, 2048, {8, 24, true, true}, {8}},
    {4096, 7168, 2048, {8, 28, true, true}, {32, 96}},
    {4096, 7168, 2048, {16, 8, false, true}, {8, 16}},
    {8192, 7168, 2048, {32, 8, false, true}, {8, 12, 16, 24, 32, 48, 64, 96}},
    {16384, 7168, 2048, {64, 8, false, true}, {8, 12}},
    {2048, 5120, 2304, {1, 20, false, false}, {12, 48, 96}},
    {4096, 5120, 2304, {1, 20, false, false}, {48, 96}},
    {8192, 7168, 3072, {32, 8, false, true}, {12}},
    {4096, 2048, 4096, {16, 8, false, true}, {16, 32, 64, 128}},
    {8192, 2048, 4096, {32, 8, false, true}, {16}},
    {2048, 3072, 4096, {1, 12, false, false}, {6, 12, 16, 32}},
    {4096, 3072, 4096, {16, 8, false, true}, {4}},
    {4096, 4096, 4096, {16, 8, false, true}, {8, 16, 32, 64}},
    {8192, 4096, 4096, {32, 8, false, true}, {8, 64}},
    {4096, 4608, 5120, {1, 18, false, false}, {48, 96}},
    {4096, 4096, 6144, {8, 16, true, true}, {8, 16, 32, 64}},
    {8192, 4096, 6144, {8, 16, true, true}, {8, 16, 32, 64}},
    {16384, 4096, 6144, {8, 16, true, true}, {8}},
    {2048, 4096, 7168, {8, 8, false, true}, {8, 12, 16, 24, 32, 48, 64, 96}},
    {4096, 4096, 7168, {16, 8, false, true}, {8, 12, 16, 24, 32, 48, 64, 96}},
    {8192, 4096, 7168, {8, 16, true, true}, {12, 16, 24, 32}},
    {8192, 4096, 7168, {32, 8, false, true}, {8, 48, 64, 96}},
    {16384, 4096, 7168, {8, 10, false, false}, {8, 12}},
    {2048, 6144, 7168, {8, 8, false, true}, {12, 24, 48, 96}},
    {4096, 6144, 7168, {8, 24, true, true}, {12, 24}},
    {8192, 6144, 7168, {8, 24, true, true}, {12}},
};
} // namespace grouped_gemm_wasp_detail

// gfx936 BF16 NT producer-A, 256x256 CTA. The measured exceptions reproduce
// the traversal of the selected four-producer configuration for each of the
// 310 prefill cases (2026-11-20). Unmeasured shapes use the shorter tile axis first.
constexpr GroupedGemmWaspTraversal
make_grouped_gemm_wasp_traversal(int groups, GroupedGemmWaspShape shape)
{
    const auto [m, n, k] = shape;
    if(groups <= 0 || m < 2048 || n <= 0 || k <= 0)
        return {};
    const int mt = 1 + (m - 1) / 256;
    const int nt = 1 + (n - 1) / 256;
    for(const auto& rule : grouped_gemm_wasp_detail::exceptions)
    {
        if(rule.m == m && rule.n == n && rule.k == k)
            for(const int group_count : rule.groups)
                if(group_count == groups)
                    return rule.traversal;
    }
    return mt < nt ? GroupedGemmWaspTraversal{mt, 1, true, false}
                   : GroupedGemmWaspTraversal{1, nt, false, false};
}

} // namespace ck_tile
