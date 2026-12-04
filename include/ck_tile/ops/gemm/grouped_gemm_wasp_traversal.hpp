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

    // The full-tile split uses N-major parents with no packet lookup.
    template <int Tile>
#if defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr Origin linear_origin(int block) const
    {
        static_assert(Tile == 128 || Tile == 256);
        constexpr int axis = 256 / Tile;
        const int parent = first_parent + block / (axis * axis);
        const int part = block % (axis * axis);
        const int row = parent / n_tiles;
        return {row / m_tiles, (row % m_tiles) * 256 + (part / axis) * Tile,
                (parent % n_tiles) * 256 + (part % axis) * Tile};
    }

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

// The caller launches one x workgroup per N tile, so width is positive.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr unsigned grouped_gemm_wasp_full_grid_column(unsigned x, unsigned y, unsigned width)
{
    return (width & (width - 1)) == 0 ? x ^ ((2 * y) & (width - 1)) : x;
}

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

constexpr bool grouped_gemm_wasp_full_n_fast(int groups, GroupedGemmWaspShape shape)
{
    return grouped_gemm_wasp_short_n_fast(groups, shape) ||
           ((groups == 4 || groups == 8) && shape.m == 16384 && shape.n == 1536 && shape.k == 2048);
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

// gfx936 BF16 NT prefill uses 256x256 output tiles. The shorter axis varies
// fastest (N on ties). Snake traversals alternate the slow-axis direction
// between adjacent packets in the same strip.
constexpr GroupedGemmWaspTraversal
make_grouped_gemm_wasp_traversal(int groups, GroupedGemmWaspShape shape)
{
    const auto [m, n, k] = shape;
    if(groups <= 0 || m < 2048 || n <= 0 || k <= 0)
        return {};

    const int mt = 1 + (m - 1) / 256;
    const int nt = 1 + (n - 1) / 256;
    if(nt <= 12)
        return mt < nt ? GroupedGemmWaspTraversal{mt, 1, true, false}
                       : GroupedGemmWaspTraversal{1, nt, false, false};

    // For long K and 13–16 N tiles, the measured N-fast packet depends on
    // the aspect ratio and, at intermediate heights, the B prefetch schedule.
    if(nt <= 16 && k >= 6144)
    {
        if(mt >= 4 * nt)
            return {16, 10, false, true};
        if(mt >= 2 * nt && grouped_gemm_wasp_early_b_loads(groups, shape) == 0)
            return {mt < 32 ? mt : 32, 8, false, true};
    }
    return {8, 8, mt < nt, true};
}

} // namespace ck_tile
