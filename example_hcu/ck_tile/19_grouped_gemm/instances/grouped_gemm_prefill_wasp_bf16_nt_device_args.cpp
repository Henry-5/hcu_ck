// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "grouped_gemm_impl.hpp"

int launch_grouped_gemm_prefill_wasp(void* args, int groups, int m, int n, int k,
                                     hipStream_t stream)
{
    using T   = ck_tile::bf16_t;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Col = ck_tile::tensor_layout::gemm::ColumnMajor;
    using Config = GemmConfigWasp256<T>;
    const int tiles = groups * ck_tile::integer_divide_ceil(m, Config::M_Tile) *
                      ck_tile::integer_divide_ceil(n, Config::N_Tile);
    grouped_gemm_tileloop<Config, Row, Col, Row, T, T, float, T>(
        ck_tile::stream_config{stream}, groups, args, {}, false, 0, tiles, {m, n, k});
    return static_cast<int>(hipGetLastError());
}
