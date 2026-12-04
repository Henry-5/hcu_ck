// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "grouped_gemm_impl.hpp"

int launch_grouped_gemm_prefill_wasp_full_tiles(void* args, int groups, int m, int n, int k,
                                               hipStream_t stream)
{
    using Config = GemmConfigWasp256<ck_tile::bf16_t>;
    return launch_grouped_gemm_prefill_wasp_config<Config>(args, groups, m, n, k, stream);
}
