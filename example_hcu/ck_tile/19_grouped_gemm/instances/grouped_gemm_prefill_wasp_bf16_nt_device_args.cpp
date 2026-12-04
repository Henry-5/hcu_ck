// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "grouped_gemm_impl.hpp"

int launch_grouped_gemm_prefill_wasp_full_tiles(void*, int, int, int, int, hipStream_t);

int launch_grouped_gemm_prefill_wasp(void* args, int groups, int m, int n, int k,
                                     hipStream_t stream)
{
    if(ck_tile::grouped_gemm_wasp_full_n_fast(groups, {m, n, k}))
        return launch_grouped_gemm_prefill_wasp_full_tiles(args, groups, m, n, k, stream);
    using Config = GemmConfigWasp256<ck_tile::bf16_t, false, false>;
    return launch_grouped_gemm_prefill_wasp_config<Config>(args, groups, m, n, k, stream);
}
