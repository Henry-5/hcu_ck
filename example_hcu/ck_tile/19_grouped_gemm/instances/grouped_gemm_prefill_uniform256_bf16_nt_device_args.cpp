// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/gemm/kernel/grouped_gemm_prefill_kernel.hpp"

int launch_grouped_gemm_prefill_uniform256(void* args, int groups, int m, int n, int k,
                                         hipStream_t stream)
{
    return static_cast<int>(ck_tile::launch_grouped_gemm_prefill<false, 1, 256, 8>(
        static_cast<const ck_tile::GemmTransKernelArg*>(args), groups, m, n, k, stream));
}
