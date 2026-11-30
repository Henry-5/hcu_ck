// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_small_m_kernel.hpp"

#include <cstdint>

// Internal provider for the public device-args adapter. The adapter checks the
// device architecture and the caller's explicit SmallM descriptor promise.
// Keep the descriptors unchanged: SmallM uses group_karg and computes its own
// (tile, group) grid, independently of the generic kernel's block_start/end.
extern "C" int ck_tile_hcu_grouped_gemm_small_m_bf16_nt_device_args(
    void* device_args,
    int groups,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    hipStream_t stream)
{
    ck_tile::GroupedGemmProblem problem;
    problem.arch       = ck_tile::GroupedGemmArch::gfx936;
    problem.data_type  = ck_tile::GroupedGemmDataType::bf16;
    problem.layout     = ck_tile::GroupedGemmLayout::nt;
    problem.group_count = groups;
    problem.m = ck_tile::GroupedGemmDimensionSummary::Common(m);
    problem.n = ck_tile::GroupedGemmDimensionSummary::Common(n);
    problem.k = ck_tile::GroupedGemmDimensionSummary::Common(k);
    problem.small_m_inputs_are_compatible = true;
    if(device_args == nullptr || !ck_tile::is_grouped_gemm_small_m_compatible(problem))
        return static_cast<int>(hipErrorInvalidValue);

    // The packed-span bounds above also prove all dimensions fit index_t.
    return static_cast<int>(ck_tile::launch_grouped_gemm_small_m(
        static_cast<const ck_tile::GemmTransKernelArg*>(device_args),
        groups,
        static_cast<ck_tile::index_t>(m),
        static_cast<ck_tile::index_t>(n),
        static_cast<ck_tile::index_t>(k),
        stream));
}
