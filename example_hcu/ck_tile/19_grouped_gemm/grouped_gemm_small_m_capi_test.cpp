// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"

namespace {
using T = ck_tile::bf16_t;
constexpr auto SmallM = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_BF16_NT_SMALL_M_V1;
constexpr size_t Guard = 32;

void require(bool value, const char* message)
{
    if(!value)
        throw std::runtime_error(message);
}

void check(hipError_t status)
{
    if(status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

struct Buffer
{
    void* p = nullptr;
    explicit Buffer(size_t bytes) { check(hipMalloc(&p, bytes)); }
    ~Buffer() { if(p) (void)hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Stream
{
    hipStream_t value = nullptr;
    Stream() { check(hipStreamCreateWithFlags(&value, hipStreamNonBlocking)); }
    ~Stream() { if(value) (void)hipStreamDestroy(value); }
};

ck_tile_hcu_grouped_gemm_selection_v1 selection()
{
    ck_tile_hcu_grouped_gemm_selection_v1 result{};
    result.struct_size = sizeof(result);
    result.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    return result;
}

void test(int M, int N, int K, bool aligned_output, const char* path)
{
    constexpr int G = 2;
    const int lda = K + 8, ldb = K + 24;
    const int ldc = aligned_output ? ((N + 7) / 8 + 1) * 8 : N + 5;
    const size_t as = size_t(M) * lda + 2 * Guard;
    const size_t bs = size_t(N) * ldb + 2 * Guard;
    const size_t cs = size_t(M) * ldc + 2 * Guard;
    std::vector<T> a(G * as), b(G * bs), c(G * cs);
    for(size_t i = 0; i < a.size(); ++i)
        a[i] = ck_tile::type_convert<T>(float(int(i % 11) - 5) / 16);
    for(size_t i = 0; i < b.size(); ++i)
        b[i] = ck_tile::type_convert<T>(float(int(i % 13) - 6) / 16);
    Buffer da(a.size() * sizeof(T)), db(b.size() * sizeof(T)), dc(c.size() * sizeof(T));
    check(hipMemcpy(da.p, a.data(), a.size() * sizeof(T), hipMemcpyHostToDevice));
    check(hipMemcpy(db.p, b.data(), b.size() * sizeof(T), hipMemcpyHostToDevice));
    check(hipMemset(dc.p, 0xff, c.size() * sizeof(T)));
    std::vector<ck_tile::GemmTransKernelArg> args;
    for(int g = 0; g < G; ++g)
        args.emplace_back(
            ck_tile::UniversalGemmKernelArgs<1, 1, 0>{
                {static_cast<T*>(da.p) + g * as + Guard},
                {static_cast<T*>(db.p) + g * bs + Guard}, {},
                static_cast<T*>(dc.p) + g * cs + Guard,
                M, N, K, {lda}, {ldb}, {}, ldc, 1},
            0, 0); // SmallM ignores block_start/block_end; no host tile scan is required.
    Buffer descriptors(args.size() * sizeof(args[0]));
    check(hipMemcpy(descriptors.p, args.data(), args.size() * sizeof(args[0]),
                    hipMemcpyHostToDevice));

    ck_tile_hcu_grouped_gemm_problem_v1 problem{};
    problem.struct_size = sizeof(problem);
    problem.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    problem.data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1;
    problem.layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
    problem.group_count = G;
    problem.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_SMALL_M_INPUTS_COMPATIBLE_V1;
    problem.m = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, M};
    problem.n = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, N};
    problem.k = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, K};
    auto selected = selection();
    require(ck_tile_hcu_grouped_gemm_select_device_args_v1(&problem, &selected) == 0 &&
                selected.instance_id == SmallM && selected.reason == 6000 &&
                std::strstr(selected.instance_name, "small_m.selected") != nullptr,
            "C API must select SmallM with the explicit input contract");

    Stream stream;
    ck_tile_hcu_grouped_gemm_launch_v1 launch{};
    launch.struct_size = sizeof(launch);
    launch.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    launch.device_args = descriptors.p;
    launch.stream = stream.value;
    launch.expected_instance_id = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_128_FULL_PADDING_V1;
    auto launched = selection();
    require(ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &launch, &launched) ==
                CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1,
            "A mismatched expected_instance_id must reject the launch");

    launch.expected_instance_id = SmallM;
    launch.num_cu = 1;
    require(ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &launch, nullptr) ==
                CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1,
            "A fixed-grid SmallM launch must reject a CU limit before writing output");
    launch.num_cu = 0;

    // Both opt-out routes must select the legacy fallback, and an expectation
    // of SmallM must stop before that fallback accesses these zero block ranges.
    for(bool disable : {false, true})
    {
        auto fallback = problem;
        if(disable)
            fallback.policy_disable_flags = CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_SMALL_M_V1;
        else
            fallback.problem_flags = 0;
        auto result = selection();
        require(ck_tile_hcu_grouped_gemm_select_device_args_v1(&fallback, &result) == 0 &&
                    result.instance_id != SmallM,
                "Missing contract and disable flag must preserve the legacy fallback");
        launch.expected_instance_id = SmallM;
        require(ck_tile_hcu_grouped_gemm_run_device_args_v1(&fallback, &launch, &result) ==
                    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1,
                "Fallback must honor expected_instance_id");
    }
    check(hipStreamSynchronize(stream.value));
    check(hipMemcpy(c.data(), dc.p, c.size() * sizeof(T), hipMemcpyDeviceToHost));
    for(T value : c)
        require(ck_tile::bit_cast<uint16_t>(value) == 0xffff,
                "A rejected launch must not write output");

    launch.expected_instance_id = SmallM;
    launched = selection();
    require(ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &launch, &launched) == 0 &&
                launched.instance_id == SmallM,
            "C API SmallM run failed");
    check(hipStreamSynchronize(stream.value));
    check(hipMemcpy(c.data(), dc.p, c.size() * sizeof(T), hipMemcpyDeviceToHost));
    for(int g = 0; g < G; ++g)
        for(size_t i = 0; i < cs; ++i)
        {
            const bool in_rows = i >= Guard && i < Guard + size_t(M) * ldc;
            const int m = in_rows ? (i - Guard) / ldc : M;
            const int n = in_rows ? (i - Guard) % ldc : N;
            if(m < M && n < N)
            {
                double expected = 0;
                for(int k = 0; k < K; ++k)
                    expected += double(ck_tile::type_convert<float>(a[g * as + Guard + m * lda + k])) *
                                ck_tile::type_convert<float>(b[g * bs + Guard + n * ldb + k]);
                const float actual = ck_tile::type_convert<float>(c[g * cs + i]);
                require(std::isfinite(actual) &&
                            std::abs(actual - expected) <= 0.01 + 0.01 * std::abs(expected),
                        "C API output differs from the CPU double reference");
            }
            else
                require(ck_tile::bit_cast<uint16_t>(c[g * cs + i]) == 0xffff,
                        "C API wrote output padding or a guard");
        }
    std::vector<T> a_after(a.size()), b_after(b.size());
    check(hipMemcpy(a_after.data(), da.p, a.size() * sizeof(T), hipMemcpyDeviceToHost));
    check(hipMemcpy(b_after.data(), db.p, b.size() * sizeof(T), hipMemcpyDeviceToHost));
    require(std::memcmp(a.data(), a_after.data(), a.size() * sizeof(T)) == 0,
            "C API changed A or its padding/guards");
    require(std::memcmp(b.data(), b_after.data(), b.size() * sizeof(T)) == 0,
            "C API changed B or its padding/guards");
    std::cout << "CAPI_PASS path=" << path << " M=" << M << " N=" << N << " K=" << K
              << " id=" << launched.instance_id << '\n';
}
} // namespace

int main()
{
    try
    {
        check(hipSetDevice(0));
        hipDeviceProp_t device{};
        check(hipGetDeviceProperties(&device, 0));
        require(std::string(device.gcnArchName).find("gfx936") == 0, "This test requires gfx936");
        char pci[64];
        check(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
        std::cout << "DEVICE " << device.gcnArchName << " PCI=" << pci << '\n';
        test(1, 17, 24, false, "private-register");
        test(32, 33, 136, false, "private-direct-to-lds");
        test(64, 65, 264, false, "private-register");
        test(128, 257, 72, false, "cooperative");
        test(256, 256, 512, true, "cooperative-full-output");
        test(256, 17, 4104, false, "stripe-tail");
        test(256, 256, 4160, true, "stripe-full-output");
        std::cout << "CAPI_ALL_PASS cases=7\n";
    }
    catch(const std::exception& error)
    {
        std::cerr << "CAPI_FAIL " << error.what() << '\n';
        return 1;
    }
}
