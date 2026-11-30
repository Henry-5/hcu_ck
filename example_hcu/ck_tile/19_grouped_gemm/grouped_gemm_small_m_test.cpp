// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>
#include <iostream>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <vector>
#include "ck_tile/ops/gemm/kernel/grouped_gemm_small_m_kernel.hpp"

namespace {
using T = ck_tile::bf16_t;
void check(hipError_t error)
{
    if(error != hipSuccess)
        throw std::runtime_error(hipGetErrorString(error));
}
struct Buffer
{
    void* p = nullptr;
    explicit Buffer(size_t bytes) { check(hipMalloc(&p, bytes)); }
    ~Buffer()
    {
        if(p)
            (void)hipFree(p);
    }
    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;
};

int case_count = 0;
int launch_count = 0;

void test(int M,
          int N,
          int K,
          unsigned seed,
          bool cache_stride = false,
          bool aligned_output = false,
          std::initializer_list<int> variants = {0, 1, 2, 3, 4, 5, 6, 7,
                                                  8, 9, 10, 11, 12, 13, 14})
{
    constexpr int G = 3;
    constexpr size_t Guard = 32;
    const int lda   = cache_stride ? ((K + 31) / 32 + 1) * 32 : ((K + 7) / 8 + 1) * 8;
    const int ldb   = lda + (cache_stride ? 32 : 8);
    const int ldc   = aligned_output ? ((N + 7) / 8 + 1) * 8 : N + 5;
    const size_t as = size_t(M) * lda + 2 * Guard;
    const size_t bs = size_t(N) * ldb + 2 * Guard;
    const size_t cs = size_t(M) * ldc + 2 * Guard;
    std::vector<T> a(as * G), b(bs * G), c(cs * G);
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> uniform(-1, 1);
    for(auto& x : a)
        x = ck_tile::type_convert<T>(uniform(random));
    for(auto& x : b)
        x = ck_tile::type_convert<T>(uniform(random));
    std::vector<double> ref(size_t(G) * M * N);
    for(int g = 0; g < G; ++g)
        for(int m = 0; m < M; ++m)
            for(int n = 0; n < N; ++n)
            {
                double sum = 0;
                for(int k = 0; k < K; ++k)
                    sum += double(ck_tile::type_convert<float>(a[g * as + Guard + m * lda + k])) *
                           ck_tile::type_convert<float>(b[g * bs + Guard + n * ldb + k]);
                ref[(g * M + m) * N + n] = sum;
            }
    Buffer da(a.size() * sizeof(T)), db(b.size() * sizeof(T)), dc(c.size() * sizeof(T));
    check(hipMemcpy(da.p, a.data(), a.size() * sizeof(T), hipMemcpyHostToDevice));
    check(hipMemcpy(db.p, b.data(), b.size() * sizeof(T), hipMemcpyHostToDevice));
    std::vector<ck_tile::GemmTransKernelArg> args;
    for(int g = 0; g < G; ++g)
        args.emplace_back(
            ck_tile::UniversalGemmKernelArgs<1, 1, 0>{{static_cast<T*>(da.p) + g * as + Guard},
                                                      {static_cast<T*>(db.p) + g * bs + Guard},
                                                      {},
                                                      static_cast<T*>(dc.p) + g * cs + Guard,
                                                      M,
                                                      N,
                                                      K,
                                                      {lda},
                                                      {ldb},
                                                      {},
                                                      ldc,
                                                      1},
            0,
            0);
    Buffer descriptors(args.size() * sizeof(args[0]));
    check(hipMemcpy(
        descriptors.p, args.data(), args.size() * sizeof(args[0]), hipMemcpyHostToDevice));
    const auto* ptr    = static_cast<const ck_tile::GemmTransKernelArg*>(descriptors.p);
    for(int variant : variants)
    {
        check(hipMemset(dc.p, 0xff, c.size() * sizeof(T)));
        switch(variant)
        {
        case 0: check(ck_tile::launch_grouped_gemm_small_m(ptr, G, M, N, K)); break;
        case 1:
            ck_tile::launch_grouped_gemm_small_m_config<32, 64, 64, 1>(ptr, G, M, N, nullptr);
            break;
        case 2:
            ck_tile::launch_grouped_gemm_small_m_config<32, 32, 128, 4>(ptr, G, M, N, nullptr);
            break;
        case 3:
            ck_tile::launch_grouped_gemm_small_m_config<32, 16, 128, 2>(ptr, G, M, N, nullptr);
            break;
        case 4:
            ck_tile::launch_grouped_gemm_small_m_config<32, 16, 128, 1>(ptr, G, M, N, nullptr);
            break;
        case 5:
            ck_tile::launch_grouped_gemm_small_m_config<16, 16, 256, 1>(ptr, G, M, N, nullptr);
            break;
        case 6:
            ck_tile::launch_grouped_gemm_small_m_config<16, 32, 128, 1>(ptr, G, M, N, nullptr);
            break;
        case 7:
            ck_tile::launch_grouped_gemm_small_m_config<32, 32, 128, 2, true>(
                ptr, G, M, N, nullptr);
            break;
        case 8:
            ck_tile::launch_grouped_gemm_small_m_config<32, 32, 128, 4, true>(
                ptr, G, M, N, nullptr);
            break;
        case 9:
            ck_tile::launch_grouped_gemm_small_m_config<64, 32, 64, 4, true>(ptr, G, M, N, nullptr);
            break;
        case 10:
            ck_tile::launch_grouped_gemm_small_m_config<64, 64, 64, 4, true>(ptr, G, M, N, nullptr);
            break;
        case 11:
            ck_tile::launch_grouped_gemm_small_m_config<64, 64, 64, 2, false>(
                ptr, G, M, N, nullptr);
            break;
        case 12:
            ck_tile::launch_grouped_gemm_small_m_cooperative<64, 64, 64, 2, 2, 2>(
                ptr, G, M, N, nullptr);
            break;
        case 13:
            ck_tile::launch_grouped_gemm_small_m_cooperative<64, 64, 32, 2, 4, 2>(
                ptr, G, M, N, nullptr);
            break;
        case 14:
            ck_tile::launch_grouped_gemm_small_m_cooperative<64, 64, 32, 4, 4, 2>(
                ptr, G, M, N, nullptr);
            break;
        case 15:
            ck_tile::launch_grouped_gemm_small_m_config<32, 16, 128, 1, false, true>(
                ptr, G, M, N, nullptr);
            break;
        case 16:
            ck_tile::launch_grouped_gemm_small_m_config<32, 16, 128, 2, false, true>(
                ptr, G, M, N, nullptr);
            break;
        case 32:
            ck_tile::launch_grouped_gemm_small_m_stripe<8, true>(ptr, G, M, N, nullptr);
            break;
        default:
        {
            // Force all five production policies at each cooperative geometry:
            // physical pitch, virtual A, virtual B, virtual A+B, single barrier.
            if(variant < 17 || variant > 31)
                throw std::runtime_error("Unknown variant");
            const int geometry = (variant - 17) / 5;
            const ck_tile::GroupedGemmSmallMConfig configs[] = {
                {64, 64, 64, 4, false, 2, 2, 2},
                {64, 64, 32, 8, false, 2, 4, 2},
                {64, 64, 32, 16, false, 4, 4, 2}};
            const auto& cfg = configs[geometry];
            switch((variant - 17) % 5)
            {
            case 0:
                ck_tile::launch_grouped_gemm_small_m_cooperative_selected<false, 0, true>(
                    ptr, G, M, N, cfg, nullptr);
                break;
            case 1:
                ck_tile::launch_grouped_gemm_small_m_cooperative_selected<false, 1, true>(
                    ptr, G, M, N, cfg, nullptr);
                break;
            case 2:
                ck_tile::launch_grouped_gemm_small_m_cooperative_selected<false, 2, true>(
                    ptr, G, M, N, cfg, nullptr);
                break;
            case 3:
                ck_tile::launch_grouped_gemm_small_m_cooperative_selected<false, 3, true>(
                    ptr, G, M, N, cfg, nullptr);
                break;
            case 4:
                ck_tile::launch_grouped_gemm_small_m_cooperative_selected<true, 3, true>(
                    ptr, G, M, N, cfg, nullptr);
                break;
            }
            break;
        }
        }
        check(hipGetLastError());
        check(hipMemcpy(c.data(), dc.p, c.size() * sizeof(T), hipMemcpyDeviceToHost));
        for(int g = 0; g < G; ++g)
            for(size_t i = 0; i < cs; ++i)
            {
                const bool in_rows = i >= Guard && i < Guard + size_t(M) * ldc;
                const int m = in_rows ? (i - Guard) / ldc : M;
                const int n = in_rows ? (i - Guard) % ldc : N;
                const T x = c[g * cs + i];
                bool valid;
                if(m < M && n < N)
                {
                    const double expected = ref[(g * M + m) * N + n];
                    const float actual    = ck_tile::type_convert<float>(x);
                    valid                 = std::isfinite(actual) &&
                            std::abs(actual - expected) <= 0.01 + 0.01 * std::abs(expected);
                }
                else
                    valid = ck_tile::bit_cast<uint16_t>(x) == 0xffff;
                if(!valid)
                    throw std::runtime_error(
                        "Mismatch M=" + std::to_string(M) + " N=" + std::to_string(N) +
                        " K=" + std::to_string(K) + " variant=" + std::to_string(variant) +
                        " group=" + std::to_string(g) + " index=" + std::to_string(i));
            }
    }
    std::vector<T> a_after(a.size()), b_after(b.size());
    check(hipMemcpy(a_after.data(), da.p, a.size() * sizeof(T), hipMemcpyDeviceToHost));
    check(hipMemcpy(b_after.data(), db.p, b.size() * sizeof(T), hipMemcpyDeviceToHost));
    for(size_t i = 0; i < a.size(); ++i)
        if(ck_tile::bit_cast<uint16_t>(a[i]) != ck_tile::bit_cast<uint16_t>(a_after[i]))
            throw std::runtime_error("A was modified");
    for(size_t i = 0; i < b.size(); ++i)
        if(ck_tile::bit_cast<uint16_t>(b[i]) != ck_tile::bit_cast<uint16_t>(b_after[i]))
            throw std::runtime_error("B was modified");
    ++case_count;
    launch_count += variants.size();
    std::cout << "PASS M=" << M << " N=" << N << " K=" << K
              << " cache_stride=" << cache_stride << " aligned_output=" << aligned_output
              << " variants=" << variants.size() << '\n';
}
__global__ void convert_values(const uint32_t* input, uint16_t* output, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < count)
    {
        output[i] = ck_tile::GemmPipelineAgBgCrSmallM<64, 64, 32>::FastBf16(
            ck_tile::bit_cast<float>(input[i]));
        output[count + i] = ck_tile::GemmPipelineAgBgCrSmallM<64, 64, 32>::FastBf16NanClass(
            ck_tile::bit_cast<float>(input[i]));
    }
}

void test_conversion()
{
    std::vector<uint32_t> bits{0,
                               0x80000000u,
                               0x7f800000u,
                               0xff800000u,
                               0x7fc00000u,
                               0x7f800001u,
                               0xff800001u,
                               0x7fffffffu,
                               0x00000001u,
                               0x007fffffu,
                               0x00800000u,
                               0x7f7fffffu,
                               0x3f808000u,
                               0x3f818000u,
                               0xbf808000u,
                               0xbf818000u};
    std::mt19937 random(177);
    for(int i = 0; i < 4096; ++i)
        bits.push_back(random());
    std::vector<uint16_t> output(2 * bits.size());
    Buffer input(bits.size() * sizeof(uint32_t)), result(output.size() * sizeof(uint16_t));
    check(hipMemcpy(input.p, bits.data(), bits.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    convert_values<<<(bits.size() + 255) / 256, 256>>>(
        static_cast<const uint32_t*>(input.p), static_cast<uint16_t*>(result.p), bits.size());
    check(hipGetLastError());
    check(hipMemcpy(
        output.data(), result.p, output.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    for(size_t helper = 0; helper < 2; ++helper)
        for(size_t i = 0; i < bits.size(); ++i)
            if(output[helper * bits.size() + i] !=
               ck_tile::float_to_bf16_rtn_raw(ck_tile::bit_cast<float>(bits[i])))
                throw std::runtime_error("BF16 conversion mismatch helper=" +
                                         std::to_string(helper) + " index=" + std::to_string(i));
    std::cout << "CONVERSION_PASS helpers=2 values_per_helper=" << bits.size() << std::endl;
}

} // namespace

int main()
{
    try
    {
        check(hipSetDevice(0));
        hipDeviceProp_t device;
        check(hipGetDeviceProperties(&device, 0));
        if(std::string(device.gcnArchName).find("gfx936") != 0)
            throw std::runtime_error("This test requires gfx936");
        char pci[64];
        check(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
        std::cout << "DEVICE " << device.gcnArchName << " PCI=" << pci << std::endl;
        unsigned seed  = 0;
        const int ms[] = {
            1, 3, 7, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 96, 128, 129, 192, 255, 256};
        const int ns[] = {1, 15, 17, 31, 33, 63, 65, 123};
        const int ks[] = {8, 24, 56, 64, 72, 120, 128, 136, 248, 256, 264, 1232};
        for(int m : ms)
            for(int j = 0; j < 4; ++j)
            {
                const unsigned i = seed++;
                test(m, ns[i % 8], ks[i % 12], i);
            }
        test(1, 65, 8192, seed++);
        test(32, 65, 8192, seed++);
        test(64, 33, 8192, seed++);
        for(bool cache_stride : {false, true})
        {
            test(128, 257, 72, seed++, cache_stride);
            test(256, 264, 1232, seed++, cache_stride);
            test(128, 65, 8192, seed++, cache_stride);
            test(256, 33, 8192, seed++, cache_stride);
            test(128, 256, 512, seed++, cache_stride);
            test(256, 257, 1536, seed++, cache_stride);
        }
        for(bool cache_stride : {false, true})
        {
            test(17, 33, 136, seed++, cache_stride, false, {15, 16});
            test(32, 64, 256, seed++, cache_stride, true, {15, 16});
            test(63, 65, 264, seed++, cache_stride, false, {15, 16});
            test(128, 257, 72, seed++, cache_stride, false,
                 {0, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31});
            test(256, 256, 512, seed++, cache_stride, true,
                 {0, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31});
            test(255, 257, 1232, seed++, cache_stride, false,
                 {17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31});
            test(256, 17, 4104, seed++, cache_stride, false, {0, 32});
            test(256, 256, 4160, seed++, cache_stride, true, {0, 32});
            test(255, 17, 4104, seed++, cache_stride, false, {32});
        }
        test_conversion();
        if(ck_tile::launch_grouped_gemm_small_m(nullptr, 1, 1, 16, 128) != hipErrorInvalidValue)
            throw std::runtime_error("Null descriptor must be rejected");
        if(ck_tile::launch_grouped_gemm_small_m(
               reinterpret_cast<const ck_tile::GemmTransKernelArg*>(uintptr_t(16)),
               1,
               257,
               16,
               128) != hipErrorInvalidValue)
            throw std::runtime_error("M=257 must be rejected");
        const auto* dummy = reinterpret_cast<const ck_tile::GemmTransKernelArg*>(uintptr_t(16));
        for(const auto& dims : {std::array<int, 4>{0, 1, 16, 128},
                                {65536, 1, 16, 128}, {1, 0, 16, 128},
                                {1, 1, 0, 128}, {1, 1, 16, 0},
                                {1, 1, 16, 127}, {1, 1, 1048576, 1024}})
            if(ck_tile::launch_grouped_gemm_small_m(
                   dummy, dims[0], dims[1], dims[2], dims[3]) != hipErrorInvalidValue)
                throw std::runtime_error("Invalid host dimensions must be rejected");
        std::cout << "ALL_PASS cases=" << case_count << " launches=" << launch_count << '\n';
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
