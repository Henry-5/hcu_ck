# BF16 NT short-K prefill pipeline (gfx936)

`GemmPipelineAgBgCrPrefill` is a separate, non-WASP pipeline: all eight waves
load both inputs and compute. The explicit device-argument launcher is
`ck_tile::launch_grouped_gemm_prefill<>` in
`ck_tile/ops/gemm/kernel/grouped_gemm_prefill_kernel.hpp`.

The device-args selector exposes this pipeline as instance `7001` for packed
gfx936 BF16 NT with G=64, N=256, K=512 and 8 to 64 full 256-row tiles.
The selector checks the runtime shape; the kernel reads the actual dimensions
and strides from each group descriptor.
The caller sets the existing `PREFILL_WASP_INPUTS_COMPATIBLE_V1` problem
flag to promise the common packed descriptor contract. The lower-level
launcher also accepts explicit calls with the contract below.

## Selected implementation

| Item | Configuration |
|---|---|
| CTA | 256M x 256N, 512 threads / 8 waves |
| Wave tile | 64M x 128N; 4 x 2 wave grid |
| K stage | 32; two 32-KiB LDS slots |
| Input path | Both A and B directly from global memory to LDS |
| Operand registers | Two banks, 48 VGPR per bank |
| Accumulators | 128 FP32 VGPR per lane |
| MMAC order | B first, with the matching output lane mapping |
| Output | FP32-to-BF16 conversion and direct `buffer_store_short` |
| CTA order | N varies fastest |
| Compiled resources | 233 VGPR, 40 SGPR, 64 KiB LDS, no spill/scratch |

The next operand bank is read before computing the current bank. Its LDS wait
follows the MMAC work. A barrier publishes the next input stage and releases
the LDS slot before reuse. The final two steps perform no dummy DMA, and the
direct epilogue does not reuse LDS or require a final CTA barrier. The first
MMAC sweep uses one shared zero operand instead of clearing every accumulator.

The launcher template controls are
`<VectorEpilogue, TileOrder, TileSize, NumWaves>`. They retain an LDS
output-transpose control and M-first traversal for comparison. The default
`<false, 1, 256, 8>` is the selected configuration for the 43-shape results.
Explicit `<false, 1, 128, 8>` and `<false, 1, 128, 4>` calls are occupancy
experiments; the vector epilogue is supported only for the original 256 tile.

## Caller contract

- gfx936 only; BF16 A/B/C, FP32 accumulation, alpha=1, beta=0, no split-K.
- Every group has the same positive M/N/K and independent valid pointers;
  output regions must not overlap inputs or other groups' outputs.
- A is physical `[M,K]`, B is physical `[N,K]`, both K-contiguous; C is
  row-major `[M,N]`. Strides count BF16 elements.
- M and N are multiples of TileSize (256 by default); K >= 64 and divisible by 32. Other shapes
  must use another implementation. The low-level validity range is wider
  than the measured short-K performance range.
- A/B are 16-byte aligned; lda/ldb >= K and divisible by eight. C is
  BF16-aligned, with ldc >= N.
- Physical input spans `M*lda*2` and `N*ldb*2`, including the last row's
  stride padding, are strictly below 2 GiB and backed by valid allocations.
- `args` addresses G valid `GemmTransKernelArg` records on the device.
  Host G/M/N/K must match their contents; descriptor block ranges are ignored.
  The launcher builds its own grid and honors each group's pointers/strides.
- G <= 65535 and the M/N tile count fits the launcher's grid bound. The host
  checks shapes and packed span lower bounds, but cannot inspect device-side
  pointers, strides or allocation lengths. These remain caller guarantees.

```cpp
#include "ck_tile/ops/gemm/kernel/grouped_gemm_prefill_kernel.hpp"

// After checking the contract for every descriptor:
hipError_t status = ck_tile::launch_grouped_gemm_prefill<>(
    device_args, groups, M, N, K, stream);
```

## GPU6 results, 2026-11-05

All 43 measured prefill shapes with K <= 1024 from the 1191-shape table used
one fixed configuration. Both historical tuned algorithm IDs were remeasured
on GPU6 (gfx936, PCI `0000:d5:00.0`) in the same run. The denominator is
`max(tuned GroupedGemm TFLOPS, tuned ordinary Matmul TFLOPS)`.
Ordinary Matmul means G independent calls on one stream; each timing covers
all G matrices. This run reused tuned IDs; it did not repeat exhaustive tuning.

| K | Shapes | Geometric mean CK / best baseline | >= 1.00 | >= 0.95 |
|---:|---:|---:|---:|---:|
| 512 | 18 | 1.022128 | 15 | 18 |
| 768 | 16 | 1.000045 | 10 | 15 |
| 1024 | 9 | 1.055085 | 8 | 9 |
| All | 43 | 1.020611 | 33 | 42 |

The worst case remains G=4, M=N=2048, K=768: 176.182 TFLOPS versus tuned
Matmul's 194.401 TFLOPS (0.906282). This is not an all-shape parity claim.

Each backend had five warmups, six rounds of 20 repeats, with reversed and
rotated backend order; throughput uses median elapsed time and `2*G*M*N*K`.
Every measured output was checked against the grouped baseline, with CPU
samples, output guards and unchanged-input checks before and after timing.
The final default entry additionally passed 38 full CPU-reference cases
(5,242,880 output elements), padded strides/base offsets, and 16 host
rejection cases. Production warning/codegen options compiled successfully.

The final kernel's 8426 machine words and all AMDGPU metadata except renamed
symbols match the measured candidate. A separate four-shape replay exercised
the cleaned default launcher. K=1536/2048 boundary experiments do not justify
extending the performance scope to long K.

The workspace archive contains the benchmark, correctness harness, exact
compile/link commands, tuned ISA, raw logs, CSV/Excel and identity checks:
`/home/ggemm/prefill_small_k_gpu6_20261105/`. Start with `REPORT.md`,
`final_results/results.xlsx`, `final_build/compile.command.json`, and
`final_identity/identity.json`. Compilation uses the existing gfx936 BF16
codegen options, including disabled machine/code sinking and post-misched;
do not assume an arbitrary compiler configuration preserves these results.

Measurement clarification (2026-11-09): the above 43-shape timings use a
32-byte C guard on each side of each group, so C starts at 32 modulo 64 bytes.
They do not establish the same ratios for cache-line-aligned output. A later
paired GPU6 check with 256-byte C guards measured new-prefill / best-BLASLt
ratios of 0.984467, 0.863445 and 1.016635 on A0046/A0097/A0136 respectively.
On those same aligned buffers, the old producer-A WASP is faster than this
pipeline on A0046 and A0136, while this pipeline is faster on A0097. Thus the
43-shape BLASLt comparison is not evidence to replace all short-K WASP paths.
The full aligned shape set has not been remeasured. See
`/home/ggemm/prefill_small_k_vs_wasp_a_20261109/REPORT.md` for paired results,
the historical 39-shape join and the output-layout control experiment.

## 128 x 128 occupancy experiment, GPU6, 2026-11-09

The 128 variants preserve K32, two LDS slots, N-first traversal, the same
wait/barrier schedule and direct BF16 output. The 8-wave variant has a 32x64
wave tile; the 4-wave control has a 64x64 wave tile. Both halve LDS allocation
to 32 KiB. The default 256 kernel's 8426 instruction words and resource
metadata remain identical to the original build (except its template symbol).

| CTA / waves | VGPR | LDS KiB | Compiler waves/SIMD | A0046 TFLOPS | A0136 TFLOPS |
|---|---:|---:|---:|---:|---:|
| 256 x 256 / 8 | 233 | 64 | 2 | 178.655 | 239.147 |
| 128 x 128 / 8 | 87 | 32 | 4 | 143.068 | 161.430 |
| 128 x 128 / 4 | 137 | 32 | 2 | 144.038 | 161.003 |

A0046 is G8/M4096/N2048/K512; A0136 is G16/M2048/N4096/K1024. These are
unprofiled medians over ten balanced rounds of twenty launches, five warmups
per backend per round. Both tuned baseline IDs were remeasured in the same
run; their best throughputs were 172.221 and 227.395 TFLOPS respectively.
All variants have zero spill/scratch. The smaller CTA doubles total logical
A/B load bytes by reducing reuse across output rows/columns. Its increased
residency does not recover that cost in these two measured cases, so the
default remains 256 x 256.

Correctness passed 134 launches over 48 CPU-reference cases, including
true 128 boundaries, multi-CTA/group indexing, padded strides, 16-byte base
alignment and guard checks (17,268,736 output comparisons). The archive is
`/home/ggemm/prefill_tile128_gpu6_20261109/`, including raw timing logs,
CSV/Excel, counter captures, geometry enumeration and disassembly.
