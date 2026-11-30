# Three BF16 NT decode pipelines on gfx936

The SmallM entry point supports uniform grouped GEMMs with `1 <= M <= 256`,
BF16 inputs/output and FP32 accumulation. A fixed shape selector chooses one
of three main pipelines; it performs no runtime tuning or per-shape-ID lookup.
There are no dedicated producer waves in these three pipelines.

| Main pipeline | Selected shapes | Data movement and computation |
|---|---|---|
| Private | M other than exactly 128 or 256 | Each wave owns an XOR-swizzled LDS slab. `Register` and `DirectToLds` are two input-loading policies of the same K loop and output layout. |
| Cooperative | M in {128, 256} and K <= 4096 | All waves load and compute. A/B panels are shared across the CTA, using direct global-to-LDS loads and two LDS slots. |
| Stripe | M in {128, 256} and K > 4096 | Each wave owns 32 M rows, loads A into registers and cooperatively loads B into two 32 KiB LDS slots. |

The private path chooses 16/32/64-row wave tiles. For M=17..32, the fixed
selector uses `DirectToLds` when `G*N <= 12288`, or when `G <= 8`, `N >= 4096`
and `K >= 4096`. For the existing M=64 private configurations with a
32x32x128 wave tile, four DMA waves are selected when K is divisible by
128, has 16 to 32 stages, and the grid has at least 320 CTAs. The grid
contains `2 * G * ceil(N / 128)` CTAs.
Register loading uses coalesced 16-byte reads into VGPRs followed by LDS
stores. DirectToLds loads into the same LDS layout without a VGPR payload.
Both policies share the fragment reads, MMAC loop and vector output.
`gemm_pipeline_ag_bg_cr_small_m_dma.hpp` is a compatibility wrapper around
that load policy, not a fourth independent pipeline.

The cooperative configurations are 128x128 / 4 waves, 128x256 / 8 waves,
and 256x256 / 16 waves. The policy chooses physical or virtual cache pitch
for A/B and a one- or two-barrier schedule. Actual descriptor strides always
control physical addresses; the policy uses packed K only as a performance
estimate. The tuning model assumes the measured 80-CU gfx936 target.
A physical cache pitch is encoded only when its byte pitch is a power of two
in [64, 16383]; larger or irregular pitches keep raw addressing.

The M=128 stripe uses four waves and a 128x128x128 CTA. The M=256 stripe
uses eight waves. Define `rounds(w) = ceil(G * ceil(N / w) / 80)` for an
N tile of width w. A 128-wide CTA does half the output work of a 256-wide
CTA. The launch uses 256x128x128 when `rounds(128) < 2 * rounds(256)`,
and 256x256x64 otherwise. This heuristic captures partially occupied final
rounds on the 80-CU tuning target.

For the 256-column stripe, power-of-two packed BF16 row pitches keep the
standard load schedule and descriptor. An irregular pitch divisible by 4096
bytes selects a factored B cache pitch with the original prefetch order. The kernel
uses the actual B stride from the descriptor to encode the pitch and compute
addresses. For example, a 12288-byte row encodes a 4096-byte cache pitch
and advances by 12288 bytes in memory. Other irregular pitches select an early
B DMA, with next-stage A register loads issued after the third current-stage
B LDS read chunk begins.

The drained input LDS storage is reused to arrange BF16 output into
consecutive eight-element vectors. Complete aligned vectors use 16-byte
stores, while tails and unaligned rows use masked stores. The cooperative
full-tile path also uses bounded buffer stores when its alignment, stride and
output-span checks pass. STANDARD BF16 conversion preserves round-to-nearest-even
and NaN payload behavior; other compile-time rounding modes use `type_convert`.
No global workspace, atomic accumulation or Split-K is used.

## Caller contract

The direct C++ launcher and the C API SmallM contract require:

- gfx936; BF16 A/B/output; NT; alpha=1, beta=0 and `k_batch == 1`.
- All groups have the same host-supplied M/N/K, with `1 <= M <= 256`,
  positive N/K and `K % 8 == 0`. Group count is in [1, 65535].
- A is row-major `[M,K]`; physical B is row-major `[N,K]`, contiguous in K;
  output is row-major `[M,N]`. A/B pointers are 16-byte aligned.
- `lda` and `ldb` are positive multiples of eight and at least K;
  `ldc` is positive and at least N. Allocations cover every addressed element.
- For every group, `M * lda * sizeof(bf16_t) < 2 GiB` and
  `N * ldb * sizeof(bf16_t) < 2 GiB`. These bounds include the final row's
  stride padding because the buffer descriptors encode `rows * stride`.
- M/N tails and eight-element K tails are masked; no extra padding rows are
  needed. `GemmTransKernelArg::block_start/block_end` are ignored by SmallM.

The host launcher checks host dimensions. It does not read device descriptors
to verify pointers, strides, group lengths or the physical allocation bounds.
Intermediate M values such as 17, 65 and 255 are supported and tested for
correctness; the performance dataset does not cover every integer M.

## Public C API selection and launch

The versioned device-argument ABI is declared in
`include/ck_tile/ops/gemm/grouped_gemm_device_args.h`. It retains its struct sizes
and existing function signatures. The new stable candidate is:

- Instance ID: `CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_BF16_NT_SMALL_M_V1`
  (6000), canonical name `small_m.selected`, family `SMALL_M` (5).
- Selection reason: `CK_TILE_HCU_GROUPED_GEMM_SELECTION_GFX936_BF16_NT_SMALL_M_V1`
  (6000).
- Metadata contract: `CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_SMALL_M_INPUTS_V1`.

Set `problem.problem_flags |=
CK_TILE_HCU_GROUPED_GEMM_PROBLEM_SMALL_M_INPUTS_COMPATIBLE_V1` only after
establishing every descriptor guarantee above. With this promise, three COMMON
dimensions, no ragged/possibly-empty groups and compatible shape/architecture,
the normal selector chooses ID 6000. Existing callers that omit the promise
retain their previous fallback route. C++ selector users express the same
promise as `GroupedGemmProblem::small_m_inputs_are_compatible = true`.

Prepare/upload the existing `GemmTransKernelArg` array before calling
`ck_tile_hcu_grouped_gemm_run_device_args_v1`. Set `launch.expected_instance_id`
to the result of `ck_tile_hcu_grouped_gemm_select_device_args_v1` to reject a
selection mismatch before launching; `launch.stream` is honored.
The single public ID dispatches internally among all three pipelines and
private loading policies.

To opt out while retaining the promise, set
`CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_SMALL_M_V1` in
`problem.policy_disable_flags` (C++: `enable_gfx936_small_m = false`).
Non-BF16, non-NT, other architectures, M>256, unaligned K, capacity dimensions,
ragged groups and unavailable providers continue through the existing selector.
The SmallM provider is enabled only for the supported non-RDC gfx936 build.

The direct C++ entry point remains available for callers that already enforce
these constraints:

```cpp
#include "ck_tile/ops/gemm/kernel/grouped_gemm_small_m_kernel.hpp"

hipError_t status = ck_tile::launch_grouped_gemm_small_m(
    device_args, group_count, common_m, common_n, common_k, stream);
```

`select_grouped_gemm_small_m_config(G,M,N,K)` reports the wave tile, wave count,
LDS stages, `direct_to_lds` and `striped` flags, and `stripe_policy` for the
256-column stripe schedule. The public selector checks eligibility before launch.

## Build and correctness checks

Configure CK with the HCU compiler and `GPU_TARGETS=gfx936`, without RDC, then:

```bash
cmake --build <build-dir> --target \
  tile_example_grouped_gemm_selector_test \
  tile_example_grouped_gemm_device_args_query_test \
  tile_example_grouped_gemm_small_m_test \
  tile_example_grouped_gemm_small_m_capi_test -j 2
<build-dir>/bin/tile_example_grouped_gemm_selector_test
HIP_VISIBLE_DEVICES=6 CUDA_VISIBLE_DEVICES=6 \
  <build-dir>/bin/tile_example_grouped_gemm_device_args_query_test
HIP_VISIBLE_DEVICES=6 CUDA_VISIBLE_DEVICES=6 \
  <build-dir>/bin/tile_example_grouped_gemm_small_m_test
HIP_VISIBLE_DEVICES=6 CUDA_VISIBLE_DEVICES=6 \
  <build-dir>/bin/tile_example_grouped_gemm_small_m_capi_test
```

Use the selected build's actual executable directory if it differs from `bin`.
The GPU tests print the PCI address so physical device selection is verifiable.
The CPU-only selector test can also be built independently:

```bash
g++ -O2 -std=c++17 -I include \
  example_hcu/ck_tile/19_grouped_gemm/grouped_gemm_selector_test.cpp \
  -o /tmp/grouped_gemm_selector_test
/tmp/grouped_gemm_selector_test
```

The direct test covers 109 shape/stride cases and 1481 launches. It preserves
the original fourteen forced configurations and adds both private DMA wave
counts, all five cooperative policies at all three geometries, and stripe
K>4096. Tests include M/N/K-stage tails, aligned full output, padded strides,
leading/trailing output guards, unchanged A/B inputs and their padding/guards.
All output elements are compared with CPU double dot products. Two conversion
helpers each undergo 4112 bitwise checks including ties, signed zero,
subnormals, infinities and NaNs. Invalid host dimensions are rejected before
launch.

The C API integration test selects and runs seven cases through the real public
entry points, covering the three main pipelines and both private load policies.
It checks a non-default stream, CPU references, output guards and input
preservation. It also checks expected-ID rejection, missing-promise fallback
and explicit disable fallback, including that rejected launches write nothing.
The CPU selector adds 52 SmallM eligibility/fallback cases to the original
80 cases, and the C query test checks the 21 registered candidates and new
contract metadata.

## Performance evidence and limits

The November 5 three-pipeline implementation was measured on physical GPU6, gfx936,
with 881 BF16 NT decode shapes. The main baseline is the larger throughput of
the tuned native BLASLt GroupedGemm and tuned ordinary Matmul implementations:
`CK / max(tuned GroupedGemm, tuned Matmul)`. The final merged table reports
876/881 ratios at least one, with geometric mean 1.207646. Breakdown:

| Pipeline | Shapes | Ratio >= 1 | Geometric mean ratio |
|---|---:|---:|---:|
| Private | 763 | 762 | 1.227782 |
| Cooperative | 115 | 114 | 1.087976 |
| Stripe | 3 | 0 | 0.983408 |

The remaining below-parity IDs are A0447, A0885, A1025, A1095 and A1104.
This is a fixed-selector result, not a best-candidate-per-row envelope, and it
does not establish parity for every supported shape. There are no CK prefill
measurements in that merged comparison.

Reproduction artifacts and timing provenance remain outside the source tree:

- `/home/ggemm/small_m_counter_opt_gpu6_20261105/three_pipeline_results/`:
  original 872 decode cases, six balanced rounds, same-card native GroupedGemm
  remeasurement using previously tuned algorithm IDs.
- `/home/ggemm/supplement_g64_n256_k512_20261105/`:
  nine additional decode cases with G64/N256/K512 and new baseline tuning.
- `/home/ggemm/merged_matmul_grouped_three_pipeline_20261105/`:
  `decode881.csv`, `merged_all1191.csv`, `merged.xlsx` and the baseline-selection
  provenance. The original ordinary-Matmul measurements and current native
  GroupedGemm measurements have different timestamps; the merged table records
  their sources instead of treating them as a same-session measurement.

The November 26 update compares the public SmallM entry point with the
previous dispatch and both tuned Lt backends on GPU6. Its workbook identifies
each row whose throughput was remeasured and each row carried forward from the
881-shape run. The off-table probes compare the two CK versions on the same
inputs. [November 26 report](/home/ggemm/decode_policy_gpu6_20261126/REPORT.md)
