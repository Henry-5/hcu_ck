# gfx936 BF16 NT prefill 的 WASP 优化

截至 2026-11-30，范围为本工作区的 grouped GEMM、`M ≥ 2048`。当前实例 `7000` 使用 producer-A、双缓冲、consumer B 的硬件 cache swizzle、分块 LDS 重排和 BF16 宽写。WASP 在启动时选择 CTA 遍历、consumer B 的预取节奏、尾批切分和写回调度。11 月 20 日全量表还使用了多版 consumer 预取节奏和 CTA 同步。表中各行的吞吐属于对应的实验二进制。[当前启动入口](instances/grouped_gemm_prefill_wasp_bf16_nt_device_args.cpp) · [310 行冻结路由](../../../../ggemm/prefill_all310_four_producers_gpu6_20261120/frozen_routes.csv)

## 当前实例 7000 怎么运行

| 环节 | 当前实现 |
|---|---|
| 分派 | 顶层 selector 根据 gfx936、BF16 NT、统一且非空的分组、packed 输入约定和尺寸边界选择 WASP。进入 WASP 后按 256×256 输出 tile 数选择遍历。N tile 数至多 12 时走完整行或整列，A0097 在行内用 XOR 排列列号。超过 12 时默认按 8×8 个输出 tile 分组做蛇形遍历。`13 ≤ nt ≤ 16` 且 K 至少 6144 时，按网格长宽比和 B 预取节奏为高瘦网格选 16×10 或32×8，边缘分组按剩余 tile 数处理。[分组选参](README.md#bf16-nt-prefill-的-wasp-tile-遍历)。两种方式均沿 tile 数较少的轴连续，同长时选 N。默认每个 256×256 输出 tile 启动一个 CTA。A0705 和 A0921 还会根据当前 stream 的可用 CU 数选择是否把尾批四等分。[selector](../../../include/ck_tile/ops/gemm/grouped_gemm_selector.hpp#L365) · [WASP 启动](instances/grouped_gemm_impl.hpp#L1072) |
| 搬运 | 主批 CTA 每 stage 计算 256×256×64。4 个 producer 各搬 A 的 64×64，直接 GM→LDS。两个 K64 槽各 32 KiB。8 个 consumer 各负责 256M×32N，从 LDS 读 A，自己将 B 从 GM 预取到两套 VGPR。B 的 SRD 在每个 tile 入口构造，producer-A 的 SRD 关闭硬件 cache swizzle。producer 的 8 个 lane 地址在 tile 入口计算，K 循环用标量偏移推进。[A 地址与搬运](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L615) · [B 寄存器和分工](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L1593) |
| 稳态 K 循环 | 每个 K64 分为两次 K32 计算。两组 consumer 采用 C/C′ 错相，每个 wave 在 Q0 和 Q2 分批发出下一 stage 的 4 条 B load。默认 **0+4**，十四个已测的 G/M/N/K 组合采用 **1+3** 或 **2+2**。已知共同 K 是 128 的正整数倍时，producer 按两个 LDS 槽展开，两组 consumer 只在首末 stage 做 mid，每个 stage 都做 end。其余情况每轮保留 mid 和 end。consumer 用 `vmcnt` 等待自己的 B 到达 VGPR，producer 在 end 前等下一槽 A 的 DMA 完成。[consumer 的 Q0/Q2](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L1016) · [producer 的等待](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L1539) |
| 输出 | 每个 consumer 按 16 行把 FP32 累加值做 RNE 转换并写入自己的 4 KiB LDS 区域。每满 64×32 个 BF16，wave 按输出行序读回并做 4 次 128 位宽写。完整的 256×32 共 16 次 wave 级宽写。8 个 consumer 共用 32 KiB，每个 wave 独占其中一段。[LDS 微块与向量写出](grouped_gemm_wasp_epilogue.hpp#L126) |

### Consumer B 的预取节奏

节奏记作 `Q0 条数 + Q2 条数`。每个 consumer wave 以 `N0.h0、N0.h1、N1.h0、N1.h1` 的顺序读取下一 stage 的四个 B 片段。Q0 在当前 B 到齐、当前 A.h0 的 LDS read 完成后发出前一批，Q2 在 A.h1 的两批 LDS read 之间发出其余部分。首个 stage 预装完整 B，最后一个 stage 停止预取。C 和 C′ 都在 Q0 用 `vmcnt(0)` 等待当前 B。节奏由 host 选择，K 循环中的分批在编译期确定。[流水实现](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L788) · [启动条件](../../../include/ck_tile/ops/gemm/grouped_gemm_wasp_traversal.hpp#L93)

下表是 GPU6 上从公共 selector 进入实例 7000 的结果。每个 shape 在相同地址上交错测旧 0+4、集成版和独立实验版，每批 24 轮，第二批反转后端顺序。吞吐取两批中位吞吐的均值。[逐批数据](../../../../ggemm/profile/wasp_b_prefetch_integration_gpu6_20261126/results.csv) · [xprof 实际分派](../../../../ggemm/profile/wasp_b_prefetch_integration_gpu6_20261126/dispatch.csv)

| G | M | N | K | Q0+Q2 | 旧 0+4 TFLOPS | 集成版 TFLOPS | 提升 |
|---:|---:|---:|---:|:---:|---:|---:|---:|
| 8 | 2048 | 4096 | 7168 | 1+3 | 371.61 | 381.70 | +2.72% |
| 12 | 4096 | 6144 | 7168 | 1+3 | 368.17 | 382.39 | +3.86% |
| 64 | 2048 | 4096 | 8192 | 1+3 | 370.01 | 376.14 | +1.66% |
| 8 | 4096 | 4096 | 8192 | 1+3 | 347.71 | 365.51 | +5.12% |
| 8 | 4096 | 4096 | 6656 | 2+2 | 346.24 | 369.37 | +6.68% |
| 8 | 4096 | 4096 | 7680 | 2+2 | 344.17 | 372.75 | +8.31% |

另有八组 K=7168 在正式启动时选 1+3。N=4096 时，包括 M=8192 配 G=12、16、24、32，以及 M=16384 配 G=8、12。N=6144 时，包括 M=4096 配 G=24 和 M=8192 配 G=12。GPU6 正序对照使用同一组输入地址，每行分母取同场两种 tuned Lt 的较高吞吐。[九组集成前后对照](../../../../ggemm/prefill_routes_forward_gpu6_20261126/prefill_routes.xlsx)

其余 shape、显式 persistent 路径和 128×128 尾批采用 0+4。A1124 与 A1123 的 K 相同，独立测试中 A1124 的 1+3 相对 0+4 有升有降，因此按完整 shape 匹配。A1178 另做三批对照，1+3 均快于按 K32 切分并为 C/C′ 设置不同等待阈值的 2+2。[节奏筛选](../../../../ggemm/profile/wasp_b_prefetch_shape_gpu6_20261125/results.csv) · [等待策略同场对照](../../../../ggemm/profile/wasp_b_prefetch_integration_gpu6_20261126/candidates.csv)

按冻结算法在另一组同场测试中复测，以 `max(tuned Matmul, tuned GroupedGEMM)` 为分母，A1123、A1163、A1178 分别为 **1.159×、1.043×、1.091×**。[两项基线与逐批数据](../../../../ggemm/profile/wasp_b_prefetch_integration_gpu6_20261126/tuned_lt.csv)

### 尾批按输出坐标拆成四个 CTA

A0705（G=4、M=16384、N=1536、K=2048）和 A0921（G=4、M=8192、N=3072、K=4096）都有 1536 个 256×256 父 tile。GPU6 的普通 stream 可用 80 个 CU。第一条 dispatch 发 1520 个 12-wave CTA，第二条在同一 stream 发 64 个 6-wave CTA。每个小 CTA 完整归约 K，只写一个 128×128 象限；2 个 producer 填 A，4 个 consumer 各算 128×32。父 tile 编号始终来自完整网格，先按原遍历求出父块坐标，再加象限偏移。[启动条件](../../../include/ck_tile/ops/gemm/grouped_gemm_wasp_traversal.hpp#L84) · [父块和象限坐标](../../../include/ck_tile/ops/gemm/grouped_gemm_wasp_traversal.hpp#L54)

启动逻辑只在这两种实测 shape 使用切分，并要求至少一整轮主 CTA，且剩余父块的所有象限可在一轮 CU 中排下。A0921 在 64-CU stream 上恰好填满 24 轮。实测只发一次 1536 CTA，完整输出通过校验。[实际 dispatch](../../../../ggemm/profile/wasp_tail_split_gpu6_20261125/dispatch.csv) · [64-CU 校验](../../../../ggemm/profile/wasp_tail_split_gpu6_20261125/mask.log)

11 月 25 日的 GPU6 切尾对照沿用集成前的双槽、0+4、去稳态 mid 和融合宽写。每批做 48 轮交错计时，再反转后端顺序重测。下表为两批吞吐均值，集成后数值取公共 selector 入口，计时包含整组的两次 launch。[逐批吞吐](../../../../ggemm/profile/wasp_tail_split_gpu6_20261125/results.csv) · [全输出和保护区校验](../../../../ggemm/profile/wasp_tail_split_gpu6_20261125/forward.log)

| Shape | 整 tile TFLOPS | 切尾批 TFLOPS | 提升 | 较快 tuned Lt TFLOPS | CK / 较快 Lt |
|---|---:|---:|---:|---:|---:|
| A0705 | 332.62 | 339.07 | +1.94% | 344.87 | 98.32% |
| A0921 | 372.48 | 381.29 | +2.37% | 382.26 | 99.75% |

### 短 N 的三组完整 tile

A0701 和 A0705 每行有六个 N tile。A0701 的矩形遍历对照均慢于整行 N 连续。两组均将 256×256 主块的原点折入 A、B、C 指针，按完整块的边界启动 WASP，在 K 循环之后宽写。A0705 在 80 个 CU 上保留 1520 个主 CTA 和 64 个尾 CTA，小 CTA 仍在最后 K16 写回。A0097 在同一行内用 `x ^ ((2*y) & (nt-1))` 选列，保持每行八列各遍历一次。[遍历对照](../../../../ggemm/prefill_nt_midband_gpu6_z0B1OJ/sweep701.log) · [主块与尾块对照](../../../../ggemm/prefill_nt_midband_gpu6_z0B1OJ/final3/split.log) · [实际 grid](../../../../ggemm/prefill_nt_midband_gpu6_z0B1OJ/final3/edges.log)

GPU6 在每组相同的缓冲区上轮换 CK、tuned Matmul、tuned GroupedGEMM。比值取 CK 吞吐除以同批较快 Lt 吞吐，下表三组的较快 Lt 都是 Matmul。改动前列取自此前的 36 轮复测，其余三列取自最终构建的独立 60 轮复测。[改动前数据](../../../../ggemm/prefill_nt_midband_gpu6_z0B1OJ/outside_repeat.csv) · [最终复测日志](../../../../ggemm/prefill_nt_midband_gpu6_z0B1OJ/final3/hold-published.log)

| Shape | 改动前 CK / Lt | 最终 CK TFLOPS | 同场较快 Lt TFLOPS | 最终 CK / Lt |
|---|---:|---:|---:|---:|
| A0097 | 0.9922× | 203.68 | 203.36 | 1.0016× |
| A0701 | 0.9985× | 350.42 | 345.11 | 1.0154× |
| A0705 | 0.9877× | 347.42 | 344.95 | 1.0071× |

### Consumer 的行距编码

NT 下 B 按 `B[n,k]` 访问，真实字节行距取自描述符的 `stride_B × sizeof(BF16)`。WASP 将行地址拆成 `(n × index_scale) × SRD.STRIDE`。可直接编码的 2 的幂沿用原行距。混合因子行距选最大不超过 2048 B 的 2 的幂因子；超出 14 位的纯 2 的幂行距用 8192 B。每个 tile 只缩放一次行号，K 循环仍用标量字节偏移。比如 K=3072 用 `3n × 2048 B`，K=7168 用 `7n × 2048 B`，K=8192 用 `2n × 8192 B`。在 gfx936，满足至少 64 B 的这些编码都会置 SRD 的 CACHE_SWIZZLE 位。[行距拆分与 SRD](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L234) · [consumer 的索引对](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L1593)

集成前，K=8192 的物理行距 16384 B 截断到 14 位后变成零。A1178 当时有 534,279,882 个 BF16 输出错误。本次对 A1178 和 A1177 的全部 536,870,912 和 1,073,741,824 个输出分别与 tuned GroupedGEMM 3741 比较，均逐位一致。[旧版校验](../../../../ggemm/profile/prefill_wasp_k8192_check_gpu6_20261125/A1178.log) · [集成后完整校验](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/final_large.log)

### 写回调度

| 启动条件 | LDS 重排和宽写发生在哪 |
|---|---|
| A0097，G=4、M=N=2048、K=768，常规 exact grid | 三维 grid 的 y 选 M tile，z 选 group。每行内按 `x ^ ((2*y) & 7)` 选 N tile，8 个列位置各覆盖一次。每个 CTA 完成 12 个 K64 stage 之后，经 LDS 重排用 `buffer_store_dwordx4` 写回。 |
| A0701、A0705，G=8 或 4、M=16384、N=1536、K=2048 | N 连续。256×256 主块将坐标先折入 A、B、C 指针，用块内边界计算，在 K 后宽写。A0705 的 128×128 尾块在最后 K16 交错写回。 |
| 其余已知共同 K 为偶数个 K64 stage、K 取 512、8192 以外的值 | 两组 consumer 在最后一道 end barrier 前读完 slot 1 的 A。最后 K16 的每个 M16 子块完成时就转换并写入 slot 0，四个子块凑满 64 行后发 `buffer_store_dwordx4`。采用 128×128 尾批切分时，小 CTA 也用同一条宽写。 |
| K=8192 | 同样与最后 K16 交错，完整 64 行块用 `buffer_store_dwordx4`。A1178 和 A1177 在同场各 14 轮对照中，融合 buffer 宽写分别为 364.59、361.00 TFLOPS，融合 global 宽写分别为 339.67、339.96 TFLOPS。[两种融合宽写对照](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/stores_large.log) |
| K=512、奇数个 K64 stage 或没有共同 K | 保留 post-K 同步，在主循环之后分四个 64 行块写回。完整块用 `buffer_store_dwordx4`，M 尾块按行检查后做 global 宽写。K=512 的代表用例在这条路径上更快。[K512 分块与融合写回对照](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/regular.log) |

WASP 对 A0097、A0701、A0705 按运行时 G/M/N/K 选择完整 tile 路径，其他形状按共同 K 选择写回调度。完整的 64×32 输出块在字节跨度可用 32 位 buffer 描述符表示时走 buffer 宽写；其余块保留带边界检查的 global 宽写。此前验证的四个整 tile 版本均为零 spill、零 scratch。通用 post-K 和双槽 post-K 各用 248 个 VGPR，双槽融合 buffer store 用 252 个，双槽融合 global store 用 251 个。奇数 stage 和不完整 M 块在公共 API 做过独立校验。[写回选型](grouped_gemm_wasp_epilogue.hpp#L252) · [末轮计算与屏障](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L1110) · [边界校验](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/edges.log)

### 双槽展开和稳态同步

WASP 启动时从共同 K 确定内核版本。对偶数个 K64 stage，producer 先发布 A(0)，在 stage 0 搬 A(1) 到槽 1。稳态每次循环执行两个 stage，依次预取到槽 0 和槽 1。每个 stage 的 end 前，producer 用 `vmcnt(0)` 等下一块 A 的 DMA 完成，两组 consumer 用 `lgkmcnt(0)` 等当前 A 的 LDS 读取完成。C′ 跨轮携带的最后 K32 已经在 VGPR 里。这样经过 end 后，下一轮可以读取刚发布的槽，producer 也可以覆盖上一轮读完的槽。[producer 双槽循环](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L1539) · [两组 consumer 对应的 mid、end](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L1110)

prologue、首末 stage 的硬件 mid 和每一轮 end 都保留。中间 stage 的 consumer 在原 mid 位置只保留编译器调度屏障。K=7168 有 112 个 K64 stage，每个 CTA 省去 110 次硬件会合。反汇编中，producer 原来的循环每轮 8 条 DMA、1 次 DMA wait、2 条 `s_barrier`；集成后每轮 16 条 DMA、2 次 DMA wait、2 条 `s_barrier`，覆盖两个 stage。[原版 producer 循环](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/before_producer_loop.isa) · [集成后 producer 循环](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/new_producer_loop.isa)

K=512 使用独立编译的双槽 post-K 版本，写回策略沿用此前选择。A0046 在设备端同时保留两种稳态循环的候选只有 168.36 TFLOPS，改为启动时选中双槽版本后，同场为 200.61 TFLOPS，原版为 198.93 TFLOPS。奇数 stage 或没有共同 K 的低层调用使用通用双 barrier 版本。[四组 K512 对照](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/short.log) · [WASP 启动分派](instances/grouped_gemm_impl.hpp#L1098)

GPU6 上用相同输入、输出地址、遍历和写回比较三版 CK 以及 tuned Matmul 和 tuned GroupedGEMM。每批每个实现测 48 轮，逐轮轮换，第二批反转初始顺序。吞吐列为第一批中位耗时换算的整组 TFLOPS。A1163 的收益在两批中变号。A1177 和 A1178 的 K 都是 8192，两批均快于各自的原版和同场较快 Lt。[逐组 CSV](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/results.csv) · [第一批](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/release.log) · [第二批](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/reverse.log)

| Shape | G | M | N | K | 原版 | 仅展开、保留 mid | 当前 | 相对原版，两批 | 当前 / 较快 Lt，第一批 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0046 | 8 | 4096 | 2048 | 512 | 198.98 | 200.65 | 200.70 | +0.86% / +0.84% | 1.125× |
| A0752 | 8 | 8192 | 3072 | 3072 | 356.98 | 359.66 | 361.17 | +1.17% / +0.58% | 1.033× |
| A1163 | 12 | 4096 | 6144 | 7168 | 359.82 | 352.37 | 362.31 | +0.69% / -0.70% | 0.989× |
| A0921 | 4 | 8192 | 3072 | 4096 | 366.74 | 371.08 | 371.95 | +1.42% / +0.38% | 0.972× |
| A1178 | 64 | 2048 | 4096 | 8192 | 362.69 | 347.08 | 368.60 | +1.63% / +2.21% | 1.069× |
| A1177 | 128 | 2048 | 4096 | 8192 | 361.79 | 346.18 | 369.12 | +2.03% / +2.07% | 1.088× |
| A1123 | 8 | 2048 | 4096 | 7168 | 367.01 | 356.83 | 368.90 | +0.52% / +1.67% | 1.122× |
| A1189 | 64 | 4096 | 256 | 512 | 140.08 | 140.34 | 140.22 | +0.10% / +0.74% | 0.961× |
| A1190 | 64 | 8192 | 256 | 512 | 145.96 | 146.06 | 145.95 | -0.01% / +0.09% | 0.969× |
| A1191 | 64 | 16384 | 256 | 512 | 144.81 | 145.01 | 145.17 | +0.25% / +0.25% | 0.950× |

两批十组均在计时前后逐位比对全部 BF16 输出。另验 M=2051 的七种 K、同一 launch 中 K 不同的两组描述符，以及 persistent 跨 tile 的七组用例。新增的 K512 回归覆盖双槽展开与 post-K 写回的组合。[M 尾块与保护区](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/release_edges.log) · [不同 K 的描述符](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/heterogeneous.log) · [persistent 校验](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/persistent.log) · [CTest](../../../../ggemm/profile/wasp_paired_stages_gpu6_20261125/ctest.log)

### 此前单独集成 cache swizzle 与写回的 GPU6 对照

每轮在同一组 A/B/C 分配上比较，表内为整组 TFLOPS 的 HIP event 中位耗时换算值。K=8192 各 24 轮，其余各 32 轮。旧版 K=8192 地址编码有误，表中省略其吞吐。六组在计时前后都验证完整 BF16 输出和保护区。另用现有 persistent 入口逐组复查，六组均通过。正式 CMake 构建的设备指令段与计时版本逐字节一致，selector、遍历和三个 M 尾块回归均通过。最后一列分母为该行同场较快的 tuned Matmul 和 tuned GroupedGEMM。[逐项 CSV](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/results.csv) · [四组日志](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/final_regular.log) · [K8192 日志](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/final_large.log) · [persistent 校验](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/persistent.log) · [CTest](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/ctest.log)

| Shape | G | M | N | K | 集成前 | 仅 consumer swizzle | 集成后 | 较快 Lt | CK / 较快 Lt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0046 | 8 | 4096 | 2048 | 512 | 189.96 | 191.61 | 198.98 | 178.44 | 1.115× |
| A0752 | 8 | 8192 | 3072 | 3072 | 272.00 | 350.88 | 357.53 | 349.50 | 1.023× |
| A1163 | 12 | 4096 | 6144 | 7168 | 297.10 | 337.22 | 360.21 | 366.00 | 0.984× |
| A0921 | 4 | 8192 | 3072 | 4096 | 364.25 | 361.07 | 367.20 | 382.38 | 0.960× |
| A1178 | 64 | 2048 | 4096 | 8192 | — | 329.95 | 363.40 | 343.12 | 1.059× |
| A1177 | 128 | 2048 | 4096 | 8192 | — | 332.48 | 357.96 | 338.17 | 1.059× |

A1163 的整核 `SQ_LDS_BANK_CONFLICT` 从 **14,155,776 降到 0**，两版 `SQ_INSTS_LDS` 都是 138,018,816，`SQ_WAVES` 都是 55,296。新布局单独采用 post-K 写回时也测到零冲突。A1163、A0921 的集成后吞吐仍低于同场 tuned Matmul。[原版与交付版计数](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/pmc_release/results.txt) · [布局独立对照](../../../../ggemm/profile/wasp_consumer_epilogue_gpu6_20261125/pmc_staged/results.txt)

## 除 CTA 遍历外，哪些改动测出过收益

| 改动 | 改了什么 | 实测和接入状态 |
|---|---|---|
| Consumer 的硬件 CACHE_SWIZZLE | 将物理行距拆成「行号倍数 × 可编码行距」。例如 K=3072 时 B 每行 6144 B，改用 `(3 × row) × 2048 B`，最终字节地址相同，同时满足硬件 swizzle 的行距要求。 | 在原先未开启的 151 个 shape 中，各自对 4 个角色/遍历组合择优，CK/较快 Lt 几何均值从 0.8879× 到 1.0625×。当前 `7000` 已集成 consumer 拆分编码。producer-A 的 SRD 另由显式开关控制，目前关闭。输入 LDS 的 XOR 排布和 CTA 遍历各有独立作用。[拆分公式与 ISA 对照](../../../../ggemm/wasp_cache_swizzle_prefill_gpu6_20261112/kernels/README.md) · [151 组实测](../../../../ggemm/wasp_cache_swizzle_prefill_gpu6_20261112/REPORT.md) |
| Consumer 的 B 预取节奏 | 把每个 consumer wave 的 4 条下一轮 B load 分配到 Q0、Q2，测过 0+4、1+3、2+2。总读取量相同，变化的是请求发出时间以及它与 LDS read、MMAC 的重叠。 | 同为 N 连续、去稳态 mid，A1123（K=7168）从 0+4 的 **326.04** 提高到 1+3 的 **349.88** TFLOPS；A0921（K=4096）正序则从 **374.10** 降到 **364.13**。实例 7000 的默认值为 0+4，已验证的十四组例外见上文「Consumer B 的预取节奏」。[A1123 六版对照](../../../../ggemm/profile/a1123_nclean_forward_gpu6_20261123/REPORT.md) · [A0921 六版对照](../../../../ggemm/profile/a0921_nclean_mid_gpu6_20261123/REPORT.md) |
| Producer 按两个 LDS 槽展开，去稳态 mid | 在已验证的偶数 stage 快路径里，producer 显式展开奇偶两槽，所有角色一致地省去内部 stage 的 mid。保留首末同步、producer 的 DMA wait 和每轮 end，C′ 跨轮乘法读取已在 VGPR 的片段。 | 固定 A1163、8×8 遍历、1+3 时，同批 **370.15 → 372.83 → 377.94 TFLOPS**，依次为原版、只展开、展开并去稳态 mid。当前 `7000` 的双槽版本已去掉稳态 mid，consumer 的预取节奏由 WASP 启动逻辑单独选择。[逐步对照与同步边界](../../../../ggemm/wasp_a_mid_gpu6_20261118/REPORT.md) |
| Epilogue 的 LDS 布局与写出调度 | 基础版已有 16 B 宽写。进一步试过 16 行微块重排、64 行分块写回、末轮计算与写回交错，以及用 `buffer_store_dwordx4` 替换同宽的 global store。 | A1163 的 2+2 版只换 LDS 布局，整核 bank conflict 从 **14,155,776 降到 0**，吞吐 **355.159 → 355.257 TFLOPS**。新布局加 64 行分块后，换 buffer store 在 K512、K3072 的两个样点另有约 0.8%、0.6% 收益。当前已集成 16 行微块重排、64 行分块宽写和偶数 stage 的融合尾部，默认调度见上表。[零冲突对照](../../../../ggemm/wasp_355_epilogue_gpu6_20261118/REPORT.md) · [宽写指令对照](../../../../ggemm/wasp_a_epilogue_buffer_gpu6_20261117/REPORT.md) · [末轮写回](../../../../ggemm/wasp_a_final_overlap_gpu6_20261118/REPORT.md) |
| 尾批输出 tile 切分 | 主批保留 4 producer + 8 consumer 和 256×256 tile。GPU6 有 80 个 CU，针对两个总共 1536 个大 tile 的用例，先发 1520 个 CTA，再把最后 16 个大 tile 各切成 4 个 128×128 小 tile。 | 保持 12-wave 主批次，A0705 从 **333.50 → 337.73**，A0921 从 **370.08 → 377.60** TFLOPS，均含第二次 launch。双 producer 另有独立对照；11 月 20 日全量表限定四 producer。当前实例 7000 已对 A0705 和 A0921 接入尾批切分，集成后实测见上文。[主批 wave 数 × 末批切分对照](../../../../ggemm/wasp_main_waves_10_12_gpu6_20261120/REPORT.md) |

## 其他实验与默认实现的关系

- **固定 K 或固定 M/N/K 的专用版本**把完整 tile 的 K 循环次数编成常量。部分 8×10、16×5 版本还用 `grid.y` 区分 GEMM。11 月 20 日全量表中，`k1536_8x10`、`k2048_16x5`、`k7168_8x10` 分别用于 8、3、2 个 shape。这些是当时实验表的遍历配置。当前实例 `7000` 按 M/N tile 数选择遍历，从设备描述符取得 K 循环次数。[专用版本说明](../../../../ggemm/prefill_recover_gpu6_20261119/REPORT.md) · [逐行选型](../../../../ggemm/prefill_all310_four_producers_gpu6_20261120/frozen_routes.csv) · [当前 K 循环入口](../../../include/ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp#L1412)

- **Producer-A 的地址拆分**和 consumer 可以分别开关。固定 consumer 已开，producer 拆分后打开 swizzle，A1163 为 333.61 TFLOPS（原版 324.28），A1178 为 291.91（原版 303.39）。这两组结果支持逐配置判断。[Producer 的 OFF/ON 对照](../../../../ggemm/wasp_producer_a_swizzle_gpu6_20261117/REPORT.md)
- **首条 MMAC 共享零**用于历史四组合基线，让各输出的第一条 MMAC 共用零加数。当前源码在 consumer 分支执行 `acc = AccTile{}`。另测过把两个累加结果软件打包成 BF16，A1177 的零冲突版整核吞吐与原版相差 0.02%–0.05%。[四组合基线](../../../../ggemm/prefill_baseline_0p4_gpu6_20261119/REPORT.md) · [当前清零位置](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_wasp.hpp#L1571) · [打包实验](../../../../ggemm/wasp_a_bf16_pack_a1177_gpu6_20261119/REPORT.md)
- **短 K 和 persistent**各有显式入口。短 K 非 WASP 版用 8 个 wave 同时搬 A/B 和计算、K32 双缓冲、直接写 BF16；对齐缓冲的三组复测中，原 producer-A 赢两组，非 WASP 赢一组。WASP 的 persistent 版让常驻 CTA 连续处理多个 tile，在已调版本的 40 轮复测中，A1123 为 −0.035%，A0921 为 −0.833%（相对各自 exact grid）。实例 `7000` 走 producer-A、exact grid。[短 K 实现与对照](grouped_gemm_prefill.md) · [persistent 实测](../../../../ggemm/wasp_mainrepo_persistent_gpu6_20261124/results.csv)

## 全量表怎么读

11 月 20 日在 GPU6 上对 310 个 shape 逐行固定实验版本，均采用 4 个 producer 搬用户 A。每行分母取同批 `max(tuned Matmul, tuned GroupedGEMM)`，前者在一个 stream 上顺序提交 G 次，后者一次提交整组。**301/310** 达到 1.00×，**305/310** 达到 0.99×，几何均值 **1.0823×**。查看某个 shape 实际用了哪些优化，应查 Excel 或 CSV 的 `CK` 列，再对照冻结二进制。例如 A0921 用 `hintaabar1`，A1123 用 `n8s`，A1177/A1178 用 `vstream8192p0`。统一 buffer 写回版本的 310 组主测见[逐 shape 对照](../../../../ggemm/prefill_all310_buffer_store_gpu6_20261126/prefill_buffer_store.xlsx)。[GPU6 全量 Excel](../../../../ggemm/prefill_all310_four_producers_gpu6_20261120/results.xlsx) · [逐行结果](../../../../ggemm/prefill_all310_four_producers_gpu6_20261120/results.csv) · [实验二进制清单](../../../../ggemm/prefill_all310_four_producers_gpu6_20261120/kernels.json)
