# Copyright (c) 2026 Hygon Info Technologies Ltd.
# SPDX-License-Identifier: MIT

# gfx936 non-RDC optimized providers. Compile with the flags below and define
# the corresponding macro on grouped_gemm_device_args.cpp when linking them.
set(HCU_GROUPED_GEMM_SMALL_M_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/instances/grouped_gemm_small_m_bf16_nt_device_args.cpp")
set(HCU_GROUPED_GEMM_PREFILL_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/instances/grouped_gemm_prefill_wasp_bf16_nt_device_args.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/instances/grouped_gemm_prefill_wasp_full_tiles_bf16_nt_device_args.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/instances/grouped_gemm_prefill_uniform256_bf16_nt_device_args.cpp")
set(HCU_GROUPED_GEMM_SMALL_M_DEFINITION CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_SMALL_M_BF16_NT)
set(HCU_GROUPED_GEMM_PREFILL_DEFINITION CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_PREFILL_WASP)
set(HCU_GROUPED_GEMM_BF16_NT_CODEGEN
    "SHELL: -mllvm -support-768-vgprs=true"
    "-fno-offload-uniform-block"
    "SHELL: -mllvm --lsr-drop-solution=1"
    "SHELL: -mllvm -enable-post-misched=0"
    "SHELL: -mllvm -disable-machine-sink"
    "SHELL: -mllvm -disable-code-sink"
    "-fno-gpu-rdc")
