#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Extra arguments are forwarded to mpirun, before the executable. Use N=8
# locally or N=16 with --host HOST_A:8,HOST_B:8 for the cross-node ring hop.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$ROOT/tests/mccl/bin/basic_api_test_mpi}"
N="${N:-16}"
if [[ ! -x "$BIN" ]]; then
    printf 'error: missing test executable: %s\n' "$BIN" >&2
    exit 1
fi
if [[ ! "$N" =~ ^[0-9]+$ ]] || (( N < 8 || N % 8 != 0 )); then
    printf 'error: N must be a positive multiple of 8\n' >&2
    exit 1
fi

# 57600-byte payloads fit, but there is no room for an implicit 64-KiB
# control region. Repetition reuses staging and DevComms across role changes.
export MCCL_RESHARD_PACK_BUFFSIZES="${MCCL_RESHARD_PACK_BUFFSIZES:-65536:1}"
export MCCL_RESHARD_SPLIT_COMM=0
exec "${MPIEXEC:-mpirun}" -np "$N" "$@" \
    -x MCCL_RESHARD_PACK_BUFFSIZES -x MCCL_RESHARD_SPLIT_COMM \
    "$BIN" --api window --algorithm ring --copy-algorithm pack --lb-mode uniform \
    '--gtest_filter=*gd_240x240_m_2x2_rs_sr_sd_1_1_esz_2_ratio_3_1_:*gd_240x240_m_2x2_sr_sr_sd_0_0_esz_2_ratio_1_3_' \
    --gtest_repeat="${REPEATS:-4}"
