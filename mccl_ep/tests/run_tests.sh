#!/usr/bin/env bash
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MCCL_ROOT="${MCCL_ROOT:-${MCCL_HOME:-/usr/local/musa}}"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
MCCL_EP_BUILDDIR="${MCCL_EP_BUILDDIR:-${REPO_ROOT}/build/mccl_ep}"
TIMEOUT_SEC="${TIMEOUT_SEC:-300}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/ep-tests}"
mkdir -p "${LOG_DIR}"
NUM_GPUS="${1:-4}"
if [[ ! "${NUM_GPUS}" =~ ^[0-9]+$ ]] || (( NUM_GPUS < 4 )); then
    echo "ERROR: the full suite requires at least 4 GPUs."
    exit 2
fi

export LD_LIBRARY_PATH="${MCCL_EP_BUILDDIR}/lib:${MCCL_ROOT}/lib:${MCCL_ROOT}/lib64:${MUSA_HOME}/lib:${MUSA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

OVERALL_FAIL=0

run_suite() {
    local BINARY="$1"
    local SUITE_NAME="$2"
    local MIN_GPUS="${3:-4}"
    local SUITE_RANKS="${4:-${NUM_GPUS}}"
    local TEST_BIN="${MCCL_EP_BUILDDIR}/test/mccl_ep/${BINARY}"

    if [[ ! -x "${TEST_BIN}" ]]; then
        echo "ERROR: binary not found: ${TEST_BIN}"
        echo "Build first:  make -C ${SCRIPT_DIR} MCCL_ROOT=${MCCL_ROOT} MCCL_EP_BUILDDIR=${MCCL_EP_BUILDDIR}"
        return 1
    fi

    if (( NUM_GPUS < MIN_GPUS )); then
        echo "${SUITE_NAME}: requires at least ${MIN_GPUS} GPUs, found ${NUM_GPUS}. Skipping."
        return 0
    fi

    local LOG_FILE="${LOG_DIR}/${BINARY}.log"
    local FAIL=0

    echo "=== ${SUITE_NAME} ==="
    echo "  GPUs available: ${NUM_GPUS}   MPI ranks: ${SUITE_RANKS}   Binary: ${TEST_BIN}"
    echo

    local RESULT=0
    timeout --kill-after=10s "${TIMEOUT_SEC}s" mpirun --allow-run-as-root -np "${SUITE_RANKS}" "${TEST_BIN}" > "${LOG_FILE}" 2>&1 || RESULT=$?
    printf '%s\n' "${RESULT}" > "${LOG_DIR}/${BINARY}.exit"
    (( RESULT == 0 )) || FAIL=1
    cat "${LOG_FILE}"

    if (( FAIL )); then
        echo "=== ${SUITE_NAME}: FAILED ==="
        echo "Stopping GPU suites after the first failure; inspect logs and driver health before retrying."
        exit 1
    else
        echo "=== ${SUITE_NAME}: ALL PASSED ==="
    fi

}

run_suite "test_output_layout" "EP Output Layout Tests" 4 4
run_suite "test_handle_maps"   "EP Handle Maps Tests" 4 4
run_suite "test_lifecycle"     "EP Lifecycle Tests"
run_suite "test_ht_bwd"        "EP HT Backward Tests"
run_suite "test_tensor_create" "EP Tensor Create Tests"
run_suite "test_ht_stale_routing_map" "EP HT Stale Routing Map Tests"

run_suite "test_ht_expert_layout" "EP HT Expert Layout Tests" 1 1

exit "${OVERALL_FAIL}"
