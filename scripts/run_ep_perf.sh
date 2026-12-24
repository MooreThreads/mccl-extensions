#!/usr/bin/env bash
# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MCCL_ROOT="${MCCL_ROOT:-${MCCL_HOME:-/usr/local/musa}}"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
MCCL_EP_BUILDDIR="${MCCL_EP_BUILDDIR:-${ROOT_DIR}/build/mccl_ep}"
BUILD_DIR="${MCCL_EP_BUILDDIR}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs/ep_perf}"

NP="${NP:-8}"
ALGORITHM="${ALGORITHM:-ll}"
TOKENS="${TOKENS:-128}"
HIDDEN="${HIDDEN:-7168}"
TOPK="${TOPK:-8}"
EXPERTS="${EXPERTS:-256}"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-50}"
VALIDATE="${VALIDATE:-1}"
RUN_EP_TEST="${RUN_EP_TEST:-0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-300}"
JOBS="${JOBS:-$(nproc)}"
MPI_FLAGS="${MPI_FLAGS:-}"
BENCH_ARGS="${BENCH_ARGS:-}"
TEST_ARGS="${TEST_ARGS:-}"

usage() {
  cat <<'EOF'
Usage:
  scripts/run_ep_perf.sh

Environment overrides:
  NP=8                  MPI ranks / GPUs
  ALGORITHM=ll          ll or ht
  TOKENS=128
  HIDDEN=7168
  TOPK=8
  EXPERTS=256
  WARMUP=10
  ITERS=50
  VALIDATE=1            1 adds --validate to ep_bench
  RUN_EP_TEST=0         1 runs ep_test before ep_bench
  TIMEOUT_SEC=300
  JOBS=$(nproc)
  MPI_FLAGS=""          Extra mpirun flags
  BENCH_ARGS=""         Extra ep_bench args
  TEST_ARGS=""          Extra ep_test args
  LOG_DIR=logs/ep_perf

Examples:
  NP=8 scripts/run_ep_perf.sh
  NP=2 TOKENS=50 HIDDEN=7168 RUN_EP_TEST=1 scripts/run_ep_perf.sh
  ALGORITHM=ht EXPERTS=256 scripts/run_ep_perf.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

mkdir -p "${LOG_DIR}"
ts="$(date +%Y%m%d_%H%M%S)"
log_file="${LOG_DIR}/ep_${ALGORITHM}_${NP}rank_t${TOKENS}_h${HIDDEN}_k${TOPK}_e${EXPERTS}_${ts}.log"

echo "== EP perf run =="
echo "root:      ${ROOT_DIR}"
echo "log:       ${log_file}"
echo "np:        ${NP}"
echo "algorithm: ${ALGORITHM}"
echo "tokens:    ${TOKENS}"
echo "hidden:    ${HIDDEN}"
echo "topk:      ${TOPK}"
echo "experts:   ${EXPERTS}"
echo "warmup:    ${WARMUP}"
echo "iters:     ${ITERS}"
echo "validate:  ${VALIDATE}"
echo

echo "== Build ep_test ep_bench =="
make -C "${ROOT_DIR}/mccl_ep" ep_test ep_bench MPI=1 -j"${JOBS}" MCCL_ROOT="${MCCL_ROOT}" MUSA_HOME="${MUSA_HOME}" MCCL_EP_BUILDDIR="${MCCL_EP_BUILDDIR}"

export LD_LIBRARY_PATH="${BUILD_DIR}/lib:${MCCL_ROOT}/lib:${MCCL_ROOT}/lib64:${MUSA_HOME}/lib:${MUSA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

run_cmd() {
  echo
  echo "== Running: $* =="
  "$@" 2>&1 | tee -a "${log_file}"
}

if [[ "${RUN_EP_TEST}" == "1" ]]; then
  run_cmd timeout --kill-after=10s "${TIMEOUT_SEC}s" mpirun ${MPI_FLAGS} -np "${NP}" \
    "${BUILD_DIR}/test/mccl_ep/ep_test" \
    -a "${ALGORITHM}" -t "${TOKENS}" -d "${HIDDEN}" ${TEST_ARGS}
fi

validate_arg=()
if [[ "${VALIDATE}" == "1" ]]; then
  validate_arg+=(--validate)
fi

run_cmd timeout --kill-after=10s "${TIMEOUT_SEC}s" mpirun ${MPI_FLAGS} -np "${NP}" \
  "${BUILD_DIR}/test/mccl_ep/ep_bench" \
  --algorithm "${ALGORITHM}" \
  --tokens "${TOKENS}" \
  --hidden "${HIDDEN}" \
  --top-k "${TOPK}" \
  --experts "${EXPERTS}" \
  --warmup "${WARMUP}" \
  --iters "${ITERS}" \
  "${validate_arg[@]}" \
  ${BENCH_ARGS}

echo
echo "Done. Log saved to ${log_file}"
