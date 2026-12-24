/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

#ifndef MCCL_M2N_CHECKS_H_
#define MCCL_M2N_CHECKS_H_

#include <sched.h>

#include <cstdio>
#include <cstdlib>

#include "cuda_runtime.h"
#include "m2n_log.h"
#include "mccl_m2n.h"

void m2nClearLastError();
void m2nSetLastError(const char* message);

// Keep this large enough for actionable details after mcclM2nGroupEnd adds its indexed prefix.
// Grouped errors may truncate the underlying detail to fit.
constexpr size_t M2N_LAST_ERROR_BYTES = 640;

static inline bool m2nSameMesh(const mcclMesh_t& a, const mcclMesh_t& b) {
  if (a.startRank != b.startRank || a.ndims != b.ndims || a.dims == nullptr || b.dims == nullptr) {
    return false;
  }
  for (int d = 0; d < a.ndims; d++) {
    if (a.dims[d] != b.dims[d]) {
      return false;
    }
  }
  return true;
}

static inline bool m2nSameTensorTopology(const mcclDistTensor_t& a, const mcclDistTensor_t& b) {
  if (a.mesh == nullptr || b.mesh == nullptr || a.placements == nullptr || b.placements == nullptr ||
      !m2nSameMesh(*a.mesh, *b.mesh)) {
    return false;
  }
  for (int d = 0; d < a.mesh->ndims; d++) {
    if (a.placements[d] != b.placements[d]) {
      return false;
    }
  }
  return true;
}

#define MCCL_M2N_CONCAT_INNER(a, b) a##b
#define MCCL_M2N_CONCAT(a, b) MCCL_M2N_CONCAT_INNER(a, b)
#define MCCL_M2N_UNIQUE(name) MCCL_M2N_CONCAT(name, __COUNTER__)

#define MCCL_M2N_SET_ERROR_IMPL(detailVar, ...)            \
  do {                                                     \
    char detailVar[M2N_LAST_ERROR_BYTES];                  \
    (void)snprintf(detailVar, sizeof(detailVar), __VA_ARGS__); \
    m2nSetLastError(detailVar);                            \
  } while (0)

#define MCCL_M2N_SET_ERROR(...) MCCL_M2N_SET_ERROR_IMPL(MCCL_M2N_UNIQUE(m2nErrorDetail_), __VA_ARGS__)

#define MCCL_M2N_FAIL(result, rank, ...)           \
  do {                                             \
    MCCL_M2N_SET_ERROR(__VA_ARGS__);               \
    RESHARD_WARN((rank), "%s", mcclM2nGetLastError()); \
    return result;                                 \
  } while (0)

/*
 * Library-safe macros: return an error code instead of calling exit().
 * Treat ncclInProgress as non-terminal; callers must establish readiness
 * before consuming asynchronous outputs. Use these in functions that return
 * ncclResult_t.
 */
#define MCCL_M2N_CHECK_IMPL(cmd, resultVar)                                                         \
  do {                                                                                              \
    ncclResult_t resultVar = (cmd);                                                                 \
    if ((resultVar) != ncclSuccess && (resultVar) != ncclInProgress) {                            \
      if (mcclM2nGetLastError()[0] == '\0') {                                                      \
        MCCL_M2N_SET_ERROR("NCCL operation %s failed: %s", #cmd, ncclGetErrorString(resultVar));  \
        RESHARD_WARN(-1, "%s", mcclM2nGetLastError());                                            \
      }                                                                                             \
      return resultVar;                                                                             \
    }                                                                                               \
  } while (0)

#define MCCL_M2N_CHECK(cmd) MCCL_M2N_CHECK_IMPL(cmd, MCCL_M2N_UNIQUE(m2nCheckResult_))

#define MCCL_M2N_CUDACHECK_IMPL(cmd, errorVar)                                                      \
  do {                                                                                             \
    cudaError_t errorVar = (cmd);                                                                  \
    if ((errorVar) != cudaSuccess) {                                                               \
      MCCL_M2N_SET_ERROR("CUDA operation %s failed: %s", #cmd, cudaGetErrorString(errorVar));     \
      RESHARD_WARN(-1, "%s", mcclM2nGetLastError());                                             \
      (void)cudaGetLastError();                                                                    \
      return ncclUnhandledCudaError;                                                               \
    }                                                                                              \
  } while (0)

#define MCCL_M2N_CUDACHECK(cmd) MCCL_M2N_CUDACHECK_IMPL(cmd, MCCL_M2N_UNIQUE(m2nCudaError_))

#define MCCL_M2N_CHECK_ARG(cond, rank, ...) \
  do {                                          \
    if (!(cond)) {                              \
      MCCL_M2N_FAIL(ncclInvalidArgument, (rank), __VA_ARGS__); \
    }                                           \
  } while (0)

/*
 * Warn-and-continue variants: log the error code/message but do NOT
 * return.  Use in teardown paths where we must keep iterating to free
 * other resources.
 */
#define MCCL_M2N_CHECK_WARN_IMPL(cmd, resultVar)                                                     \
  do {                                                                                              \
    ncclResult_t resultVar = (cmd);                                                                 \
    if ((resultVar) != ncclSuccess) {                                                               \
      RESHARD_WARN(-1, "NCCL operation %s failed: %s (continuing)", #cmd, ncclGetErrorString(resultVar)); \
    }                                                                                               \
  } while (0)

#define MCCL_M2N_CHECK_WARN(cmd) MCCL_M2N_CHECK_WARN_IMPL(cmd, MCCL_M2N_UNIQUE(m2nCheckWarnResult_))

#define MCCL_M2N_CUDACHECK_WARN_IMPL(cmd, errorVar)                                                    \
  do {                                                                                                \
    cudaError_t errorVar = (cmd);                                                                     \
    if ((errorVar) != cudaSuccess) {                                                                  \
      RESHARD_WARN(-1, "CUDA operation %s failed: %s (continuing)", #cmd, cudaGetErrorString(errorVar)); \
    }                                                                                                 \
  } while (0)

#define MCCL_M2N_CUDACHECK_WARN(cmd) \
  MCCL_M2N_CUDACHECK_WARN_IMPL(cmd, MCCL_M2N_UNIQUE(m2nCudaWarnError_))

/* A non-blocking communicator can publish operation outputs after returning.
 * Callers unlock the M2N API gate before waiting. */
inline ncclResult_t m2nWaitCommReady(ncclComm_t comm) {
  ncclResult_t state = ncclSuccess;
  do {
    if (state == ncclInProgress) sched_yield();
    const ncclResult_t queryResult = ncclCommGetAsyncError(comm, &state);
    if (queryResult != ncclSuccess) return queryResult;
  } while (state == ncclInProgress);
  return state;
}

#endif /* MCCL_M2N_CHECKS_H_ */
