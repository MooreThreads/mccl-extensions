// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "generated/nccl_m2n_atomic_primitives.h"

/* Production wrapper names used by staging_primitives.cuh.  The generated
 * helpers are the only backend-specific implementation surface. */
__device__ __forceinline__ void st_release_sys(uint64_t* ptr, uint64_t value) {
  m2n_musa_st_release_sys_u64(ptr, value);
}

__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t* ptr) {
  return m2n_musa_ld_acquire_sys_u64(ptr);
}

__device__ __forceinline__ void st_release_gpu(uint64_t* ptr, uint64_t value) {
  m2n_musa_st_release_gpu_u64(ptr, value);
}

__device__ __forceinline__ uint64_t ld_acquire_gpu(const uint64_t* ptr) {
  return m2n_musa_ld_acquire_gpu_u64(ptr);
}
