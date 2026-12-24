// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
/* Compatibility atomic primitives for the MCCL/MUSA M2N build; keep changes mechanical. */
#include <stdint.h>
#include <musa/atomic>

__device__ __forceinline__ void m2n_musa_st_release_sys_u64(uint64_t* ptr, uint64_t value) {
  musa::atomic_ref<uint64_t, musa::thread_scope_system>{*ptr}.store(
      value, musa::memory_order_release);
}

__device__ __forceinline__ uint64_t m2n_musa_ld_acquire_sys_u64(const uint64_t* ptr) {
  return musa::atomic_ref<uint64_t, musa::thread_scope_system>{
      *const_cast<uint64_t*>(ptr)}.load(musa::memory_order_acquire);
}

__device__ __forceinline__ void m2n_musa_st_release_gpu_u64(uint64_t* ptr, uint64_t value) {
  musa::atomic_ref<uint64_t, musa::thread_scope_device>{*ptr}.store(
      value, musa::memory_order_release);
}

__device__ __forceinline__ uint64_t m2n_musa_ld_acquire_gpu_u64(const uint64_t* ptr) {
  return musa::atomic_ref<uint64_t, musa::thread_scope_device>{
      *const_cast<uint64_t*>(ptr)}.load(musa::memory_order_acquire);
}
