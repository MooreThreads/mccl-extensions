// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef MCCL_M2N_TMA_LSU_COMPAT_H_
#define MCCL_M2N_TMA_LSU_COMPAT_H_

#include <stdint.h>

/* Functional fallback for M2N's TMA-shaped tile-copy interface.
 *
 * This backend is deliberately synchronous: the issuing lane performs ordinary
 * LSU loads/stores, then publishes completion through the shared-memory word
 * that the CUDA implementation uses as an mbarrier. It preserves the contract
 * required by the kernel (wait implies tile visibility and a slot is not reused
 * before its consumer completes), but it does not preserve TMA overlap or
 * throughput. The original PTX remains in staging_primitives.cuh as the native
 * implementation and MTX migration reference. */

#ifndef M2N_MCCL_HAS_TMA_LSU_FALLBACK
#define M2N_MCCL_HAS_TMA_LSU_FALLBACK 1
#endif

__device__ __forceinline__ volatile uint32_t* m2n_musa_tile_ready(uint64_t* state) {
  return reinterpret_cast<volatile uint32_t*>(state);
}

__device__ __forceinline__ void m2n_musa_tma_lsu_init(uint64_t* state, uint32_t arrive_count) {
  (void)arrive_count;
  *m2n_musa_tile_ready(state) = 0;
}

__device__ __forceinline__ void m2n_musa_tma_lsu_fence_init() {
  __threadfence_block();
}

__device__ __forceinline__ void m2n_musa_tma_lsu_expect(uint64_t* state, int num_bytes) {
  (void)num_bytes;
  *m2n_musa_tile_ready(state) = 0;
  __threadfence_block();
}

__device__ __forceinline__ void m2n_musa_tma_lsu_load(void* shared_dst, const void* global_src,
                                                       uint64_t* state, int num_bytes) {
  char* dst = static_cast<char*>(shared_dst);
  const char* src = static_cast<const char*>(global_src);
  for (int byte = 0; byte < num_bytes; ++byte) dst[byte] = src[byte];
  __threadfence_block();
  *m2n_musa_tile_ready(state) = 1;
  __threadfence_block();
}

__device__ __forceinline__ bool m2n_musa_tma_lsu_try_wait(uint64_t* state) {
  const bool ready = *m2n_musa_tile_ready(state) != 0;
  if (ready) __threadfence_block();
  return ready;
}

__device__ __forceinline__ void m2n_musa_tma_lsu_wait(uint64_t* state) {
  while (!m2n_musa_tma_lsu_try_wait(state)) {}
}

__device__ __forceinline__ void m2n_musa_tma_lsu_store(const void* shared_src, void* global_dst,
                                                        int num_bytes) {
  const char* src = static_cast<const char*>(shared_src);
  char* dst = static_cast<char*>(global_dst);
  for (int byte = 0; byte < num_bytes; ++byte) dst[byte] = src[byte];
  __threadfence();
}

__device__ __forceinline__ void m2n_musa_tma_lsu_store_commit() {}

template <int Outstanding>
__device__ __forceinline__ void m2n_musa_tma_lsu_store_wait() {
  (void)Outstanding;
  __threadfence();
}

#endif  // MCCL_M2N_TMA_LSU_COMPAT_H_
