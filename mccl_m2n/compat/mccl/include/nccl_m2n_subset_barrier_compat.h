// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef MCCL_M2N_SUBSET_BARRIER_COMPAT_H_
#define MCCL_M2N_SUBSET_BARRIER_COMPAT_H_

#include <stdint.h>

/* Correctness-first fallback for PTX `bar.sync id, count`.
 *
 * A reusable barrier needs both an arrival counter and a generation word.
 * M2N's participant sets are complete, 32-thread-aligned warps. One leader per
 * participating warp announces arrival; making every lane branch between
 * publish and poll can deadlock on a lockstep SIMT implementation when the
 * publishing lane shares a warp with polling lanes. The last warp leader
 * resets the counter before publishing the next generation. CTA fences and
 * warp synchronization order participant writes around that publication.
 * This intentionally trades performance for correctness while the native
 * MUSA partial-CTA barrier remains disabled. */

#ifndef M2N_MUSA_SUBSET_BARRIER_SLOTS
#define M2N_MUSA_SUBSET_BARRIER_SLOTS 8
#endif

struct __align__(64) M2nMusaSubsetBarrierSlot {
  volatile uint32_t arrivals;
  volatile uint32_t generation;
};

struct M2nMusaSubsetBarrierStorage {
  M2nMusaSubsetBarrierSlot slots[M2N_MUSA_SUBSET_BARRIER_SLOTS];
};

/* Every CTA thread must call this together before role-specific branching. */
__device__ __forceinline__ void m2n_musa_subset_barrier_init(
    M2nMusaSubsetBarrierStorage* storage) {
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  if (tid < M2N_MUSA_SUBSET_BARRIER_SLOTS) {
    storage->slots[tid].arrivals = 0;
    storage->slots[tid].generation = 0;
  }
  __syncthreads();
}

__device__ __forceinline__ void m2n_musa_subset_barrier_wait(
    M2nMusaSubsetBarrierStorage* storage, int id, int count) {
  M2nMusaSubsetBarrierSlot* slot = &storage->slots[id];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const uint32_t participatingWarps = static_cast<uint32_t>(count / 32);
  __threadfence_block();
  __syncwarp();
  if (lane == 0) {
    const uint32_t generation = slot->generation;
    const uint32_t prior = atomicAdd((uint32_t*)&slot->arrivals, 1U);
    if (prior == participatingWarps - 1U) {
      atomicExch((uint32_t*)&slot->arrivals, 0U);
      __threadfence_block();
      atomicExch((uint32_t*)&slot->generation, generation + 1U);
    } else {
      while (slot->generation == generation) {}
    }
  }
  __syncwarp();
  __threadfence_block();
}

#endif  // MCCL_M2N_SUBSET_BARRIER_COMPAT_H_
