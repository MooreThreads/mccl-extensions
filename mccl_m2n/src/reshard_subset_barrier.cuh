// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef MCCL_M2N_RESHARD_SUBSET_BARRIER_CUH_
#define MCCL_M2N_RESHARD_SUBSET_BARRIER_CUH_

/* Preserve the upstream ncclCoopWarpSpan implementation unless the MCCL
 * capability explicitly disables its native partial-CTA barrier. In that
 * case, route only the warp-span sync through the correctness-first software
 * barrier supplied by the MCCL compatibility facade. */
#if defined(MCCL_M2N_BACKEND_MCCL) && !M2N_MCCL_CAP_SUBSET_BARRIER
#define M2N_RESHARD_SUBSET_BARRIER_DECLARE(name) __shared__ M2nMusaSubsetBarrierStorage name
#define M2N_RESHARD_SUBSET_BARRIER_INIT(name) m2n_musa_subset_barrier_init(&(name))
#define M2N_RESHARD_WARP_SPAN_SYNC(name, warps, barrierId, threadCount)                 \
  do {                                                                                  \
    m2n_musa_subset_barrier_wait(&(name), (barrierId), (threadCount));                  \
  } while (0)
#else
#define M2N_RESHARD_SUBSET_BARRIER_DECLARE(name)
#define M2N_RESHARD_SUBSET_BARRIER_INIT(name) ((void)0)
#define M2N_RESHARD_WARP_SPAN_SYNC(name, warps, barrierId, threadCount) \
  do {                                                               \
    (void)(barrierId);                                                \
    (void)(threadCount);                                              \
    (warps).sync();                                                   \
  } while (0)
#endif

#endif  // MCCL_M2N_RESHARD_SUBSET_BARRIER_CUH_
