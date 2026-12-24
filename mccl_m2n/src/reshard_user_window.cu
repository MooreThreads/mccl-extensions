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

/*************************************************************************
 * Tensor Reshard — PACK Path
 *
 * PACK stages data in a library-managed NCCL window, transfers it
 * with the hierarchical kernel below, then unpacks it into the destination.
 * mcclReshardWithWindow is retained as a compatibility alias for mcclReshard;
 * the caller-provided window is no longer used for transport.
 ************************************************************************/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <thread>
#include <vector>

#include "cuda_runtime.h"
#include "nccl.h"
#include "nccl_device.h"

#include "mccl_m2n.h"
#include "reshard_types.h"
#include "m2n_checks.h"
#include "m2n_checked_math.h"
#include "m2n_log.h"
#include "reshard_call_setup.h"
#include "reshard_internal.h"
#include "reshard_kernels.cuh"
#include "reshard_split.h"
#include "reshard_subset_barrier.cuh"

#ifdef MCCL_M2N_TESTING
static thread_local size_t gFusedSubmissionCount = 0;

void reshardResetFusedSubmissionCountForTest() {
  gFusedSubmissionCount = 0;
}

size_t reshardGetFusedSubmissionCountForTest() {
  return gFusedSubmissionCount;
}
#endif

#ifndef MCCL_M2N_HAS_FENCED_BARRIER
#define MCCL_M2N_HAS_FENCED_BARRIER (NCCL_VERSION_CODE >= NCCL_VERSION(2, 30, 5))
#endif

#if MCCL_M2N_HAS_FENCED_BARRIER
#define MCCL_RESHARD_GIN_FINAL_FENCE (ncclGinFenceLevel::Put | ncclGinFenceLevel::Get)
#else
#define MCCL_RESHARD_GIN_FINAL_FENCE ncclGinFenceLevel::Relaxed
#endif

__device__ void packProbeMark(char* base, const mcclReshardParams& params, uint32_t stage) {
  (void)base;
  if (params.packProbeSlots == nullptr || threadIdx.x != 0 || blockIdx.x >= 8) return;
  params.packProbeSlots[blockIdx.x] = stage;
  __threadfence_system();
}

// ============================================================================
// RING (hierarchical) kernel used by PACK
//
// Uses the GLOBAL window for local-buffer access and LSA fan-out, resolving
// peer pointers via world-rank arithmetic.
// ============================================================================

__global__ __launch_bounds__(DEFAULT_KERNEL_MAX_NTHREADS, 1) void reshardKernelUserWindow(mcclReshardParams params,
                                                                                          struct ncclDevComm devComm) {
  int ginContext = reshardMapCtaToGinContext((int)blockIdx.x, (int)gridDim.x, (int)devComm.ginContextCount);
  ncclGin gin{devComm, ginContext};

  ncclTeam world = ncclTeamWorld(devComm);
  ncclTeam lsa = ncclTeamLsa(devComm);

  int warpId = threadIdx.x / 32;
  int laneId = threadIdx.x % 32;

  M2N_RESHARD_SUBSET_BARRIER_DECLARE(subsetBarriers);
  M2N_RESHARD_SUBSET_BARRIER_INIT(subsetBarriers);

  // [USER-WINDOW] Local pointer comes from the GLOBAL window.  Offset is
  // zero by contract but
  // we still pass params.myWindowOffset for symmetry.
  char* localBuffer = (char*)ncclGetLocalPointer(params.window, params.myWindowOffset);
  packProbeMark(localBuffer, params, 1);

  __shared__ uint64_t initialSignals[MAX_SOURCES];
  const int lsaStartRank = world.rank - lsa.rank;
  // Compile-time guard: shared-array dim must be at least the prep-side cap
  // on params.numSources.
  static_assert(sizeof(initialSignals) / sizeof(initialSignals[0]) >= MAX_SOURCES,
                "initialSignals[] must be sized at least MAX_SOURCES — "
                "kernel reads initialSignals[i] for i < params.numSources, "
                "and prepareReshardParams caps params.numSources at MAX_SOURCES");

  // Read initial signals (dest ranks only)
  if (params.isDest && params.numSources > 0) {
    if (threadIdx.x < params.numSources) {
      unsigned int signalIdx = params.sources[threadIdx.x].signalBase + blockIdx.x;
      initialSignals[threadIdx.x] = gin.readSignal(signalIdx);
    }
  }
  __syncthreads();

  // Initial barrier
  ncclBarrierSession<ncclCoopCta> bar{ncclCoopCta(), ncclTeamTagWorld(), gin, blockIdx.x};
  bar.sync(ncclCoopCta(), cuda::memory_order_relaxed, ncclGinFenceLevel::Relaxed);
  packProbeMark(localBuffer, params, 2);

  // SOURCE: send data to targets
  if (params.isSource) {
    int activeSrcWarps = min(MAX_SRC_WARPS, (int)(blockDim.x / 32));
    if (warpId < activeSrcWarps) {
      for (int t = warpId; t < params.numTargets; t += activeSrcWarps) {
        mcclReshardTargetInfo& target = params.targets[t];
        mcclReshardTransferPlan& plan = target.plan;

        if (plan.totalInnerTransfers == 0) continue;

        unsigned int signalIdx = params.mySignalBase + blockIdx.x;

        if (target.isContiguous) {
          size_t totalSize = target.totalBytes;
          size_t bytesPerCta = (totalSize + params.totalCtas - 1) / params.totalCtas;
          size_t myStart = blockIdx.x * bytesPerCta;
          size_t myEnd = min(myStart + bytesPerCta, totalSize);

          if (laneId == 0) {
            if (myStart < totalSize) {
              gin.put(world, target.dstWorldRank, params.window, target.windowOffset + plan.dstBaseOffset + myStart,
                      params.window, params.myWindowOffset + plan.srcBaseOffset + myStart, myEnd - myStart,
                      ncclGin_SignalInc{signalIdx});
            } else {
              gin.signal(world, target.dstWorldRank, ncclGin_SignalInc{signalIdx});
            }
          }
        } else {
          size_t itersPerCta = (plan.totalInnerTransfers + params.totalCtas - 1) / params.totalCtas;
          size_t myIterStart = blockIdx.x * itersPerCta;
          size_t myIterEnd = min(myIterStart + itersPerCta, plan.totalInnerTransfers);
          size_t myTotalBytes = (myIterEnd - myIterStart) * plan.innerSize;
          const size_t csb = params.chunkSizeBytes;
          size_t numChunks = (myTotalBytes + csb - 1) / csb;

          for (size_t chunk = 0; chunk < numChunks; chunk++) {
            size_t byteStart = chunk * csb;
            size_t remaining = myTotalBytes - byteStart;
            size_t thisBytes = (csb < remaining) ? csb : remaining;

            if (laneId == 0) {
              emitStridedChunkPuts(gin, world, target.dstWorldRank, params.window, plan, params.ndims, myIterStart,
                                   byteStart, thisBytes, signalIdx,
                                   /*useDstAsSrc=*/false, params.myWindowOffset, target.windowOffset);
            }
          }
        }
      }
    }
  }
  if (params.isSource) packProbeMark(localBuffer, params, 3);

  // DEST: receive and replicate
  if (params.isDest && params.numSources > 0) {
    int warpsPerCta = blockDim.x / 32;
    int activeSources = min(params.numSources, min(warpsPerCta, (int)MAX_WARP_GROUPS));
    int warpsPerSource = warpsPerCta / activeSources;
    if (warpsPerSource < 1) warpsPerSource = 1;

    int mySourceGroup = warpId / warpsPerSource;
    int warpInGroup = warpId % warpsPerSource;
    int groupStartWarp = mySourceGroup * warpsPerSource;
    bool isActive = (mySourceGroup < activeSources);

    for (int srcOffset = mySourceGroup; srcOffset < params.numSources && isActive; srcOffset += activeSources) {
      mcclReshardSourceInfo& source = params.sources[srcOffset];
      if (source.peerForward) continue;
      mcclReshardTransferPlan& plan = source.plan;

      int barrierId = mySourceGroup;
      ncclCoopWarpSpan warps(groupStartWarp, warpsPerSource, barrierId);

      unsigned int signalIdx = source.signalBase + blockIdx.x;

      if (source.isContiguous) {
        size_t totalSize = source.totalBytes;
        size_t bytesPerCta = (totalSize + params.totalCtas - 1) / params.totalCtas;
        size_t myStart = blockIdx.x * bytesPerCta;
        size_t myEnd = min(myStart + bytesPerCta, totalSize);

        packProbeMark(localBuffer, params, 4);
        if (warpInGroup == 0) gin.waitSignal(ncclCoopWarp(), signalIdx, initialSignals[srcOffset] + 1);
        M2N_RESHARD_WARP_SPAN_SYNC(subsetBarriers, warps, barrierId, warpsPerSource * 32);
        packProbeMark(localBuffer, params, 5);

        if (!params.isRingLast && warpInGroup == 0 && laneId == 0) {
          if (myStart < totalSize) {
            gin.put(world, params.ringNextWorldRank, params.window,
                    params.ringNextWindowOffset + plan.dstBaseOffset + myStart, params.window,
                    params.myWindowOffset + plan.dstBaseOffset + myStart, myEnd - myStart,
                    ncclGin_SignalInc{signalIdx});
          } else {
            gin.signal(world, params.ringNextWorldRank, ncclGin_SignalInc{signalIdx});
          }
        }
        if (!params.isRingLast) packProbeMark(localBuffer, params, 6);

        // [USER-WINDOW] LSA fan-out via the global window keyed by
        // world-rank arithmetic.
        if (!params.publishPeerSignals && params.numLocalFollowers > 0 && myStart < totalSize) {
          int threadsInGroup = warpsPerSource * 32;
          int threadInGroup = warpInGroup * 32 + laneId;

          char* srcPtr = localBuffer + plan.dstBaseOffset + myStart;
          size_t chunkSize = myEnd - myStart;
          size_t dstByteOffset = plan.dstBaseOffset + myStart;

          lsaReplicateChunk(srcPtr, chunkSize, dstByteOffset,
                            /*fallbackWindow=*/params.window, params.localFollowerWorldRanks,
                            params.localFollowerWindowOffsets, lsaStartRank, params.numLocalFollowers, threadsInGroup,
                            threadInGroup);
        }

        M2N_RESHARD_WARP_SPAN_SYNC(subsetBarriers, warps, barrierId, warpsPerSource * 32);
      } else {
        size_t itersPerCta = (plan.totalInnerTransfers + params.totalCtas - 1) / params.totalCtas;
        size_t myIterStart = blockIdx.x * itersPerCta;
        size_t myIterEnd = min(myIterStart + itersPerCta, plan.totalInnerTransfers);
        size_t myTotalBytes = (myIterEnd - myIterStart) * plan.innerSize;
        const size_t csb = params.chunkSizeBytes;
        size_t numChunks = (myTotalBytes + csb - 1) / csb;

        for (size_t chunk = 0; chunk < numChunks; chunk++) {
          size_t byteStart = chunk * csb;
          size_t remaining = myTotalBytes - byteStart;
          size_t thisBytes = (csb < remaining) ? csb : remaining;

          if (warpInGroup == 0) gin.waitSignal(ncclCoopWarp(), signalIdx, initialSignals[srcOffset] + chunk + 1);
          M2N_RESHARD_WARP_SPAN_SYNC(subsetBarriers, warps, barrierId, warpsPerSource * 32);

          // Ring forward this chunk
          if (!params.isRingLast && warpInGroup == 0 && laneId == 0) {
            emitStridedChunkPuts(gin, world, params.ringNextWorldRank, params.window, plan, params.ndims, myIterStart,
                                 byteStart, thisBytes, signalIdx,
                                 /*useDstAsSrc=*/true, params.myWindowOffset, params.ringNextWindowOffset);
          }

          // [USER-WINDOW] LSA fan-out via the global window for
          // strided chunks.
          if (!params.publishPeerSignals && params.numLocalFollowers > 0 && thisBytes > 0) {
            int threadsInGroup = warpsPerSource * 32;
            int threadInGroup = warpInGroup * 32 + laneId;

            const size_t inner = plan.innerSize;
            size_t lsaIter = byteStart / inner;
            size_t lsaOffInIter = byteStart % inner;
            size_t lsaRemaining = thisBytes;

            while (lsaRemaining > 0) {
              size_t avail = inner - lsaOffInIter;
              size_t piece = (avail < lsaRemaining) ? avail : lsaRemaining;

              size_t srcOff, dstOff;
              computeTransferOffset(plan, myIterStart + lsaIter, params.ndims, &srcOff, &dstOff);

              char* piecePtr = localBuffer + dstOff + lsaOffInIter;
              size_t dstByteOffset = dstOff + lsaOffInIter;

              lsaReplicateChunk(piecePtr, piece, dstByteOffset,
                                /*fallbackWindow=*/params.window, params.localFollowerWorldRanks,
                                params.localFollowerWindowOffsets, lsaStartRank, params.numLocalFollowers,
                                threadsInGroup, threadInGroup);

              lsaRemaining -= piece;
              lsaIter++;
              lsaOffInIter = 0;
            }
          }
        }
      }
    }
  }

  // Every LSA rank participates, including sources and inactive ranks. Reuse
  // this session's epoch so the following hybrid barrier stays in lockstep.
  if (params.publishPeerSignals) {
    __threadfence_system();
    bar.lsaBarrier().sync(ncclCoopCta(), cuda::memory_order_acq_rel);
    if (params.isDest) {
      for (int srcSlot = 0; srcSlot < params.numSources; srcSlot++) {
        const mcclReshardSourceInfo& peerSource = params.sources[srcSlot];
        if (!peerSource.peerForward || peerSource.totalBytes == 0) continue;
        const size_t totalSize = peerSource.totalBytes;
        const size_t bytesPerCta = (totalSize + params.totalCtas - 1) / params.totalCtas;
        const size_t myStart = blockIdx.x * bytesPerCta;
        const size_t myEnd = min(myStart + bytesPerCta, totalSize);
        if (myStart < myEnd) {
          char* peerBase =
            (char*)ncclGetLsaPointer(params.window, 0, peerSource.peerOwnerWorldRank - lsaStartRank);
          const volatile char* srcPtr = peerBase + peerSource.plan.dstBaseOffset + myStart;
          volatile char* dstPtr = localBuffer + peerSource.plan.dstBaseOffset + myStart;
          const size_t nbytes = myEnd - myStart;
          for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) dstPtr[i] = srcPtr[i];
        }
        __threadfence_system();
        __syncthreads();
      }
    }
  }
  if (params.isDest) packProbeMark(localBuffer, params, 7);

  packProbeMark(localBuffer, params, 8);
  __threadfence_system();
#if MCCL_M2N_HAS_FENCED_BARRIER
  __syncthreads();
#else
  // Older GIN barriers do not drain puts; flush also synchronizes the CTA.
  gin.flush(ncclCoopCta());
#endif

  // Final barrier
  bar.sync(ncclCoopCta(), cuda::memory_order_acquire, MCCL_RESHARD_GIN_FINAL_FENCE);
  packProbeMark(localBuffer, params, 9);
}

// ============================================================================
// Host: mcclReshardWithWindow
// ============================================================================

struct PackStagingEventGuard {
  ncclComm_t comm = nullptr;
  cudaStream_t stream = nullptr;

  ~PackStagingEventGuard() {
    if (comm != nullptr) {
      MCCL_M2N_CHECK_WARN(packStagingRecordEvent(comm, stream));
    }
  }

  void arm(ncclComm_t guardedComm, cudaStream_t guardedStream) {
    comm = guardedComm;
    stream = guardedStream;
  }

  ncclResult_t record() {
    ncclResult_t result = packStagingRecordEvent(comm, stream);
    if (result == ncclSuccess) {
      comm = nullptr;
    }
    return result;
  }
};

extern "C" ncclResult_t mcclReshardWithWindow(mcclM2nHandle_t handle, ncclComm_t comm, ncclWindow_t window,
                                               const mcclDistTensor_t* src, const mcclDistTensor_t* dst,
                                               cudaStream_t stream) {
  (void)window;
  return mcclReshard(handle, comm, src, dst, stream);
}

// ============================================================================
// PACK copy mode
//
// Pack each destination's bytes contiguously into the reused PACK staging
// buffer (CE cudaMemcpy3D), transfer with the hierarchical
// user-window kernel over contiguous plans, then unpack into the user dst
// buffer (CE cudaMemcpy3D).
//
// Two plans per (src,dst) pair:
//   * the original plan drives pack with source strides and unpack with
//     destination strides;
//   * a synthesized contiguous plan drives the transfer kernel.
//
// The dst-side contiguous offset (rx) is keyed on the source shard index via
// packPackedRxOffset() so it is rank-independent: the cross-NVL ring forwards
// and LSA fan-out all land a given source's data at the same staging offset
// on every replica of a dst shard (the kernel forwards at plan.dstBaseOffset).
// ============================================================================

static inline bool packPlanPairBytes(const mcclReshardTransferPlan& p, size_t* bytes) {
  return m2nCheckedMulSize(p.totalInnerTransfers, p.innerSize, bytes);
}

// Build one cudaMemcpy3D descriptor from a transfer plan.  Pass nullptr for
// whichever side is the contiguous staging region.  Caps at 3-D, i.e.
// numOuterLoops <= 2 (accepted limitation for now; higher-rank cross-dim
// plans are not yet handled here).
static cudaMemcpy3DParms packBuildCopy(void* srcPtr, void* dstPtr, const mcclReshardTransferPlan& plan,
                                     const size_t* srcStrides /* nullable: contig */,
                                     const size_t* dstStrides /* nullable: contig */) {
  const size_t width = plan.innerSize;
  size_t height = 1;
  size_t depth = 1;
  if (plan.numOuterLoops == 1) {
    height = plan.outerCounts[0];
  } else if (plan.numOuterLoops >= 2) {
    height = plan.outerCounts[1];
    depth = plan.outerCounts[0];
  }

  size_t srcPitch = width;
  size_t srcSliceHeight = height;
  if (srcStrides != nullptr) {
    srcPitch = (plan.numOuterLoops >= 1) ? srcStrides[plan.numOuterLoops - 1] : width;
    srcSliceHeight = (depth > 1 && srcStrides[1] > 0) ? srcStrides[0] / srcStrides[1] : height;
  }
  size_t dstPitch = width;
  size_t dstSliceHeight = height;
  if (dstStrides != nullptr) {
    dstPitch = (plan.numOuterLoops >= 1) ? dstStrides[plan.numOuterLoops - 1] : width;
    dstSliceHeight = (depth > 1 && dstStrides[1] > 0) ? dstStrides[0] / dstStrides[1] : height;
  }

  cudaMemcpy3DParms copy = {};
  copy.kind = cudaMemcpyDeviceToDevice;
  copy.srcPtr = make_cudaPitchedPtr(srcPtr, srcPitch, width, srcSliceHeight);
  copy.dstPtr = make_cudaPitchedPtr(dstPtr, dstPitch, width, dstSliceHeight);
  copy.extent = make_cudaExtent(width, height, depth);
  return copy;
}

template <typename Params>
static ncclResult_t packPackedRxOffset(const Params& p, int dstShard, int srcShardLimit, size_t rxBase, size_t* offset) {
  size_t off = rxBase;
  for (int s = 0; s < srcShardLimit; s++) {
    mcclReshardTransferPlan probe;
    MCCL_M2N_CHECK(computeTransferPlanChecked(p.srcDims, p.srcStrides, p.srcShardTensorDim, s, p.dstDims,
                                              p.dstStrides, p.dstShardTensorDim, dstShard, p.ndims,
                                              p.elementsPerChunk, &probe));
    size_t pairBytes = 0;
    MCCL_M2N_CHECK_ARG(packPlanPairBytes(probe, &pairBytes) && m2nCheckedAddSize(off, pairBytes, &off), -1,
                       "reshardCopyPack: packed receive offset overflow for dstShard=%d srcShard=%d",
                       dstShard, s);
  }
  *offset = off;
  return ncclSuccess;
}

/* NCCL lazily initializes the host-RMA CE path with a communicator collective.
 * A ring signal/wait makes every rank enter that initialization in lockstep,
 * including ranks with no payload, and leaves no unmatched signal count. */
static ncclResult_t packLsaHputWarmup(ncclComm_t comm, int worldRank, int worldSize, cudaStream_t stream) {
  if (worldSize < 2) {
    return ncclSuccess;
  }
  const int next = (worldRank + 1) % worldSize;
  const int previous = (worldRank - 1 + worldSize) % worldSize;
  M2nApiUnlock apiUnlock;
  MCCL_M2N_CHECK(ncclSignal(next, 0, 0, 0, comm, stream));
  MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  ncclWaitSignalDesc_t wait = {1, previous, 0, 0};
  MCCL_M2N_CHECK(ncclWaitSignal(1, &wait, comm, stream));
  MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  return ncclSuccess;
}

struct PackLsaHputProtocolGuard {
  ncclComm_t comm = nullptr;

  ~PackLsaHputProtocolGuard() {
    if (comm != nullptr) {
      reshardRequireResourceQuarantine();
      RESHARD_WARN(-1,
                   "PACK host-RMA protocol failed after entry for communicator %p; the communicator epoch "
                   "is not reusable",
                   (void*)comm);
    }
  }

  void arm(ncclComm_t guardedComm) {
    comm = guardedComm;
  }

  void complete() {
    comm = nullptr;
  }
};

static ncclResult_t packGetOrRegisterStagingWindow(ncclComm_t comm, void* staging, size_t capacity,
                                                 ncclWindow_t* outWindow) {
  MCCL_M2N_CHECK_ARG(outWindow != nullptr, -1, "PACK staging-window output must be non-null");
  ncclWindow_t* cachedWin =
    findCachedInternalWindowByPtr(comm, staging, capacity, RESHARD_INTERNAL_WINDOW_PACK);
  if (cachedWin != nullptr) {
    *outWindow = *cachedWin;
    return ncclSuccess;
  }

  ncclWindow_t window = nullptr;
  {
    M2nApiUnlock apiUnlock;
    MCCL_M2N_CHECK(ncclCommWindowRegister(comm, staging, capacity, &window, NCCL_WIN_COLL_SYMMETRIC));
    MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  }
  MCCL_M2N_CHECK(cacheInternalWindow(comm, staging, capacity, RESHARD_INTERNAL_WINDOW_PACK, window));
  *outWindow = window;
  return ncclSuccess;
}

/* Entire-communicator LSA fast path: use the DIRECT ownership plan only to
 * enumerate final source/destination edges. Each unique destination shard is
 * packed once, then the same contiguous bytes are copied to every destination
 * replica assigned to this source replica. */
static ncclResult_t reshardCopyPackLsaHput(ncclComm_t comm, const mcclDistTensor_t* src,
                                                 const size_t srcDimsBytes[], const mcclDistTensor_t* dst,
                                                 const size_t dstDimsBytes[], void* staging, size_t stagingCapacity,
                                                 ncclWindow_t stagingWindow, size_t txLimit, size_t rxBase,
                                                 size_t elementsPerChunk, int worldRank, int worldSize,
                                                 cudaStream_t workStream) {
  std::vector<size_t> allWindowOffsets(worldSize, 0);
  mcclReshardDirectParams params{};
  MCCL_M2N_CHECK(validateReshardPlanLimits(worldRank, src, srcDimsBytes, dst, dstDimsBytes, elementsPerChunk,
                                           RESHARD_ALGO_DIRECT, worldSize));
  MCCL_M2N_CHECK(prepareDirectReshardParams(worldRank, src, srcDimsBytes, dst, dstDimsBytes, stagingWindow,
                                            elementsPerChunk, 1, 0, worldSize, allWindowOffsets.data(), &params));
  params.myWindowOffset = 0;

  mcclReshardTransferPlan targetPlans[MAX_DIRECT_TARGETS];
  size_t txOffset[MAX_DIRECT_TARGETS] = {0};
  size_t txBytes[MAX_DIRECT_TARGETS] = {0};
  size_t peerRx[MAX_DIRECT_TARGETS] = {0};
  size_t shardTxOffset[MAX_DIRECT_TARGETS];
  bool packTarget[MAX_DIRECT_TARGETS] = {false};
  mcclReshardTransferPlan unpackPlans[MAX_DIRECT_SOURCES] = {};
  size_t unpackBytes[MAX_DIRECT_SOURCES] = {0};
  size_t unpackRx[MAX_DIRECT_SOURCES] = {0};
  for (size_t& offset : shardTxOffset) offset = SIZE_MAX;

  if (params.isSource) {
    size_t cursor = 0;
    for (int t = 0; t < params.numTargets; t++) {
      const mcclReshardDirectTargetInfo& target = params.targets[t];
      MCCL_M2N_CHECK_ARG(target.dstShardIdx >= 0 && target.dstShardIdx < MAX_DIRECT_TARGETS, worldRank,
                         "PACK LSA target shard index %d exceeds capacity %d", target.dstShardIdx,
                         MAX_DIRECT_TARGETS);
      targetPlans[t] = target.plan;
      MCCL_M2N_CHECK_ARG(packPlanPairBytes(targetPlans[t], &txBytes[t]), worldRank,
                         "PACK LSA target %d byte count overflow", t);

      if (shardTxOffset[target.dstShardIdx] == SIZE_MAX) {
        shardTxOffset[target.dstShardIdx] = cursor;
        packTarget[t] = true;
        size_t txEnd = 0;
        MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(cursor, txBytes[t], &txEnd) && txEnd <= txLimit, worldRank,
                           "PACK LSA packed source range exceeds %zu bytes", txLimit);
        cursor = txEnd;
      }
      txOffset[t] = shardTxOffset[target.dstShardIdx];
      MCCL_M2N_CHECK(
        packPackedRxOffset(params, target.dstShardIdx, params.mySrcShardIdx, rxBase, &peerRx[t]));
      size_t peerEnd = 0;
      MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(peerRx[t], txBytes[t], &peerEnd) && peerEnd <= stagingCapacity, worldRank,
                         "PACK LSA target %d peer range exceeds %zu bytes", t, stagingCapacity);
    }
  }

  /* Complete deterministic destination validation before entering the signal
   * protocol. After GRANT/ARRIVAL work starts, an error is fail-stop for this
   * communicator epoch and the call must not be retried. */
  if (params.isDest) {
    for (int srcShard = 0; srcShard < params.srcShardCount; srcShard++) {
      mcclReshardTransferPlan& plan = unpackPlans[srcShard];
      MCCL_M2N_CHECK(computeTransferPlanChecked(params.srcDims, params.srcStrides, params.srcShardTensorDim,
                                                srcShard, params.dstDims, params.dstStrides,
                                                params.dstShardTensorDim, params.myDstShardIdx, params.ndims,
                                                params.elementsPerChunk, &plan));
      MCCL_M2N_CHECK_ARG(packPlanPairBytes(plan, &unpackBytes[srcShard]), worldRank,
                         "PACK LSA unpack shard %d byte count overflow", srcShard);
      if (unpackBytes[srcShard] == 0) {
        continue;
      }
      size_t rxEnd = 0;
      MCCL_M2N_CHECK(
        packPackedRxOffset(params, params.myDstShardIdx, srcShard, rxBase, &unpackRx[srcShard]));
      MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(unpackRx[srcShard], unpackBytes[srcShard], &rxEnd) &&
                           rxEnd <= stagingCapacity,
                         worldRank, "PACK LSA unpack shard %d range exceeds %zu bytes", srcShard,
                         stagingCapacity);
    }
  }

  bool rmaWarmed = false;
  MCCL_M2N_CHECK(getPackRmaWarmed(comm, &rmaWarmed));

  PackLsaHputProtocolGuard protocolGuard;
  protocolGuard.arm(comm);

  if (!rmaWarmed) {
    MCCL_M2N_CHECK(packLsaHputWarmup(comm, worldRank, worldSize, workStream));
    MCCL_M2N_CHECK(setPackRmaWarmed(comm, /*warmed=*/true));
  }

  /* A grant is a one-call lease for this destination's physical staging slot.
   * ensurePackStagingBuffer() has already queued any wait for the previous local
   * user's completion event on workStream, so these signals cannot reach a
   * source until the destination's RX area is safe to overwrite. The grant
   * travels on the current communicator and therefore does not need to identify
   * which communicator previously occupied the physical slot. */
  if (params.isDest && params.numSources > 0) {
    M2nApiUnlock apiUnlock;
    MCCL_M2N_CHECK(ncclGroupStart());
    ncclResult_t signalResult = ncclSuccess;
    for (int sourceIdx = 0; sourceIdx < params.numSources; sourceIdx++) {
      const int sourceRank = src->mesh->startRank + (int)params.sources[sourceIdx].signalBase;
      signalResult = ncclSignal(sourceRank, 0, 0, 0, comm, workStream);
      if (signalResult != ncclSuccess && signalResult != ncclInProgress) break;
    }
    const ncclResult_t groupResult = ncclGroupEnd();
    MCCL_M2N_CHECK(signalResult);
    MCCL_M2N_CHECK(groupResult);
    MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  }

  if (params.isSource && src->dataPtr != nullptr) {
    for (int t = 0; t < params.numTargets; t++) {
      if (!packTarget[t] || txBytes[t] == 0) {
        continue;
      }
      cudaMemcpy3DParms cp =
        packBuildCopy((char*)src->dataPtr + targetPlans[t].srcBaseOffset, (char*)staging + txOffset[t], targetPlans[t],
                    targetPlans[t].outerSrcStrides, /*dst contig=*/nullptr);
      MCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&cp, workStream));
    }
  }

  /* Packing may overlap the remote destination becoming available, but no put
   * can begin until every target grants access to its receive slot. Signal
   * index/context zero carries one balanced meaning per direction:
   * destination-to-source is GRANT; source-to-destination is ARRIVAL. */
  if (params.isSource && params.numTargets > 0) {
    ncclWaitSignalDesc_t grants[MAX_DIRECT_TARGETS];
    for (int targetIdx = 0; targetIdx < params.numTargets; targetIdx++) {
      grants[targetIdx] = {1, params.targets[targetIdx].dstWorldRank, 0, 0};
    }
    M2nApiUnlock apiUnlock;
    MCCL_M2N_CHECK(ncclWaitSignal(params.numTargets, grants, comm, workStream));
    MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  }

  {
    M2nApiUnlock apiUnlock;
    MCCL_M2N_CHECK(ncclGroupStart());
    ncclResult_t putResult = ncclSuccess;
    if (params.isSource) {
      for (int targetIdx = 0; targetIdx < params.numTargets; targetIdx++) {
        if (txBytes[targetIdx] == 0) continue;
        putResult = ncclPutSignal((char*)staging + txOffset[targetIdx], txBytes[targetIdx], ncclUint8,
                                  params.targets[targetIdx].dstWorldRank, stagingWindow, peerRx[targetIdx], 0, 0, 0,
                                  comm, workStream);
        if (putResult != ncclSuccess && putResult != ncclInProgress) break;
      }
    }
    const ncclResult_t groupResult = ncclGroupEnd();
    MCCL_M2N_CHECK(putResult);
    MCCL_M2N_CHECK(groupResult);
    MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  }

  if (params.isDest && params.numSources > 0) {
    ncclWaitSignalDesc_t arrivals[MAX_DIRECT_SOURCES];
    for (int sourceIdx = 0; sourceIdx < params.numSources; sourceIdx++) {
      const int sourceRank = src->mesh->startRank + (int)params.sources[sourceIdx].signalBase;
      arrivals[sourceIdx] = {1, sourceRank, 0, 0};
    }
    M2nApiUnlock apiUnlock;
    MCCL_M2N_CHECK(ncclWaitSignal(params.numSources, arrivals, comm, workStream));
    MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  }

  if (params.isDest && dst->dataPtr != nullptr) {
    for (int srcShard = 0; srcShard < params.srcShardCount; srcShard++) {
      const mcclReshardTransferPlan& plan = unpackPlans[srcShard];
      if (unpackBytes[srcShard] == 0) {
        continue;
      }
      cudaMemcpy3DParms cp =
        packBuildCopy((char*)staging + unpackRx[srcShard], (char*)dst->dataPtr + plan.dstBaseOffset, plan,
                    /*src contig=*/nullptr, plan.outerDstStrides);
      MCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&cp, workStream));
    }
  }

  protocolGuard.complete();
  return ncclSuccess;
}

ncclResult_t reshardCopyPackNormalized(ncclComm_t comm, const mcclDistTensor_t* src,
                                             const mcclDistTensor_t* dst, cudaStream_t workStream) {
  const int ndims = src->ndims;
  void* srcBuffer = src->dataPtr;
  void* dstBuffer = dst->dataPtr;
  const size_t* srcTensorDims = src->localShape;
  const size_t* dstTensorDims = dst->localShape;
  const size_t elementSize = getNcclDtSize(src->dtype);
  const mcclDistTensor_t* srcTensor = src;
  const mcclDistTensor_t* dstTensor = dst;
  const mcclMesh_t* srcMesh = srcTensor->mesh;
  const mcclMesh_t* dstMesh = dstTensor->mesh;

  int worldRank = 0;
  int worldSize = 0;
  MCCL_M2N_CHECK(ncclCommUserRank(comm, &worldRank));
  MCCL_M2N_CHECK(ncclCommCount(comm, &worldSize));

  size_t srcDimsBytes[MCCL_RESHARD_MAX_TENSOR_DIMS] = {0};
  size_t dstDimsBytes[MCCL_RESHARD_MAX_TENSOR_DIMS] = {0};
  MCCL_M2N_CHECK(reshardDimsToBytes(worldRank, "reshardCopyPack:", ndims, elementSize, srcTensorDims,
                                    dstTensorDims, srcDimsBytes, dstDimsBytes));

  const int srcMeshSize = srcMesh->dims[0] * srcMesh->dims[1];
  const bool isSource = worldRank >= srcMesh->startRank && worldRank < srcMesh->startRank + srcMeshSize;
  int srcShardTensorDim = -1;
  int dstShardTensorDim = -1;
  int srcShardCount = 1;
  int dstShardCount = 1;
  for (int i = 0; i < MCCL_RESHARD_MESH_NDIMS; i++) {
    if (isShardPlacement(src->placements[i])) {
      srcShardTensorDim = getShardTensorDim(src->placements[i]);
      srcShardCount = srcMesh->dims[i];
    }
    if (isShardPlacement(dst->placements[i])) {
      dstShardTensorDim = getShardTensorDim(dst->placements[i]);
      dstShardCount = dstMesh->dims[i];
    }
  }

  size_t globalDims[MCCL_RESHARD_MAX_TENSOR_DIMS];
  for (int d = 0; d < ndims; d++) {
    globalDims[d] = srcDimsBytes[d];
    if (d == srcShardTensorDim) {
      MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(globalDims[d], (size_t)srcShardCount, &globalDims[d]), worldRank,
                         "reshardCopyPack: source global size overflow at dim %d", d);
    }
  }

  size_t srcLocal = 1;
  size_t dstLocal = 1;
  for (int d = 0; d < ndims; d++) {
    size_t srcDim = (d == srcShardTensorDim && srcShardCount > 1) ? globalDims[d] / srcShardCount : globalDims[d];
    size_t dstDim = (d == dstShardTensorDim && dstShardCount > 1) ? globalDims[d] / dstShardCount : globalDims[d];
    MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(srcLocal, srcDim, &srcLocal), worldRank,
                       "reshardCopyPack: source staging size overflow at dim %d", d);
    MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(dstLocal, dstDim, &dstLocal), worldRank,
                       "reshardCopyPack: destination staging size overflow at dim %d", d);
  }

  const size_t areaBytes = std::max(std::max(srcLocal, dstLocal), kMinPackStagingBytes);
  const int numCtas = pickNumCtas(areaBytes, RESHARD_ALGO_RING);
  const size_t elementsPerChunk = pickElementsPerChunk(areaBytes, RESHARD_ALGO_RING);
  int ginSignalCount = 0;
  MCCL_M2N_CHECK(computeReshardGinSignalCount(srcMesh, numCtas, worldRank, &ginSignalCount));
  unsigned int mySignalBase = 0;
  if (isSource) {
    MCCL_M2N_CHECK(computeReshardSignalBase(srcMesh, worldRank, numCtas, worldRank, &mySignalBase));
  }

  ncclCommProperties commProperties = NCCL_COMM_PROPERTIES_INITIALIZER;
  ncclResult_t queryResult = ncclSuccess;
  {
    M2nApiUnlock apiUnlock;
    queryResult = ncclCommQueryProperties(comm, &commProperties);
  }
  MCCL_M2N_CHECK(queryResult);
  int cudaDriverVersion = 0;
  MCCL_M2N_CUDACHECK(cudaDriverGetVersion(&cudaDriverVersion));
  int ncclVersion = 0;
  MCCL_M2N_CHECK(ncclGetVersion(&ncclVersion));
  const bool lsaCePlanFits =
    worldSize <= MAX_DIRECT_TARGETS && srcShardCount <= MAX_DIRECT_SOURCES && dstShardCount <= MAX_DIRECT_TARGETS;
  const bool hostRmaOrderingSupport = ncclVersion >= NCCL_VERSION(2, 30, 7);
  const bool forwardMeshOrder = srcMesh->startRank < dstMesh->startRank;
  const bool useLsaHput = commProperties.deviceApiSupport && commProperties.hostRmaSupport &&
                          commProperties.nLsaTeams == 1 && cudaDriverVersion >= 12050 && hostRmaOrderingSupport &&
                          forwardMeshOrder && lsaCePlanFits;

  MCCL_M2N_CHECK(ensurePackStagingBuffer(comm, areaBytes, workStream));
  PackStagingEventGuard stagingEvent;
  stagingEvent.arm(comm, workStream);
  void* staging = getPackStagingBuffer(comm);
  const size_t stagingCapacity = getPackStagingCapacity(comm);

  if (useLsaHput) {
    ncclWindow_t stagingWindow = nullptr;
    MCCL_M2N_CHECK(packGetOrRegisterStagingWindow(comm, staging, stagingCapacity, &stagingWindow));
    RESHARD_INFO(worldRank,
                 "pack-lsa-hput: ranks=%d srcShards=%d dstShards=%d areaBytes=%zu stagingCapacity=%zu "
                 "splitConfigured=%d",
                 worldSize, srcShardCount, dstShardCount, areaBytes, stagingCapacity,
                 (int)reshardGetSplitCommEnabled());
    MCCL_M2N_CHECK(reshardCopyPackLsaHput(comm, srcTensor, srcDimsBytes, dstTensor, dstDimsBytes, staging,
                                                stagingCapacity, stagingWindow, areaBytes, /*rxBase=*/0,
                                                elementsPerChunk, worldRank, worldSize, workStream));
    MCCL_M2N_CHECK(stagingEvent.record());
    return ncclSuccess;
  }

  if (commProperties.nLsaTeams == 1 && !hostRmaOrderingSupport) {
    RESHARD_INFO(worldRank,
                 "pack-lsa-hput: NCCL %d.%d.%d predates ordered host-RMA data/signal launch; using existing "
                 "kernel",
                 ncclVersion / 10000, (ncclVersion % 10000) / 100, ncclVersion % 100);
  } else if (commProperties.nLsaTeams == 1 && cudaDriverVersion < 12050) {
    RESHARD_INFO(worldRank,
                 "pack-lsa-hput: CUDA driver %d.%d is below the NCCL host-RMA minimum 12.5; using existing "
                 "kernel",
                 cudaDriverVersion / 1000, (cudaDriverVersion % 1000) / 10);
  } else if (commProperties.nLsaTeams == 1 && !forwardMeshOrder) {
    RESHARD_INFO(worldRank,
                 "pack-lsa-hput: reversed source/destination mesh ordering is not enabled; using existing "
                 "kernel");
  } else if (commProperties.nLsaTeams == 1 && !lsaCePlanFits) {
    RESHARD_INFO(worldRank,
                 "pack-lsa-hput: plan exceeds conservative limits (ranks=%d srcShards=%d dstShards=%d); "
                 "using existing kernel",
                 worldSize, srcShardCount, dstShardCount);
  }

  ReshardSplitComms splitComms;
  memset(&splitComms, 0, sizeof(splitComms));
  bool splitActive = false;
  if (reshardGetSplitCommEnabled() &&
      reshardEffectiveLbMode(srcTensor, dstTensor) == RESHARD_LB_NODE_AWARE) {
    /* Source / dest replication factors (placement-independent of lsaSize)
     * feed the injection-domain count.  dstRepCount lets the split decide
     * domainsPerRep = numGenDomains / dstRepCount, so commA holds one
     * complete destination replica even when a replica spans multiple NVL
     * domains (reps/domain < 1). */
    int srcRepCount = 1;
    int dstRepCount = 1;
    for (int i = 0; i < MCCL_RESHARD_MESH_NDIMS; i++) {
      if (src->placements[i] == MCCL_RESHARD_REPLICATE) srcRepCount = srcMesh->dims[i];
      if (dst->placements[i] == MCCL_RESHARD_REPLICATE) dstRepCount = dstMesh->dims[i];
    }
    const bool dstRepStrided =
      dst->placements[1] == MCCL_RESHARD_REPLICATE && dstMesh->dims[0] > 1 && dstMesh->dims[1] > 1;
    MCCL_M2N_CHECK(reshardGetOrCreateSplitComms(comm, srcMesh, dstMesh, srcRepCount, dstRepCount, dstRepStrided,
                                                numCtas, workStream, &splitComms));
    splitActive = splitComms.active;
    const int configuredDstDomain = reshardGetDstDomainSize();
    if (splitActive && configuredDstDomain > 0 && configuredDstDomain != splitComms.lsaSize) {
      RESHARD_INFO(worldRank,
                   "split-comm: MCCL_RESHARD_DST_DOMAIN_SIZE=%d differs from probed commB lsaSize=%d -> fallback",
                   configuredDstDomain, splitComms.lsaSize);
      splitActive = false;
    }
    if (splitActive && reshardPlanHasCrossRailRingHop(src, dst, splitComms.lsaSize, dstMesh->startRank,
                                                      splitComms.strided, splitComms.numInjectionDomains,
                                                      splitComms.domainsPerRep)) {
      RESHARD_INFO(worldRank,
                   "split-comm: rail-incompatible ring hop for this layout (commB is RAIL-only) -> fallback to "
                   "non-split path");
      splitActive = false;
    }
  }

  ncclWindow_t stagingWindow = nullptr;
  if (!splitActive) {
    MCCL_M2N_CHECK(packGetOrRegisterStagingWindow(comm, staging, stagingCapacity, &stagingWindow));
  }

  ncclDevComm activeDevComm;
  ReshardDevCommUse devCommUse;
  int srcGpusPerDomain = 0;
  int dstGpusPerDomain = 0;
  int srcLsaSize = 0;
  int dstLsaSize = 0;

  if (splitActive) {
    srcLsaSize = splitComms.srcLsaSize;
    dstLsaSize = splitComms.lsaSize;
  } else {
    MCCL_M2N_CHECK(reshardGetOrCreateDevComm(comm, numCtas, ginSignalCount, 0, RESHARD_DEVCOMM_BARRIER_HYBRID,
                                             reshardGetGinContextCount(), workStream, &activeDevComm, &devCommUse));
    srcLsaSize = activeDevComm.lsaSize > 0 ? activeDevComm.lsaSize : 0;
    dstLsaSize = srcLsaSize;
  }
  MCCL_M2N_CHECK(resolveReshardDomainSizes(worldRank, RESHARD_ALGO_RING, srcLsaSize, dstLsaSize, &srcGpusPerDomain,
                                           &dstGpusPerDomain));

  std::vector<size_t> allWindowOffsets(worldSize, 0);
  const bool splitStrided = splitActive && splitComms.strided;
  const int splitNumInjectionDomains = splitActive ? splitComms.numInjectionDomains : -1;
  const int splitDomainsPerRep = splitActive ? splitComms.domainsPerRep : 1;
  mcclReshardParams params{};
  MCCL_M2N_CHECK(validateReshardPlanLimits(worldRank, src, srcDimsBytes, dst, dstDimsBytes, elementsPerChunk,
                                           RESHARD_ALGO_RING, dstGpusPerDomain));
  MCCL_M2N_CHECK(prepareReshardParams(worldRank, src, srcDimsBytes, dst, dstDimsBytes, stagingWindow,
                                      elementsPerChunk, numCtas, mySignalBase, srcGpusPerDomain, dstGpusPerDomain,
                                      allWindowOffsets.data(), &params, splitStrided,
                                      /*nodeAnchorAtMeshStart=*/splitActive, splitNumInjectionDomains,
                                      splitDomainsPerRep, /*publishLocalPeerSources=*/!splitActive));
  params.window = stagingWindow;
  params.myWindowOffset = 0;
  params.ringNextWindowOffset = 0;
  for (int follower = 0; follower < params.numLocalFollowers; follower++) {
    params.localFollowerWindowOffsets[follower] = 0;
  }

  RESHARD_INFO(worldRank,
	               "reshardCopyPack: isSource=%d isDest=%d numTargets=%d numSources=%d numCtas=%d "
	               "ginSignal=%d areaBytes=%zu stagingCapacity=%zu staging=%p lsa=%d",
	               (int)params.isSource, (int)params.isDest, params.numTargets, params.numSources, numCtas, ginSignalCount,
	               areaBytes, stagingCapacity, staging, dstLsaSize);

  mcclReshardTransferPlan origTargetPlan[MAX_TARGETS];
  size_t txOffset[MAX_TARGETS] = {0};
  size_t txBytes[MAX_TARGETS] = {0};
  size_t peerRx[MAX_TARGETS] = {0};
  size_t rxOffset[MAX_SOURCES] = {0};
  size_t rxBytes[MAX_SOURCES] = {0};

  if (params.isSource) {
    size_t cursor = 0;
    for (int t = 0; t < params.numTargets; t++) {
      origTargetPlan[t] = params.targets[t].plan;
      MCCL_M2N_CHECK_ARG(packPlanPairBytes(origTargetPlan[t], &txBytes[t]), worldRank,
                         "reshardCopyPack: target %d byte count overflow", t);
      int reuse = -1;
      for (int prev = 0; prev < t; prev++) {
        if (params.targets[prev].dstShardIdx == params.targets[t].dstShardIdx) {
          reuse = prev;
          break;
        }
      }
      if (reuse >= 0) {
        /* Lone-leader direct hops carry the same shard pair as the primary
         * target.  Pack the bytes once and let every hop put that region. */
        txOffset[t] = txOffset[reuse];
        txBytes[t] = txBytes[reuse];
        peerRx[t] = peerRx[reuse];
        continue;
      }
      txOffset[t] = cursor;
      MCCL_M2N_CHECK(packPackedRxOffset(params, params.targets[t].dstShardIdx, params.mySrcShardIdx, /*rxBase=*/0,
                                      &peerRx[t]));
      size_t txEnd = 0;
      size_t peerEnd = 0;
      MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(cursor, txBytes[t], &txEnd) && txEnd <= areaBytes, worldRank,
                         "reshardCopyPack: target %d staging range exceeds %zu bytes", t, areaBytes);
      MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(peerRx[t], txBytes[t], &peerEnd) && peerEnd <= stagingCapacity, worldRank,
                         "reshardCopyPack: target %d peer range exceeds %zu bytes", t, stagingCapacity);
      cursor = txEnd;
    }
  }

  if (params.isDest) {
    for (int s = 0; s < params.numSources; s++) {
      MCCL_M2N_CHECK_ARG(packPlanPairBytes(params.sources[s].plan, &rxBytes[s]), worldRank,
                         "reshardCopyPack: source %d byte count overflow", s);
      MCCL_M2N_CHECK(packPackedRxOffset(params, params.myDstShardIdx, params.sources[s].srcShardIdx, /*rxBase=*/0,
                                      &rxOffset[s]));
      size_t rxEnd = 0;
      MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(rxOffset[s], rxBytes[s], &rxEnd) && rxEnd <= stagingCapacity, worldRank,
                         "reshardCopyPack: source %d staging range exceeds %zu bytes", s, stagingCapacity);
    }
  }

  if (params.isSource && srcBuffer != nullptr) {
    for (int t = 0; t < params.numTargets; t++) {
      if (txBytes[t] == 0) {
        continue;
      }
      cudaMemcpy3DParms cp = packBuildCopy((char*)srcBuffer + origTargetPlan[t].srcBaseOffset, (char*)staging + txOffset[t],
                                         origTargetPlan[t], origTargetPlan[t].outerSrcStrides, /*dst contig=*/nullptr);
      MCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&cp, workStream));
    }
  }

  if (params.isSource) {
    for (int targetIdx = 0; targetIdx < params.numTargets; targetIdx++) {
      mcclReshardTargetInfo& target = params.targets[targetIdx];
      target.windowOffset = 0;
      target.isContiguous = true;
      target.totalBytes = txBytes[targetIdx];
      target.plan.srcBaseOffset = txOffset[targetIdx];
      target.plan.dstBaseOffset = peerRx[targetIdx];
      if (target.plan.totalInnerTransfers == 0) target.plan.totalInnerTransfers = 1;
    }
  }
  if (params.isDest) {
    for (int sourceIdx = 0; sourceIdx < params.numSources; sourceIdx++) {
      mcclReshardSourceInfo& source = params.sources[sourceIdx];
      source.isContiguous = true;
      source.totalBytes = rxBytes[sourceIdx];
      source.plan.dstBaseOffset = rxOffset[sourceIdx];
      if (source.plan.totalInnerTransfers == 0) source.plan.totalInnerTransfers = 1;
    }
  }

  const int threadsPerCta = DEFAULT_KERNEL_MAX_NTHREADS;
  if (splitActive) {
    MCCL_M2N_CHECK(reshardLaunchPackSplit(&splitComms, staging, getPackStagingCapacity(comm), &params, numCtas,
                                              workStream));
  } else {
    reshardKernelUserWindow<<<numCtas, threadsPerCta, 0, workStream>>>(params, activeDevComm);
    cudaError_t launchErr = cudaGetLastError();
    if (launchErr != cudaSuccess) {
      MCCL_M2N_FAIL(ncclSystemError, worldRank, "reshardCopyPack kernel launch failed: %s [numCtas=%d]",
                    cudaGetErrorString(launchErr), numCtas);
    }
  }

  if (params.isDest && dstBuffer != nullptr) {
    for (int srcShard = 0; srcShard < params.srcShardCount; srcShard++) {
      mcclReshardTransferPlan plan;
      MCCL_M2N_CHECK(computeTransferPlanChecked(params.srcDims, params.srcStrides, params.srcShardTensorDim, srcShard,
                                                params.dstDims, params.dstStrides, params.dstShardTensorDim,
                                                params.myDstShardIdx, params.ndims, params.elementsPerChunk, &plan));
      size_t pairBytes = 0;
      MCCL_M2N_CHECK_ARG(packPlanPairBytes(plan, &pairBytes), worldRank,
                         "reshardCopyPack: unpack shard %d byte count overflow", srcShard);
      if (pairBytes == 0) {
        continue;  // src shard does not overlap my dst shard
      }
      size_t rxOff = 0;
      size_t rxEnd = 0;
      MCCL_M2N_CHECK(packPackedRxOffset(params, params.myDstShardIdx, srcShard, /*rxBase=*/0, &rxOff));
      MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(rxOff, pairBytes, &rxEnd) && rxEnd <= stagingCapacity, worldRank,
                         "reshardCopyPack: unpack shard %d staging range exceeds %zu bytes", srcShard,
                         stagingCapacity);
      cudaMemcpy3DParms cp = packBuildCopy((char*)staging + rxOff, (char*)dstBuffer + plan.dstBaseOffset, plan,
                                         /*src contig=*/nullptr, plan.outerDstStrides);
      MCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&cp, workStream));
    }
  }

  if (!splitActive) {
    MCCL_M2N_CHECK(reshardRecordDevCommUse(&devCommUse, workStream));
  }
  MCCL_M2N_CHECK(stagingEvent.record());
  return ncclSuccess;
}

// ============================================================================
// Cross-tensor PACK group fusion.
//
// All entries share one normalized mesh/placement signature.  Each entry is
// prepared independently, then its per-(src shard, dst shard) fragment is
// packed into a source-major batch layout:
//
//   [src shard 0: tensor 0..N][src shard 1: tensor 0..N]...
//
// A source therefore sends one contiguous payload to each destination and the
// existing PACK kernel performs one barrier/signal epoch for the group.
// ============================================================================

static bool packGroupSameTopology(const ReshardTensorSetup& first, const ReshardTensorSetup& entry) {
  return m2nSameTensorTopology(first.srcTensor, entry.srcTensor) &&
         m2nSameTensorTopology(first.dstTensor, entry.dstTensor);
}

static ncclResult_t packGroupTensorBytes(int worldRank, const ReshardTensorSetup& setup, size_t* srcBytes,
                                       size_t* dstBytes) {
  // Match the single-entry PACK path: reconstruct the global shape,
  // then derive both canonical local regions from mesh shard counts.
  size_t srcDimsBytes[MCCL_RESHARD_MAX_TENSOR_DIMS] = {};
  size_t dstDimsBytes[MCCL_RESHARD_MAX_TENSOR_DIMS] = {};
  MCCL_M2N_CHECK(reshardDimsToBytes(worldRank, "mcclM2nGroupEnd:", setup.ndims, setup.elementSize,
                                    setup.srcTensor.localShape, setup.dstTensor.localShape, srcDimsBytes,
                                    dstDimsBytes));

  int srcShardDim = -1;
  int dstShardDim = -1;
  int srcShardCount = 1;
  int dstShardCount = 1;
  for (int i = 0; i < MCCL_RESHARD_MESH_NDIMS; i++) {
    if (isShardPlacement(setup.srcTensor.placements[i])) {
      srcShardDim = getShardTensorDim(setup.srcTensor.placements[i]);
      srcShardCount = setup.srcMesh.dims[i];
    }
    if (isShardPlacement(setup.dstTensor.placements[i])) {
      dstShardDim = getShardTensorDim(setup.dstTensor.placements[i]);
      dstShardCount = setup.dstMesh.dims[i];
    }
  }

  *srcBytes = 1;
  *dstBytes = 1;
  for (int d = 0; d < setup.ndims; d++) {
    size_t globalDim = srcDimsBytes[d];
    if (d == srcShardDim) {
      MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(globalDim, (size_t)srcShardCount, &globalDim), worldRank,
                         "mcclM2nGroupEnd: source global size overflow at dim %d", d);
    }
    size_t dstGlobalDim = dstDimsBytes[d];
    if (d == dstShardDim) {
      MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(dstGlobalDim, (size_t)dstShardCount, &dstGlobalDim), worldRank,
                         "mcclM2nGroupEnd: destination global size overflow at dim %d", d);
    }
    MCCL_M2N_CHECK_ARG(globalDim == dstGlobalDim, worldRank,
                       "mcclM2nGroupEnd: source and destination global shapes differ at dim %d", d);
    const size_t srcDim = (d == srcShardDim && srcShardCount > 1) ? globalDim / srcShardCount : globalDim;
    const size_t dstDim = (d == dstShardDim && dstShardCount > 1) ? globalDim / dstShardCount : globalDim;
    MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(*srcBytes, srcDim, srcBytes), worldRank,
                       "mcclM2nGroupEnd: source local byte size overflow at dim %d", d);
    MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(*dstBytes, dstDim, dstBytes), worldRank,
                       "mcclM2nGroupEnd: destination local byte size overflow at dim %d", d);
  }
  return ncclSuccess;
}

struct PackGroupBin {
  std::vector<size_t> entries;
  size_t srcBytes = 0;
  size_t dstBytes = 0;
  size_t areaBytes = 0;
};

static size_t groupOriginalIndex(const size_t* originalIndices, size_t entry) {
  return originalIndices == nullptr ? entry : originalIndices[entry];
}

static ncclResult_t packGroupPairOffset(const size_t* pairBytes, size_t count, int srcShardCount, int dstShardCount,
                                      int srcShard, int dstShard, size_t entry, size_t rxBase, size_t* offset) {
  size_t result = rxBase;
  for (int s = 0; s < srcShard; s++) {
    for (size_t e = 0; e < count; e++) {
      const size_t index = (e * (size_t)srcShardCount + (size_t)s) * (size_t)dstShardCount + (size_t)dstShard;
      MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(result, pairBytes[index], &result), -1,
                         "mcclM2nGroupEnd: packed receive offset overflow");
    }
  }
  for (size_t e = 0; e < entry; e++) {
    const size_t index = (e * (size_t)srcShardCount + (size_t)srcShard) * (size_t)dstShardCount + (size_t)dstShard;
    MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(result, pairBytes[index], &result), -1,
                       "mcclM2nGroupEnd: packed receive offset overflow");
  }
  *offset = result;
  return ncclSuccess;
}

static ncclResult_t reshardCopyPackGroupNormalized(ncclComm_t comm, const ReshardTensorSetup* setups,
                                                         const size_t* entries, const size_t* originalIndices,
                                                         size_t count, cudaStream_t workStream,
                                                         size_t* failedOriginalIndex) {
  *failedOriginalIndex = groupOriginalIndex(originalIndices, entries[0]);
  int worldRank = 0;
  int worldSize = 0;
  MCCL_M2N_CHECK(ncclCommUserRank(comm, &worldRank));
  MCCL_M2N_CHECK(ncclCommCount(comm, &worldSize));

  size_t srcBatchBytes = 0;
  size_t dstBatchBytes = 0;
  for (size_t e = 0; e < count; e++) {
    *failedOriginalIndex = groupOriginalIndex(originalIndices, entries[e]);
    const ReshardTensorSetup& setup = setups[entries[e]];
    size_t srcBytes = 0;
    size_t dstBytes = 0;
    MCCL_M2N_CHECK(packGroupTensorBytes(worldRank, setup, &srcBytes, &dstBytes));
    MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(srcBatchBytes, srcBytes, &srcBatchBytes) &&
                         m2nCheckedAddSize(dstBatchBytes, dstBytes, &dstBatchBytes),
                       worldRank, "mcclM2nGroupEnd: aggregate local byte size overflow at entry %zu", entries[e]);
  }

  const size_t areaBytes = std::max(std::max(srcBatchBytes, dstBatchBytes), kMinPackStagingBytes);
  const int numCtas = pickNumCtas(areaBytes, RESHARD_ALGO_RING);
  const size_t elementsPerChunk = pickElementsPerChunk(areaBytes, RESHARD_ALGO_RING);

  const mcclMesh_t* srcMesh = &setups[entries[0]].srcMesh;
  const bool isSource = reshardRankInMesh(srcMesh, worldRank);
  int ginSignalCount = 0;
  MCCL_M2N_CHECK(computeReshardGinSignalCount(srcMesh, numCtas, worldRank, &ginSignalCount));
  unsigned int mySignalBase = 0;
  if (isSource) {
    MCCL_M2N_CHECK(computeReshardSignalBase(srcMesh, worldRank, numCtas, worldRank, &mySignalBase));
  }

  MCCL_M2N_CHECK(ensurePackStagingBuffer(comm, areaBytes, workStream));
  PackStagingEventGuard stagingEvent;
  stagingEvent.arm(comm, workStream);
  void* staging = getPackStagingBuffer(comm);
  const size_t stagingCapacity = getPackStagingCapacity(comm);

  ncclWindow_t stagingWindow = nullptr;
  MCCL_M2N_CHECK(packGetOrRegisterStagingWindow(comm, staging, stagingCapacity, &stagingWindow));

  ncclDevComm activeDevComm;
  ReshardDevCommUse devCommUse;
  MCCL_M2N_CHECK(reshardGetOrCreateDevComm(comm, numCtas, ginSignalCount, 0, RESHARD_DEVCOMM_BARRIER_HYBRID,
                                           reshardGetGinContextCount(), workStream, &activeDevComm, &devCommUse));
  const int lsaSize = activeDevComm.lsaSize > 0 ? activeDevComm.lsaSize : 0;
  int srcGpusPerDomain = 0;
  int dstGpusPerDomain = 0;
  MCCL_M2N_CHECK(resolveReshardDomainSizes(worldRank, RESHARD_ALGO_RING, lsaSize, lsaSize, &srcGpusPerDomain,
                                           &dstGpusPerDomain));

  size_t planSlots = 0;
  size_t pairSlots = 0;
  MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(count, (size_t)MAX_TARGETS, &planSlots), worldRank,
                     "mcclM2nGroupEnd: target plan count overflow");

  std::unique_ptr<mcclReshardParams> aggregate(new (std::nothrow) mcclReshardParams);
  std::unique_ptr<mcclReshardParams> entryParams(new (std::nothrow) mcclReshardParams);
  std::unique_ptr<mcclReshardTransferPlan[]> targetPlans(
    new (std::nothrow) mcclReshardTransferPlan[planSlots]);
  std::unique_ptr<size_t[]> targetBytes(new (std::nothrow) size_t[planSlots]);
  if (aggregate == nullptr || entryParams == nullptr || targetPlans == nullptr || targetBytes == nullptr) {
    MCCL_M2N_FAIL(ncclSystemError, worldRank, "mcclM2nGroupEnd: failed to allocate host planning storage");
  }

  std::unique_ptr<size_t[]> allWindowOffsets(new (std::nothrow) size_t[(size_t)worldSize]());
  if (allWindowOffsets == nullptr) {
    MCCL_M2N_FAIL(ncclSystemError, worldRank, "mcclM2nGroupEnd: failed to allocate window-offset storage");
  }
  std::unique_ptr<mcclReshardTransferPlan[]> unpackPlans;
  std::unique_ptr<size_t[]> pairBytes;
  int srcShardCount = 0;
  int dstShardCount = 0;

  for (size_t e = 0; e < count; e++) {
    *failedOriginalIndex = groupOriginalIndex(originalIndices, entries[e]);
    const ReshardTensorSetup& setup = setups[entries[e]];
    size_t srcDimsBytes[MCCL_RESHARD_MAX_TENSOR_DIMS] = {0};
    size_t dstDimsBytes[MCCL_RESHARD_MAX_TENSOR_DIMS] = {0};
    MCCL_M2N_CHECK(reshardDimsToBytes(worldRank, "mcclM2nGroupEnd:", setup.ndims, setup.elementSize,
                                      setup.srcTensor.localShape, setup.dstTensor.localShape, srcDimsBytes,
                                      dstDimsBytes));
    MCCL_M2N_CHECK(validateReshardPlanLimits(worldRank, &setup.srcTensor, srcDimsBytes, &setup.dstTensor,
                                             dstDimsBytes, elementsPerChunk, RESHARD_ALGO_RING, dstGpusPerDomain));
    memset(entryParams.get(), 0, sizeof(*entryParams));
    MCCL_M2N_CHECK(prepareReshardParams(worldRank, &setup.srcTensor, srcDimsBytes, &setup.dstTensor, dstDimsBytes,
                                        stagingWindow, elementsPerChunk, numCtas, mySignalBase, srcGpusPerDomain,
                                        dstGpusPerDomain, allWindowOffsets.get(), entryParams.get(),
                                        /*splitStrided=*/false, /*nodeAnchorAtMeshStart=*/false,
                                        /*splitNumInjectionDomains=*/-1, /*splitDomainsPerRep=*/1,
                                        /*publishLocalPeerSources=*/true));

    if (e == 0) {
      *aggregate = *entryParams;
      srcShardCount = aggregate->srcShardCount;
      dstShardCount = aggregate->dstShardCount;
      size_t unpackSlots = 0;
      MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(count, (size_t)srcShardCount, &unpackSlots) &&
                           m2nCheckedMulSize(unpackSlots, (size_t)dstShardCount, &pairSlots),
                         worldRank, "mcclM2nGroupEnd: source plan count overflow");
      unpackPlans.reset(new (std::nothrow) mcclReshardTransferPlan[unpackSlots]);
      pairBytes.reset(new (std::nothrow) size_t[pairSlots]);
      if (unpackPlans == nullptr || pairBytes == nullptr) {
        MCCL_M2N_FAIL(ncclSystemError, worldRank, "mcclM2nGroupEnd: failed to allocate host planning storage");
      }
    } else {
      MCCL_M2N_CHECK_ARG(entryParams->numTargets == aggregate->numTargets &&
                         entryParams->numSources == aggregate->numSources &&
                           entryParams->srcShardCount == srcShardCount && entryParams->dstShardCount == dstShardCount,
                         worldRank, "mcclM2nGroupEnd: entry %zu produced a different peer topology", entries[e]);
      for (int t = 0; t < aggregate->numTargets; t++) {
        MCCL_M2N_CHECK_ARG(entryParams->targets[t].dstWorldRank == aggregate->targets[t].dstWorldRank &&
                             entryParams->targets[t].dstShardIdx == aggregate->targets[t].dstShardIdx,
                           worldRank, "mcclM2nGroupEnd: entry %zu produced a different target order", entries[e]);
      }
      for (int s = 0; s < aggregate->numSources; s++) {
        MCCL_M2N_CHECK_ARG(entryParams->sources[s].srcShardIdx == aggregate->sources[s].srcShardIdx, worldRank,
                           "mcclM2nGroupEnd: entry %zu produced a different source order", entries[e]);
      }
    }

    for (int t = 0; t < aggregate->numTargets; t++) {
      const size_t index = e * (size_t)MAX_TARGETS + (size_t)t;
      targetPlans[index] = entryParams->targets[t].plan;
      MCCL_M2N_CHECK_ARG(packPlanPairBytes(targetPlans[index], &targetBytes[index]), worldRank,
                         "mcclM2nGroupEnd: target byte count overflow at entry %zu", entries[e]);
    }

    for (int s = 0; s < srcShardCount; s++) {
      mcclReshardTransferPlan& plan = unpackPlans[e * (size_t)srcShardCount + (size_t)s];
      memset(&plan, 0, sizeof(plan));
      if (entryParams->isDest) {
        MCCL_M2N_CHECK(computeTransferPlanChecked(entryParams->srcDims, entryParams->srcStrides,
                                                  entryParams->srcShardTensorDim, s, entryParams->dstDims,
                                                  entryParams->dstStrides, entryParams->dstShardTensorDim,
                                                  entryParams->myDstShardIdx, entryParams->ndims,
                                                  entryParams->elementsPerChunk, &plan));
      }
      for (int d = 0; d < dstShardCount; d++) {
        mcclReshardTransferPlan pairPlan;
        MCCL_M2N_CHECK(computeTransferPlanChecked(entryParams->srcDims, entryParams->srcStrides,
                                                  entryParams->srcShardTensorDim, s, entryParams->dstDims,
                                                  entryParams->dstStrides, entryParams->dstShardTensorDim, d,
                                                  entryParams->ndims, entryParams->elementsPerChunk, &pairPlan));
        const size_t index = (e * (size_t)srcShardCount + (size_t)s) * (size_t)dstShardCount + (size_t)d;
        MCCL_M2N_CHECK_ARG(packPlanPairBytes(pairPlan, &pairBytes[index]), worldRank,
                           "mcclM2nGroupEnd: pair byte count overflow at entry %zu", entries[e]);
      }
    }
  }

  aggregate->window = stagingWindow;
  aggregate->myWindowOffset = 0;
  aggregate->ringNextWindowOffset = 0;
  for (int f = 0; f < aggregate->numLocalFollowers; f++) {
    aggregate->localFollowerWindowOffsets[f] = 0;
  }

  size_t txCursor = 0;
  for (int t = 0; t < aggregate->numTargets; t++) {
    size_t total = 0;
    for (size_t e = 0; e < count; e++) {
      MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(total, targetBytes[e * (size_t)MAX_TARGETS + (size_t)t], &total),
                         worldRank, "mcclM2nGroupEnd: target payload overflow");
    }
    /* Lone-leader direct hops repeat the same destination shard on another
     * rank.  The single-tensor path packs that payload once.  Packing it
     * again walks txCursor past the source's local bytes, so this rank
     * returns before launch and every other rank waits in the world barrier. */
    int reuse = -1;
    for (int prev = 0; prev < t; prev++) {
      if (aggregate->targets[prev].dstShardIdx == aggregate->targets[t].dstShardIdx) {
        reuse = prev;
        break;
      }
    }
    if (reuse >= 0) {
      const mcclReshardTargetInfo& primary = aggregate->targets[reuse];
      MCCL_M2N_CHECK_ARG(total == primary.totalBytes, worldRank,
                         "mcclM2nGroupEnd: direct-hop target %d payload %zu differs from shard target %d payload %zu",
                         t, total, reuse, primary.totalBytes);
      mcclReshardTargetInfo& target = aggregate->targets[t];
      target.windowOffset = 0;
      target.isContiguous = true;
      target.totalBytes = primary.totalBytes;
      target.plan.srcBaseOffset = primary.plan.srcBaseOffset;
      target.plan.dstBaseOffset = primary.plan.dstBaseOffset;
      target.plan.totalInnerTransfers = 1;
      continue;
    }
    size_t txEnd = 0;
    MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(txCursor, total, &txEnd) && txEnd <= areaBytes, worldRank,
                       "mcclM2nGroupEnd: source staging range exceeds %zu bytes", areaBytes);
    size_t peerOffset = 0;
    MCCL_M2N_CHECK(packGroupPairOffset(pairBytes.get(), count, srcShardCount, dstShardCount,
                                     aggregate->mySrcShardIdx, aggregate->targets[t].dstShardIdx, 0, /*rxBase=*/0,
                                     &peerOffset));
    size_t peerEnd = 0;
    MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(peerOffset, total, &peerEnd) && peerEnd <= stagingCapacity, worldRank,
                       "mcclM2nGroupEnd: destination staging range exceeds %zu bytes", stagingCapacity);

    size_t entryCursor = txCursor;
    if (aggregate->isSource) {
      for (size_t e = 0; e < count; e++) {
        *failedOriginalIndex = groupOriginalIndex(originalIndices, entries[e]);
        const size_t index = e * (size_t)MAX_TARGETS + (size_t)t;
        if (targetBytes[index] != 0) {
          const mcclReshardTransferPlan& plan = targetPlans[index];
          cudaMemcpy3DParms cp = packBuildCopy((char*)setups[entries[e]].srcTensor.dataPtr + plan.srcBaseOffset,
                                             (char*)staging + entryCursor, plan, plan.outerSrcStrides, nullptr);
          MCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&cp, workStream));
        }
        MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(entryCursor, targetBytes[index], &entryCursor), worldRank,
                           "mcclM2nGroupEnd: source packing offset overflow");
      }
    }

    mcclReshardTargetInfo& target = aggregate->targets[t];
    target.windowOffset = 0;
    target.isContiguous = true;
    target.totalBytes = total;
    target.plan.srcBaseOffset = txCursor;
    target.plan.dstBaseOffset = peerOffset;
    target.plan.totalInnerTransfers = 1;
    txCursor = txEnd;
  }

  if (aggregate->isDest) {
    for (int i = 0; i < aggregate->numSources; i++) {
      mcclReshardSourceInfo& source = aggregate->sources[i];
      size_t total = 0;
      for (size_t e = 0; e < count; e++) {
        const size_t index = (e * (size_t)srcShardCount + (size_t)source.srcShardIdx) *
                               (size_t)dstShardCount +
                             (size_t)aggregate->myDstShardIdx;
        MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(total, pairBytes[index], &total), worldRank,
                           "mcclM2nGroupEnd: source payload overflow");
      }
      size_t offset = 0;
      MCCL_M2N_CHECK(packGroupPairOffset(pairBytes.get(), count, srcShardCount, dstShardCount, source.srcShardIdx,
                                       aggregate->myDstShardIdx, 0, /*rxBase=*/0, &offset));
      source.isContiguous = true;
      source.totalBytes = total;
      source.plan.dstBaseOffset = offset;
      source.plan.totalInnerTransfers = 1;
    }
  }

  RESHARD_INFO(worldRank,
               "mcclM2nGroupEnd: count=%zu numTargets=%d numSources=%d numCtas=%d areaBytes=%zu staging=%p",
               count, aggregate->numTargets, aggregate->numSources, numCtas, areaBytes, staging);

  reshardKernelUserWindow<<<numCtas, DEFAULT_KERNEL_MAX_NTHREADS, 0, workStream>>>(*aggregate, activeDevComm);
  cudaError_t launchError = cudaGetLastError();
  if (launchError != cudaSuccess) {
    MCCL_M2N_FAIL(ncclSystemError, worldRank, "mcclM2nGroupEnd kernel launch failed: %s [numCtas=%d]",
                  cudaGetErrorString(launchError), numCtas);
  }
  if (aggregate->isDest) {
    for (int s = 0; s < srcShardCount; s++) {
      for (size_t e = 0; e < count; e++) {
        *failedOriginalIndex = groupOriginalIndex(originalIndices, entries[e]);
        const size_t pairIndex = (e * (size_t)srcShardCount + (size_t)s) * (size_t)dstShardCount +
                                 (size_t)aggregate->myDstShardIdx;
        if (pairBytes[pairIndex] == 0) {
          continue;
        }
        const mcclReshardTransferPlan& plan = unpackPlans[e * (size_t)srcShardCount + (size_t)s];
        size_t offset = 0;
        MCCL_M2N_CHECK(packGroupPairOffset(pairBytes.get(), count, srcShardCount, dstShardCount, s,
                                         aggregate->myDstShardIdx, e, /*rxBase=*/0, &offset));
        size_t end = 0;
        MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(offset, pairBytes[pairIndex], &end) && end <= stagingCapacity, worldRank,
                           "mcclM2nGroupEnd: unpack range exceeds %zu bytes", stagingCapacity);
        cudaMemcpy3DParms cp =
          packBuildCopy((char*)staging + offset,
                      (char*)setups[entries[e]].dstTensor.dataPtr + plan.dstBaseOffset, plan, nullptr,
                      plan.outerDstStrides);
        MCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&cp, workStream));
      }
    }
  }

  MCCL_M2N_CHECK(reshardRecordDevCommUse(&devCommUse, workStream));
  MCCL_M2N_CHECK(stagingEvent.record());
  return ncclSuccess;
}

ncclResult_t reshardTryExecuteStagingGroup(mcclM2nHandle_t handle, ncclComm_t comm,
                                           const mcclDistTensor_t* srcs, const mcclDistTensor_t* dsts,
                                           const size_t* originalIndices, size_t count, cudaStream_t stream,
                                           bool* handled, size_t* failedOriginalIndex) {
  *handled = false;
  if (count < 2 || count > kM2nGroupMaxFusionEntries ||
      reshardGetCopyAlgorithm() != RESHARD_COPY_ALGO_PACK) {
    return ncclSuccess;
  }
  *failedOriginalIndex = groupOriginalIndex(originalIndices, 0);

  M2nApiLock apiLock;
  m2nClearLastError();
  MCCL_M2N_CHECK_ARG(comm != nullptr, -1, "mcclM2nGroupEnd: comm must be non-null");
  MCCL_M2N_CHECK_ARG(srcs != nullptr && dsts != nullptr, -1,
                     "mcclM2nGroupEnd: srcs and dsts must both be non-null");

  std::unique_ptr<ReshardTensorSetup[]> setups(new (std::nothrow) ReshardTensorSetup[count]);
  if (setups == nullptr) {
    MCCL_M2N_FAIL(ncclSystemError, -1, "mcclM2nGroupEnd: failed to allocate descriptor storage");
  }
  for (size_t e = 0; e < count; e++) {
    *failedOriginalIndex = groupOriginalIndex(originalIndices, e);
    MCCL_M2N_CHECK(reshardPrepareTensorSetup("mcclM2nGroupEnd", &srcs[e], &dsts[e], &setups[e]));
  }

  std::shared_ptr<mcclM2nHandleState> handleState;
  MCCL_M2N_CHECK(acquireM2nHandle(handle, &handleState));
  /* Grouped execution bypasses mcclReshard; ready the parent before metadata. */
  {
    M2nApiUnlock apiUnlock;
    MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  }
  int parentCommSize = 0;
  MCCL_M2N_CHECK(ncclCommCount(comm, &parentCommSize));
  reshardResolveAdaptiveScaleConfig(parentCommSize, /*splitCapable=*/false);
  if (reshardGetSplitCommEnabled()) {
    return ncclSuccess;
  }

  int worldRank = 0;
  int worldSize = 0;
  MCCL_M2N_CHECK(ncclCommUserRank(comm, &worldRank));
  MCCL_M2N_CHECK(ncclCommCount(comm, &worldSize));
  for (size_t e = 0; e < count; e++) {
    *failedOriginalIndex = groupOriginalIndex(originalIndices, e);
    MCCL_M2N_CHECK(validateReshardMeshBounds(&setups[e].srcMesh, &setups[e].dstMesh, worldSize, worldRank));
    MCCL_M2N_CHECK(
      reshardValidateActiveBuffers("mcclM2nGroupEnd", worldRank, &setups[e].srcTensor, &setups[e].dstTensor));
  }

  int currentCudaDev = 0;
  ncclCommProperties commProps = NCCL_COMM_PROPERTIES_INITIALIZER;
  ncclResult_t propsResult = ncclSuccess;
  MCCL_M2N_CHECK(reshardMatchCommCudaDevice(comm, &currentCudaDev, &commProps, &propsResult));
  ncclResult_t captureResult = reshardRejectGraphCapture("mcclReshard", stream);
  if (captureResult == ncclInvalidUsage) {
    return ncclSuccess;
  }
  MCCL_M2N_CHECK(captureResult);

  std::unique_ptr<size_t[]> srcEntryBytes(new (std::nothrow) size_t[count]);
  std::unique_ptr<size_t[]> dstEntryBytes(new (std::nothrow) size_t[count]);
  if (srcEntryBytes == nullptr || dstEntryBytes == nullptr) {
    MCCL_M2N_FAIL(ncclSystemError, worldRank, "mcclM2nGroupEnd: failed to allocate bin sizing storage");
  }
  size_t largestSingleArea = 0;
  for (size_t e = 0; e < count; e++) {
    *failedOriginalIndex = groupOriginalIndex(originalIndices, e);
    MCCL_M2N_CHECK(packGroupTensorBytes(worldRank, setups[e], &srcEntryBytes[e], &dstEntryBytes[e]));
    largestSingleArea =
      std::max(largestSingleArea, std::max(std::max(srcEntryBytes[e], dstEntryBytes[e]), (size_t)2048));
  }

  struct GroupBufferRange {
    uintptr_t begin;
    uintptr_t end;
    size_t entry;
  };
  std::vector<GroupBufferRange> ranges;
  try {
    ranges.reserve(count * 2);
    for (size_t e = 0; e < count; e++) {
      *failedOriginalIndex = groupOriginalIndex(originalIndices, e);
      if (setups[e].srcTensor.dataPtr != nullptr && srcEntryBytes[e] > 0) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(setups[e].srcTensor.dataPtr);
        size_t end = 0;
        MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(begin, srcEntryBytes[e], &end), worldRank,
                           "mcclM2nGroupEnd: source range overflow at entry %zu",
                           groupOriginalIndex(originalIndices, e));
        ranges.push_back({begin, end, groupOriginalIndex(originalIndices, e)});
      }
      if (setups[e].dstTensor.dataPtr != nullptr && dstEntryBytes[e] > 0) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(setups[e].dstTensor.dataPtr);
        size_t end = 0;
        MCCL_M2N_CHECK_ARG(m2nCheckedAddSize(begin, dstEntryBytes[e], &end), worldRank,
                           "mcclM2nGroupEnd: destination range overflow at entry %zu",
                           groupOriginalIndex(originalIndices, e));
        ranges.push_back({begin, end, groupOriginalIndex(originalIndices, e)});
      }
    }
    std::sort(ranges.begin(), ranges.end(), [](const GroupBufferRange& a, const GroupBufferRange& b) {
      return a.begin < b.begin;
    });
    for (size_t i = 0; i < ranges.size(); i++) {
      for (size_t j = i + 1; j < ranges.size() && ranges[j].begin < ranges[i].end; j++) {
        const size_t firstEntry = std::min(ranges[i].entry, ranges[j].entry);
        const size_t secondEntry = std::max(ranges[i].entry, ranges[j].entry);
        *failedOriginalIndex = secondEntry;
        MCCL_M2N_CHECK_ARG(ranges[i].entry == ranges[j].entry, worldRank,
                           "mcclM2nGroupEnd: grouped entries %zu and %zu have overlapping buffers",
                           firstEntry, secondEntry);
      }
    }
  } catch (const std::bad_alloc&) {
    MCCL_M2N_FAIL(ncclSystemError, worldRank, "mcclM2nGroupEnd: failed to allocate overlap validation storage");
  }

  size_t stagingBudget = gReshardStagingBuckets[gReshardStagingBucketCount - 1].size;
  for (int i = 0; i < gReshardStagingBucketCount; i++) {
    if (gReshardStagingBuckets[i].size >= largestSingleArea) {
      stagingBudget = gReshardStagingBuckets[i].size;
      break;
    }
  }

  std::vector<PackGroupBin> bins;
  try {
    for (size_t e = 0; e < count; e++) {
      *failedOriginalIndex = groupOriginalIndex(originalIndices, e);
      bool added = false;
      for (PackGroupBin& bin : bins) {
        if (!packGroupSameTopology(setups[bin.entries.front()], setups[e])) {
          continue;
        }
        size_t srcBytes = 0;
        size_t dstBytes = 0;
        if (!m2nCheckedAddSize(bin.srcBytes, srcEntryBytes[e], &srcBytes) ||
            !m2nCheckedAddSize(bin.dstBytes, dstEntryBytes[e], &dstBytes) ||
            std::max(std::max(srcBytes, dstBytes), kMinPackStagingBytes) > stagingBudget) {
          continue;
        }
        bin.entries.push_back(e);
        bin.srcBytes = srcBytes;
        bin.dstBytes = dstBytes;
        bin.areaBytes = std::max(std::max(srcBytes, dstBytes), kMinPackStagingBytes);
        added = true;
        break;
      }
      if (!added) {
        PackGroupBin bin;
        bin.entries.push_back(e);
        bin.srcBytes = srcEntryBytes[e];
        bin.dstBytes = dstEntryBytes[e];
        bin.areaBytes = std::max(std::max(bin.srcBytes, bin.dstBytes), kMinPackStagingBytes);
        bins.push_back(std::move(bin));
      }
    }
    std::stable_sort(bins.begin(), bins.end(),
                     [](const PackGroupBin& a, const PackGroupBin& b) { return a.areaBytes > b.areaBytes; });
  } catch (const std::bad_alloc&) {
    MCCL_M2N_FAIL(ncclSystemError, worldRank, "mcclM2nGroupEnd: failed to allocate fusion bins");
  }

  ReshardWorkStream work{};
  MCCL_M2N_CHECK(reshardSetupWorkStream(comm, stream, currentCudaDev, propsResult, &commProps, &work));
  ReshardWorkStreamCompletion workCompletion(stream, &work);
  size_t fusedBins = 0;
  size_t maxBinEntries = 0;
  for (const PackGroupBin& bin : bins) {
    *failedOriginalIndex = groupOriginalIndex(originalIndices, bin.entries.front());
    maxBinEntries = std::max(maxBinEntries, bin.entries.size());
    if (bin.entries.size() == 1) {
      const ReshardTensorSetup& setup = setups[bin.entries.front()];
      MCCL_M2N_CHECK(
        reshardCopyPackNormalized(comm, &setup.srcTensor, &setup.dstTensor, work.stream));
      continue;
    }
    MCCL_M2N_CHECK(reshardCopyPackGroupNormalized(comm, setups.get(), bin.entries.data(), originalIndices,
                                                        bin.entries.size(), work.stream, failedOriginalIndex));
    fusedBins++;
#ifdef MCCL_M2N_TESTING
    gFusedSubmissionCount++;
#endif
  }
  RESHARD_INFO(worldRank, "mcclM2nGroupEnd: entries=%zu bins=%zu fusedBins=%zu maxBinEntries=%zu budget=%zu", count,
               bins.size(), fusedBins, maxBinEntries, stagingBudget);
  *handled = true;
  return workCompletion.complete();
}
