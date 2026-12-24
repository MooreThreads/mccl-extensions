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

#include "reshard_call_setup.h"

#include <limits>

static ncclResult_t validateDescriptorHeader(const char* apiName, const char* fieldName, size_t size,
                                             unsigned int version, size_t expectedSize) {
  MCCL_M2N_CHECK_ARG(size >= expectedSize, -1, "%s: %s descriptor size %zu is smaller than required size %zu", apiName,
                     fieldName, size, expectedSize);
  MCCL_M2N_CHECK_ARG(version == MCCL_M2N_API_VERSION, -1,
                     "%s: %s descriptor ABI version %u does not match library version %u", apiName, fieldName, version,
                     MCCL_M2N_API_VERSION);
  return ncclSuccess;
}

static ncclResult_t reshardCopyPublicTensor(const char* apiName, const char* fieldName, const mcclDistTensor_t* input,
                                            size_t* localShape, mcclMesh_t* mesh, int* meshDims,
                                            mcclDistTensor_t* tensor, int* placements) {
  MCCL_M2N_CHECK(validateDescriptorHeader(apiName, fieldName, input->size, input->version, sizeof(mcclDistTensor_t)));
  MCCL_M2N_CHECK_ARG(input->ndims >= 1 && input->ndims <= MCCL_RESHARD_MAX_TENSOR_DIMS, -1,
                     "%s: %s->ndims (%d) must be in [1, %d]", apiName, fieldName, input->ndims,
                     MCCL_RESHARD_MAX_TENSOR_DIMS);
  MCCL_M2N_CHECK_ARG(input->localShape != nullptr, -1, "%s: %s->localShape must be non-null", apiName, fieldName);
  MCCL_M2N_CHECK_ARG(input->mesh != nullptr, -1, "%s: %s->mesh must be non-null on every rank", apiName, fieldName);
  MCCL_M2N_CHECK(validateDescriptorHeader(apiName, "mesh", input->mesh->size, input->mesh->version,
                                          sizeof(mcclMesh_t)));
  MCCL_M2N_CHECK_ARG(input->mesh->ndims >= 1 && input->mesh->ndims <= MCCL_RESHARD_MAX_MESH_DIMS, -1,
                     "%s: %s->mesh->ndims (%d) must be in [1, %d]", apiName, fieldName, input->mesh->ndims,
                     MCCL_RESHARD_MAX_MESH_DIMS);
  MCCL_M2N_CHECK_ARG(input->mesh->dims != nullptr, -1, "%s: %s->mesh->dims must be non-null", apiName, fieldName);
  MCCL_M2N_CHECK_ARG(input->placements != nullptr, -1, "%s: %s->placements must be non-null", apiName, fieldName);

  *mesh = *input->mesh;
  mesh->ndims = MCCL_RESHARD_MAX_MESH_DIMS;
  mesh->dims = meshDims;
  for (int d = 0; d < MCCL_RESHARD_MAX_MESH_DIMS; d++) {
    meshDims[d] = (d < input->mesh->ndims) ? input->mesh->dims[d] : 1;
    placements[d] = (d < input->mesh->ndims) ? input->placements[d] : MCCL_RESHARD_REPLICATE;
  }

  *tensor = *input;
  for (int d = 0; d < input->ndims; d++) {
    localShape[d] = input->localShape[d];
  }
  tensor->localShape = localShape;
  tensor->mesh = mesh;
  tensor->placements = placements;
  return ncclSuccess;
}

static ncclResult_t reshardFixFullyReplicated(mcclMesh_t* mesh, int* placements) {
  if (placements[0] == MCCL_RESHARD_REPLICATE && placements[1] == MCCL_RESHARD_REPLICATE) {
    ReshardMeshInterval interval{};
    MCCL_M2N_CHECK(computeReshardMeshInterval(mesh, -1, &interval));
    mesh->dims[0] = interval.size;
    mesh->dims[1] = 1;
    placements[1] = MCCL_RESHARD_SHARD(0);
  }
  return ncclSuccess;
}

ncclResult_t reshardPrepareTensorSetup(const char* apiName, const mcclDistTensor_t* src, const mcclDistTensor_t* dst,
                                       ReshardTensorSetup* setup) {
  MCCL_M2N_CHECK_ARG(src != nullptr && dst != nullptr && setup != nullptr, -1,
                     "%s: src, dst, and setup must be non-null", apiName);
  MCCL_M2N_CHECK(reshardCopyPublicTensor(apiName, "src", src, setup->srcLocalShape, &setup->srcMesh, setup->srcMeshDims,
                                         &setup->srcTensor, setup->srcPlacements));
  MCCL_M2N_CHECK(reshardCopyPublicTensor(apiName, "dst", dst, setup->dstLocalShape, &setup->dstMesh, setup->dstMeshDims,
                                         &setup->dstTensor, setup->dstPlacements));
  MCCL_M2N_CHECK(validateReshardMeshDims(&setup->srcMesh, &setup->dstMesh));
  MCCL_M2N_CHECK_ARG(setup->srcTensor.ndims == setup->dstTensor.ndims, -1,
                     "%s: src->ndims (%d) and dst->ndims (%d) must match", apiName, setup->srcTensor.ndims,
                     setup->dstTensor.ndims);
  MCCL_M2N_CHECK_ARG(setup->srcTensor.dtype == setup->dstTensor.dtype, -1,
                     "%s: src->dtype (%d) and dst->dtype (%d) must match", apiName, (int)setup->srcTensor.dtype,
                     (int)setup->dstTensor.dtype);
  setup->ndims = setup->srcTensor.ndims;
  setup->elementSize = getNcclDtSize(setup->srcTensor.dtype);
  MCCL_M2N_CHECK_ARG(setup->elementSize != 0, -1, "%s: unsupported data type %d", apiName, (int)src->dtype);

  MCCL_M2N_CHECK(reshardFixFullyReplicated(&setup->srcMesh, setup->srcPlacements));
  MCCL_M2N_CHECK(reshardFixFullyReplicated(&setup->dstMesh, setup->dstPlacements));
  MCCL_M2N_CHECK(validateReshardPlacement(&setup->srcTensor, apiName, "src"));
  MCCL_M2N_CHECK(validateReshardPlacement(&setup->dstTensor, apiName, "dst"));
  return ncclSuccess;
}

ncclResult_t reshardValidateActiveBuffers(const char* apiName, int worldRank, const mcclDistTensor_t* src,
                                          const mcclDistTensor_t* dst) {
  MCCL_M2N_CHECK_ARG(src != nullptr && dst != nullptr && src->mesh != nullptr && dst->mesh != nullptr, worldRank,
                     "%s: tensor descriptors and meshes must be non-null", apiName);
  MCCL_M2N_CHECK_ARG(!reshardRankInMesh(src->mesh, worldRank) || src->dataPtr != nullptr, worldRank,
                     "%s: src->dataPtr must be non-null on active source rank %d", apiName, worldRank);
  MCCL_M2N_CHECK_ARG(!reshardRankInMesh(dst->mesh, worldRank) || dst->dataPtr != nullptr, worldRank,
                     "%s: dst->dataPtr must be non-null on active destination rank %d", apiName, worldRank);
  return ncclSuccess;
}

ncclResult_t reshardComputeLocalBytes(int logRank, const char* apiPrefix, const char* side, const void* buffer,
                                      const size_t* dims, int ndims, size_t elementSize, size_t* bytes) {
  *bytes = 0;
  if (buffer == nullptr) {
    return ncclSuccess;
  }
  size_t total = elementSize;
  for (int d = 0; d < ndims; d++) {
    MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(total, dims[d], &total), logRank,
                       "%s %s local byte size overflow at dim %d: current=%zu dim=%zu", apiPrefix, side, d, total,
                       dims[d]);
  }
  *bytes = total;
  return ncclSuccess;
}

ncclResult_t reshardComputeStagingGinCounts(int logRank, int numCtas, size_t maxPeers, int* signalCount,
                                            int* counterCount) {
  MCCL_M2N_CHECK_ARG(signalCount != nullptr && counterCount != nullptr, logRank,
                     "reshard: staging GIN count outputs must be non-null");
  MCCL_M2N_CHECK_ARG(numCtas > 0 && maxPeers > 0, logRank,
                     "reshard: staging GIN counts require positive numCtas and maxPeers (numCtas=%d, maxPeers=%zu)",
                     numCtas, maxPeers);

  size_t counters = 0;
  MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(static_cast<size_t>(numCtas), maxPeers, &counters) &&
                       counters <= static_cast<size_t>(std::numeric_limits<int>::max()),
                     logRank, "reshard: staging GIN counter count overflows NCCL int field (numCtas=%d, maxPeers=%zu)",
                     numCtas, maxPeers);
  size_t signals = 0;
  MCCL_M2N_CHECK_ARG(m2nCheckedMulSize(counters, static_cast<size_t>(2), &signals) &&
                       signals <= static_cast<size_t>(std::numeric_limits<int>::max()),
                     logRank, "reshard: staging GIN signal count overflows NCCL int field (numCtas=%d, maxPeers=%zu)",
                     numCtas, maxPeers);

  *signalCount = static_cast<int>(signals);
  *counterCount = static_cast<int>(counters);
  return ncclSuccess;
}

/* One GPU per node makes the ring stay on a single NIC rail, so MCCL
 * advertises RAIL and rejects FULL with invalid argument. ginType is set
 * only when FULL is available; railedGinType stays set for RAIL. Device puts
 * already divide a world rank by lsaSize when the DevComm is railed. */
static int reshardResolveGinConnection(ncclComm_t comm, int requested) {
  if (requested != NCCL_GIN_CONNECTION_FULL) return requested;
  ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
  ncclResult_t query = ncclSuccess;
  {
    M2nApiUnlock apiUnlock;
    query = ncclCommQueryProperties(comm, &props);
  }
  if (query != ncclSuccess) return requested;
  if (props.ginType != MCCL_GIN_TYPE_NONE) return NCCL_GIN_CONNECTION_FULL;
  if (props.railedGinType != MCCL_GIN_TYPE_NONE) return NCCL_GIN_CONNECTION_RAIL;
  return requested;
}

ncclResult_t reshardGetOrCreateDevCommWithRequirements(ncclComm_t comm, int barrierCount, int ginSignalCount,
                                                       int ginCounterCount, ReshardDevCommBarrierKind barrierKind,
                                                       int ginContextCount, int ginConnectionType, cudaStream_t stream,
                                                       ncclDevComm* activeDevComm, ReshardDevCommUse* use) {
  MCCL_M2N_CHECK_ARG(activeDevComm != nullptr && use != nullptr, -1,
                     "reshardGetOrCreateDevComm: output DevComm and use token must be non-null");
  const int resolvedGinConnection = reshardResolveGinConnection(comm, ginConnectionType);
  cudaEvent_t completionEvent = nullptr;
  std::shared_ptr<ReshardDevCommUseState> useState;
  const int effectiveGinContextCount = (ginContextCount > 0) ? ginContextCount : reshardGetGinContextCount();
  const ReshardDevCommCacheKey key = {
    comm, barrierCount, ginSignalCount, ginCounterCount, effectiveGinContextCount, resolvedGinConnection, barrierKind
  };
  ncclDevComm* devComm = findCachedDevComm(key, &completionEvent, &useState);
  if (devComm != nullptr) {
    *activeDevComm = *devComm;
    return reshardPrepareDevCommUse(completionEvent, useState, stream, use);
  }
  if (resolvedGinConnection != ginConnectionType) {
    RESHARD_INFO(-1, "DevComm GIN connection uses RAIL; this communicator does not support FULL");
  }
  ncclDevComm localDevComm = {};
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  if (barrierKind == RESHARD_DEVCOMM_BARRIER_WORLD) {
    reqs.worldGinBarrierCount = barrierCount;
  } else if (barrierKind == RESHARD_DEVCOMM_BARRIER_HYBRID) {
    reqs.barrierCount = barrierCount;
  }
  reqs.ginSignalCount = ginSignalCount;
  reqs.ginCounterCount = ginCounterCount;
  reqs.ginConnectionType = (decltype(reqs.ginConnectionType))resolvedGinConnection;
  reqs.ginContextCount = effectiveGinContextCount;

  {
    M2nApiUnlock apiUnlock;
    MCCL_M2N_CHECK(ncclDevCommCreate(comm, &reqs, &localDevComm));
    MCCL_M2N_CHECK(m2nWaitCommReady(comm));
  }
  ncclResult_t cacheResult = cacheDevComm(key, &localDevComm);
  if (cacheResult != ncclSuccess) {
    {
      M2nApiUnlock apiUnlock;
      MCCL_M2N_CHECK_WARN(ncclDevCommDestroy(comm, &localDevComm));
    }
    return cacheResult;
  }
  devComm = findCachedDevComm(key, &completionEvent, &useState);
  MCCL_M2N_CHECK_ARG(devComm != nullptr, -1, "reshardGetOrCreateDevComm: newly cached DevComm was not found");
  *activeDevComm = *devComm;
  return reshardPrepareDevCommUse(completionEvent, useState, stream, use);
}

ncclResult_t reshardGetOrCreateDevComm(ncclComm_t comm, int numCtas, int ginSignalCount, int ginCounterCount,
                                       ReshardDevCommBarrierKind barrierKind, int ginContextCount, cudaStream_t stream,
                                       ncclDevComm* activeDevComm, ReshardDevCommUse* use) {
  return reshardGetOrCreateDevCommWithRequirements(comm, numCtas, ginSignalCount, ginCounterCount, barrierKind,
                                                   ginContextCount, NCCL_GIN_CONNECTION_FULL, stream, activeDevComm,
                                                   use);
}
