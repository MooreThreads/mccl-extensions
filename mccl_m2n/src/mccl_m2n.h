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
 * MCCL M2N — Public C API (reshard release)
 *
 * This header exposes the complete public API for the MCCL M2N library.
 *
 * Callers include this one header; internal implementation details are
 * in src/reshard_*.h (not installed).
 ************************************************************************/

#ifndef MCCL_M2N_H_
#define MCCL_M2N_H_

#include <limits.h>
#include <stddef.h>

#include <musa_runtime_api.h>
#include <mccl.h>

// Library release version. These are the single source of truth for the
// version this library ships as. Distinct from MCCL_M2N_API_VERSION below,
// which guards the public struct ABI and moves only when that layout changes.
#define MCCL_M2N_MAJOR 0
#define MCCL_M2N_MINOR 2
#define MCCL_M2N_PATCH 0

// Packed version code: MAJOR*10000 + MINOR*100 + PATCH. Mirrors MCCL_VERSION_CODE.
#define MCCL_M2N_VERSION_CODE (MCCL_M2N_MAJOR * 10000 + MCCL_M2N_MINOR * 100 + MCCL_M2N_PATCH)

/** MCCL M2N public struct ABI version. Not the library release version. */
#define MCCL_M2N_API_VERSION 2u

/** Requires a matching MCCL package with the Device APIs used by this build. */

#if defined(__GNUC__) || defined(__clang__)
#define MCCL_M2N_API __attribute__((visibility("default")))
#else
#define MCCL_M2N_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ======================================================================
 * Mesh Specification
 * ====================================================================*/

/** Maximum mesh rank accepted by this implementation. The public descriptors
 * use pointer-backed arrays so this implementation limit can grow without
 * another struct-layout change. */
#define MCCL_RESHARD_MAX_MESH_DIMS 2

/** Compatibility alias for code that used the former fixed array extent. */
#define MCCL_RESHARD_MESH_NDIMS MCCL_RESHARD_MAX_MESH_DIMS

/**
 * N-D mesh descriptor for one side of a reshard — pure topology, no
 * tensor placement.  Analogous to PyTorch DTensor's `DeviceMesh` or
 * JAX's `Mesh` (the per-tensor placement spec lives on the distributed
 * tensor, see mcclDistTensor_t::placements[]).  The mesh owns ranks
 * [startRank, startRank + product(dims[0..ndims))).
 *
 * dims is borrowed host memory. It must remain valid until the reshard call
 * returns. Grouped calls copy it while the entry is recorded, so it need not
 * remain valid until mcclM2nGroupEnd().
 */
typedef struct mcclMesh_v2 {
  /** Struct size; initialized by MCCL_M2N_MESH_INITIALIZER. */
  size_t size;
  /** MCCL M2N public struct ABI version. */
  unsigned int version;
  /** Number of active entries in dims (currently 1 or 2). */
  int ndims;
  /** Caller-owned positive mesh dimensions; host array of length ndims. */
  int* dims;
  /** First world rank in this side's contiguous rank interval.  Must be
   * non-negative, and the interval end must not exceed the communicator. */
  int startRank;
} mcclMesh_t;

/** Static initializer for a caller-owned mesh descriptor. */
#define MCCL_M2N_MESH_INITIALIZER \
  {                               \
    sizeof(mcclMesh_t),           \
    MCCL_M2N_API_VERSION,         \
    0,                            \
    NULL,                         \
    0,                            \
  }

/** Placement helper for replicated mcclDistTensor_t::placements[] entries. */
#define MCCL_RESHARD_REPLICATE (-1)

/** Placement helper for sharded mcclDistTensor_t::placements[] entries. */
#define MCCL_RESHARD_SHARD(td) (td)

/* ======================================================================
 * Distributed Tensor Descriptor
 * ====================================================================*/

/** Maximum tensor rank handled by mcclReshardWithWindow and mcclReshard. */
#define MCCL_RESHARD_MAX_TENSOR_DIMS 3

/**
 * Distributed tensor descriptor — the per-rank tile + the topology +
 * the placement of the global tensor over the mesh.  Modeled after
 * PyTorch DTensor's (local_tensor, DeviceMesh, placements) and JAX's
 * (jax.Array, NamedSharding(mesh, spec)) — the mesh is topology only;
 * placements[] describes how the global tensor maps onto mesh axes.
 */
typedef struct mcclDistTensor_v2 {
  /** Struct size; initialized by MCCL_M2N_DIST_TENSOR_INITIALIZER. */
  size_t size;
  /** MCCL M2N public struct ABI version. */
  unsigned int version;
  /** Local buffer for this rank.  Must be non-NULL when this rank belongs to
   * this side's mesh; may be NULL when it does not participate as this side. */
  void* dataPtr;
  /** Per-axis element count on this rank. This is borrowed host memory with
   * `ndims` entries. Inactive ranks must still provide the side's local shape
   * metadata so every rank derives identical transfer geometry. */
  size_t* localShape;
  /** Number of tensor dimensions (1, 2, or 3). */
  int ndims;
  /** Element data type.  Supported: mcclInt8, mcclUint8, mcclFloat8e4m3,
   * mcclFloat8e5m2, mcclFloat16, mcclBfloat16, mcclInt32, mcclUint32,
   * mcclFloat32, mcclInt64, mcclUint64, mcclFloat64. */
  mcclDataType_t dtype;
  /** Caller-owned mesh descriptor — topology only.  Required on every rank,
   * including ranks where dataPtr is NULL: the library uses both meshes
   * everywhere to compute who-talks-to-whom. */
  const mcclMesh_t* mesh;
  /** Per-mesh-axis tensor placements; required on every rank. This is
   * borrowed host memory with mesh->ndims entries and the same lifetime as
   * mesh->dims.
   * placements[i] is one of:
   *     MCCL_RESHARD_REPLICATE   Axis replicates the tensor slice.
   *     MCCL_RESHARD_SHARD(d)    Axis shards tensor dimension d.
   * A sharded layout must have exactly one SHARD axis.  A fully replicated
   * layout uses REPLICATE on every active axis. */
  int* placements;
} mcclDistTensor_t;

/** Static initializer for a caller-owned distributed-tensor descriptor. */
#define MCCL_M2N_DIST_TENSOR_INITIALIZER \
  {                                      \
    sizeof(mcclDistTensor_t),            \
    MCCL_M2N_API_VERSION,                \
    NULL,                                \
    NULL,                                \
    0,                                   \
    (mcclDataType_t)0,                   \
    NULL,                                \
    NULL,                                \
  }

/* ======================================================================
 * Library Configuration
 * ====================================================================*/

/** Sentinel for config fields left at the library default. */
#define MCCL_M2N_CONFIG_UNDEF_INT INT_MIN

/** ABI guard value set by MCCL_M2N_CONFIG_INITIALIZER. */
#define MCCL_M2N_API_MAGIC 0x4d324e32u /* 'M2N2' */

/**
 * Modeled after mcclConfig_t.  Callers fill an mcclM2nConfig_t with
 * MCCL_M2N_CONFIG_INITIALIZER, optionally override fields, and pass
 * a pointer to mcclM2nInit() along with an output handle pointer.  The handle
 * stores a copy of the config for future API growth.  Process-global runtime
 * state is resolved on the first init call in an init/finalize epoch; runtime
 * env vars have highest precedence, so MCCL_RESHARD_NUM_CTAS can override
 * config.maxCta.  Passing NULL config is equivalent to passing an
 * all-default-initialized config.  Fields left at
 * MCCL_M2N_CONFIG_UNDEF_INT keep the library default.
 */
typedef struct mcclM2nConfig_v2 {
  /** Struct size; initialized by MCCL_M2N_CONFIG_INITIALIZER. */
  size_t size;
  /** ABI guard; initialized by MCCL_M2N_CONFIG_INITIALIZER. */
  unsigned int magic;
  /** MCCL M2N API version used by this config. */
  unsigned int version;
  /** Max number of CTAs used by reshard kernel. */
  int maxCta;
} mcclM2nConfig_t;

/** Static initializer for mcclM2nConfig_t. */
#define MCCL_M2N_CONFIG_INITIALIZER \
  {                                 \
    sizeof(mcclM2nConfig_t),        \
    MCCL_M2N_API_MAGIC,             \
    MCCL_M2N_API_VERSION,           \
    MCCL_M2N_CONFIG_UNDEF_INT,      \
  }

/* ======================================================================
 * Library Lifecycle
 * ====================================================================*/

/** Opaque handle returned by mcclM2nInit and passed to MCCL M2N calls. */
typedef struct mcclM2nHandle* mcclM2nHandle_t;

/**
 * Initialize MCCL M2N and return an explicit handle.
 *
 * The handle records the caller's configuration (or defaults when `config` is
 * NULL) and serves as the runtime context for subsequent MCCL M2N calls.
 * Implementation-owned runtime state, including environment-derived settings
 * and internal caches, is initialized once on the first successful init call in
 * an init/finalize epoch and released when the last handle is finalized.  Later
 * handles in the same epoch keep their own config copy but do not reconfigure
 * the shared runtime state.  Environment variables may override matching
 * configuration fields at runtime.
 *
 * @param[out] handle Pointer that receives the newly initialized handle.  Must
 *                    be non-NULL.  The output slot is set to NULL before any
 *                    work is performed and receives a valid handle on success.
 * @param[in] config  Optional configuration.  NULL means all defaults.
 *
 * @return mcclSuccess on success, mcclInvalidArgument for a NULL output pointer
 *         or malformed config, and mcclSystemError if the handle allocation
 *         fails.
 */
MCCL_M2N_API mcclResult_t mcclM2nInit(mcclM2nHandle_t* handle, const mcclM2nConfig_t* config);

/**
 * Finalize a handle returned by mcclM2nInit.
 *
 * Passing NULL finalizes the internal default handle used by reshard calls that
 * receive a NULL handle.  Repeated NULL finalization is allowed.  A non-NULL
 * handle must not be reused after this call returns; finalizing an unknown or
 * already-finalized non-NULL handle returns mcclInvalidArgument.  Internal
 * process-global caches and temporary PACK staging buffers are released when the
 * last active handle is finalized.  Caller-owned comms, windows, streams, and
 * buffers are not destroyed.  Reshard calls enqueue asynchronous MUSA work;
 * this function does not synchronize caller streams.  Before finalizing a
 * handle, callers must complete all M2N work submitted with that handle.  Before
 * finalizing the last explicit or default handle in an init/finalize epoch,
 * callers must complete all M2N work submitted in that epoch.  Communicators,
 * windows, streams, and buffers used by that work must remain valid until it
 * completes.  Callers must also not race finalization with a host reshard call
 * using the same handle or the internal default handle. Finalization while a
 * group is active on the calling host thread returns mcclInvalidArgument.
 *
 * @param[in] handle Handle returned by mcclM2nInit, or NULL for the internal
 *                   default handle.
 *
 * @return mcclSuccess on success, or mcclInvalidArgument for an unknown or
 *         already-finalized non-NULL handle.
 */
MCCL_M2N_API mcclResult_t mcclM2nFinalize(mcclM2nHandle_t handle);

/**
 * Return detail for the most recent MCCL M2N error on the calling host thread.
 *
 * The returned string is owned by the library and remains valid until the next
 * MCCL M2N API call on the same thread.  Returns an empty string when no detail
 * is available.  The numeric mcclResult_t remains the authoritative status.
 */
MCCL_M2N_API const char* mcclM2nGetLastError(void);

/* ======================================================================
 * Group Submission
 * ====================================================================*/

/**
 * Begin recording reshard calls on the calling host thread.
 *
 * Calls to mcclReshard or mcclReshardWithWindow made before the matching
 * mcclM2nGroupEnd are recorded instead of issued immediately.  One group may
 * span handles, communicators, and streams. Calls are bucketed by handle,
 * communicator, and normalized stream; the reshard entry point and window
 * argument do not create separate execution contexts.
 * `NULL` and `musaStreamLegacy` identify the same execution context;
 * `musaStreamPerThread` remains distinct.  Buckets are submitted sequentially
 * in first-occurrence order.  Entries outside documented fused paths retain
 * submission order; fused paths may partition independent entries by topology.
 * Nested groups are flattened into the outer group; only the outermost
 * mcclM2nGroupEnd issues the recorded calls.
 *
 * The library copies tensor descriptors and their meshes while recording.
 * Tensor storage remains caller-owned and must remain valid and unmodified
 * until mcclM2nGroupEnd has issued the group and the normal stream-ordered
 * completion contract has been satisfied.  Within one execution-context
 * bucket, PACK-fused calls may share read-only source storage, but every
 * destination range must remain non-overlapping with all ranges of other
 * entries.  Calls outside the PACK path retain submission order and do
 * not currently validate cross-entry aliases, so callers must avoid overlap
 * involving a destination.  Fused grouped calls must have no ordering
 * dependency.
 *
 * Each context bucket is a collective contract: every rank in its communicator
 * must record the same bucket entries in the same order, with identical
 * descriptor metadata.  Within each connected component of context buckets
 * whose communicator memberships overlap, callers must define one common total
 * order; each rank records its participating buckets in that order.  This
 * includes distinct contexts on the same communicator.  Consistent ordering
 * across ranks avoids cyclic collective-order deadlock; the library cannot
 * detect or prevent a mismatch.  Inactive ranks still provide the same meshes,
 * placements, local shapes, tensor ranks, and dtypes as active ranks.  A group
 * must start and end on the same host thread and must not span other M2N
 * lifecycle operations.  Callers must serialize concurrent mcclM2nGroupEnd
 * calls that target the same communicator; use separate communicators for
 * independently concurrent groups.
 *
 * @return mcclSuccess.
 */
MCCL_M2N_API mcclResult_t mcclM2nGroupStart(void);

/**
 * Close one group level and, at the outermost level, issue and clear the
 * reshard group recorded by mcclM2nGroupStart.
 *
 * Calls are partitioned by handle, communicator, and normalized stream.  The
 * reshard entry point and window argument do not create separate buckets.
 * Buckets are submitted sequentially on the calling host thread in
 * first-occurrence order; buckets on distinct streams may execute concurrently
 * on the device.  Within each bucket, compatible mcclReshard calls are
 * partitioned by normalized topology and packed into staging-bounded PACK
 * submissions.  Within one bucket, PACK-fused calls may share read-only
 * source storage, but every destination range must remain non-overlapping with
 * all ranges of other entries.  Calls outside the PACK staging path
 * retain submission order and do not currently validate cross-entry aliases,
 * so callers must avoid overlap involving a destination.  Calls must have no
 * ordering dependency when fused.  Storage must not overlap across buckets
 * because cross-bucket ranges are not checked.
 * Validation and execution errors that cannot be detected while recording are
 * returned here with the original group entry index.  Remaining entries in that
 * bucket and all later buckets are not issued.  An empty group succeeds.
 *
 * @return mcclSuccess when all recorded calls are issued, mcclInvalidUsage
 *         when no group is active, mcclInvalidArgument for incompatible calls,
 *         any deferred recorded group error (for example mcclSystemError), or
 *         the first error returned while issuing a recorded reshard call.
 */
MCCL_M2N_API mcclResult_t mcclM2nGroupEnd(void);

/* ======================================================================
 * Group Abort
 * ====================================================================*/

/**
 * Discard an active M2N group on the calling host thread.
 *
 * Clears all nested levels of a group begun by mcclM2nGroupStart without
 * issuing its recorded reshard calls.  The operation is idempotent when no
 * group is active.  It does not destroy M2N handles, abort an MCCL
 * communicator, or cancel MUSA/MCCL work that has already been submitted.
 *
 * @return mcclSuccess.
 */
MCCL_M2N_API mcclResult_t mcclM2nGroupAbort(void);

/* ======================================================================
 * Resharding Entry Points
 * ====================================================================*/

/**
 * Alternative reshard entry point for callers that provide an MCCL window.
 * The current implementation does not use the caller-provided window and
 * follows mcclReshard's transport selection, including
 * MCCL_RESHARD_COPY_ALGORITHM and its PACK default.  A future
 * implementation may use the window when beneficial; callers must not assume
 * that providing one guarantees zero-copy execution.
 *
 * Both descriptors are required on every rank — they each carry one
 * side's mesh, and the library reads both meshes everywhere to compute
 * which ranks own source data and which receive it.  A rank that does
 * not participate on a given side passes a fully-formed descriptor
 * with `dataPtr = NULL` on that side, while still providing shape
 * metadata for that side so all ranks validate the same plan.
 * For communicators larger than one rank, the source and destination mesh
 * rank intervals must be disjoint. A one-rank self-copy is retained for local
 * API-contract testing.
 *
 * @param[in] handle  MCCL M2N handle returned by mcclM2nInit, or NULL for the
 *                    internal default handle.
 * @param[in] comm    MCCL communicator containing all ranks (src + dst).
 * @param[in] window  User-provided MCCL window; may be NULL. The current
 *                    implementation may not use it for best performance.
 * @param[in] src     Source-side tensor descriptor (non-NULL on every rank).
 *                    `dataPtr` may be NULL on dest-only ranks.  `mesh`,
 *                    `placements`, `ndims`, and `dtype` are required and
 *                    `ndims` / `dtype` must match `dst->ndims` /
 *                    `dst->dtype`.
 * @param[in] dst     Destination-side tensor descriptor (non-NULL on every
 *                    rank).  `dataPtr` may be NULL on source-only ranks.
 * @param[in] stream  Explicit MUSA stream, or the default stream (NULL /
 *                    `musaStreamLegacy` / `musaStreamPerThread`).  Default-
 *                    stream callers run on a library-owned non-blocking
 *                    stream from a per-(comm, device) pool.  Readiness and
 *                    completion events preserve the caller stream's ordering
 *                    before and after the reshard operation.
 *
 * @return Same error contract as mcclReshard, including its fail-stop rule for
 *         errors reported after PACK host-RMA protocol entry.
 */
MCCL_M2N_API mcclResult_t mcclReshardWithWindow(mcclM2nHandle_t handle, mcclComm_t comm,
                                                mcclWindow_t window,
                                                const mcclDistTensor_t* src,
                                                const mcclDistTensor_t* dst,
                                                musaStream_t stream);

/**
 * Copy/staging-based resharding (no caller-registered window needed).
 *
 * A communicator created with `mcclConfig_t.blocking = 0` is supported. The
 * library waits for it before accessing communicator metadata or resources and
 * returns any terminal asynchronous MCCL error.
 * For communicators larger than one rank, the source and destination mesh
 * rank intervals must be disjoint. A one-rank self-copy is retained for local
 * API-contract testing.
 *
 * @param[in] handle  MCCL M2N handle returned by mcclM2nInit, or NULL for the
 *                    internal default handle.
 * @param[in] comm    MCCL communicator containing all ranks (src + dst).
 * @param[in] src     Source-side tensor descriptor (non-NULL on every rank).
 * @param[in] dst     Destination-side tensor descriptor (non-NULL on every rank).
 * @param[in] stream  MUSA stream (explicit or default).
 *
 * @return mcclSuccess on success, mcclInvalidArgument if a precondition is
 *         violated, or another mcclResult_t reported by setup or transport
 *         operations. A pre-entry validation error enqueues no transfer work.
 *         If an error is reported after PACK host-RMA protocol work has
 *         begun, the participating communicator and M2N runtime epoch are
 *         fail-stop: all ranks must stop issuing M2N work on this communicator
 *         and coordinate communicator or process-group shutdown. Retrying the
 *         failed reshard or continuing with another tensor is unsupported;
 *         local resource quarantine is not distributed recovery.
 */
MCCL_M2N_API mcclResult_t mcclReshard(mcclM2nHandle_t handle, mcclComm_t comm,
                                      const mcclDistTensor_t* src, const mcclDistTensor_t* dst,
                                      musaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* MCCL_M2N_H_ */
