// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/* Forced-include entry point for the mechanical MCCL/MUSA source facade. */
#define MCCL_M2N_BACKEND_MCCL 1

#include <musa_runtime.h>
#include <mccl.h>
#include "generated/nccl_m2n_capabilities.h"
#include "generated/nccl_m2n_api_map.h"
#include "generated/nccl_m2n_atomic_primitives.h"
#include "nccl_m2n_subset_barrier_compat.h"
#include "nccl_m2n_tma_lsu_compat.h"

/* Keep source changes narrow: only the public communicator-property field has
 * a spelling mismatch which cannot safely be expressed as a global macro. */
#define MCCL_M2N_COMM_DEVICE(properties) ((properties).musaDev)

/* Source gates use these backend-neutral spellings. */
#define MCCL_M2N_HAS_FENCED_BARRIER M2N_MCCL_CAP_FENCED_BARRIER
#define MCCL_M2N_HAS_TMA M2N_MCCL_CAP_TMA
#define MCCL_M2N_HAS_LSA_TILE_COPY (MCCL_M2N_HAS_TMA || M2N_MCCL_HAS_TMA_LSU_FALLBACK)
#define MCCLM2N_PIPE_HAS_LAUNCH_COMPLETION_EVENT M2N_MCCL_CAP_LAUNCH_COMPLETION_EVENT
#define MCCL_M2N_HAS_PIPE_LSA_RUNTIME M2N_MCCL_CAP_PIPE_LSA_RUNTIME_READY

/* Use scalar copies for PIPE shared-to-global unpack; keep other copies
 * vectorized where eligible. */
#define MCCL_M2N_USE_SCALAR_SHARED_UNPACK 1
