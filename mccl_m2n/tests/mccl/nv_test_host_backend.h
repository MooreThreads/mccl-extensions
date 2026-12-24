// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/* Host-only companion to nccl_m2n_backend.h. NVIDIA's .cc tests are compiled
 * without a device pass, so do not expose headers that implement device
 * barriers, atomics, or tile copies here. */
#define MCCL_M2N_BACKEND_MCCL 1

#include <musa_runtime.h>
#include <mccl.h>
#include "generated/nccl_m2n_capabilities.h"
#include "generated/nccl_m2n_api_map.h"

#define MCCL_M2N_COMM_DEVICE(properties) ((properties).musaDev)
#define MCCL_M2N_HAS_FENCED_BARRIER M2N_MCCL_CAP_FENCED_BARRIER
#define MCCL_M2N_HAS_TMA M2N_MCCL_CAP_TMA
#define MCCL_M2N_HAS_LSA_TILE_COPY (MCCL_M2N_HAS_TMA || M2N_MCCL_HAS_TMA_LSU_FALLBACK)
#define MCCLM2N_PIPE_HAS_LAUNCH_COMPLETION_EVENT M2N_MCCL_CAP_LAUNCH_COMPLETION_EVENT
#define MCCL_M2N_HAS_PIPE_LSA_RUNTIME M2N_MCCL_CAP_PIPE_LSA_RUNTIME_READY
#define MCCL_M2N_USE_SCALAR_SHARED_UNPACK 1
